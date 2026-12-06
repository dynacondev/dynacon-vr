/*
 * WiVRn VR streaming
 * Copyright (C) 2026  Patrick Nicolas <patricknicolas@laposte.net>
 *
 * Fused warp fragment: per-foveated-texel gather replacing standalone
 * foveate on warped frames. Reads the shared tables SSBO (same buffer
 * foveation uploads, read-only) and the eye's source color, box-averages
 * over the table spans (same MAX_SAMPLES cap as foveation.comp), and
 * imageStores Y/CbCr directly to the encoder image. No subgroups:
 * chroma uses the widened-span union (adjacent spans are contiguous
 * partitions, so the union is exact).
 */

#version 450

#define MAX_DIM 4097
#define MAX_SAMPLES 4

layout(set = 0, binding = 1) uniform sampler2D src_color;

// Unqualified storage image formats (matching foveation.comp): the
// encoder views are R8 at 8-bit and R16 at 10-bit, and the shader must
// accept whichever the session negotiated instead of pinning one.
layout(set = 0, binding = 2) writeonly uniform image2DArray dst_y;
layout(set = 0, binding = 3) writeonly uniform image2DArray dst_cbcr;

layout(set = 0, binding = 4, std430) readonly buffer Tables
{
	uint fx[2 * MAX_DIM];
	uint fy[2 * MAX_DIM];
}
tables;

layout(push_constant) uniform WarpPush
{
	mat4 clip_to_target;
	vec4 depth_rect;
	float depth_flip;
	float density_cx;
	float density_cy;
	float _pad0;
	vec4 color_rect;
	float color_flip;
	float edge_tolerance;
	vec2 fov_ab_x;
	vec2 fov_ab_y;
	uint view_index;
	float _pad1;
} push;

layout(constant_id = 0) const int alpha_width = 0;

const mat3 color_space = mat3(
	0.2126, 0.7152, 0.0722,
	-0.1146, -0.3854, 0.5,
	0.5, -0.4542, -0.0458);

vec3 rgb_to_ycbcr(vec3 color)
{
	return transpose(color_space) * color + vec3(0, 0.5, 0.5);
}

float from_linear_to_srgb_channel(float value)
{
	if (value < 0.0031308)
		return 12.92 * value;
	else
		return 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}

vec3 from_linear_to_srgb(vec3 linear_rgb)
{
	return vec3(
		from_linear_to_srgb_channel(linear_rgb.r),
		from_linear_to_srgb_channel(linear_rgb.g),
		from_linear_to_srgb_channel(linear_rgb.b));
}

layout(location = 0) in vec2 warp_uv_src;

void main()
{
	// Foveated output texel from raster position (viewport is baked at
	// foveated size, origin 0,0). Tables give the foveation span for
	// this texel (in warp-target pixels); the warp displacement comes
	// from the interpolated source UV below. Color follows the same
	// displacement as depth: the gather is centered at the warped
	// source location with the tables-sized support.
	ivec2 out_xy = ivec2(gl_FragCoord.xy - vec2(0.5));
	uint iz = push.view_index;
	ivec3 img_size = imageSize(dst_y);
	if (out_xy.x < 0 || out_xy.y < 0 || out_xy.x >= img_size.x || out_xy.y >= img_size.y)
		return;

	// Tables span for this foveated texel (support size only; absolute
	// coords are post-warp, so only the width/height transfer to the
	// pre-warp source gather — the center comes from the warp below).
	// Compositor gates layer size == warp-target size, so target-pixel
	// spans are source-texel spans 1:1.
	uint txmin = tables.fx[MAX_DIM * iz + uint(out_xy.x)];
	uint txmax = tables.fx[MAX_DIM * iz + uint(out_xy.x) + 1u];
	uint tymin = tables.fy[MAX_DIM * iz + uint(out_xy.y)];
	uint tymax = tables.fy[MAX_DIM * iz + uint(out_xy.y) + 1u];
	uint span_w = txmax > txmin ? txmax - txmin : txmin - txmax;
	uint span_h = tymax > tymin ? tymax - tymin : tymin - tymax;
	span_w = max(span_w, 1u);
	span_h = max(span_h, 1u);

	// Warp-aware center: interpolated source sub-image UV with the
	// layer's rect/flip (uses color_rect/color_flip — the layer sub-image
	// convention). Any non-full norm_rect or flip_y flow lands here.
	vec2 cguv = vec2(warp_uv_src.x, warp_uv_src.y + push.color_flip * (1.0 - 2.0 * warp_uv_src.y));
	vec2 cuv = push.color_rect.xy + cguv * push.color_rect.zw;
	ivec2 src_size = textureSize(src_color, 0);
	vec2 center_f = cuv * vec2(src_size);
	// Box around the warped center with the tables-sized support.
	int x0 = int(floor(center_f.x - float(span_w) * 0.5));
	int y0 = int(floor(center_f.y - float(span_h) * 0.5));

	uint xstep = (span_w + uint(MAX_SAMPLES) - 1u) / uint(MAX_SAMPLES);
	uint ystep = (span_h + uint(MAX_SAMPLES) - 1u) / uint(MAX_SAMPLES);
	xstep = max(xstep, 1u);
	ystep = max(ystep, 1u);

	vec4 colour = vec4(0);
	uint count = 0u;
	for (uint yy = 0u; yy < span_h; yy += ystep)
	{
		for (uint xx = 0u; xx < span_w; xx += xstep)
		{
			ivec2 p = ivec2(x0 + int(xx), y0 + int(yy));
			p = clamp(p, ivec2(0), src_size - ivec2(1));
			colour += texelFetch(src_color, p, 0);
			++count;
		}
	}
	colour /= float(max(count, 1u));
	// Alpha is preserved from the source (averaged like color), matching
	// straight foveate (which carries sum.w). Depth layers are usually
	// opaque (alpha 1), so this is a no-op there; ALPHA_BLEND + depth
	// keeps transparency instead of crushing to opaque.
	colour.rgb = rgb_to_ycbcr(from_linear_to_srgb(colour.rgb));

	imageStore(dst_y, ivec3(out_xy, int(iz)), vec4(colour.x));

	if ((out_xy.x & 1) == 0 && (out_xy.y & 1) == 0)
	{
		// Chroma union width from the neighbour spans (same contiguous-
		// partition exactness as before), centered at the same warped
		// location. Clamp the +2 table index to the foveated width
		// (tables hold width+1 valid entries).
		uint ix2 = min(uint(out_xy.x) + 2u, uint(img_size.x));
		uint iy2 = min(uint(out_xy.y) + 2u, uint(img_size.y));
		uint nxmax = tables.fx[MAX_DIM * iz + ix2];
		uint nymax = tables.fy[MAX_DIM * iz + iy2];
		uint w2 = span_w + (nxmax > txmax ? nxmax - txmax : txmax - nxmax);
		uint h2 = span_h + (nymax > tymax ? nymax - tymax : tymax - nymax);
		// Fresh re-gather with 2x stride cap (not bit-identical to the
		// subgroup average in foveation.comp, ~2x chroma taps —
		// intentional, same support, negligible cost at half res).
		w2 = max(w2, 1u);
		h2 = max(h2, 1u);
		int cx0 = int(floor(center_f.x - float(w2) * 0.5));
		int cy0 = int(floor(center_f.y - float(h2) * 0.5));
		uint xs2 = (w2 + uint(MAX_SAMPLES * 2) - 1u) / uint(MAX_SAMPLES * 2);
		uint ys2 = (h2 + uint(MAX_SAMPLES * 2) - 1u) / uint(MAX_SAMPLES * 2);
		xs2 = max(xs2, 1u);
		ys2 = max(ys2, 1u);
		vec4 sum = vec4(0);
		uint c2 = 0u;
		for (uint yy = 0u; yy < h2; yy += ys2)
		{
			for (uint xx = 0u; xx < w2; xx += xs2)
			{
				ivec2 p = clamp(ivec2(cx0 + int(xx), cy0 + int(yy)), ivec2(0), src_size - ivec2(1));
				sum += texelFetch(src_color, p, 0);
				++c2;
			}
		}
		float inv_c2 = 1.0 / float(max(c2, 1u));
		sum *= inv_c2;
		float avg_alpha = sum.a;
		sum.rgb = rgb_to_ycbcr(from_linear_to_srgb(sum.rgb));
		imageStore(dst_cbcr, ivec3(out_xy.x / 2, out_xy.y / 2, int(iz)), vec4(sum.y, sum.z, 0, 0));

		if (alpha_width > 0)
		{
			int offset = alpha_width * int(iz);
			imageStore(dst_y, ivec3(offset + out_xy.x / 2, out_xy.y / 2, 2), vec4(avg_alpha, 0, 0, 0));
			imageStore(dst_cbcr, ivec3(offset + out_xy.x / 2, out_xy.y / 2, 2), vec4(0.5, 0.5, 0, 0));
		}
	}
}
