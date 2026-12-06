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

layout(location = 0) in vec2 warp_disp;

void main()
{
	// Foveated output texel from raster position (viewport is baked at
	// foveated size, origin 0,0). The box is this texel's absolute
	// table span shifted by the interpolated warp displacement below,
	// so color follows the same displacement as depth with ring-exact
	// support (matching foveation.comp at zero warp).
	ivec2 out_xy = ivec2(gl_FragCoord.xy - vec2(0.5));
	uint iz = push.view_index;
	ivec3 img_size = imageSize(dst_y);
	if (out_xy.x < 0 || out_xy.y < 0 || out_xy.x >= img_size.x || out_xy.y >= img_size.y)
		return;

	// Absolute span bounds from the tables — the same source the plain
	// foveate path gathers (order-normalized, so the upload-time flip
	// is absorbed here and no rect/flip math is needed). The box is the
	// absolute span shifted by the measured warp displacement, so
	// support stays ring-exact like plain foveate instead of bowed like
	// an analytic-centered box. At zero warp the shift is 0 and taps
	// match foveation.comp exactly.
	// Compositor gates layer size == warp-target size, so target-pixel
	// spans are source-texel spans 1:1.
	uint ex0 = tables.fx[MAX_DIM * iz + uint(out_xy.x)];
	uint ex1 = tables.fx[MAX_DIM * iz + uint(out_xy.x) + 1u];
	uint ey0 = tables.fy[MAX_DIM * iz + uint(out_xy.y)];
	uint ey1 = tables.fy[MAX_DIM * iz + uint(out_xy.y) + 1u];
	uint lxmin = ex0 < ex1 ? ex0 : ex1;
	uint lxmax = ex0 < ex1 ? ex1 : ex0;
	uint lymin = ey0 < ey1 ? ey0 : ey1;
	uint lymax = ey0 < ey1 ? ey1 : ey0;
	uint span_w = lxmax - lxmin;
	uint span_h = lymax - lymin;
	span_w = max(span_w, 1u);
	span_h = max(span_h, 1u);

	// Measured warp displacement, output texels -> source texels.
	// Sign: output p is covered by the vertex resting at q = p - d,
	// so the box shifts by -S'(p)*d where S' is the table direction
	// (+span where tables increase, -span where they decrease —
	// warped Y tables decrease under the GL-ordered flip, X
	// increases). One output texel covers span_w/h source texels
	// locally, so the output-space shift scales by the span width.
	ivec2 src_size = textureSize(src_color, 0);
	float dir_x = ex1 >= ex0 ? 1.0 : -1.0;
	float dir_y = ey1 >= ey0 ? 1.0 : -1.0;
	vec2 shift_out = -warp_disp * 0.5 * vec2(float(img_size.x), float(img_size.y));
	vec2 d_src = vec2(shift_out.x * dir_x * float(span_w), shift_out.y * dir_y * float(span_h));
	// Bound the shift before float->int: w<=0-saturated verts can
	// report ~1e9 NDC, and int() of that is UB. Clamp generously
	// (anything past the image clamps to an edge smear anyway).
	vec2 shift_bound = vec2(src_size) + vec2(float(span_w), float(span_h));
	d_src = clamp(d_src, -shift_bound, shift_bound);
	// Snap sub-quantization shifts to zero: rest residual is
	// float noise (~1e-7..1e-3 texels) but floor(int + eps) flips a
	// full texel for negative eps, which would cost ~half the 1:1
	// foveal pixels their exact tap. 0.015 is far above the noise
	// and far below visible motion.
	d_src = mix(d_src, vec2(0.0), lessThan(abs(d_src), vec2(0.015)));
	// Box around the shifted absolute span (fractional shift, same
	// integer lattice foveation.comp walks — count stays span-sized).
	int x0 = int(floor(float(lxmin) + d_src.x));
	int y0 = int(floor(float(lymin) + d_src.y));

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
		// Chroma union width from the neighbour spans: the two spans
		// share boundary ex1/ey1 (adjacent spans are contiguous
		// partitions), so the union is [min, max] of the three edges —
		// exact. Clamp the +2 table index to the foveated width
		// (tables hold width+1 valid entries). Same warp shift,
		// scaled by the union width over its 2 output texels.
		uint ix2 = min(uint(out_xy.x) + 2u, uint(img_size.x));
		uint iy2 = min(uint(out_xy.y) + 2u, uint(img_size.y));
		uint ex2 = tables.fx[MAX_DIM * iz + ix2];
		uint ey2 = tables.fy[MAX_DIM * iz + iy2];
		uint ux0 = lxmin < ex2 ? lxmin : ex2;
		uint ux1 = lxmax > ex2 ? lxmax : ex2;
		uint uy0 = lymin < ey2 ? lymin : ey2;
		uint uy1 = lymax > ey2 ? lymax : ey2;
		uint w2 = ux1 - ux0;
		uint h2 = uy1 - uy0;
		// Fresh re-gather with 2x stride cap (not bit-identical to the
		// subgroup average in foveation.comp, ~2x chroma taps —
		// intentional, same support, negligible cost at half res).
		w2 = max(w2, 1u);
		h2 = max(h2, 1u);
		vec2 d_chr = vec2(shift_out.x * dir_x * float(w2) * 0.5, shift_out.y * dir_y * float(h2) * 0.5);
		d_chr = clamp(d_chr, -shift_bound, shift_bound);
		d_chr = mix(d_chr, vec2(0.0), lessThan(abs(d_chr), vec2(0.015)));
		int cx0 = int(floor(float(ux0) + d_chr.x));
		int cy0 = int(floor(float(uy0) + d_chr.y));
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
