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

layout(set = 0, binding = 2, r16) writeonly uniform image2DArray dst_y;
layout(set = 0, binding = 3, rg16) writeonly uniform image2DArray dst_cbcr;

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

void main()
{
	// Foveated output texel from raster position (viewport is baked at
	// foveated size, origin 0,0).
	ivec2 out_xy = ivec2(gl_FragCoord.xy - vec2(0.5));
	uint iz = push.view_index;
	ivec3 img_size = imageSize(dst_y);
	if (out_xy.x < 0 || out_xy.y < 0 || out_xy.x >= img_size.x || out_xy.y >= img_size.y)
		return;

	uint xmin = tables.fx[MAX_DIM * iz + uint(out_xy.x)];
	uint xmax = tables.fx[MAX_DIM * iz + uint(out_xy.x) + 1u];
	uint ymin = tables.fy[MAX_DIM * iz + uint(out_xy.y)];
	uint ymax = tables.fy[MAX_DIM * iz + uint(out_xy.y) + 1u];
	if (xmin > xmax)
	{
		uint tmp = xmin;
		xmin = xmax;
		xmax = tmp;
	}
	if (ymin > ymax)
	{
		uint tmp = ymin;
		ymin = ymax;
		ymax = tmp;
	}
	// Clamp against the source image (same belt-and-braces as depth_pack).
	ivec2 src_size = textureSize(src_color, 0);
	xmin = min(xmin, uint(src_size.x));
	xmax = min(xmax, uint(src_size.x));
	ymin = min(ymin, uint(src_size.y));
	ymax = min(ymax, uint(src_size.y));

	uint xstep = (xmax > xmin ? (xmax - xmin + uint(MAX_SAMPLES) - 1u) / uint(MAX_SAMPLES) : 1u);
	uint ystep = (ymax > ymin ? (ymax - ymin + uint(MAX_SAMPLES) - 1u) / uint(MAX_SAMPLES) : 1u);
	xstep = max(xstep, 1u);
	ystep = max(ystep, 1u);

	vec4 colour = vec4(0);
	uint count = 0u;
	for (uint y = ymin; y < ymax; y += ystep)
	{
		for (uint x = xmin; x < xmax; x += xstep)
		{
			colour.rgb += texelFetch(src_color, ivec2(x, y), 0).rgb;
			colour.a += 1.0;
			++count;
		}
	}
	colour /= float(max(count, 1u));
	// Alpha: source has none on this path (opaque-emitting, matching the
	// plain warped chain); keep the channel at 1 so chroma/alpha packing
	// below stays identical.
	colour.a = 1.0;
	colour.rgb = rgb_to_ycbcr(from_linear_to_srgb(colour.rgb));

	imageStore(dst_y, ivec3(out_xy, int(iz)), vec4(colour.x));

	if ((out_xy.x & 1) == 0 && (out_xy.y & 1) == 0)
	{
		uint xmax2 = tables.fx[MAX_DIM * iz + uint(out_xy.x) + 2u];
		uint ymax2 = tables.fy[MAX_DIM * iz + uint(out_xy.y) + 2u];
		// Union with the neighbour span (contiguous partitions).
		uint xlo = min(xmin, min(xmax, xmax2));
		uint xhi = max(xmin, max(xmax, xmax2));
		uint ylo = min(ymin, min(ymax, ymax2));
		uint yhi = max(ymin, max(ymax, ymax2));
		xlo = min(xlo, uint(src_size.x));
		xhi = min(xhi, uint(src_size.x));
		ylo = min(ylo, uint(src_size.y));
		yhi = min(yhi, uint(src_size.y));
		uint xs2 = (xhi > xlo ? (xhi - xlo + uint(MAX_SAMPLES * 2) - 1u) / uint(MAX_SAMPLES * 2) : 1u);
		uint ys2 = (yhi > ylo ? (yhi - ylo + uint(MAX_SAMPLES * 2) - 1u) / uint(MAX_SAMPLES * 2) : 1u);
		xs2 = max(xs2, 1u);
		ys2 = max(ys2, 1u);
		vec4 sum = vec4(0);
		uint c2 = 0u;
		for (uint y = ylo; y < yhi; y += ys2)
		{
			for (uint x = xlo; x < xhi; x += xs2)
			{
				vec3 c = texelFetch(src_color, ivec2(x, y), 0).rgb;
				sum.rgb += c;
				++c2;
			}
		}
		sum.rgb /= float(max(c2, 1u));
		sum.rgb = rgb_to_ycbcr(from_linear_to_srgb(sum.rgb));
		imageStore(dst_cbcr, ivec3(out_xy.x / 2, out_xy.y / 2, int(iz)), vec4(sum.y, sum.z, 0, 0));

		if (alpha_width > 0)
		{
			int offset = alpha_width * int(iz);
			imageStore(dst_y, ivec3(offset + out_xy.x / 2, out_xy.y / 2, 2), vec4(1.0, 0, 0, 0));
			imageStore(dst_cbcr, ivec3(offset + out_xy.x / 2, out_xy.y / 2, 2), vec4(0.5, 0.5, 0, 0));
		}
	}
}
