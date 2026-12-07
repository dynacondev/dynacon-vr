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

// Early fragment tests: color leaves via imageStore side effects,
// which a late depth test cannot roll back. Without this, two warped
// triangles covering one pixel both store and last-completion wins —
// depth says foreground while color flickers fg/bg at every fold.
// Early-z kills occluded fragments before they execute the store, so
// ROP primitive order makes foreground win deterministically.
layout(early_fragment_tests) in;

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
layout(constant_id = 1) const float LAMBDA_X = 0.5;
layout(constant_id = 2) const float LAMBDA_Y = 0.5;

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

layout(location = 0) in vec2 warp_guv;
layout(location = 1) in float warp_bleed;

float foveate_axis(float x_src, float a, float b, float lambda, float c)
{
	if (abs(a) < 1e-6)
		return x_src;
	return (atan(a * (x_src - c) / lambda) - b) / a;
}

void main()
{
	// Foveated output texel from raster position (viewport is baked at
	// foveated size, origin 0,0). The box is the true table span at
	// this texel's backward-flow rest position (see below), so color
	// follows the same displacement as depth with exact local support
	// (matching foveation.comp bit-for-bit at zero warp).
	ivec2 out_xy = ivec2(gl_FragCoord.xy - vec2(0.5));
	uint iz = push.view_index;
	ivec3 img_size = imageSize(dst_y);
	if (out_xy.x < 0 || out_xy.y < 0 || out_xy.x >= img_size.x || out_xy.y >= img_size.y)
		return;

	// Backward-flow span lookup. warp_guv interpolates the mesh's own
	// inverse map: at this output it holds the unwarped source of the
	// covering vertex. Invert the unwarped map (foveate) to recover
	// that vertex's rest output position in texel units (raster NDC is
	// wire-ordered: NDC.x = fx, NDC.y = -fy after the vertex Y flip),
	// then gather the true table spans covering it — the warped frame
	// resampled from the rest-foveated image. Exact under translation
	// and span crossing (true local spans, never modeled ones; unit
	// footprint is approximate under stretch); at rest the deadband
	// below restores this texel exactly and taps match foveation.comp
	// bit-for-bit away from depth silhouettes (where bleed erosion
	// below intentionally narrows support).
	// Compositor gates layer size == warp-target size, so target-pixel
	// spans are source-texel spans 1:1.
	ivec2 src_size = textureSize(src_color, 0);
	float cx_ndc = push.density_cx * 2.0 - 1.0;
	float cy_ndc = 1.0 - push.density_cy * 2.0;
	vec2 Xsrc = warp_guv * 2.0 - 1.0;
	vec2 xq = vec2(
		foveate_axis(Xsrc.x, push.fov_ab_x.x, push.fov_ab_x.y, LAMBDA_X, cx_ndc),
		foveate_axis(Xsrc.y, push.fov_ab_y.x, push.fov_ab_y.y, LAMBDA_Y, cy_ndc));
	vec2 q_rest = vec2((xq.x + 1.0) * 0.5 * float(img_size.x), (1.0 - xq.y) * 0.5 * float(img_size.y));
	vec2 p_ctr = vec2(out_xy) + vec2(0.5);
	vec2 q_err = q_rest - p_ctr;
	// Snap rest noise to exact: interpolation + atan lib error is
	// ~1e-3 texels; anything below 0.02 is rest, and must take the
	// single rest span (not a 2-span union) to match foveation.comp.
	bool at_rest = abs(q_err.x) < 0.02 && abs(q_err.y) < 0.02;
	if (at_rest)
		q_rest = p_ctr;
	// Texel indices overlapped by the displaced unit footprint
	// [q-0.5, q+0.5]: up to two spans per axis under motion, exactly
	// this texel when snapped.
	int jx0 = at_rest ? out_xy.x : int(floor(q_rest.x - 0.5));
	int jx1 = at_rest ? out_xy.x : int(floor(q_rest.x - 0.5)) + 1;
	int jy0 = at_rest ? out_xy.y : int(floor(q_rest.y - 0.5));
	int jy1 = at_rest ? out_xy.y : int(floor(q_rest.y - 0.5)) + 1;
	jx0 = clamp(jx0, 0, img_size.x - 1);
	// Upper footprint index clamps to the last valid *span*
	// (not edge): the +1 edge read below must land on index W,
	// the last valid table entry. Clamping to W would read W+1
	// (stale fill), exploding the box to near-full-source width.
	jx1 = clamp(jx1, 0, img_size.x - 1);
	jy0 = clamp(jy0, 0, img_size.y - 1);
	jy1 = clamp(jy1, 0, img_size.y - 1);
	// Absolute span bounds over j0..j1 (order-normalized: the flip is
	// absorbed here, no rect/flip math needed — the upload baked it).
	uint exA = tables.fx[MAX_DIM * iz + uint(jx0)];
	uint exB = tables.fx[MAX_DIM * iz + uint(jx1) + 1u];
	uint eyA = tables.fy[MAX_DIM * iz + uint(jy0)];
	uint eyB = tables.fy[MAX_DIM * iz + uint(jy1) + 1u];
	uint lxmin = exA < exB ? exA : exB;
	uint lxmax = exA < exB ? exB : exA;
	uint lymin = eyA < eyB ? eyA : eyB;
	uint lymax = eyA < eyB ? eyB : eyA;
	uint span_w = lxmax - lxmin;
	uint span_h = lymax - lymin;
	span_w = max(span_w, 1u);
	span_h = max(span_h, 1u);
	// Bleed-driven erosion: where the covering geometry was
	// foreground-collapsed, the interpolated center mixes fg/bg source
	// while retained depth claims foreground, so trim the box edges
	// (typically background) instead of averaging the full span.
	// warp_bleed == 0 away from silhouettes: keep == 1 exactly, taps
	// bit-identical to foveation.comp.
	float keep = 1.0 - 0.5 * warp_bleed;
	float inset_x = float(span_w) * (1.0 - keep) * 0.5;
	float inset_y = float(span_h) * (1.0 - keep) * 0.5;
	uint cut_x = uint(inset_x);
	uint cut_y = uint(inset_y);
	// Same integer lattice foveation.comp walks — count stays
	// span-sized.
	int x0 = int(lxmin) + int(cut_x);
	int y0 = int(lymin) + int(cut_y);
	span_w = span_w - 2u * cut_x;
	span_h = span_h - 2u * cut_y;
	span_w = max(span_w, 1u);
	span_h = max(span_h, 1u);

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
		// Chroma union over the displaced footprint: even-align the
		// displaced base (the &1 gate above anchors chroma to even
		// luma texels; the displaced base can be odd) and extend to
		// the +3 edge so both displaced luma footprints are fully
		// covered. At rest the base is this texel (already even) with
		// the +2 edge, reproducing the plain union exactly.
		uint jxe = at_rest ? uint(out_xy.x) : (uint(jx0) & ~1u);
		uint jye = at_rest ? uint(out_xy.y) : (uint(jy0) & ~1u);
		uint ix2 = min(jxe + (at_rest ? 2u : 3u), uint(img_size.x));
		uint iy2 = min(jye + (at_rest ? 2u : 3u), uint(img_size.y));
		uint ex0 = tables.fx[MAX_DIM * iz + jxe];
		uint ey0 = tables.fy[MAX_DIM * iz + jye];
		uint ex2 = tables.fx[MAX_DIM * iz + ix2];
		uint ey2 = tables.fy[MAX_DIM * iz + iy2];
		// Union over {luma span, even base edge, +2/+3 edge}: at rest
		// the luma span is [e_out, e_out+1] and ex0/ex2 are its exact
		// edges, so min/max are no-ops and the plain union reproduces.
		uint ux0 = lxmin < ex2 ? lxmin : ex2;
		ux0 = ux0 < ex0 ? ux0 : ex0;
		uint ux1 = lxmax > ex2 ? lxmax : ex2;
		ux1 = ux1 > ex0 ? ux1 : ex0;
		uint uy0 = lymin < ey2 ? lymin : ey2;
		uy0 = uy0 < ey0 ? uy0 : ey0;
		uint uy1 = lymax > ey2 ? lymax : ey2;
		uy1 = uy1 > ey0 ? uy1 : ey0;
		uint w2 = ux1 - ux0;
		uint h2 = uy1 - uy0;
		// Fresh re-gather with 2x stride cap (not bit-identical to the
		// subgroup average in foveation.comp, ~2x chroma taps —
		// intentional, same support, negligible cost at half res).
		w2 = max(w2, 1u);
		h2 = max(h2, 1u);
		// Same bleed erosion as luma (keep computed above): the chroma
		// union is already coarse, so trim it identically rather than
		// reintroducing background at half rate.
		float inset_cx = float(w2) * (1.0 - keep) * 0.5;
		float inset_cy = float(h2) * (1.0 - keep) * 0.5;
		uint ccut_x = uint(inset_cx);
		uint ccut_y = uint(inset_cy);
		int cx0 = int(ux0) + int(ccut_x);
		int cy0 = int(uy0) + int(ccut_y);
		w2 = w2 - 2u * ccut_x;
		h2 = h2 - 2u * ccut_y;
		w2 = max(w2, 1u);
		h2 = max(h2, 1u);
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
		// Alpha averaged over the luma support (colour.a survived the
		// rgb overwrite above), matching straight foveate's per-span
		// sum.w — the chroma union below is double-width and would
		// mistint transparency edges.
		float avg_alpha = colour.a;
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
