/*
 * WiVRn VR streaming
 * Copyright (C) 2026  Patrick Nicolas <patricknicolas@laposte.net>
 *
 * Fused mesh warp vertex stage: defoveate tap from the shared solve,
 * depth bleed, sky rule, reverse-Z, then output fold to foveated NDC
 * so the rasterizer covers the foveated image directly. The fragment
 * then gathers per-foveated-texel (replacing standalone foveate).
 */

#version 450

layout(location = 0) in vec2 in_uv;

layout(set = 0, binding = 0) uniform sampler2D src_depth;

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

layout(constant_id = 0) const bool REVERSE_Z = true;
layout(constant_id = 1) const float LAMBDA_X = 0.5;
layout(constant_id = 2) const float LAMBDA_Y = 0.5;

layout(location = 0) out vec2 warp_guv;
layout(location = 1) out float warp_bleed;

float defoveate_axis(float x_fov, float a, float b, float lambda, float c)
{
	if (abs(a) < 1e-6)
		return x_fov;
	return lambda / a * tan(a * x_fov + b) + c;
}

float foveate_axis(float x_src, float a, float b, float lambda, float c)
{
	if (abs(a) < 1e-6)
		return x_src;
	return (atan(a * (x_src - c) / lambda) - b) / a;
}

void main()
{
	float cx_ndc = push.density_cx * 2.0 - 1.0;
	float cy_ndc = 1.0 - push.density_cy * 2.0;
	vec2 x_fov = in_uv * 2.0 - 1.0;
	vec2 X_src = vec2(
		defoveate_axis(x_fov.x, push.fov_ab_x.x, push.fov_ab_x.y, LAMBDA_X, cx_ndc),
		defoveate_axis(x_fov.y, push.fov_ab_y.x, push.fov_ab_y.y, LAMBDA_Y, cy_ndc));
	vec2 guv = X_src * 0.5 + 0.5;
	vec2 dguv = vec2(guv.x, guv.y + push.depth_flip * (1.0 - 2.0 * guv.y));
	vec2 duv = push.depth_rect.xy + dguv * push.depth_rect.zw;

	float zraw = textureLod(src_depth, duv, 0.0).x;
	float z = REVERSE_Z ? 1.0 - zraw : zraw;

	if (z >= 1.0 - 1e-6)
		z = 1.0;

	float zn = z * 2.0 - 1.0;
	vec2 texel = 1.0 / vec2(textureSize(src_depth, 0));
	vec4 g0 = textureGather(src_depth, duv, 0);
	vec4 g1 = textureGather(src_depth, duv + vec2(texel.x, 0.0), 0);
	vec4 g2 = textureGather(src_depth, duv + vec2(0.0, texel.y), 0);
	vec4 g3 = textureGather(src_depth, duv + texel, 0);
	vec4 c0 = REVERSE_Z ? 1.0 - g0 : g0;
	vec4 c1 = REVERSE_Z ? 1.0 - g1 : g1;
	vec4 c2 = REVERSE_Z ? 1.0 - g2 : g2;
	vec4 c3 = REVERSE_Z ? 1.0 - g3 : g3;
	float m01 = min(min(min(c0.x, c0.y), min(c0.z, c0.w)), min(min(c1.x, c1.y), min(c1.z, c1.w)));
	float m23 = min(min(min(c2.x, c2.y), min(c2.z, c2.w)), min(min(c3.x, c3.y), min(c3.z, c3.w)));
	float outlier = min(m01, m23);
	// Multi-scale bleed, same as the vertex bleed: wide MIN over the
	// sec^2 footprint (exactly 1 at the gaze, up to 4 peripherally),
	// sparse by design (misses only streak, never invents).
	{
		float tx = push.fov_ab_x.x * x_fov.x + push.fov_ab_x.y;
		float ty = push.fov_ab_y.x * x_fov.y + push.fov_ab_y.y;
		float sec2x = 1.0 + tan(tx) * tan(tx);
		float sec2y = 1.0 + tan(ty) * tan(ty);
		vec2 wide_step = clamp(vec2(sec2x, sec2y), vec2(1.0), vec2(4.0)) * texel;
		vec4 w0 = g0; // identical tap (see above), reuse — one gather saved per vertex
		vec4 w1 = textureGather(src_depth, duv + vec2(wide_step.x, 0.0), 0);
		vec4 w2 = textureGather(src_depth, duv + vec2(0.0, wide_step.y), 0);
		vec4 w3 = textureGather(src_depth, duv + wide_step, 0);
		vec4 wc0 = REVERSE_Z ? 1.0 - w0 : w0;
		vec4 wc1 = REVERSE_Z ? 1.0 - w1 : w1;
		vec4 wc2 = REVERSE_Z ? 1.0 - w2 : w2;
		vec4 wc3 = REVERSE_Z ? 1.0 - w3 : w3;
		float wm01 = min(min(min(wc0.x, wc0.y), min(wc0.z, wc0.w)), min(min(wc1.x, wc1.y), min(wc1.z, wc1.w)));
		float wm23 = min(min(min(wc2.x, wc2.y), min(wc2.z, wc2.w)), min(min(wc3.x, wc3.y), min(wc3.z, wc3.w)));
		outlier = min(outlier, min(wm01, wm23));
	}
	float outlier_n = outlier * 2.0 - 1.0;
	if (zn - outlier_n > push.edge_tolerance)
		z = outlier;
	// Foreground-bias outcome for the fragment's color support: how far
	// this vertex's depth was dragged toward the bleed MIN, relative to
	// the collapse threshold. 0 away from silhouettes (rest taps stay
	// bit-identical), ramping to 1 across hard depth steps. Interpolated
	// across the raster, it lets the fragment narrow its gather box
	// where the interpolated center mixes foreground/background source
	// while retained depth claims foreground.
	float bleed_excess = (zn - outlier_n) / max(push.edge_tolerance, 1e-9);
	warp_bleed = clamp((bleed_excess - 1.0) * 0.25, 0.0, 1.0);

	vec4 clip_pos = vec4(guv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0);
	vec4 result = push.clip_to_target * clip_pos;

	if (result.w > 0.0)
		result.z = min(result.z, result.w);

	// Target NDC -> foveated NDC fold (analytic inverse of defoveate).
	// w<=0 still clips (no abs(w) mirror-project).
	vec2 target_ndc = result.xy / max(result.w, 1e-9);
	vec2 fov_raw = vec2(
		foveate_axis(target_ndc.x, push.fov_ab_x.x, push.fov_ab_x.y, LAMBDA_X, cx_ndc),
		-foveate_axis(target_ndc.y, push.fov_ab_y.x, push.fov_ab_y.y, LAMBDA_Y, cy_ndc));
	vec2 fov_ndc = fov_raw;
	// Pre-warp source UV for the fragment's backward lookup. guv is the
	// mesh's own inverse map: interpolated across the warped raster, at
	// output p it holds the unwarped source of the vertex covering p.
	// The fragment inverts the unwarped map (foveate) to recover that
	// vertex's rest output position and gathers the true table spans
	// there — no shift arithmetic, so no sign, scale-step, or width
	// approximation. guv is pre-fold, so clamping below is irrelevant
	// to it.
	// Clamp the fold to the raster range: tan/atan stay finite inside
	// the solve, but prediction deltas can push target NDC slightly
	// outside [-1,1]; clamping keeps the overscan ring sealed instead
	// of spraying verts to infinity.
	fov_ndc = clamp(fov_ndc, vec2(-1.05), vec2(1.05));

	gl_Position = vec4(fov_ndc * result.w, (result.z + result.w) * 0.5, result.w);
	warp_guv = guv;
}
