/*
 * WiVRn VR streaming
 * Copyright (C) 2026  Patrick Nicolas <patricknicolas@laposte.net>
 *
 * Baseline mesh warp, vertex stage: foveated-density grid lookup with
 * narrow + wide foreground-bias collapse, then a single clip->clip warp.
 *
 * in_uv is a uniform grid in foveated s-space (interior [0,1], overscan
 * ring extending whole cells beyond each edge — never renormalized, so
 * the frustum edge stays exactly 0.0/1.0 and the perimeter pin below
 * keeps testing the right verts). It is mapped through the SAME
 * defoveate(a,b,lambda,c) the color foveation tables are solved from
 * (per-commit push, per-eye), so mesh breakpoints match color
 * foveation by construction. Output is full-res: no foveated fold —
 * the foveation compute runs after this pass.
 */

#version 450

layout(location = 0) in vec2 in_uv;

layout(set = 0, binding = 0) uniform sampler2D src_depth;

layout(push_constant) uniform WarpPush
{
	mat4 clip_to_target;
	vec2 density_c; // NDC center (cx, cy), same convention as the tables solve
	vec2 fov_ab_x; // (a,b) foveation shape, x axis, this eye
	vec2 fov_ab_y; // (a,b) foveation shape, y axis, this eye
	float flip_src_v; // 1 = mirror V tap (Vulkan-stored source)
	float _pad;
}
push;

layout(constant_id = 0) const bool REVERSE_Z = true;
layout(constant_id = 1) const float LAMBDA_X = 0.5;
layout(constant_id = 2) const float LAMBDA_Y = 0.5;

layout(location = 0) noperspective out vec2 src_uv;
layout(location = 1) noperspective out vec2 v_depth_nd;
// v_depth_nd carries the guide-depth pair (clip_z, clip_w), computed post FAR
// clamp and post w<=0 collapse: the fragment divides noperspective(z) by
// noperspective(w), which is exactly the rasterizer's linear-clip-divide.
// Must be noperspective, NOT smooth: smooth/smooth double-divides by w
// (smooth(z)/smooth(w) = nopersp(z/w)), wrong by the full fg-bg gap on
// stretch triangles and unbounded on mixed w<=0 triangles. Do NOT
// pre-divide in the vertex: perspective-correct interpolation of the
// per-vertex quotient is a different nonlinear mean from the quotient of
// interpolations (off by clip_w even on constant triangles), and the 1/w
// reciprocal destroys precision on mixed-collapse triangles.

float defoveate_axis(float x_fov, float a, float b, float lambda, float c)
{
	if (abs(a) < 1e-6)
		return x_fov;
	return lambda / a * tan(a * x_fov + b) + c;
}

void main()
{
	// Grid UV -> foveated NDC -> defoveated source NDC. Edge-pinned by
	// the solve (f(-1)=-1, f(1)=1); identity when a=b=0 (foveated size
	// covers the source on that axis).
	vec2 x_fov = in_uv * 2.0 - 1.0;
	vec2 X_src = vec2(
		defoveate_axis(x_fov.x, push.fov_ab_x.x, push.fov_ab_x.y, LAMBDA_X, push.density_c.x),
		defoveate_axis(x_fov.y, push.fov_ab_y.x, push.fov_ab_y.y, LAMBDA_Y, push.density_c.y));
	// Pole seal: the solve only covers x in [-1,1]; ring verts evaluate
	// outside, and at edge gaze the far edge nears the tan pole. Clamp
	// keeps the ring sealed (interior never touches it). Do NOT
	// renormalize the ring into [0,1]: the frustum edge must stay
	// exactly 0.0/1.0 for the perimeter pin below.
	X_src = clamp(X_src, vec2(-1.1), vec2(1.1));
	vec2 guv = X_src * 0.5 + 0.5;
	// GL-layout tap: the mesh clip below maps guv.y=0 to the
	// frustum-down ray, so GL-stored layers sample directly while
	// Vulkan-stored layers mirror V into the same space. src_uv carries
	// the SAME flipped coordinate to the fragment: color and depth must
	// sample one location, or color smears mirrored against geometry.
	vec2 duv = vec2(guv.x, mix(guv.y, 1.0 - guv.y, push.flip_src_v));

	float zraw = textureLod(src_depth, duv, 0.0).x;
	float z = REVERSE_Z ? 1.0 - zraw : zraw;

	if (z >= 1.0 - 1e-6)
		z = 1.0;

	// Narrow 3x3 foreground-bias collapse: MIN over the 3x3 texel block
	// around the tap texel. The four gathers sit at the diagonal
	// half-texel offsets so their union is phase-invariant (same texels
	// at every sub-texel phase) — a corner-anchored union shifts
	// coverage with phase and drags asymmetrically under motion.
	float zn = z * 2.0 - 1.0;
	vec2 texel = 1.0 / vec2(textureSize(src_depth, 0));
	vec2 h = 0.5 * texel;
	vec4 g0 = textureGather(src_depth, duv + vec2(-h.x, -h.y), 0);
	vec4 g1 = textureGather(src_depth, duv + vec2(+h.x, -h.y), 0);
	vec4 g2 = textureGather(src_depth, duv + vec2(-h.x, +h.y), 0);
	vec4 g3 = textureGather(src_depth, duv + vec2(+h.x, +h.y), 0);
	vec4 c0 = REVERSE_Z ? 1.0 - g0 : g0;
	vec4 c1 = REVERSE_Z ? 1.0 - g1 : g1;
	vec4 c2 = REVERSE_Z ? 1.0 - g2 : g2;
	vec4 c3 = REVERSE_Z ? 1.0 - g3 : g3;
	float m01 = min(min(min(c0.x, c0.y), min(c0.z, c0.w)), min(min(c1.x, c1.y), min(c1.z, c1.w)));
	float m23 = min(min(min(c2.x, c2.y), min(c2.z, c2.w)), min(min(c3.x, c3.y), min(c3.z, c3.w)));
	float outlier = min(m01, m23);
	// Wide symmetric MIN over the sec^2 footprint (~1 texel at the
	// gaze, up to 4 peripherally; diagonal blocks reach Chebyshev
	// distance 2 at some phases): diagonal quadrants at
	// (+/-wx, +/-wy) so coverage is symmetric in all four directions.
	// Peripheral quads span several source texels, so the narrow tier
	// alone leaves background-depth verts unwelded and foreground
	// tears. Narrow + wide are a symmetric pair — never extend one
	// quadrant alone (that drags directionally under motion).
	{
		float tx = push.fov_ab_x.x * x_fov.x + push.fov_ab_x.y;
		float ty = push.fov_ab_y.x * x_fov.y + push.fov_ab_y.y;
		float sec2x = 1.0 + tan(tx) * tan(tx);
		float sec2y = 1.0 + tan(ty) * tan(ty);
		vec2 wide_step = clamp(vec2(sec2x, sec2y), vec2(1.0), vec2(4.0)) * texel;
		vec4 w0 = textureGather(src_depth, duv + vec2(-wide_step.x, -wide_step.y), 0);
		vec4 w1 = textureGather(src_depth, duv + vec2(+wide_step.x, -wide_step.y), 0);
		vec4 w2 = textureGather(src_depth, duv + vec2(-wide_step.x, +wide_step.y), 0);
		vec4 w3 = textureGather(src_depth, duv + vec2(+wide_step.x, +wide_step.y), 0);
		vec4 wc0 = REVERSE_Z ? 1.0 - w0 : w0;
		vec4 wc1 = REVERSE_Z ? 1.0 - w1 : w1;
		vec4 wc2 = REVERSE_Z ? 1.0 - w2 : w2;
		vec4 wc3 = REVERSE_Z ? 1.0 - w3 : w3;
		float wm01 = min(min(min(wc0.x, wc0.y), min(wc0.z, wc0.w)), min(min(wc1.x, wc1.y), min(wc1.z, wc1.w)));
		float wm23 = min(min(min(wc2.x, wc2.y), min(wc2.z, wc2.w)), min(min(wc3.x, wc3.y), min(wc3.z, wc3.w)));
		outlier = min(outlier, min(wm01, wm23));
	}
	float outlier_n = outlier * 2.0 - 1.0;
	if (zn - outlier_n > 1e-4)
		z = outlier;

	vec4 clip_pos = vec4(X_src, z * 2.0 - 1.0, 1.0);
	vec4 result = push.clip_to_target * clip_pos;

	// Perimeter pin: frustum-edge verts (in_uv exactly 0.0/1.0 — the
	// ring lives strictly outside, so this still tests the right verts)
	// clamp to the frustum edge so edge motion smears the edge texel
	// instead of opening a hole. Interior verts are untouched.
	vec2 ndc = result.xy / max(result.w, 1e-9);
	if (in_uv.x == 0.0 || in_uv.x == 1.0 || in_uv.y == 0.0 || in_uv.y == 1.0)
		ndc = clamp(ndc, vec2(-1.0), vec2(1.0));

	// FAR stays FAR: clamp behind-far instead of wrapping.
	float zc = result.z;
	if (result.w > 0.0)
		zc = min(result.z, result.w);

	// W<=0 (behind the target camera) has no valid projection: the
	// divide above mirror-scales interior verts and the unclamped z
	// sweeps depth through the w=0 singularity, so poisoned triangles
	// beat LEQUAL in bands. Collapse to a far-depth frustum-edge point
	// instead: sign-correct Chebyshev direction keeps the exit edge,
	// far depth loses the retained test so valid content always wins.
	vec2 clip_xy = ndc * result.w;
	float clip_z = (zc + result.w) * 0.5;
	float clip_w = result.w;
	if (result.w <= 0.0)
	{
		vec2 axy = vec2(abs(result.xy.x), abs(result.xy.y));
		vec2 dir = result.xy / max(max(axy.x, axy.y), 1e-9);
		dir = clamp(dir, vec2(-1.0), vec2(1.0));
		clip_xy = dir * 1e-6;
		clip_z = 1e-6;
		clip_w = 1e-6;
	}

	// GL-style clip remapped to Vulkan depth (0..1) for gl_Position;
	// the frustum fold on the CPU is GL-style to match.
	// clip_w > 0 on both paths (normal path guarded by the branch
	// above, collapse path pinned to 1e-6): the fragment divide is safe.
	v_depth_nd = vec2(clip_z, clip_w);
	gl_Position = vec4(clip_xy, clip_z, clip_w);
	src_uv = duv;
}
