/*
 * WiVRn VR streaming
 * Copyright (C) 2026  Patrick Nicolas <patricknicolas@laposte.net>
 *
 * Baseline full-res mesh warp, vertex stage: per-vertex depth tap with
 * narrow 3x3 foreground-bias collapse, then a single clip->clip warp.
 * No foveation density, no tables, no bleed varying: the fragment just
 * bilinear-samples the source at the interpolated UV and the existing
 * foveation compute runs after this pass.
 */

#version 450

layout(location = 0) in vec2 in_uv;

layout(set = 0, binding = 0) uniform sampler2D src_depth;

layout(push_constant) uniform WarpPush
{
	mat4 clip_to_target;
	float flip_src_v;
}
push;

layout(constant_id = 0) const bool REVERSE_Z = true;

layout(location = 0) noperspective out vec2 src_uv;

void main()
{
	// GL-layout tap: the mesh clip below maps uv.y=0 to the frustum-down
	// ray, so GL-stored layers (flip_y, row 0 = scene-down) sample
	// directly while Vulkan-stored layers mirror V into the same space.
	vec2 duv = vec2(in_uv.x, mix(in_uv.y, 1.0 - in_uv.y, push.flip_src_v));

	float zraw = textureLod(src_depth, duv, 0.0).x;
	float z = REVERSE_Z ? 1.0 - zraw : zraw;

	if (z >= 1.0 - 1e-6)
		z = 1.0;

	// Narrow 3x3 foreground-bias collapse: MIN over the tap's own 2x2
	// block plus the 3 neighbours covering the 3x3 footprint. Stretched
	// background quads collapse onto the foreground depth so the
	// retained-depth LEQUAL test keeps foreground sharp and lets
	// background stretch behind it (the fill). No wide sec^2 tier in
	// the baseline: with 1-quad-per-pixel density the narrow footprint
	// covers every silhouette the mesh can resolve.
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
	float outlier_n = outlier * 2.0 - 1.0;
	if (zn - outlier_n > 1e-4)
		z = outlier;

	vec4 clip_pos = vec4(in_uv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0);
	vec4 result = push.clip_to_target * clip_pos;

	// Perimeter pin: border verts clamp to the frustum edge so edge
	// motion smears the edge texel instead of opening a hole. Interior
	// verts are untouched (clamping them would fold triangles). Exact
	// float compares are safe: border UVs are exactly 0.0/1.0 from the
	// grid build. Applied below to the w>0 path only.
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
	gl_Position = vec4(clip_xy, clip_z, clip_w);
	src_uv = in_uv;
}
