/*
 * WiVRn VR streaming
 * Copyright (C) 2026  Patrick Nicolas <patricknicolas@laposte.net>
 *
 * Baseline mesh warp, fragment stage: bilinear color sample plus
 * per-fragment background collapse of depth. A stretched triangle
 * spanning a depth edge interpolates a fg->bg ramp (the rasterizer
 * cannot represent the step); the downstream pack MIN keeps the near
 * end and smears foreground into background. The fragment instead
 * votes a small source-domain neighborhood around its own tap:
 * uniform regions reproduce the rasterizer depth exactly (guide),
 * stretched interiors collapse to the background extreme.
 * Center-keyed: the center texel decides its side, so depth follows
 * the displayed color texel — no threshold band, no wire deletion,
 * no contour chatter. (Sub-texel features may still disagree with the
 * blended color by up to half a texel: bilinear color blends up to 4
 * texels while depth keys off trunc(src_uv*size) — deterministic and
 * stable, accepted tradeoff.) Color is untouched (single bilinear tap).
 */

#version 450

layout(set = 0, binding = 0) uniform sampler2D src_depth;
layout(set = 0, binding = 1) uniform sampler2D src_color;

// Session-fixed source polarity (specialization): reverse-Z apps
// store near=1, standard apps near=0. The guide domain below is always
// standard (0 near, 1 far), so raw taps are converted once here.
layout(constant_id = 0) const bool REVERSE_Z = true;

layout(location = 0) noperspective in vec2 src_uv;
// Guide pair (clip_z, clip_w): x/y reproduces the rasterizer depth exactly
// (see vertex note on noperspective — the pair must be raw, not pre-divided).
layout(location = 1) noperspective in vec2 v_depth_nd;

layout(location = 0) out vec4 out_color;

float to_guide_domain(float raw)
{
	return REVERSE_Z ? (1.0 - raw) : raw;
}

void main()
{
	out_color = texture(src_color, src_uv);

	float guide = v_depth_nd.x / v_depth_nd.y;

	// Source-domain neighborhood: the same 4 diagonal half-texel
	// gathers (phase-invariant 3x3 union) the vertex narrow tier uses,
	// plus the center texel the color tap is built around. All taps are
	// evaluated unconditionally in uniform control flow (implicit-LOD
	// gathers are well-defined here; texelFetch is derivative-free)
	// before the single unconditional gl_FragDepth assignment below.
	ivec2 size = textureSize(src_depth, 0);
	vec2 h = 0.5 / vec2(size);
	vec4 g[4];
	g[0] = textureGather(src_depth, src_uv + vec2(-h.x, -h.y), 0);
	g[1] = textureGather(src_depth, src_uv + vec2(+h.x, -h.y), 0);
	g[2] = textureGather(src_depth, src_uv + vec2(-h.x, +h.y), 0);
	g[3] = textureGather(src_depth, src_uv + vec2(+h.x, +h.y), 0);
	ivec2 pc = ivec2(src_uv * vec2(size));
	pc = clamp(pc, ivec2(0), size - ivec2(1));
	float dc = to_guide_domain(texelFetch(src_depth, pc, 0).x);
	float lo = dc;
	float hi = dc;
	for (int i = 0; i < 4; ++i)
	{
		for (int j = 0; j < 4; ++j)
		{
			float d = to_guide_domain(g[i][j]);
			lo = min(lo, d);
			hi = max(hi, d);
		}
	}

	// Center-keyed collapse: uniform regions (lo == hi) and
	// foreground-side centers take the guide — identical to the old
	// rasterizer depth. Background-side centers (stretched interiors)
	// take the background extreme. The bg value is source-domain
	// (target-vs-source differs by per-commit motion only — mm-scale
	// against the meters of ramp removed; classification dominates
	// precision here). Epsilon biases exact ties to the guide (1e-6 is
	// well above far-plane ulp, well below any genuine spread).
	gl_FragDepth = ((dc - lo) <= (hi - dc) + 1e-6) ? guide : hi;
}
