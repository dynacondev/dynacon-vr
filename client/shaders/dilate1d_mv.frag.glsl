#version 450

#extension GL_EXT_multiview : require

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

// PATCH (not root fix): box-maximum closing-dilate half. Hides residual
// exactly-1-texel dark pinholes (fixed-point vs fp32 divorce, T-junction
// residuals) without fixing the underlying coverage divorce (triangle-ID
// ownership + full bake closure remain the proper root solution).
// Identical shape to erode1d_mv.frag.glsl with min->max. Same push layout
// (24 bytes), so it shares the blur pipeline layout. Taps stay on exact
// texel centers: pair with the point sampler, as in the erode path.
// Radius 1 fills exactly 1-texel dark holes (0-in-1); the following
// box-min (radius r+1) restores the feather inset, net shape-preserving
// for straight edges/ramps, fail-safe over-reveal for sub-pixel gaps.
layout(set = 0, binding = 0) uniform sampler2DArray src;

layout(push_constant) uniform Push
{
	vec2 texel;
	vec2 dir;
	float radius;
	float pad;
}
pc;

void main()
{
	int r = int(pc.radius + 0.5);
	vec3 duv = vec3(pc.dir * pc.texel, 0);
	vec3 base_uv = vec3(uv, float(gl_ViewIndex));
	float m = texture(src, base_uv).r;
	for (int i = -8; i <= 8; ++i)
	{
		if (i == 0 || abs(i) > r)
			continue;
		m = max(m, texture(src, base_uv + duv * float(i)).r);
	}
	out_color = vec4(m);
}
