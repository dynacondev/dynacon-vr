#version 450

#extension GL_EXT_multiview : require

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

// Multiview twin of erode1d.frag.glsl: identical box-minimum pass,
// reading the calling view's layer. Same push layout (24 bytes), so it
// shares the blur pipeline layout. Taps stay on exact texel centers:
// pair with the point sampler, as in the single-view path.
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
		m = min(m, texture(src, base_uv + duv * float(i)).r);
	}
	out_color = vec4(m);
}
