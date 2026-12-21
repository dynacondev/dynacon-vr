#version 450

#extension GL_EXT_multiview : require

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

// Verdict apply: merged contributor alpha (NEAREST — the feather
// bands are already filtered) times the fractional verdict coverage
// (NEAREST — the coverage itself is the AA; the runtime compositor
// upscale smooths it). No push.
// RGB stays zero (downstream the REPLACE blend preserves dst color
// and the veil bias touches alpha only, same as the plain merge it
// replaces). Always paired: the mask-only path (unpaired depth)
// takes vr_apply_mask_mv instead and never binds this pipeline.
layout(set = 0, binding = 0) uniform sampler2DArray merged_tex;
layout(set = 0, binding = 1) uniform sampler2DArray verdict_tex;

void main()
{
	vec3 buv = vec3(uv, float(gl_ViewIndex));
	float a = texture(merged_tex, buv).a;
	float v = texture(verdict_tex, buv).r;
	out_color = vec4(0.0, 0.0, 0.0, a * v);
}
