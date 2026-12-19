#version 450

#extension GL_GOOGLE_include_directive : require

#include "depth_viz_common.glsl.inc"

// Splat colorize: false-colors the transient splatted planar depth
// (R16F, meters, display space) with the sensor ramp. No-data reads as
// FAR red through the ramp itself (clear value 65504 saturates t to 1),
// so no explicit no-data branch is needed. Standard 4-byte eye push,
// like all viz fragment shaders.

layout(location = 0) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2DArray splat_tex;

layout(push_constant) uniform pc
{
	int eye;
	float near_z;
	float far_z;
	float opacity;
} push;

void main()
{
	float d = texture(splat_tex, vec3(v_uv, float(push.eye))).r;
	float n = push.near_z;
	float f = push.far_z;
	// Infinite far (unbounded or classic): normalize against the
	// reconstructed distance itself (t = 1 - near/d).
	float denom;
	if (!(f > n) || f > 1e9)
		denom = max(d, 1e-6);
	else
		denom = f - n;
	float t = clamp((d - n) / denom, 0.0, 1.0);
	vec3 col = viz_ramp(t);

	out_color = vec4(col, push.opacity);
}
