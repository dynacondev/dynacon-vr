#version 450

#extension GL_GOOGLE_include_directive : require

#include "depth_viz_common.glsl.inc"

// Verdict debug view: samples the fractional R8 verdict (1 = full
// passthrough reveal, 0 = VR wins, fractions = partial coverage) and
// paints green / red (fractions render yellow via the mix). Geometry-free pixels
// (layer FAR >= 65000: no-window frames, reversed-only cuts, hidden,
// debug cutouts) read opaque black regardless of the verdict value,
// so empty frames never read all-green. Far-vs-far reads red (VR wins),
// same as the verdict.
//
// No Y-flip: both targets share the top-left UV convention of the
// fullscreen triangle.
//
// Plain scalar math only (no mat3/ternary on this driver path).

layout(location = 0) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2DArray verdict_tex;
layout(set = 0, binding = 1) uniform sampler2DArray layer_tex;

layout(push_constant) uniform pc
{
	int eye;
	float near_z;
	float far_z;
	float opacity;
} push;

void main()
{
	float e = float(push.eye);
	float v = texture(verdict_tex, vec3(v_uv, e)).r;
	float l = texture(layer_tex, vec3(v_uv, e)).r;

	float empty = step(65000.0, l);
	vec3 col = mix(vec3(0.9, 0.15, 0.1), vec3(0.1, 0.9, 0.2), v);
	col = mix(col, vec3(0.0), empty);

	out_color = vec4(col, push.opacity);
}
