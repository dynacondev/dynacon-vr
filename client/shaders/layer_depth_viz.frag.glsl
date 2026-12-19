#version 450

#extension GL_GOOGLE_include_directive : require

#include "depth_viz_common.glsl.inc"

// Composited-layer debug false-color: samples the owned R16F common
// depth layer (linear meters, 2-layer array, quarter merge res) and maps
// 0..2.046m green->red to match the VR-depth viz, so the two are
// directly comparable. Far windows (>2.041m, same cut as the verdict)
// saturate red; FAR clear (65504, geometry-free pixels incl.
// no-window frames, reversed-only cuts, hidden and debug cutouts at
// >=65000) reads opaque black, never transparent.
//
// No Y-flip: the layer shares the top-left UV convention of the
// fullscreen triangle it was rasterized with.
//
// Plain scalar math only (no mat3/ternary on this driver path).

layout(location = 0) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2DArray layer_tex;

layout(push_constant) uniform pc
{
	int eye;
	float near_z;
	float far_z;
	float opacity;
} push;

void main()
{
	float l = texture(layer_tex, vec3(v_uv, float(push.eye))).r;

	float empty = step(65000.0, l);
	float d = clamp(l, 0.0, 2.046);
	float t = d / 2.046;
	vec3 col = viz_ramp(t);
	col = mix(col, vec3(0.0), empty);

	out_color = vec4(col, push.opacity);
}
