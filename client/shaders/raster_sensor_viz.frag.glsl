#version 450

#extension GL_GOOGLE_include_directive : require

#include "depth_viz_common.glsl.inc"

// Raster-vs-sensor validation view: compares the owned R16F common depth
// layer (linear meters, 2-layer array, quarter merge res) against the
// runtime D16 environment depth (linearized in-shader with the UBO
// near/far, same math as depth_viz.frag), per eye. Green = agree,
// red ramp = |layer - sensor| over 0..2m. Both-far reads green (caps at
// 10m match, same far-vs-far convention as the verdict).
// Geometry-free pixels (layer FAR >= 65000: no-window frames,
// reversed-only cuts, hidden, debug cutouts) and sensor no-returns
// (D >= 0.9999) read opaque black — neither side can validate there.
//
// Eye-UV caveat: the layer is rasterized on the server video-eye
// timebase, the sensor is live. Normalized-UV taps assume the same eye,
// so trust only static scenes (ideally fronto-parallel, centre-weighted);
// contours and motion show registration red, not value error.
//
// No Y-flip on the layer (top-left convention of the fullscreen
// triangle it was rasterized with); the sensor texture is bottom-up,
// sampled flipped like depth_viz.frag.
//
// Plain scalar math only (no mat3/ternary on this driver path).

layout(location = 0) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2DArray layer_tex;

layout(set = 0, binding = 1) uniform sampler2DArray sensor_tex;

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
	float l = texture(layer_tex, vec3(v_uv, e)).r;
	float ds = texture(sensor_tex, vec3(v_uv.x, 1.0 - v_uv.y, e)).r;

	float absent = step(65000.0, l);
	float no_return = step(0.9999, ds);
	float noval = max(absent, no_return);

	float d = viz_linearize_depth(ds, push.near_z, push.far_z);
	float lc = min(l, 10.0);
	float dc = min(d, 10.0);
	float t = clamp(abs(lc - dc) * 0.5, 0.0, 1.0);
	vec3 col = viz_ramp(t);
	col = mix(col, vec3(0.0), noval);

	out_color = vec4(col, push.opacity);
}
