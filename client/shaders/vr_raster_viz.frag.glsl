/*
 * WiVRn VR streaming
 * Copyright (C) 2026  Guillaume Meunier <guillaume.meunier@centraliens.net>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#version 450

#extension GL_GOOGLE_include_directive : require

#include "depth_viz_common.glsl.inc"

// VR-depth viz with the composited raster pasted on top: samples the
// decoded SBS virtual-depth frame (single image, both eyes side by
// side) with the frame handle's own generation sampler and maps 0..2.046m green->red
// (far past 1020 reads black, same decode convention as the verdict:
// green channel, 2mm/LSB, server clamp + guard band), then replaces
// every pixel where the owned R16F common depth layer holds a window
// (linear meters, 2-layer array, quarter merge res) with the same
// green->red ramp of the raster depth. Scale mismatches between the
// two paths read directly off the shared ramp: same wall, different
// color = the paths disagree by that ramp distance. The foveated virt
// packing is unwarped through per-frame tables (verdict convention,
// SUB=1) so both taps share display domain; linear sampling would
// show the warped packing.
//
// No Y-flip on either tap: the SBS image shares the top-left UV
// convention of the fullscreen triangle (verdict path), and so does
// the raster layer it was co-rendered with.
//
// Plain scalar math only (no mat3/ternary on this driver path).

layout(location = 0) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D virt_tex;

layout(set = 0, binding = 1) uniform sampler2DArray layer_tex;

// Viz unfoveation tables, set 1 (shared family, see depth_overlay):
// t[0]=W, t[1]=H, then [x0(W)][x1(W)][y0(H)][y1(H)] packed indices.
// Same helper/convention as the verdict (SUB=1); LINEAR-at-center
// taps stay exact, never interpolated.
layout(set = 1, binding = 0) readonly buffer VizFovea
{
	uint t[];
};

layout(push_constant) uniform pc
{
	int eye;
	float near_z;
	float far_z;
	float opacity;
} push;

void main()
{
	int eye = push.eye;
	int W = int(t[0]);
	int H = int(t[1]);
	ivec2 dst = ivec2(v_uv * vec2(W, H));
	dst = clamp(dst, ivec2(0, 0), ivec2(W, H) - ivec2(1, 1));
	uint px = t[2 + eye * W + dst.x];
	uint py = t[2 + 2 * W + eye * H + dst.y];
	ivec2 vsize = textureSize(virt_tex, 0).xy;
	int half_w = vsize.x / 2;
	vec2 vuv = vec2((float(int(px) + eye * half_w) + 0.5) / float(vsize.x), (float(py) + 0.5) / float(vsize.y));
	float vd = texture(virt_tex, vuv).g;

	float vempty = step(1020.5 / 1023.0, vd);
	float v = clamp(vd * 2.046, 0.0, 2.046);
	vec3 col = viz_ramp(v / 2.046);
	col = mix(col, vec3(0.0), vempty);

	float l = texture(layer_tex, vec3(v_uv, float(eye))).r;
	float present = 1.0 - step(65000.0, l);
	float d = clamp(l, 0.0, 2.046);
	vec3 lcol = viz_ramp(d / 2.046);
	col = mix(col, lcol, present);

	out_color = vec4(col, push.opacity);
}
