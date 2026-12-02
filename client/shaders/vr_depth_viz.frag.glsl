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

// VR-depth debug false-color: samples the decoded SBS virtual-depth
// frame (single image, both eyes side by side) with the frame handle's
// own generation sampler and maps 0..2.046m green->red. Same decode convention as the
// verdict: green channel (smallest chroma-crosstalk gain under the 709
// conversion), 2mm/LSB, valid codes 0-1020 (0-2.040m); holes, sky and
// beyond-range pin to 1023, anything past 1020 decodes as far (black).
// Far reads opaque black (same as the layer and verdict viz modes),
// never transparent.
//
// The foveated packing is unwarped through per-frame CPU-expanded
// tables (same helper/convention as the verdict, SUB=1: one packed
// texel per viz pixel, exact texel centers, LINEAR-at-center exact).
// Sampling the packed SBS linearly would show the warped packing
// stretched, not the display-domain depth.
//
// No Y-flip: the SBS image shares the top-left UV convention of the
// fullscreen triangle (verdict path), unlike the runtime D16 which is
// bottom-up.
//
// Plain scalar math only (no mat3/ternary on this driver path).

layout(location = 0) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D virt_tex;

// Viz unfoveation tables, set 1 (shared family, see depth_overlay):
// t[0]=W, t[1]=H, then [x0(W)][x1(W)][y0(H)][y1(H)] packed indices.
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

	float empty = step(1020.5 / 1023.0, vd);
	float d = clamp(vd * 2.046, 0.0, 2.046);
	float t_ = d / 2.046;
	vec3 col = viz_ramp(t_);
	col = mix(col, vec3(0.0), empty);

	out_color = vec4(col, push.opacity);
}
