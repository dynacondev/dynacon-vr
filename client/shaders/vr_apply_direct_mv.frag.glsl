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

#define VERDICT_DIAG_BINARY 1 // DIAGNOSTIC for shadow-band investigation: threshold fractional coverage to binary in the submit tap only (viz keeps fractions for A/B). Revert to 0/removed after the test.

void main()
{
	vec3 buv = vec3(uv, float(gl_ViewIndex));
	float a = texture(merged_tex, buv).a;
	float v = texture(verdict_tex, buv).r;
#if VERDICT_DIAG_BINARY
	v = step(0.5, v); // majority vote per quarter pixel: keeps 4x4 edge placement, drops the gray fringe
#endif
	out_color = vec4(0.0, 0.0, 0.0, a * v);
}
