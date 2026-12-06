/*
 * WiVRn VR streaming
 * Copyright (C) 2026  Patrick Nicolas <patricknicolas@laposte.net>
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
 * along with this program.  If not, see <https://www.gnu.org/>.
 */

/*
 * Mesh warp fragment stage (Vulkan).
 *
 * One thread per covered target pixel: taps the layer color through
 * the eye's sub-image rect at the interpolated mesh UV and writes it
 * out opaque. The rasterizer + LEQUAL retained depth buffer already
 * resolved occlusion (foreground wins), so no atomics and no
 * depth-consistent gather are needed here; the packer samples that
 * same depth buffer for virtual depth. Stretched triangles smear
 * foreground over disocclusions — that smear IS the fill, by design.
 *
 * Warp math follows the OpenWarp family (https://github.com/Zee2/openwarp,
 * NCSA-licensed).
 */

#version 450

layout(set = 0, binding = 1) uniform sampler2D src_color;

// Push mirror of mesh_warp_push (depth_reprojector.h): same block as
// the vertex stage (shared layout); only color_rect/color_flip used.
layout(push_constant) uniform WarpPush
{
	mat4 clip_to_target; // vertex use; here for a shared layout
	vec4 depth_rect; // vertex use; here for a shared layout
	float depth_flip; // vertex use; here for a shared layout
	float density_cx; // vertex use; here for a shared layout
	float density_cy; // vertex use; here for a shared layout
	float _pad0;
	vec4 color_rect; // normalized color sub-image: x, y, w, h
	float color_flip; // 1 = mirror rows (Vulkan-ordered source)
	float edge_tolerance; // vertex use; here for a shared layout
	vec2 fov_ab_x; // vertex use; here for a shared layout
	vec2 fov_ab_y; // vertex use; here for a shared layout
	uint view_index; // vertex use; here for a shared layout
	float _pad1;
} push;

layout(location = 0) in vec2 warp_uv;

layout(location = 0) out vec4 out_color;

void main()
{
	vec2 cguv = vec2(warp_uv.x, warp_uv.y + push.color_flip * (1.0 - 2.0 * warp_uv.y));
	vec2 cuv = push.color_rect.xy + cguv * push.color_rect.zw;
	vec3 c = texture(src_color, cuv).rgb;
	out_color = vec4(c, 1.0);
}
