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
 * along with this program.  If not, see <http://www.gnu.org/>.
 */

/*
 * Mesh warp depth-only fragment stage (Vulkan).
 *
 * Pairs with mesh_warp_vert (COLLAPSE=false) for the full-density depth
 * pre-pass: writes only the post-depth-test target-view depth encoded
 * for the virtual-depth packer (MRT1). No color tap, no UBO, no sampler
 * — deliberately cheap: the pre-pass exists to establish per-pixel
 * depth (MRT1) + transient occlusion, not color. The color draw
 * (mesh_warp_frag, MRT1 masked off) must not clobber MRT1 afterwards.
 *
 * Only location 1 is declared: MRT0 has an empty write mask in the
 * depth pipeline, so the missing output is by design (cleared content
 * is preserved for the color draw).
 */

#version 450

layout(location = 1) out uint out_depth;

#define DEPTH_SCALE 16777215.0

void main()
{
	// Post-depth-test target-view depth, same 24-bit encoding the
	// packer MIN-gathers: the HW depth test already picked the
	// foreground surface, so a plain store orders correctly.
	out_depth = uint(clamp(gl_FragCoord.z, 0.0, 1.0) * DEPTH_SCALE);
}
