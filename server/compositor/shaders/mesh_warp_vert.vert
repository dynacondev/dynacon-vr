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
 * Mesh warp vertex stage (Vulkan).
 *
 * One thread per triangle-list vertex (procedural grid, no buffers):
 * taps the layer depth image through the
 * eye's sub-image rect, unprojects with the render (source) inverses
 * and reprojects to the target pose — the same math as the former
 * compute warp (same UBO fold, same sky rule, same row flip),
 * only the tail differs: the GL-style target clip is remapped to
 * Vulkan (z 0..1) for gl_Position. Behind-camera verts (w <= 0) are
 * left for the rasterizer to clip — no abs(w) fold-over (that would
 * mirror-project them onto the frame).
 *
 * Edge handling mirrors the original openwarp mesh warp: each vertex
 * also takes the min of 6 depth taps one mesh quad away, and when the
 * center sits further than edge_tolerance behind that min it snaps
 * forward. This collapses stretched quads at silhouettes (less
 * rubber-sheet) without creating holes — the smear IS the fill.
 *
 * Warp math follows the OpenWarp family (https://github.com/Zee2/openwarp,
 * NCSA-licensed).
 */

#version 450

// No vertex input: the grid is procedural from gl_VertexIndex (one
// non-indexed triangle list, 6 verts per quad). GRID_W/H specialize
// per pipeline (depth = full res, color = configured density).
layout(set = 0, binding = 0) uniform sampler2D src_depth;

layout(set = 0, binding = 2) uniform WarpUBO
{
	mat4 clip_to_target; // source clip -> target clip (render_inv_vp then warp_vp, folded on CPU)
	vec4 depth_rect; // normalized depth sub-image: x, y, w, h
	float depth_flip; // 1 = mirror rows (Vulkan-ordered source)
	float src_reverse_z; // 1 = reverse-Z source (convert 1-z)
	vec2 _pad0;
	vec4 color_rect; // normalized color sub-image (fragment use; here for a shared layout)
	float color_flip; // 1 = mirror rows (fragment use; here for a shared layout)
	float edge_tolerance; // bleed compare threshold, NDC units (~1e-4)
	vec2 bleed_quad; // min-neighbor tap distance, depth-UV units (one mesh quad)
} ubo;

layout(constant_id = 0) const bool COLLAPSE = true;
// Specialization gate for the bleed collapse below: the full-density
// depth pre-pass builds this module with COLLAPSE=false (depth density
// is correctness-coupled), the color mesh keeps the default true.
layout(constant_id = 1) const int GRID_W = 1;
layout(constant_id = 2) const int GRID_H = 1;
// Procedural grid dims: quads per dimension (depth = full target res,
// color = configured density). No vertex/index buffers exist.

layout(location = 0) out vec2 warp_uv;

void main()
{
	// Triangle-list expansion of the openwarp UV grid: 6 verts per
	// quad, same triangle order as the former index buffer
	// ((0,0),(0,1),(1,0) / (1,0),(0,1),(1,1) in (dx,dy)). Shared grid
	// points compute bit-identical UVs in every invocation, so edges
	// stay watertight without shared verts. Border ring replicates
	// the old mesh: half-image overscan for motion margin.
	uint vid = uint(gl_VertexIndex);
	uint qid = vid / 6u;
	uint corner = vid % 6u;
	uint qx = qid % uint(GRID_W);
	uint qy = qid / uint(GRID_W);
	uint dx = (corner == 2u || corner == 3u || corner == 5u) ? 1u : 0u;
	uint dy = (corner == 1u || corner == 4u || corner == 5u) ? 1u : 0u;
	uint i = qx + dx;
	uint j = qy + dy;
	vec2 guv = vec2(float(i) / float(GRID_W), float(j) / float(GRID_H));
	if (i == 0u)
		guv.x = -0.5f;
	if (i == uint(GRID_W))
		guv.x = 1.5f;
	if (j == 0u)
		guv.y = -0.5f;
	if (j == uint(GRID_H))
		guv.y = 1.5f;
	vec2 dguv = vec2(guv.x, guv.y + ubo.depth_flip * (1.0 - 2.0 * guv.y));
	vec2 duv = ubo.depth_rect.xy + dguv * ubo.depth_rect.zw;

	// Source depth is standard 0..1 nonlinear (reverse-Z sources are
	// converted here, once, instead of in a separate resolve pass).
	// Taps convert before the min: for reverse-Z nearer is larger, so
	// the min must run on converted values to keep picking the
	// foreground.
	float rev = ubo.src_reverse_z;
	float zraw = textureLod(src_depth, duv, 0.0).x;
	float z = mix(zraw, 1.0 - zraw, rev);

	// Sky rule: clear pixels sit at exactly 1.0 (== far plane). Snap
	// near-1.0 dust to exactly far; everything else passes through
	// untouched. (A previous min(z, 0.995) here collapsed the whole
	// 1.5 m..far range onto ~1.5 m: 0.995 sits at ~200x near whenever
	// far>>near. Do not reintroduce a buffer-space clamp.)
	if (z >= 1.0 - 1e-6)
		z = 1.0;

	// Bleed collapse (specialization-gated): the full-density depth
	// pre-pass builds this module with COLLAPSE=false, the color mesh
	// keeps the default true.
	if (COLLAPSE)
	{
		float zn = z * 2.0 - 1.0;
		// Bleed collapse: min over 6 taps one mesh quad away, compared in
		// NDC units exactly like the openwarp original.
		vec2 q = ubo.bleed_quad;
		float lraw = textureLod(src_depth, duv - vec2(q.x, 0.0), 0.0).x;
		float rraw = textureLod(src_depth, duv + vec2(q.x, 0.0), 0.0).x;
		float draw = textureLod(src_depth, duv - vec2(0.0, q.y), 0.0).x;
		float uraw = textureLod(src_depth, duv + vec2(0.0, q.y), 0.0).x;
		float e1raw = textureLod(src_depth, duv + vec2(q.x, q.y) * 1.41421356, 0.0).x;
		float e2raw = textureLod(src_depth, duv - vec2(q.x, q.y) * 1.41421356, 0.0).x;
		float l = mix(lraw, 1.0 - lraw, rev);
		float r = mix(rraw, 1.0 - rraw, rev);
		float d = mix(draw, 1.0 - draw, rev);
		float u = mix(uraw, 1.0 - uraw, rev);
		float e1 = mix(e1raw, 1.0 - e1raw, rev);
		float e2 = mix(e2raw, 1.0 - e2raw, rev);
		float outlier = min(min(min(l, r), min(d, u)), min(e1, e2));
		float outlier_n = outlier * 2.0 - 1.0;
		if (zn - outlier_n > ubo.edge_tolerance)
			z = outlier;
	}

	vec4 clip_pos = vec4(guv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0);
	vec4 result = ubo.clip_to_target * clip_pos;

	// Far clamp: depth at/beside the far plane (sky) reprojects
	// marginally past w on backward motion; without this the rasterizer
	// clips those verts and the sky flickers black. Clamping pins them
	// onto the far plane (the fragment then encodes FAR) instead of
	// discarding them — show the pixel unless there is truly nothing to
	// show. w <= 0 (behind the target camera) is left alone so it
	// still clips.
	if (result.w > 0.0)
		result.z = min(result.z, result.w);

	// GL-style target clip -> Vulkan: x/y pass through (positive
	// viewport keeps the GL row order the foveation tables expect),
	// z remaps [-1,1] -> [0,1]. w <= 0 (behind the target camera)
	// clips in the rasterizer — the old mesh abs(w) is deliberately
	// gone, it used to mirror-project those verts onto the frame.
	gl_Position = vec4(result.xy, (result.z + result.w) * 0.5, result.w);
	warp_uv = guv;
}
