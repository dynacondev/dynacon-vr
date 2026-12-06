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
 * One thread per mesh vertex (foveated-density grid: full-density quads
 * at the gaze center, ~4px quads in the periphery): taps the layer
 * depth image through the eye's sub-image rect, unprojects with the
 * render (source) inverses and reprojects to the target pose — the same
 * math as the former compute warp (same matrix fold, same sky rule,
 * same row flip), only the tail differs: the GL-style target clip is
 * remapped to Vulkan (z 0..1) for gl_Position. Behind-camera verts
 * (w <= 0) are left for the rasterizer to clip — no abs(w) fold-over
 * (that would mirror-project them onto the frame).
 *
 * The static mesh is a coarse uniform grid in s; F concentrates verts
 * at the per-eye gaze center (full-density quads, no reprojection
 * aliasing in the fovea) and spreads them in the periphery. F is
 * strictly monotonic for every center, so shared grid points stay
 * watertight and the overscan ring stays sealed. No holes are created
 * by the density falloff: the rasterizer still covers the screen once,
 * only the displacement field is coarser off-center (where the
 * foveated encode crushes detail far below warp-quad scale anyway).
 *
 * Edge handling mirrors the original openwarp mesh warp: each vertex
 * also takes the min over the full 3x3 neighborhood around its tap
 * (four textureGather 2x2 quadrants), and when the center sits further
 * than edge_tolerance behind that min it snaps forward. This collapses
 * stretched quads at silhouettes (less rubber-sheet) without creating
 * holes — the smear IS the fill.
 *
 * Warp math follows the OpenWarp family (https://github.com/Zee2/openwarp,
 * NCSA-licensed).
 */

#version 450

// Raw grid param (uniform coarse grid + overscan ring cells), NOT the
// final UV: the density remap below derives that.
layout(location = 0) in vec2 in_uv;

layout(set = 0, binding = 0) uniform sampler2D src_depth;

// Push mirror of mesh_warp_push (depth_reprojector.h): source clip ->
// target clip, depth sampling params, color params (fragment use) and
// the bleed knob. Same offsets in both stages (shared layout).
layout(push_constant) uniform WarpPush
{
	mat4 clip_to_target; // source clip -> target clip (render_inv_vp then warp_vp, folded on CPU)
	vec4 depth_rect; // normalized depth sub-image: x, y, w, h
	float depth_flip; // 1 = mirror rows (Vulkan-ordered source)
	float density_cx; // foveated-density center x, grid UV 0..1 (gaze)
	float density_cy; // foveated-density center y, grid UV 0..1 (gaze, vertically inverted)
	float _pad0;
	vec4 color_rect; // normalized color sub-image (fragment use)
	float color_flip; // 1 = mirror rows (fragment use)
	float edge_tolerance; // bleed compare threshold, NDC units (~1e-4)
	vec2 fov_ab_x; // (a,b) foveation shape, x axis, this eye (0,0 = identity)
	vec2 fov_ab_y; // (a,b) foveation shape, y axis
	uint view_index; // eye index (tables layer + dst routing, fused use)
	float _pad1;
} push;

// Depth encoding of the submitting app (config source-reverse-z,
// baked at pipeline creation): true = reverse-Z (1 at near). No
// in-band signal carries this, so it specializes the pipeline.
layout(constant_id = 0) const bool REVERSE_Z = true;
// Session-fixed foveation pixel ratios (foveated/render per axis).
// Same lambda the CPU solve used (solve_foveation scale).
layout(constant_id = 1) const float LAMBDA_X = 0.5;
layout(constant_id = 2) const float LAMBDA_Y = 0.5;

layout(location = 0) out vec2 warp_uv;

// Foveated-density remap derived from the same family as the color
// tables (foveation.cpp defoveate): X_src = lambda/a*tan(a*x+b)+c,
// with x the uniform foveated NDC (s*2-1) and c the gaze center in
// NDC. Vert density tracks the tables by construction: dense where
// the tables emit 1:1, coarse where spans widen. a==0 is the
// no-foveation identity (foveated>=source on that axis).
// Strictly monotonic (sec^2>0), endpoints pinned by the solve, ring
// extrapolates monotonically: the solve keeps a*x+b strictly inside
// +-pi/2 at x=+-1 (atan outputs), with comfortable margin for the
// 16-cell overscan at render sizes.
float defoveate_axis(float x_fov, float a, float b, float lambda, float c)
{
	if (abs(a) < 1e-6)
		return x_fov;
	return lambda / a * tan(a * x_fov + b) + c;
}

void main()
{
	// Uniform foveated-grid param -> source UV via the table family's
	// defoveate. c reconstructs from the grid-UV density center (y
	// carries the vertical inversion: grid v=0 is scene-down while
	// cy=-1 is scene-up). Row flip applies downstream as before.
	float cx_ndc = push.density_cx * 2.0 - 1.0;
	float cy_ndc = 1.0 - push.density_cy * 2.0;
	vec2 x_fov = in_uv * 2.0 - 1.0;
	vec2 X_src = vec2(
		defoveate_axis(x_fov.x, push.fov_ab_x.x, push.fov_ab_x.y, LAMBDA_X, cx_ndc),
		defoveate_axis(x_fov.y, push.fov_ab_y.x, push.fov_ab_y.y, LAMBDA_Y, cy_ndc));
	vec2 guv = X_src * 0.5 + 0.5;
	vec2 dguv = vec2(guv.x, guv.y + push.depth_flip * (1.0 - 2.0 * guv.y));
	vec2 duv = push.depth_rect.xy + dguv * push.depth_rect.zw;

	// Source depth is standard 0..1 nonlinear (reverse-Z sources are
	// converted here, once, instead of in a separate resolve pass).
	// Taps convert before the min: for reverse-Z nearer is larger, so
	// the min must run on converted values to keep picking the
	// foreground. REVERSE_Z specializes: the dead side folds away.
	float zraw = textureLod(src_depth, duv, 0.0).x;
	float z = REVERSE_Z ? 1.0 - zraw : zraw;

	// Sky rule: clear pixels sit at exactly 1.0 (== far plane). Snap
	// near-1.0 dust to exactly far; everything else passes through
	// untouched. (A previous min(z, 0.995) here collapsed the whole
	// 1.5 m..far range onto ~1.5 m: 0.995 sits at ~200x near whenever
	// far>>near. Do not reintroduce a buffer-space clamp.)
	if (z >= 1.0 - 1e-6)
		z = 1.0;

	float zn = z * 2.0 - 1.0;
	// Bleed collapse: min over the full 3x3 neighborhood around the
	// tap (four gather 2x2 quadrants: at duv and one texel forward in
	// x, y, and both — the union is the tap-centered 3x3), compared
	// in NDC units exactly like the openwarp original. Symmetric in
	// every motion direction (a single block or backward-only offsets
	// cover one side and blur the uncovered diagonals); sampler-clamped
	// so the overscan border ring stays defined. Five texture ops
	// replace 9 explicit taps.
	vec2 texel = 1.0 / vec2(textureSize(src_depth, 0));
	vec4 g0 = textureGather(src_depth, duv, 0);
	vec4 g1 = textureGather(src_depth, duv + vec2(texel.x, 0.0), 0);
	vec4 g2 = textureGather(src_depth, duv + vec2(0.0, texel.y), 0);
	vec4 g3 = textureGather(src_depth, duv + texel, 0);
	vec4 c0 = REVERSE_Z ? 1.0 - g0 : g0;
	vec4 c1 = REVERSE_Z ? 1.0 - g1 : g1;
	vec4 c2 = REVERSE_Z ? 1.0 - g2 : g2;
	vec4 c3 = REVERSE_Z ? 1.0 - g3 : g3;
	float m01 = min(min(min(c0.x, c0.y), min(c0.z, c0.w)), min(min(c1.x, c1.y), min(c1.z, c1.w)));
	float m23 = min(min(min(c2.x, c2.y), min(c2.z, c2.w)), min(min(c3.x, c3.y), min(c3.z, c3.w)));
	float outlier = min(m01, m23);
	// Multi-scale bleed: wide min over the local source footprint
	// (derived from the same a,b: sec^2 = 1+tan^2(ax+b) is exactly 1
	// at the gaze — the solve maps gaze to ax+b=0 — and grows
	// peripherally, capped at 4 texels for the ~4px peripheral
	// quads). A silhouette inside a wide quad is invisible to the
	// 1-texel min above; the wide min snaps the background-side
	// endpoint forward, converting the streak into fill. Foreground-
	// biased (safe direction), same snap rule. The wide taps sample
	// a sparse grid (stride up to 4 leaves texels 2-3 between gather
	// footprints uncovered): deliberate — edges are extended
	// structures, and a miss only streaks as before, never invents.
	{
		float tx = push.fov_ab_x.x * x_fov.x + push.fov_ab_x.y;
		float ty = push.fov_ab_y.x * x_fov.y + push.fov_ab_y.y;
		// Identity (a==0) -> sec^2 = 1, narrow only.
		float sec2x = 1.0 + tan(tx) * tan(tx);
		float sec2y = 1.0 + tan(ty) * tan(ty);
		// Clamp the stride: 1 at the gaze, up to 4 peripherally. When
		// a==0 the tan is tan(b)==0, so this is exactly 1.
		vec2 wide_step = clamp(vec2(sec2x, sec2y), vec2(1.0), vec2(4.0)) * texel;
		vec4 w0 = textureGather(src_depth, duv, 0);
		vec4 w1 = textureGather(src_depth, duv + vec2(wide_step.x, 0.0), 0);
		vec4 w2 = textureGather(src_depth, duv + vec2(0.0, wide_step.y), 0);
		vec4 w3 = textureGather(src_depth, duv + wide_step, 0);
		vec4 wc0 = REVERSE_Z ? 1.0 - w0 : w0;
		vec4 wc1 = REVERSE_Z ? 1.0 - w1 : w1;
		vec4 wc2 = REVERSE_Z ? 1.0 - w2 : w2;
		vec4 wc3 = REVERSE_Z ? 1.0 - w3 : w3;
		float wm01 = min(min(min(wc0.x, wc0.y), min(wc0.z, wc0.w)), min(min(wc1.x, wc1.y), min(wc1.z, wc1.w)));
		float wm23 = min(min(min(wc2.x, wc2.y), min(wc2.z, wc2.w)), min(min(wc3.x, wc3.y), min(wc3.z, wc3.w)));
		outlier = min(outlier, min(wm01, wm23));
	}
	float outlier_n = outlier * 2.0 - 1.0;
	if (zn - outlier_n > push.edge_tolerance)
		z = outlier;

	vec4 clip_pos = vec4(guv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0);
	vec4 result = push.clip_to_target * clip_pos;

	// Far clamp: depth at/beside the far plane (sky) reprojects
	// marginally past w on backward motion; without this the rasterizer
	// clips those verts and the sky flickers black. Clamping pins them
	// onto the far plane (the packer samples FAR) instead of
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
