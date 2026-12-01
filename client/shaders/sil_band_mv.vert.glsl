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

// Explicit silhouette band vertex shader: one instance per baked loop
// edge (inline positions a/b/c0/c1, per-instance rate), 4 verts as a
// triangle strip forming a ~2px screen-space quad centred on the edge
// with 1px square-cap extensions past both endpoints (gaps become
// overlaps: every ambiguity over-reveals, never pinholes).
//
// Per-eye exact: facing comes from the calling view's MVP for fully
// in-front edges (screen-space areas) and from the model-space eye
// (push constant) for near-plane straddlers (gl_ViewIndex selects,
// plain integer indexing, no mat3/ternary).
// Non-silhouette edges collapse to a behind-far point (zero
// fragments, static instance count, no compaction pass). Behind-camera
// edges (either endpoint w <= 0, or both opposites behind) collapse
// too: the binary raster clips those correctly on its own, the band
// just stays out of its way (aliasing, no hole). A single behind-plane
// opposite vert never collapses the quad: facing falls back to an
// exact model-space test (screen areas are garbage across the near
// plane), emitting true rims and collapsing interior straddlers, with
// the front taken from the in-front opposite (edge midpoint if the
// front itself is behind — degenerate, paints via the inner fallback).
// Degenerate screen edges (< 1e-6 px) collapse (NaN-guard).
//
// c1 == c0 (bitwise, inline copies of one vertex) marks a forced emit:
// boundary, non-manifold or inconsistent winding. Fail-safe direction.
layout(location = 0) in vec3 a;
layout(location = 1) in vec3 b;
layout(location = 2) in vec3 c0;
layout(location = 3) in vec3 c1;

layout(push_constant) uniform PushConstants
{
	mat4 mvp[2];
	float opacity;
	float vp_w;
	float vp_h;
	// Model-space eye per view (w unused): 3D facing test when a
	// triangle straddles the near plane (screen areas garbage there).
	// Offset 144, size 176 total (matches band_push).
	vec4 eye_model[2];
}
pc;

layout(location = 0) flat out vec2 fA;
layout(location = 1) flat out vec2 fB;
layout(location = 2) flat out float fSide;
layout(location = 3) flat out float fOpacity;
// Front triangle's third vertex (screen px): the inner draw clips its
// ramp to the edge's own front triangle (deterministic, depth-free).
// Same per-eye predicate as the side selection below.
layout(location = 4) flat out vec2 fC;

void main()
{
	mat4 M = pc.mvp[gl_ViewIndex];
	vec4 ca = M * vec4(a, 1.0);
	vec4 cb = M * vec4(b, 1.0);
	vec4 cc0 = M * vec4(c0, 1.0);
	vec4 cc1 = M * vec4(c1, 1.0);
	vec2 vp = vec2(pc.vp_w, pc.vp_h);
	bool forced = all(equal(c0, c1));
	// Near-plane gate: the quad spans the edge endpoints, so only they
	// must be in front. A behind-plane opposite vert must never kill a
	// visible rim quad (it carries no quad pixels); the front fallback
	// below keeps fC valid by taking the in-front opposite instead.
	// All four in front: exact screen-space facing test. Edge in front
	// with one opposite behind: model-space facing test (screen areas
	// are garbage from the negative-w divide, but model-space facing
	// is exact there). Edge itself behind, or both opposites behind:
	// collapse (the binary raster clips those correctly on its own).
	float mw_edge = min(ca.w, cb.w);
	bool c0ok = cc0.w > 1e-6;
	bool c1ok = cc1.w > 1e-6;
	// 3D facing (model space): exact with behind-plane verts. Normals
	// follow the baked outward-CCW winding: T0=(a,b,c0), T1=(b,a,c1).
	vec3 n0 = cross(b - a, c0 - a);
	vec3 n1 = cross(a - b, c1 - b);
	vec3 E = pc.eye_model[gl_ViewIndex].xyz;
	bool f0 = dot(n0, E - a) > 0.0;
	bool f1 = dot(n1, E - b) > 0.0;
	vec2 pa = (ca.xy / ca.w * 0.5 + 0.5) * vp;
	vec2 pb = (cb.xy / cb.w * 0.5 + 0.5) * vp;
	vec2 p0 = (cc0.xy / cc0.w * 0.5 + 0.5) * vp;
	vec2 p1 = (cc1.xy / cc1.w * 0.5 + 0.5) * vp;
	float area0 = (pb.x - pa.x) * (p0.y - pa.y) - (pb.y - pa.y) * (p0.x - pa.x);
	float area1 = (pa.x - pb.x) * (p1.y - pb.y) - (pa.y - pb.y) * (p1.x - pb.x);
	bool all_in_front = mw_edge > 1e-6 && c0ok && c1ok;
	bool sil;
	if (all_in_front)
		sil = forced || area0 * area1 < 0.0;
	else if (mw_edge > 1e-6 && (c0ok || c1ok))
		sil = (f0 != f1); // straddle: exact 3D classification
	else
		sil = false;
	vec2 e = pb - pa;
	float len = length(e);
	if (!sil || len < 1e-6)
	{
		// Collapse: behind-far point, zero fragments.
		gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
		fA = vec2(0.0);
		fB = vec2(0.0);
		fSide = 1.0;
		fOpacity = 0.0;
		fC = vec2(0.0);
		return;
	}
	vec2 t = e / len;
	vec2 n = vec2(-t.y, t.x);
	// Never derive the front from a behind-plane vert (its projected
	// position is garbage from the negative-w divide). All-in-front
	// keeps the area pick; straddle takes the 3D front-facing
	// triangle's opposite when it projects validly, else the edge
	// midpoint (degenerate → inner paints via its fallback, bounded
	// over-reveal). The picked side stays self-consistent for the
	// inner clip below.
	vec2 front;
	if (all_in_front)
		front = area0 > 0.0 ? p0 : p1;
	else if (sil)
	{
		vec2 fc = f0 ? p0 : p1;
		bool fc_ok = f0 ? c0ok : c1ok;
		front = fc_ok ? fc : (pa + pb) * 0.5;
	}
	else
		front = vec2(0.0);
	float s = dot(front - pa, n) >= 0.0 ? 1.0 : -1.0;
	// Strip corners 0..3: (a,-) (a,+) (b,-) (b,+).
	bool is_b = gl_VertexIndex >= 2;
	bool is_plus = (gl_VertexIndex == 1 || gl_VertexIndex == 3);
	vec2 base = is_b ? pb : pa;
	vec4 base_clip = is_b ? cb : ca;
	vec2 px = base + n * (is_plus ? 1.0 : -1.0) + t * (is_b ? 1.0 : -1.0);
	vec2 ndc_off = (px - base) / vp * 2.0;
	gl_Position = vec4(base_clip.xy + ndc_off * base_clip.w, base_clip.zw);
	fA = pa;
	fB = pb;
	fSide = s;
	fOpacity = pc.opacity;
	fC = front;
}
