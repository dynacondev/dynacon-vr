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

#define VSUB 4 // must match union_merge.h verdict_sub (4x4 = 16x coverage)

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

// Foveated virtual-depth decode + V-only coverage verdict at the pinned
// quarter merge res (the apply samples it NEAREST; the runtime compositor
// upscale smooths the fractions). One fullscreen pass, no intermediate
// depth canvas: the verdict compares the uniform raster layer against the
// foveated SBS depth through the shared foveation tables (same tables as
// color: same gaze center and source size on every depth-carrying warped
// frame).
//
// layer_tex: R16F common layer (linear meters, MIN of the positive
// window draws, FAR clear 65504 reads as absent). NEAREST, single tap
// per loop pixel (V-only: L is uniform across the subtaps by design).
//
// virt_tex: decoded stream-3 SBS frame (single image, both eyes side
// by side), sampled with the frame handle's own generation sampler,
// which is LINEAR — a LINEAR tap exactly on a texel center returns that
// texel, so all taps below land on packed centers and stay exact.
// Green channel: smallest chroma-crosstalk gain under the 709 conversion.
// Taps must never go off-center: interpolating depths would blend
// foreground/background into false mid-depths (halo); the broadcast
// used here (many uniform pixels sharing one packed texel) is exact
// by construction.
//
// Tables: CPU-expanded per frame from the shared compact runs into a
// direct packed-index map per verdict sub-tap (merge->render scale baked
// in at SUBx the pinned quarter res). SUB=4 (4x4 = 16x coverage), layout:
// [x0(SUB*W)] [x1(SUB*W)] [y0(SUB*H)] [y1(SUB*H)] uint32s, W/H = merge
// extent. SSBO (not UBO): the expanded map exceeds the guaranteed
// maxUniformBufferRange. Must match union_merge.h verdict_sub.
//
// SBS encoding: 10-bit 2mm/LSB luma, valid codes 0-1020 (0-2.040m);
// holes, sky and beyond-range pin to 1023 (far); 1021-1023 is a guard
// band absorbing lossy wobble. Anything past 1020 decodes as far. No
// near/far push: SBS codes are already meters (code * 0.002), so
// neither side needs a frustum to agree. The raster layer uses the
// same cut: l >= 2.041m (1020.5 * 0.002) is far.
//
// verdict: absent (FAR clear) keeps merged; far-vs-far is a VR win
// (reveal 0); virt-far alone keeps the window (reveal 1); otherwise
// reveal = !(virt strictly nearer) per subtap, averaged over the
// SUBxSUB taps into fractional coverage. Tie keeps the window.
// Exact per tap, no bias anywhere.
// Scope: converges to true coverage where L is uniform (V silhouette
// inside the window — the dominant edge); window raster edges stay
// binary-staircased at merge res (half-res layer follow-up, not here).
// Geometry-free pixels (reversed-only cuts, hidden, debug cutouts
// never write the layer) read FAR and keep whatever
// the merged union says. Global: applies to every group at once,
// after all alpha is combined; reversed cuts stay per-group feather
// alpha and are unaffected here.
//
// Layout note: the decoder image is normalized to GENERAL at frame
// top on the main command buffer and sampled read-only here under
// the same steady-state discipline as the video path. Transition
// frames sit the verdict out scene-side (depth_verdict_safe: neutral
// merged submit, fail-open), so this pass only ever samples
// steady-state GENERAL — including on the async mask path.
//
// Plain scalar math only (no mat3/ternary on this driver path). The
// table fetch is derivative-free (integer indexing, no sampling), so
// no derivative concerns anywhere in this shader.
layout(set = 0, binding = 0) uniform sampler2DArray layer_tex;
layout(set = 0, binding = 1) uniform sampler2D virt_tex;
layout(set = 0, binding = 2) readonly buffer Fovea
{
	uint t[];
};

void main()
{
	float vi = float(gl_ViewIndex);
	int eye = int(gl_ViewIndex);
	vec3 buv = vec3(uv, vi);
	float l = texture(layer_tex, buv).r;
	float layer_absent = step(65000.0, l);
	// Empty-pixel fast path: every tap below (SSBO index fetch,
	// YCbCr depth sample) is wasted where the layer is FAR-clear —
	// for a small window that is ~all pixels. Exact: the reveal
	// formula below forces reveal=1 whenever layer_absent=1.
	if (layer_absent > 0.5)
	{
		out_color = vec4(1.0);
		return;
	}

	// Merge pixel -> 4x4 packed texels through the CPU-expanded tables
	// (single domain: same normalized uv as the layer tap, so the
	// verdict cannot misalign under a future viewport offset).
	// VSUBxVSUB macro-unrolled to 16 explicit taps (Adreno-safe: no loops,
	// integer SSBO indexing, texel-center UVs only).
	ivec2 msize = textureSize(layer_tex, 0).xy;
	ivec2 dst_texel = ivec2(uv * vec2(msize));
	dst_texel = clamp(dst_texel, ivec2(0, 0), msize - ivec2(1, 1));
	int W = msize.x;
	int H = msize.y;
	int bx = dst_texel.x * VSUB;
	int by = dst_texel.y * VSUB;
	uint px0 = t[eye * VSUB * W + bx + 0];
	uint px1 = t[eye * VSUB * W + bx + 1];
	uint px2 = t[eye * VSUB * W + bx + 2];
	uint px3 = t[eye * VSUB * W + bx + 3];
	uint py0 = t[2 * VSUB * W + eye * VSUB * H + by + 0];
	uint py1 = t[2 * VSUB * W + eye * VSUB * H + by + 1];
	uint py2 = t[2 * VSUB * W + eye * VSUB * H + by + 2];
	uint py3 = t[2 * VSUB * W + eye * VSUB * H + by + 3];

	// Texel-center UVs into the SBS frame (row 0 = scene top on the
	// wire, matching the tables' top-down packed rows). LINEAR-at-center
	// is exact; off-center would halo, so the +0.5 stays.
	ivec2 vsize = textureSize(virt_tex, 0).xy;
	int half_w = vsize.x / 2;
	float layer_far = step(2.041, l);
	float wins = 0.0;
#define VWIN(PX, PY)                                                                                                  \
	{                                                                                                             \
		vec2 vuv = vec2((float(int(PX) + eye * half_w) + 0.5) / float(vsize.x), (float(PY) + 0.5) / float(vsize.y)); \
		float vd = texture(virt_tex, vuv).g;                                                                  \
		float vf = step(1020.5 / 1023.0, vd);                                                                 \
		wins += max((1.0 - vf) * (1.0 - step(l, vd * 2.046)), vf * layer_far);                                 \
	}
	VWIN(px0, py0) VWIN(px1, py0) VWIN(px2, py0) VWIN(px3, py0) VWIN(px0, py1) VWIN(px1, py1) VWIN(px2, py1) VWIN(px3, py1)
	    VWIN(px0, py2) VWIN(px1, py2) VWIN(px2, py2) VWIN(px3, py2) VWIN(px0, py3) VWIN(px1, py3) VWIN(px2, py3) VWIN(px3, py3)
#undef VWIN

	float reveal = 1.0 - wins * 0.0625;
	out_color = vec4(reveal);
}
