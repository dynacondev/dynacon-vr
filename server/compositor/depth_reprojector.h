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

#pragma once

#include "vk/allocation.h"

#include "xrt/xrt_defines.h"

#include <array>
#include <vulkan/vulkan_raii.hpp>

// Push mirror of server/compositor/shaders/mesh_warp_fused_{vert,frag}
// WarpPush block: source clip -> target clip, plus depth/color
// sampling params and the mesh bleed knob. mat4 arrays are
// column-major on both sides: xrt_matrix_4x4::v copies straight
// across. The clip->clip product is folded on the CPU (one
// mat4-vector per vertex instead of two). Identical layout in both
// stages (shared block); reverse-Z rides a pipeline specialization
// constant, not this block. 144 bytes (loud fail if the device
// reports <144 maxPushConstantsSize; NVIDIA 3060+/Linux is 256).
struct mesh_warp_push
{
	xrt_matrix_4x4 clip_to_target; // vert: warp matrix. Frag: unused (lookup is backward-flow).
	float depth_rect[4]; // normalized depth sub-image: x, y, w, h (vert taps)
	float depth_flip; // 1 = mirror rows (Vulkan-ordered source, vert taps)
	float density_center[2]; // foveated-density center, grid UV 0..1 (per-eye gaze, both stages)
	float pad0;
	float color_rect[4]; // normalized color sub-image (retained for layout; frag uses absolute table spans)
	float color_flip; // retained for layout; frag uses absolute table spans
	float edge_tolerance; // bleed compare threshold, NDC units (~1e-4, vert only)
	float fov_ab_x[2]; // (a,b) foveation shape, x axis, this eye (0,0 = identity, both stages)
	float fov_ab_y[2]; // (a,b) foveation shape, y axis, this eye (both stages)
	uint32_t view_index; // eye index (tables layer + dst layer routing, frag only)
	float pad1;
};
static_assert(sizeof(mesh_warp_push) == 144);

namespace wivrn
{
struct vk_bundle;

// Server-side 6DoF mesh reprojection: every commit carrying depth warps
// the layer's own color+depth from its generation pose to the latest
// predicted pose. No retained sources and no gates on the warp itself:
// depth always travels paired with its color, so the warp reads the
// layer images directly and runs at most once per commit.
//
// One graphics pass per eye: a uniform foveated-space static UV grid
// mesh (+ overscan ring) displaces each vertex by its depth tap (with
// the openwarp gather-block bleed collapse), the rasterizer +
// early-fragment-tested LEQUAL retained depth resolves occlusion, and
// the fragment imageStores color direct to the encoder image (YCbCr
// is not renderable, so there are no color attachments). The fragment
// inverts the unwarped map per texel (backward-flow lookup) and
// gathers the true foveation-table spans covering the rest position —
// no analytic centering, no shift arithmetic. Stretched triangles smear
// foreground over disocclusions — that smear IS the fill, by design:
// no holes, no hole search (so the color fill is an fg→bg gradient
// across stretched triangles, not a hard foreground win — only depth
// is foreground-biased via the bleed MIN; the fragment narrows its
// gather box where the bleed collapsed, which mitigates but does not
// eliminate the gradient). Target-view depth is read
// back from the retained depth buffer itself (sampled D32F, 1.0 = far)
// — no encoded MRT, no extra resolve target.
//
// Fixed owned scratch per (slot, eye): foveated retained depth only
// (no color scratch — direct encoder stores) — not a pool, no
// acquire/release. First use after (re)creation clears via loadOp;
// reuse is tracked by fused_ready. The mesh buffers
// are shared across slots/eyes (raw coarse-grid params, defoveated
// per-eye in-shader; per-eye warp comes from push constants +
// per-eye targets). Per-warp descriptor rewrites land in the commit's
// slot, so overlapping submits never share
// CPU-written state (the safety story is slot ownership via
// image-busy lifetime, not the commit tail).
class depth_reprojector
{
public:
	depth_reprojector(vk_bundle & vk, vk::Extent2D target_size, vk::Extent2D foveated_size, bool reverse_z, bool enable_warp);

	void reset_stats_queries(int slot, vk::raii::CommandBuffer & cmd);
	bool poll_stats(int slot, int view, uint64_t out[4]);

	// Render size (solve source size): the foveation warp_rect spans
	// this (never the stream staging size). The fused draw rasterizes
	// at fused_extent below.
	vk::Extent2D target_extent() const
	{
		return extent;
	}

	// Fused warp+foveate output size (== encoder per-eye size). The
	// fused draw rasterizes here; color goes direct to the encoder
	// image, depth to the foveated retained target below.
	vk::Extent2D fused_extent() const
	{
		return foveated_extent;
	}

	// Fused warp: displacement from the shared solve, output fold
	// lands in foveated NDC and the fragment gathers per-foveated-texel
	// (replacing standalone foveate). Color writes direct to the
	// encoder image (dst_y/dst_cbcr 2DArray views); depth resolves to
	// the foveated retained target. tables is the same per-slot buffer
	// foveation uploads (read-only). alpha_width mirrors the foveation
	// pipeline variant (0 or foveated_width/2). Returns false on
	// degenerate input (caller falls back to straight: no warp recorded).
	bool reproject_fused(vk::raii::Device & device,
	                     vk::raii::CommandBuffer & cmd,
	                     int slot,
	                     int view,
	                     vk::ImageView src_color,
	                     vk::ImageView src_depth,
	                     const std::array<float, 4> & color_rect,
	                     const std::array<float, 4> & depth_rect,
	                     bool flip_color,
	                     bool flip_depth,
	                     const xrt_pose & src_pose,
	                     const xrt_fov & src_fov,
	                     float src_near_z,
	                     float src_far_z,
	                     const xrt_pose & dst_pose,
	                     const xrt_fov & dst_fov,
	                     const std::array<float, 2> & density_center,
	                     const std::array<float, 2> & fov_ab_x,
	                     const std::array<float, 2> & fov_ab_y,
	                     vk::Buffer tables,
	                     vk::ImageView dst_y,
	                     vk::ImageView dst_cbcr,
	                     int alpha_width);

	std::array<vk::ImageView, 2> get_fused_depth_views(int slot);

private:
	// Depth encoding at construction (config source-reverse-z):
	// reverse-Z sources convert in the vertex stage, baked into the
	// pipeline as a specialization constant (REVERSE_Z), so the hot
	// path never touches the config.
	const bool reverse_z;
	// False when reprojection is disabled in config: fused depth,
	// mesh, pipelines and sets are skipped (extents + stats pool are
	// kept — gates and triage read them unconditionally).
	// reproject_fused stands down immediately.
	const bool warp_enabled;
	const vk::Extent2D extent;
	const vk::Extent2D foveated_extent;

	vk::raii::Sampler color_sampler = nullptr;
	vk::raii::Sampler depth_sampler = nullptr;

	static constexpr size_t num_slots = 2;

	// Pipeline statistics for throttled perf triage (one query per
	// (slot, view), reset at record start, begun/ended around the
	// warp draw inside reproject_fused, polled lazily like the timestamp
	// queries). Counters, in increasing flag-bit order:
	// input-assembly primitives, vertex-shader invocations,
	// clipping primitives, fragment-shader invocations.
	vk::raii::QueryPool stats_pool = nullptr;

	// Fused warp+foveate: foveated retained depth per (slot, eye) +
	// shared foveated mesh (base grid + ring) + pipeline/layout/sets.
	// Color needs no scratch (direct encoder imageStore). Slot-owned:
	// the commit for images[i] only touches slot i, so a warp
	// recording into slot i can never race a still-executing submit
	// that used slot 1-i.
	std::array<std::array<image_allocation, 2>, num_slots> fused_depth;
	std::array<std::array<vk::raii::ImageView, 2>, num_slots> fused_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
	std::array<std::array<vk::raii::ImageView, 2>, num_slots> fused_sampled_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
	std::array<std::array<bool, 2>, num_slots> fused_ready = {};
	buffer_allocation fused_vertices;
	buffer_allocation fused_indices;
	uint32_t fused_index_count = 0;
	vk::raii::DescriptorSetLayout fused_ds_layout = nullptr;
	vk::raii::PipelineLayout fused_pipe_layout = nullptr;
	std::array<vk::raii::Pipeline, 2> fused_pipeline = {{nullptr, nullptr}};
	vk::raii::DescriptorPool fused_pool = nullptr;
	// Per-(slot, eye): b0 depth sampler (vert), b1 color sampler
	// (frag), b2 dst luma storage, b3 dst chroma storage, b4 tables
	// SSBO (frag, shared foveation upload). Rewritten per warp.
	std::array<std::array<vk::DescriptorSet, 2>, num_slots> fused_sets;
};
} // namespace wivrn
