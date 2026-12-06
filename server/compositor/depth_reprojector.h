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

// Push mirror of server/compositor/shaders/mesh_warp_{vert,frag}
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
	xrt_matrix_4x4 clip_to_target;
	float depth_rect[4]; // normalized depth sub-image: x, y, w, h
	float depth_flip; // 1 = mirror rows (Vulkan-ordered source)
	float density_center[2]; // foveated-density center, grid UV 0..1 (per-eye gaze)
	float pad0;
	float color_rect[4]; // normalized color sub-image: x, y, w, h
	float color_flip; // 1 = mirror rows (Vulkan-ordered source)
	float edge_tolerance; // bleed compare threshold, NDC units (~1e-4)
	float fov_ab_x[2]; // (a,b) foveation shape, x axis, this eye (0,0 = identity)
	float fov_ab_y[2]; // (a,b) foveation shape, y axis, this eye
	uint32_t view_index; // eye index (tables layer + dst layer routing)
	float pad1;
};
static_assert(sizeof(mesh_warp_push) == 144);

namespace wivrn
{
struct vk_bundle;

// Server-side 6DoF mesh reprojection: every commit carrying depth warps
// the layer's own color+depth from its generation pose to the latest
// predicted pose. No retained sources, no freshness tracking, no gates:
// depth always travels paired with its color, so the warp reads the
// layer images directly and runs at most once per commit.
//
// One graphics pass per eye: a foveated-density static UV grid mesh
// (full-density quads at the per-eye gaze center, ~4px quads in the
// periphery, plus overscan ring) displaces each vertex by its depth
// tap (with the openwarp gather-block bleed collapse), the rasterizer
// + LEQUAL retained depth resolves occlusion, and the fragment writes
// warped color (single MRT, opaque). Stretched triangles smear
// foreground over disocclusions — that smear IS the fill, by design:
// no holes, no hole search. Target-view depth is read back from the
// retained depth buffer itself (sampled D32F, 1.0 = far) — no encoded
// R32Uint MRT, no extra resolve target.
//
// Fixed owned scratch per (slot, eye): warped color + retained depth
// — not a pool, no acquire/release. The mesh buffers
// are shared across slots/eyes (raw coarse-grid params, remapped
// per-eye in-shader; per-eye warp comes from push constants +
// per-eye targets). Per-warp descriptor rewrites land in the commit's
// rewrites land in the commit's slot, so overlapping submits never share
// CPU-written state (the safety story is slot ownership via
// image-busy lifetime, not the commit tail).
class depth_reprojector
{
public:
	depth_reprojector(vk_bundle & vk, vk::Extent2D target_size, vk::Extent2D foveated_size, bool reverse_z);

	// Warps one eye's layer images (generation pose/params) to
	// dst_pose/dst_fov, recording into cmd. Slot selects the commit's
	// per-slot scratch/sets (== compositor image index); view
	// selects the eye. density_center is the foveated-density center
	// for this eye in grid UV 0..1 (unflipped row order — the row flip
	// applies downstream of the remap). Norm-rects map each eye's
	// sub-image; the flip flags select the per-plane row order (true = caller rows are
	// Vulkan-ordered, top row first). src_color/src_depth must already
	// be in SHADER_READ_ONLY_OPTIMAL (same convention as the squasher
	// and foveation inputs — the warp records no source-layout
	// barrier). Color and retained-depth outputs both end in
	// SHADER_READ_ONLY_OPTIMAL, ready to feed foveation (see get_views)
	// and the packer (see get_depth_views). Returns false on degenerate
	// input (caller falls back: no warp recorded, slot's ready flags
	// untouched).
	bool reproject(vk::raii::Device & device,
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
	               const std::array<float, 2> & fov_ab_y);

	std::array<vk::ImageView, 2> get_views(int slot);

	// Warp scratch: per-eye target-view dense depth (sampled D32F,
	// 1.0 = far for clipped pixels and sky — the mesh covers every
	// other pixel), SHADER_READ_ONLY_OPTIMAL. Valid only
	// after a recorded warp in this slot; consumed read-only by the
	// depth packer. Slot-owned like everything above.
	std::array<vk::ImageView, 2> get_depth_views(int slot);

	void reset_stats_queries(int slot, vk::raii::CommandBuffer & cmd);
	bool poll_stats(int slot, int view, uint64_t out[4]);

	// Warp grid size (== target/encode allocation extent): the foveation
	// warp_rect and the depth pack src extent must track this, never
	// the stream staging size.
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

	// Fused warp: same displacement as reproject, but the output fold
	// lands in foveated NDC and the fragment gathers per-foveated-texel
	// (replacing standalone foveate). Color writes direct to the
	// encoder image (dst_y/dst_cbcr 2DArray views); depth resolves to
	// the foveated retained target. tables is the same per-slot buffer
	// foveation uploads (read-only). alpha_width mirrors the foveation
	// pipeline variant (0 or foveated_width/2). Returns false on
	// degenerate input (caller falls back: plain chain or straight).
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
	const vk::Extent2D extent;
	const vk::Extent2D foveated_extent;

	vk::raii::Sampler color_sampler = nullptr;
	vk::raii::Sampler depth_sampler = nullptr;

	// Per-(slot, eye) warped color targets (UNORM, sampled by
	// foveation) + per-(slot, eye) retained occlusion/sampling
	// depth (D32F, STORE, sampled by the packer). Color and depth
	// both end SHADER_READ_ONLY between warps. Slot == compositor
	// image index: the commit for images[i] only touches slot i, so a
	// warp recording into slot i can never race a still-executing
	// submit that used slot 1-i.
	static constexpr size_t num_slots = 2;
	std::array<std::array<bool, 2>, num_slots> warp_ready = {};
	std::array<std::array<image_allocation, 2>, num_slots> target;
	std::array<std::array<vk::raii::ImageView, 2>, num_slots> target_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
	std::array<std::array<image_allocation, 2>, num_slots> retained_depth;
	std::array<std::array<vk::raii::ImageView, 2>, num_slots> retained_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
	std::array<std::array<vk::raii::ImageView, 2>, num_slots> depth_sampled_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};

	// Shared mesh topology: static UV grid (+ overscan border ring),
	// one copy for all slots/eyes. Host-written once at construction
	// (VMA host-visible, device-preferred — a device-local + staging
	// upload is the perf follow-up if the warp ever dominates).
	buffer_allocation mesh_vertices;
	buffer_allocation mesh_indices;
	uint32_t mesh_index_count = 0;

	vk::raii::DescriptorSetLayout ds_layout = nullptr;
	vk::raii::PipelineLayout pipe_layout = nullptr;
	vk::raii::Pipeline pipeline = nullptr;
	vk::raii::DescriptorPool pool = nullptr;
	// Per-(slot, eye): depth sampler + color sampler. Rewritten
	// per warp (src views change per app frame). CPU rewrites are
	// unordered by GPU barriers, so sharing one set across overlapping
	// submits would race.
	std::array<std::array<vk::DescriptorSet, 2>, num_slots> sets;

	// Pipeline statistics for throttled perf triage (one query per
	// (slot, view), reset at record start, begun/ended around the
	// warp draw inside reproject, polled lazily like the timestamp
	// queries). Counters, in increasing flag-bit order:
	// input-assembly primitives, vertex-shader invocations,
	// clipping primitives, fragment-shader invocations.
	vk::raii::QueryPool stats_pool = nullptr;

	// Fused chain (in addition to the plain chain above): foveated
	// retained depth per (slot, eye) + shared fused mesh (foveated
	// base grid + ring) + fused pipeline/layout/sets. Color needs no
	// scratch (direct encoder imageStore). Slot-owned like the plain
	// targets.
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
	// SSBO (frag). b5 reserved for the future vertex tables read
	// (multi-scale bleed). Rewritten per fused warp.
	std::array<std::array<vk::DescriptorSet, 2>, num_slots> fused_sets;
};
} // namespace wivrn
