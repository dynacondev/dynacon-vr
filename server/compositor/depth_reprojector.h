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
#include <string>
#include <vulkan/vulkan_raii.hpp>

// UBO mirror of server/compositor/shaders/mesh_warp_{vert,frag}:
// source clip -> target clip, plus depth/color sampling params and
// mesh bleed knobs. mat4 arrays are column-major on both sides:
// xrt_matrix_4x4::v copies straight across. The clip->clip product is
// folded on the CPU (one mat4-vector per vertex instead of two).
struct mesh_warp_ubo
{
	xrt_matrix_4x4 clip_to_target;
	float depth_rect[4]; // normalized depth sub-image: x, y, w, h
	float depth_flip; // 1 = mirror rows (Vulkan-ordered source)
	float src_reverse_z; // 1 = reverse-Z source (convert 1-z)
	float pad0[2];
	float color_rect[4]; // normalized color sub-image: x, y, w, h
	float color_flip; // 1 = mirror rows (Vulkan-ordered source)
	float edge_tolerance; // bleed compare threshold, NDC units (~1e-4)
	float bleed_quad[2]; // min-neighbor tap distance, depth-UV units (one mesh quad)
};
static_assert(sizeof(mesh_warp_ubo) == 128);

namespace wivrn
{
struct vk_bundle;

// Server-side 6DoF mesh reprojection: every commit carrying depth warps
// the layer's own color+depth from its generation pose to the latest
// predicted pose. No retained sources, no freshness tracking, no gates:
// depth always travels paired with its color, so the warp reads the
// layer images directly and runs at most once per commit.
//
// One graphics pass per eye: a static UV grid mesh (density from
// reprojection.mesh-density) displaces each vertex by its depth tap
// (with the openwarp min-neighbor bleed collapse), the rasterizer +
// LEQUAL transient depth resolves occlusion, and the fragment writes
// warped color (MRT0, opaque) plus the winning target-view depth
// (MRT1, DEPTH_SCALE-encoded, 0xffffffff sentinel for clipped pixels).
// Stretched triangles smear foreground over disocclusions — that smear
// IS the fill, by design: no holes, no hole search.
//
// Fixed owned scratch per (slot, eye): warped color + encoded depth +
// transient depth — not a pool, no acquire/release. The mesh buffers
// are shared across slots/eyes (pure UV topology; per-eye warp comes
// from the UBO + per-eye targets). Per-warp descriptor rewrites and
// UBO uploads land in the commit's slot, so overlapping submits never
// share CPU-written state (the safety story is slot ownership via
// image-busy lifetime, not the commit tail).
class depth_reprojector
{
public:
	depth_reprojector(vk_bundle & vk, vk::Extent2D target_size, bool reverse_z, const std::string & mesh_density);

	// Warps one eye's layer images (generation pose/params) to
	// dst_pose/dst_fov, recording into cmd. Slot selects the commit's
	// per-slot scratch/UBO/sets (== compositor image index); view
	// selects the eye. Norm-rects map each eye's sub-image; the flip
	// flags select the per-plane row order (true = caller rows are
	// Vulkan-ordered, top row first). src_color/src_depth must already
	// be in SHADER_READ_ONLY_OPTIMAL (same convention as the squasher
	// and foveation inputs — the warp records no source-layout
	// barrier). Color output ends in SHADER_READ_ONLY_OPTIMAL, ready
	// to feed foveation (see get_views); depth output ends GENERAL
	// for the packer. Returns false on degenerate input (caller falls
	// back: no warp recorded, slot's ready flags untouched).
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
	               const xrt_fov & dst_fov);

	std::array<vk::ImageView, 2> get_views(int slot);

	// Warp scratch: per-eye target-view dense depth (R32Uint,
	// DEPTH_SCALE-encoded NDC, 0xffffffff for clipped pixels only —
	// the mesh covers every other pixel), GENERAL layout. Valid only
	// after a recorded warp in this slot; consumed read-only by the
	// depth packer. Slot-owned like everything above.
	std::array<vk::ImageView, 2> get_depth_views(int slot);

	// Warp grid size (== target/encode allocation extent): the foveation
	// warp_rect and the depth pack src extent must track this, never
	// the stream staging size.
	vk::Extent2D target_extent() const
	{
		return extent;
	}

private:
	// Depth encoding at construction (config source-reverse-z):
	// reverse-Z sources are converted in the vertex stage. Read once
	// here so the hot path never touches the config.
	const bool reverse_z;
	const vk::Extent2D extent;
	// Mesh quads per dim (from mesh-density): the vertex sampling
	// rate. Targets always stay full render res.
	const uint32_t mesh_quads_w;
	const uint32_t mesh_quads_h;

	vk::raii::Sampler color_sampler = nullptr;
	vk::raii::Sampler depth_sampler = nullptr;

	// Per-(slot, eye) warped color targets (UNORM, sampled by
	// foveation) + per-(slot, eye) encoded-depth targets (R32_UINT,
	// sampled by the packer) + per-(slot, eye) transient occlusion
	// depth (D32F, DONT_CARE store). Color ends SHADER_READ_ONLY,
	// encoded depth ends GENERAL, between warps. Slot == compositor
	// image index: the commit for images[i] only touches slot i, so a
	// warp recording into slot i can never race a still-executing
	// submit that used slot 1-i.
	static constexpr size_t num_slots = 2;
	std::array<std::array<bool, 2>, num_slots> warp_ready = {};
	std::array<std::array<image_allocation, 2>, num_slots> target;
	std::array<std::array<vk::raii::ImageView, 2>, num_slots> target_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
	std::array<std::array<image_allocation, 2>, num_slots> enc_depth;
	std::array<std::array<vk::raii::ImageView, 2>, num_slots> enc_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
	std::array<std::array<image_allocation, 2>, num_slots> transient_depth;
	std::array<std::array<vk::raii::ImageView, 2>, num_slots> transient_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};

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
	// Per-(slot, eye): depth sampler + color sampler + UBO. Rewritten
	// per warp (src views change per app frame). CPU rewrites are
	// unordered by GPU barriers, so sharing one set across overlapping
	// submits would race.
	std::array<std::array<vk::DescriptorSet, 2>, num_slots> sets;

	std::array<std::array<buffer_allocation, 2>, num_slots> ubo;
};
} // namespace wivrn
