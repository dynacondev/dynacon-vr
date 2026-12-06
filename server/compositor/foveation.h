/*
 * WiVRn VR streaming
 * Copyright (C) 2024  galister <galister@librevr.org>
 * Copyright (C) 2025  Patrick Nicolas <patricknicolas@laposte.net>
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

#pragma once

#include "vk/allocation.h"
#include "wivrn_packets.h"
#include "xrt/xrt_defines.h"

#include <mutex>
#include <vulkan/vulkan_raii.hpp>

#include <cassert>

struct render_resources;

namespace wivrn
{

struct clock_offset;
struct vk_bundle;

class foveation
{
	std::mutex mutex;

	const vk::Extent3D foveated_size; // per eye

	// Natural vertical gaze angle
	const float angle_offset;
	// Optionally defined from environment variables
	const float convergence_distance;

	float eye_x[2] = {}; // eye x position
	xrt_quat gaze = {};
	from_headset::override_foveation_center manual_foveation = {};
	// Per-slot solved parameters (slot == compositor image index): the
	// cache-hit path returns these without recomputing, so sharing one
	// copy would hand slot A's metadata to slot B's frame.
	static constexpr size_t num_slots = 2;
	std::array<std::array<to_headset::foveation_parameter, 2>, num_slots> params;

	vk::raii::Sampler sampler;

	vk::raii::DescriptorSetLayout ds_layout;
	vk::raii::PipelineLayout layout;
	std::array<vk::raii::Pipeline, 2> pipeline;
	vk::raii::DescriptorPool descriptor_pool;
	// Per-slot upload/read state (slot == compositor image index).
	std::array<buffer_allocation, num_slots> gpu_buffers;
	std::array<vk::DescriptorSet, num_slots> descriptor_sets;

	// parameters used for last computation, per slot (a shared cache
	// would false-skip uploads against another slot's buffer).
	struct P
	{
		xrt_quat gaze = {};
		bool flip_y = false;
		xrt_rect src[2] = {};
		xrt_fov fovs[2] = {};
		float eye_x[2] = {};

		from_headset::override_foveation_center manual_foveation = {};
	};
	std::array<P, num_slots> last;

	// must hold lock on mutex to call it
	void compute_params(int slot);

	void update_ubo(
	        int slot,
	        bool flip_y,
	        std::array<xrt_rect, 2> src_rect,
	        std::array<xrt_fov, 2> src_fov);

public:
	foveation(wivrn::vk_bundle &,
	          vk::Extent3D foveated_size);

	void update_tracking(const from_headset::tracking &);
	void update_foveation_center_override(const from_headset::override_foveation_center &);

	// Single solve feeding both the wire tables and the warp mesh:
	// per-eye foveation shape (a,b) per axis, NDC centers, and the
	// grid-UV density centers (with the vertical inversion baked so
	// gaze-up lands at v=1). Solved from one gaze snapshot so push and
	// wire can never skew; tracks foveation strength via the same
	// solve_foveation/defoveate family the tables use.
	struct warped_sample
	{
		std::array<to_headset::foveation_parameter, 2> params;
		float ab_x[2][2] = {}; // [eye][0]=a, [1]=b for x axis (0,0 = identity/no-foveation)
		float ab_y[2][2] = {}; // [eye][0]=a, [1]=b for y axis
		std::array<std::array<float, 2>, 2> density_centers{};
	};

	// Solves + uploads the foveation tables for (src_rect, src_fov,
	// flip_y) exactly like update_ubo/foveate, and returns the shape
	// params for the warp mesh. Call BEFORE the warp (replaces
	// uv_centers on the warped path); the post-warp foveate() call
	// then hits its cache. Must be called with the warp target's
	// rects/fovs (full render extents, dst fovs, flip_y=true for the
	// GL-ordered warp target).
	warped_sample begin_warped_frame(
	        int slot,
	        std::array<xrt_rect, 2> src_rect,
	        std::array<xrt_fov, 2> src_fov);

	// Per-eye gaze center in grid UV 0..1 for the warp's foveated-density
	// remap, solved from the same gaze snapshot the tables use. fovs is
	// the source (generation) frustum pair — the mesh lives in source
	// space, within one frame of head motion of the tables' target-space
	// center. Mirrors compute_params' center math (manual override,
	// convergence, natural-gaze offset, NaN fallback); keep in sync.
	std::array<std::array<float, 2>, 2> uv_centers(const std::array<xrt_fov, 2> & fovs);

	std::array<to_headset::foveation_parameter, 2> foveate(
	        vk::raii::Device &,
	        vk::raii::CommandBuffer & cmd,
	        int slot,
	        vk::ImageView y,
	        vk::ImageView cbcr,
	        bool flip_y,
	        std::array<vk::ImageView, 2> src,
	        std::array<xrt_rect, 2> src_rect,
	        std::array<xrt_fov, 2> src_fov,
	        bool alpha);

	// Shared foveation tables for the depth packer: the same per-slot
	// storage buffer color foveation uploads. Read-only; valid once
	// foveate() ran this slot this commit (it owns the upload — the
	// packer must not re-upload, or a gaze update landing between the
	// two would skew depth against the already-sent color params).
	vk::Buffer tables_buffer(int slot)
	{
		assert(slot >= 0 and slot < int(num_slots));
		return vk::Buffer(gpu_buffers[slot]); // implicit operator T(), unambiguous
	}
};
} // namespace wivrn
