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

#include <cassert>
#include <mutex>
#include <vulkan/vulkan_raii.hpp>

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

	// Fused warped-frame path (color foveation + depth pack in one
	// dispatch): separate objects so the straight path above stays
	// untouched. Extra bindings carry the warped depth inputs, the
	// depth SBS outputs, and the per-eye near/far push.
	vk::raii::Sampler pack_depth_sampler = nullptr;
	vk::raii::DescriptorSetLayout pack_ds_layout = nullptr;
	vk::raii::PipelineLayout pack_layout = nullptr;
	std::array<vk::raii::Pipeline, 2> pack_pipeline;
	vk::raii::DescriptorPool pack_pool = nullptr;
	std::array<vk::DescriptorSet, num_slots> pack_sets;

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
	// Per-eye foveated-density shape for the warp mesh: the analytic
	// (a,b) per axis plus the NDC center c, from the same
	// solve_foveation/angles_to_center chain as the color tables — so
	// mesh breakpoints match color foveation by construction. Pure
	// query: snapshots gaze under lock, solves without touching slot
	// state or uploading anything. Identity (a=b=0) on any axis where
	// the foveated size covers the source (mirrors the tail's
	// foveated<extent gate); the shader's abs(a)<1e-6 guard then falls
	// through to X_src=x_fov (c is still stored there — shader-inert).
	struct eye_density
	{
		float ab_x[2] = {}; // (a,b) x axis, (0,0) = identity
		float ab_y[2] = {}; // (a,b) y axis
		float c[2] = {}; // NDC center (cx, cy), same convention as the tables solve
	};
	struct density_sample
	{
		std::array<eye_density, 2> eye;
	};
	density_sample solve_density(const std::array<xrt_fov, 2> & fovs, vk::Extent2D src_size);

	foveation(wivrn::vk_bundle &,
	          vk::Extent3D foveated_size);

	void update_tracking(const from_headset::tracking &);
	void update_foveation_center_override(const from_headset::override_foveation_center &);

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

	// Fused warped-frame foveation+pack: same color math as foveate()
	// (same tables upload, same dispatch, same alpha variant) plus the
	// depth MIN/linearize/quantize over the identical spans, written
	// to the depth SBS staging views. Only for warped frames where the
	// caller verified stream-vs-SBS sizing; straight frames keep using
	// foveate(). Depth taps read the warp scratch (dst pose space),
	// already in SHADER_READ_ONLY from the warp out-barriers.
	struct pack_push
	{
		float near_l, far_l;
		float near_r, far_r;
	};
	static_assert(sizeof(pack_push) == 16);
	std::array<to_headset::foveation_parameter, 2> foveate_and_pack(
	        vk::raii::Device &,
	        vk::raii::CommandBuffer & cmd,
	        int slot,
	        vk::ImageView y,
	        vk::ImageView cbcr,
	        bool flip_y,
	        std::array<vk::ImageView, 2> src,
	        std::array<xrt_rect, 2> src_rect,
	        std::array<xrt_fov, 2> src_fov,
	        bool alpha,
	        std::array<vk::ImageView, 2> warped_depth,
	        float near_l,
	        float far_l,
	        float near_r,
	        float far_r,
	        vk::ImageView depth_y,
	        vk::ImageView depth_cbcr);
};
} // namespace wivrn
