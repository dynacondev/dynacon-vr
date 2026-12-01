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

namespace wivrn
{
struct vk_bundle;

// Server-side 6DoF reprojection stub: the compute warp
// (splat/pull/bgmax/fill) is deleted pending the graphics mesh warp.
// Same public interface so callers compile; reproject() always stands
// down (returns false = degenerate/straight, records nothing), so the
// packer never reads the views. Target color scratch + samplers are
// kept — the mesh pass will reuse them.
class depth_reprojector
{
public:
	depth_reprojector(vk_bundle & vk, vk::Extent2D target_size, bool reverse_z);

	// Warp stood down: always returns false, records nothing.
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

	// Warp scratch views (mesh warp will produce dense depth codes
	// here; sentinel only for clipped pixels). Currently aliases the
	// target views as valid-but-unread handles — warped is never true
	// so the packer never samples them.
	std::array<vk::ImageView, 2> get_splat_views(int slot);

	// Warp grid size: the foveation warp_rect and the depth pack src
	// extent must track this, never the stream staging size.
	vk::Extent2D target_extent() const
	{
		return extent;
	}

private:
	const vk::Extent2D extent;

	vk::raii::Sampler color_sampler = nullptr;
	vk::raii::Sampler depth_sampler = nullptr;

	// Per-(slot, eye) warped color targets (plain UNORM scratch; the
	// mesh pass will reuse them). Slot == compositor image index.
	static constexpr size_t num_slots = 2;
	std::array<std::array<image_allocation, 2>, num_slots> target;
	std::array<std::array<vk::raii::ImageView, 2>, num_slots> target_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
};
} // namespace wivrn
