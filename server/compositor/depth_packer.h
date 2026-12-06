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

#include <array>
#include <vulkan/vulkan_raii.hpp>

namespace wivrn
{
struct vk_bundle;

// Packs warped virtual depth for the depth video stream (stream_idx 3).
//
// Input: the warp's per-eye retained depth views (sampled D32F NDC,
// 1.0 = far for clipped pixels and sky — the mesh warp covers every
// other pixel) at full render size, plus the dst frustum near/far per
// eye, plus color's per-slot foveation tables (shared gaze center and
// source size, read-only — never re-uploaded here). Output: the Y plane (2D view on layer 3) of the
// SBS staging image — left eye x[0..half), right eye x[half..2*half),
// 10-bit 2mm/LSB valid codes 0-1020 (0-2.040m); clipped pixels, sky and
// beyond-range pin to 1023 (far), 1021-1023 = guard band absorbing
// lossy wobble, decoded as far. Each eye is foveated to per-eye stream
// resolution with the same tables as color. The CbCr plane (2D R16G16
// view on the same layer 3) is filled with neutral 0.5 by the same
// dispatch — a clearColorImage here would be illegal
// (VUID-02498/01545: no clears on YCbCr-conversion planes).
// Gather is a variable-footprint MIN over the shared table spans
// (foreground wins, order-independent): bilinear filtering of nonlinear
// depth would blend foreground/background into false mid-depths.
// Clipped pixels and sky sample exactly 1.0 (far clear), so a plain min
// keeps them far automatically; all-far windows stay far. Linearisation +
// quantize run at depth resolution. See shaders/depth_pack.comp.
//
// Slot ownership mirrors depth_reprojector: one descriptor set per commit
// slot, rewritten per pack; the caller records only into its owned slot
// while the other may still execute. Push constants carry near/far; the
// table buffer rides the new storage-buffer binding.
class depth_packer
{
public:
	depth_packer(vk_bundle & vk);

	// Records the pack into cmd. Returns false on degenerate input
	// (nothing recorded). The caller owns layout/barrier transitions of
	// dst_y/dst_cbcr (GENERAL on entry); depth inputs must be in
	// SHADER_READ_ONLY_OPTIMAL and visible for shader read.
	// dst_extent sizes the dispatch and must match the dst_y image.
	bool pack(vk::raii::Device & device,
	          vk::raii::CommandBuffer & cmd,
	          int slot,
	          vk::ImageView depth_l,
	          vk::ImageView depth_r,
	          vk::Extent2D src_extent,
	          float near_l,
	          float far_l,
	          float near_r,
	          float far_r,
	          vk::ImageView dst_y,
	          vk::ImageView dst_cbcr,
	          vk::Extent2D dst_extent,
	          vk::Buffer foveation_tables);

private:
	struct push
	{
		float near_l, far_l;
		float near_r, far_r;
	};
	static_assert(sizeof(push) == 16);

	static constexpr size_t num_slots = 2;
	vk::raii::Sampler depth_sampler = nullptr;
	vk::raii::DescriptorSetLayout set_layout = nullptr;
	vk::raii::PipelineLayout pipe_layout = nullptr;
	vk::raii::Pipeline pipeline = nullptr;
	vk::raii::DescriptorPool pool = nullptr;
	std::array<vk::DescriptorSet, num_slots> sets;

	// Fused pack: per-texel 1:1 linearize+quantize (no tables gather).
	// Input is the fused warp's foveated retained depth (same variable
	// rate as color by construction). Output is the same SBS staging.
	vk::raii::DescriptorSetLayout fused_set_layout = nullptr;
	vk::raii::PipelineLayout fused_pipe_layout = nullptr;
	vk::raii::Pipeline fused_pipeline = nullptr;
	vk::raii::DescriptorPool fused_pool = nullptr;
	std::array<vk::DescriptorSet, num_slots> fused_sets;

public:
	// Fused pack (no tables arg): 1:1 per texel from foveated depth.
	bool pack_fused(vk::raii::Device & device,
	                vk::raii::CommandBuffer & cmd,
	                int slot,
	                vk::ImageView depth_l,
	                vk::ImageView depth_r,
	                float near_l,
	                float far_l,
	                float near_r,
	                float far_r,
	                vk::ImageView dst_y,
	                vk::ImageView dst_cbcr,
	                vk::Extent2D dst_extent);
};
} // namespace wivrn
