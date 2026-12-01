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

#include "depth_reprojector.h"

#include "utils/wivrn_vk_bundle.h"

#include <format>

namespace
{
vk::raii::Sampler make_sampler(wivrn::vk_bundle & vk, vk::Filter filter, const char * name)
{
	vk::raii::Sampler res{
	        vk.device,
	        vk::SamplerCreateInfo{
	                .magFilter = filter,
	                .minFilter = filter,
	                .mipmapMode = vk::SamplerMipmapMode::eNearest,
	                .addressModeU = vk::SamplerAddressMode::eClampToEdge,
	                .addressModeV = vk::SamplerAddressMode::eClampToEdge,
	                .addressModeW = vk::SamplerAddressMode::eClampToEdge,
	                .minLod = 0.0f,
	                .maxLod = 0.0f,
	                .borderColor = vk::BorderColor::eFloatOpaqueBlack,
	        }};
	vk.name(res, name);
	return res;
}

image_allocation make_target(
        wivrn::vk_bundle & vk,
        vk::Extent2D extent,
        vk::Format format,
        vk::ImageUsageFlags usage,
        const char * name)
{
	return image_allocation{
	        vk.device,
	        vk::ImageCreateInfo{
	                .imageType = vk::ImageType::e2D,
	                .format = format,
	                .extent = {extent.width, extent.height, 1},
	                .mipLevels = 1,
	                .arrayLayers = 1,
	                .samples = vk::SampleCountFlagBits::e1,
	                .usage = usage,
	        },
	        VmaAllocationCreateInfo{.usage = VMA_MEMORY_USAGE_AUTO},
	        name};
}

vk::raii::ImageView make_view(
        wivrn::vk_bundle & vk,
        vk::Image image,
        vk::Format format,
        vk::ImageUsageFlags usage,
        const char * name)
{
	vk::ImageViewUsageCreateInfo view_usage{
	        .usage = usage,
	};
	vk::raii::ImageView res{
	        vk.device,
	        vk::ImageViewCreateInfo{
	                .pNext = &view_usage,
	                .image = image,
	                .viewType = vk::ImageViewType::e2D,
	                .format = format,
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eColor,
	                        .levelCount = 1,
	                        .layerCount = 1,
	                },
	        },
	};
	vk.name(res, name);
	return res;
}

} // namespace

namespace wivrn
{

depth_reprojector::depth_reprojector(vk_bundle & vk, vk::Extent2D target_size, bool) :
        extent(target_size),
        color_sampler(make_sampler(vk, vk::Filter::eLinear, "reproject color sampler")),
        depth_sampler(make_sampler(vk, vk::Filter::eNearest, "reproject depth sampler"))
{
	for (size_t slot = 0; slot < num_slots; ++slot)
	{
		for (int view = 0; view < 2; ++view)
		{
			target[slot][view] = make_target(
			        vk, target_size, vk::Format::eR8G8B8A8Unorm,
			        vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
			        std::format("reproject target {}:{}", slot, view).c_str());
			target_view[slot][view] = make_view(
			        vk, target[slot][view], vk::Format::eR8G8B8A8Unorm,
			        vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
			        std::format("reproject target view {}:{}", slot, view).c_str());
		}
	}
}

bool depth_reprojector::reproject(
        vk::raii::Device &,
        vk::raii::CommandBuffer &,
        int,
        int,
        vk::ImageView,
        vk::ImageView,
        const std::array<float, 4> &,
        const std::array<float, 4> &,
        bool,
        bool,
        const xrt_pose &,
        const xrt_fov &,
        float,
        float,
        const xrt_pose &,
        const xrt_fov &)
{
	// Stub stood down pending the mesh warp: straight frames, no depth.
	return false;
}

std::array<vk::ImageView, 2> depth_reprojector::get_views(int slot)
{
	return {*target_view[slot][0], *target_view[slot][1]};
}

std::array<vk::ImageView, 2> depth_reprojector::get_splat_views(int slot)
{
	// Stub: valid-but-unread handles (warped never true so the packer
	// never samples them); the mesh pass will back these with dense
	// depth codes.
	return {*target_view[slot][0], *target_view[slot][1]};
}

} // namespace wivrn
