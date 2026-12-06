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
#include "vk/specialization_constants.h"

#include "math/m_space.h"
#include "util/u_logging.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <vector>

namespace
{
// GL-style asymmetric frustum projection matching a standard 0..1
// nonlinear depth buffer. Column-major (GLSL mat4 order):
// v[col * 4 + row]. Returns false on degenerate input (caller falls
// back: no warp recorded).
//
// GL internal convention (NDC z in [-1,1], remapped *0.5+0.5 for
// storage) reproduces exactly the depth values a Vulkan app stores:
// Vulkan's [0,1] NDC was defined to coincide with the remapped GL
// values (both are f/(f-n) - nf/((f-n)*d)). So this matrix matches
// Vulkan-rendered depth buffers; the mesh vertex shader remaps the
// resulting GL-style target clip to Vulkan (z 0..1) for gl_Position,
// which keeps this fold — and the packer's linearize — identical to
// the proven compute warp.
bool frustum_gl(const xrt_fov & fov, float near_z, float far_z, xrt_matrix_4x4 & out)
{
	if (not(std::isfinite(near_z) and std::isfinite(far_z)) or near_z <= 0 or far_z <= near_z)
		return false;
	float l = near_z * tanf(fov.angle_left);
	float r = near_z * tanf(fov.angle_right);
	float b = near_z * tanf(fov.angle_down);
	float t = near_z * tanf(fov.angle_up);
	if (not(std::isfinite(l) and std::isfinite(r) and std::isfinite(b) and std::isfinite(t)) or not(r > l and t > b))
		return false;
	float rl = 2 * near_z / (r - l);
	float tb = 2 * near_z / (t - b);
	float rl_mid = (r + l) / (r - l);
	float tb_mid = (t + b) / (t - b);
	float fn = -(far_z + near_z) / (far_z - near_z);
	float fn2 = -2 * far_z * near_z / (far_z - near_z);
	// Column 0
	out.v[0] = rl;
	out.v[1] = 0;
	out.v[2] = 0;
	out.v[3] = 0;
	// Column 1
	out.v[4] = 0;
	out.v[5] = tb;
	out.v[6] = 0;
	out.v[7] = 0;
	// Column 2
	out.v[8] = rl_mid;
	out.v[9] = tb_mid;
	out.v[10] = fn;
	out.v[11] = -1;
	// Column 3
	out.v[12] = 0;
	out.v[13] = 0;
	out.v[14] = fn2;
	out.v[15] = 0;
	return true;
}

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

vk::raii::ImageView make_depth_view(
        wivrn::vk_bundle & vk,
        vk::Image image,
        const char * name)
{
	vk::ImageViewUsageCreateInfo view_usage{
	        .usage = vk::ImageUsageFlagBits::eDepthStencilAttachment,
	};
	vk::raii::ImageView res{
	        vk.device,
	        vk::ImageViewCreateInfo{
	                .pNext = &view_usage,
	                .image = image,
	                .viewType = vk::ImageViewType::e2D,
	                .format = vk::Format::eD32Sfloat,
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eDepth,
	                        .levelCount = 1,
	                        .layerCount = 1,
	                },
	        },
	};
	vk.name(res, name);
	return res;
}

vk::raii::ImageView make_sampled_depth_view(
        wivrn::vk_bundle & vk,
        vk::Image image,
        const char * name)
{
	vk::ImageViewUsageCreateInfo view_usage{
	        .usage = vk::ImageUsageFlagBits::eSampled,
	};
	vk::raii::ImageView res{
	        vk.device,
	        vk::ImageViewCreateInfo{
	                .pNext = &view_usage,
	                .image = image,
	                .viewType = vk::ImageViewType::e2D,
	                .format = vk::Format::eD32Sfloat,
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eDepth,
	                        .levelCount = 1,
	                        .layerCount = 1,
	                },
	        },
	};
	vk.name(res, name);
	return res;
}

buffer_allocation make_buffer(
        vk::raii::Device & device,
        vk::DeviceSize size,
        vk::BufferUsageFlags usage,
        const char * name)
{
	// Host-visible, device-preferred: written once (mesh topology at
	// construction), read by the GPU every warp.
	return buffer_allocation{
	        device,
	        vk::BufferCreateInfo{
	                .size = size,
	                .usage = usage,
	        },
	        VmaAllocationCreateInfo{
	                .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
	                .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	        },
	        name};
}

void upload_bytes(buffer_allocation & buf, const void * data, size_t size)
{
	vmaCopyMemoryToAllocation(vk_allocator::instance(), data, buf, 0, size);
}

struct mesh_vert
{
	float uv[2];
};

// Foveated-density static grid mesh, ported from openwarp's BuildMesh:
// (qw+2R+1)*(qh+2R+1) verts, (qw+2R)*(qh+2R)*6 indices. qw/qh are the
// HALF-linear base counts; the vertex shader remaps raw grid params
// through the gaze-centered density function. The overscan ring pushes
// R whole coarse cells past each edge so edge quads stretch outside
// the frustum and cover outward motion instead of clamping at the
// screen edge. The bleed footprint covers the 2x2 block around each
// tap, so the wider peripheral quads only shrink the collapse radius
// out there — harmless (still a valid foreground-min; the ring is
// motion margin only). Interior grid line j maps to s=(j-R)/qw before
// the density remap; with the y-up clip + positive viewport the output stays GL-ordered, which is what the foveation
// tables and the packer expect. Winding is irrelevant (CULL_NONE).
void build_mesh(uint32_t qw, uint32_t qh, uint32_t ring, std::vector<mesh_vert> & verts, std::vector<uint32_t> & indices)
{
	const uint32_t gw = qw + 2 * ring;
	const uint32_t gh = qh + 2 * ring;
	verts.resize(size_t(gw + 1) * (gh + 1));
	indices.resize(size_t(gw) * gh * 6);
	for (uint32_t y = 0; y < gh; y++)
	{
		for (uint32_t x = 0; x < gw; x++)
		{
			const size_t offset = (size_t(y) * gw + x) * 6;
			indices[offset + 0] = (y + 0) * (gw + 1) + (x + 0);
			indices[offset + 1] = (y + 1) * (gw + 1) + (x + 0);
			indices[offset + 2] = (y + 0) * (gw + 1) + (x + 1);
			indices[offset + 3] = (y + 0) * (gw + 1) + (x + 1);
			indices[offset + 4] = (y + 1) * (gw + 1) + (x + 0);
			indices[offset + 5] = (y + 1) * (gw + 1) + (x + 1);
		}
	}
	for (uint32_t j = 0; j < gh + 1; j++)
	{
		for (uint32_t i = 0; i < gw + 1; i++)
		{
			mesh_vert & v = verts[size_t(j) * (gw + 1) + i];
			// Raw grid params in s-space: interior spans [0,1], the
			// ring extends whole coarse cells beyond each edge (the
			// density remap extrapolates monotonically, so the ring
			// stays sealed outside the frustum).
			v.uv[0] = (float(i) - float(ring)) / float(qw);
			v.uv[1] = (float(j) - float(ring)) / float(qh);
		}
	}
}

vk::raii::DescriptorSetLayout make_ds_layout(wivrn::vk_bundle & vk)
{
	// binding 0: depth sampler (vertex), binding 1: color sampler
	// (fragment). Warp params ride push constants (no UBO).
	std::array bindings{
	        vk::DescriptorSetLayoutBinding{
	                .binding = 0,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eVertex,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eFragment,
	        },
	};
	vk::raii::DescriptorSetLayout res{
	        vk.device,
	        vk::DescriptorSetLayoutCreateInfo{
	                .bindingCount = bindings.size(),
	                .pBindings = bindings.data(),
	        },
	};
	vk.name(*res, "mesh warp set layout");
	return res;
}

vk::raii::Pipeline make_graphics_pipeline(
        wivrn::vk_bundle & vk,
        vk::PipelineLayout layout,
        vk::ShaderModule vert,
        vk::ShaderModule frag,
        vk::Extent2D extent,
        const vk::SpecializationInfo * vert_spec,
        const char * name)
{
	std::array stages{
	        vk::PipelineShaderStageCreateInfo{
	                .stage = vk::ShaderStageFlagBits::eVertex,
	                .module = vert,
	                .pName = "main",
	                .pSpecializationInfo = vert_spec,
	        },
	        vk::PipelineShaderStageCreateInfo{
	                .stage = vk::ShaderStageFlagBits::eFragment,
	                .module = frag,
	                .pName = "main",
	        },
	};
	vk::VertexInputBindingDescription binding{
	        .binding = 0,
	        .stride = sizeof(mesh_vert),
	        .inputRate = vk::VertexInputRate::eVertex,
	};
	vk::VertexInputAttributeDescription attribute{
	        .location = 0,
	        .binding = 0,
	        .format = vk::Format::eR32G32Sfloat,
	        .offset = 0,
	};
	vk::PipelineVertexInputStateCreateInfo vertex_input{
	        .vertexBindingDescriptionCount = 1,
	        .pVertexBindingDescriptions = &binding,
	        .vertexAttributeDescriptionCount = 1,
	        .pVertexAttributeDescriptions = &attribute,
	};
	vk::PipelineInputAssemblyStateCreateInfo input_assembly{
	        .topology = vk::PrimitiveTopology::eTriangleList,
	};
	// Viewport/scissor are baked static: the warp extent is fixed at
	// construction, so no per-draw dynamic state is needed.
	vk::Viewport viewport{
	        .x = 0.0f,
	        .y = 0.0f,
	        .width = float(extent.width),
	        .height = float(extent.height),
	        .minDepth = 0.0f,
	        .maxDepth = 1.0f,
	};
	vk::Rect2D scissor{{0, 0}, extent};
	vk::PipelineViewportStateCreateInfo viewport_state{
	        .viewportCount = 1,
	        .pViewports = &viewport,
	        .scissorCount = 1,
	        .pScissors = &scissor,
	};
	vk::PipelineRasterizationStateCreateInfo rasterization{
	        .polygonMode = vk::PolygonMode::eFill,
	        .cullMode = vk::CullModeFlagBits::eNone,
	        .frontFace = vk::FrontFace::eCounterClockwise,
	        .lineWidth = 1.0f,
	};
	vk::PipelineMultisampleStateCreateInfo multisample{
	        .rasterizationSamples = vk::SampleCountFlagBits::e1,
	};
	vk::PipelineDepthStencilStateCreateInfo depth_stencil{
	        .depthTestEnable = vk::True,
	        .depthWriteEnable = vk::True,
	        .depthCompareOp = vk::CompareOp::eLessOrEqual,
	};
	std::array blend_attachments{
	        vk::PipelineColorBlendAttachmentState{
	                .blendEnable = vk::False,
	                .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
	                vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
	        },
	};
	vk::PipelineColorBlendStateCreateInfo color_blend{
	        .attachmentCount = blend_attachments.size(),
	        .pAttachments = blend_attachments.data(),
	};
	// No dynamic state: viewport/scissor are baked above (extent is
	// construction-fixed), and nothing else varies per draw.
	std::array color_formats{
	        vk::Format::eR8G8B8A8Unorm,
	};
	vk::PipelineRenderingCreateInfo rendering{
	        .viewMask = 0,
	        .colorAttachmentCount = color_formats.size(),
	        .pColorAttachmentFormats = color_formats.data(),
	        .depthAttachmentFormat = vk::Format::eD32Sfloat,
	};
	vk::raii::Pipeline res{
	        vk.device,
	        nullptr,
	        vk::GraphicsPipelineCreateInfo{
	                .pNext = &rendering,
	                .stageCount = stages.size(),
	                .pStages = stages.data(),
	                .pVertexInputState = &vertex_input,
	                .pInputAssemblyState = &input_assembly,
	                .pViewportState = &viewport_state,
	                .pRasterizationState = &rasterization,
	                .pMultisampleState = &multisample,
	                .pDepthStencilState = &depth_stencil,
	                .pColorBlendState = &color_blend,
	                .pDynamicState = nullptr,
	                .layout = layout,
	                .renderPass = nullptr,
	        },
	};
	vk.name(*res, name);
	return res;
}

vk::raii::DescriptorSetLayout make_fused_ds_layout(wivrn::vk_bundle & vk)
{
	// b0 depth sampler (vert), b1 color sampler (frag), b2 dst luma
	// storage (frag), b3 dst chroma storage (frag), b4 tables SSBO
	// (frag), b5 tables SSBO (vert, reserved for multi-scale bleed).
	std::array bindings{
	        vk::DescriptorSetLayoutBinding{
	                .binding = 0,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eVertex,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eFragment,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 2,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eFragment,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 3,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eFragment,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 4,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eFragment,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 5,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eVertex,
	        },
	};
	vk::raii::DescriptorSetLayout res{
	        vk.device,
	        vk::DescriptorSetLayoutCreateInfo{
	                .bindingCount = bindings.size(),
	                .pBindings = bindings.data(),
	        },
	};
	vk.name(*res, "mesh warp fused set layout");
	return res;
}

vk::raii::Pipeline make_fused_graphics_pipeline(
        wivrn::vk_bundle & vk,
        vk::PipelineLayout layout,
        vk::ShaderModule vert,
        vk::ShaderModule frag,
        vk::Extent2D extent,
        const vk::SpecializationInfo * vert_spec,
        const vk::SpecializationInfo * frag_spec,
        const char * name)
{
	std::array stages{
	        vk::PipelineShaderStageCreateInfo{
	                .stage = vk::ShaderStageFlagBits::eVertex,
	                .module = vert,
	                .pName = "main",
	                .pSpecializationInfo = vert_spec,
	        },
	        vk::PipelineShaderStageCreateInfo{
	                .stage = vk::ShaderStageFlagBits::eFragment,
	                .module = frag,
	                .pName = "main",
	                .pSpecializationInfo = frag_spec,
	        },
	};
	vk::VertexInputBindingDescription binding{
	        .binding = 0,
	        .stride = sizeof(mesh_vert),
	        .inputRate = vk::VertexInputRate::eVertex,
	};
	vk::VertexInputAttributeDescription attribute{
	        .location = 0,
	        .binding = 0,
	        .format = vk::Format::eR32G32Sfloat,
	        .offset = 0,
	};
	vk::PipelineVertexInputStateCreateInfo vertex_input{
	        .vertexBindingDescriptionCount = 1,
	        .pVertexBindingDescriptions = &binding,
	        .vertexAttributeDescriptionCount = 1,
	        .pVertexAttributeDescriptions = &attribute,
	};
	vk::PipelineInputAssemblyStateCreateInfo input_assembly{
	        .topology = vk::PrimitiveTopology::eTriangleList,
	};
	vk::Viewport viewport{
	        .x = 0.0f,
	        .y = 0.0f,
	        .width = float(extent.width),
	        .height = float(extent.height),
	        .minDepth = 0.0f,
	        .maxDepth = 1.0f,
	};
	vk::Rect2D scissor{{0, 0}, extent};
	vk::PipelineViewportStateCreateInfo viewport_state{
	        .viewportCount = 1,
	        .pViewports = &viewport,
	        .scissorCount = 1,
	        .pScissors = &scissor,
	};
	vk::PipelineRasterizationStateCreateInfo rasterization{
	        .polygonMode = vk::PolygonMode::eFill,
	        .cullMode = vk::CullModeFlagBits::eNone,
	        .frontFace = vk::FrontFace::eCounterClockwise,
	        .lineWidth = 1.0f,
	};
	vk::PipelineMultisampleStateCreateInfo multisample{
	        .rasterizationSamples = vk::SampleCountFlagBits::e1,
	};
	vk::PipelineDepthStencilStateCreateInfo depth_stencil{
	        .depthTestEnable = vk::True,
	        .depthWriteEnable = vk::True,
	        .depthCompareOp = vk::CompareOp::eLessOrEqual,
	};
	// Depth-only rendering: color travels via frag imageStore to the
	// encoder image (YCbCr is not renderable). No color attachments.
	vk::PipelineColorBlendStateCreateInfo color_blend{
	        .attachmentCount = 0,
	};
	vk::PipelineRenderingCreateInfo rendering{
	        .viewMask = 0,
	        .colorAttachmentCount = 0,
	        .depthAttachmentFormat = vk::Format::eD32Sfloat,
	};
	vk::raii::Pipeline res{
	        vk.device,
	        nullptr,
	        vk::GraphicsPipelineCreateInfo{
	                .pNext = &rendering,
	                .stageCount = stages.size(),
	                .pStages = stages.data(),
	                .pVertexInputState = &vertex_input,
	                .pInputAssemblyState = &input_assembly,
	                .pViewportState = &viewport_state,
	                .pRasterizationState = &rasterization,
	                .pMultisampleState = &multisample,
	                .pDepthStencilState = &depth_stencil,
	                .pColorBlendState = &color_blend,
	                .pDynamicState = nullptr,
	                .layout = layout,
	                .renderPass = nullptr,
	        },
	};
	vk.name(*res, name);
	return res;
}

} // namespace

namespace wivrn
{

depth_reprojector::depth_reprojector(vk_bundle & vk, vk::Extent2D target_size, vk::Extent2D foveated_size, bool reverse_z) :
        reverse_z(reverse_z),
        extent(target_size),
        foveated_extent(foveated_size),
        color_sampler(make_sampler(vk, vk::Filter::eLinear, "mesh warp color sampler")),
        depth_sampler(make_sampler(vk, vk::Filter::eNearest, "mesh warp depth sampler"))
{
	// Push growth beyond the 128-byte guarantee: loud fail at init,
	// no fallback (target is NVIDIA 3060+/Linux, 256 bytes).
	{
		auto limits = vk.physical_device.getProperties().limits;
		if (limits.maxPushConstantsSize < sizeof(mesh_warp_push))
			throw std::runtime_error(std::format("mesh warp push {} bytes exceeds maxPushConstantsSize {}", sizeof(mesh_warp_push), limits.maxPushConstantsSize));
	}
	for (size_t slot = 0; slot < num_slots; ++slot)
	{
		for (int view = 0; view < 2; ++view)
		{
			target[slot][view] = make_target(
			        vk, target_size, vk::Format::eR8G8B8A8Unorm,
			        vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
			        std::format("mesh warp target {}:{}", slot, view).c_str());
			target_view[slot][view] = make_view(
			        vk, target[slot][view], vk::Format::eR8G8B8A8Unorm,
			        vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
			        std::format("mesh warp target view {}:{}", slot, view).c_str());
			retained_depth[slot][view] = make_target(
			        vk, target_size, vk::Format::eD32Sfloat,
			        vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
			        std::format("mesh warp retained depth {}:{}", slot, view).c_str());
			retained_view[slot][view] = make_depth_view(
			        vk, retained_depth[slot][view],
			        std::format("mesh warp depth attachment view {}:{}", slot, view).c_str());
			depth_sampled_view[slot][view] = make_sampled_depth_view(
			        vk, retained_depth[slot][view],
			        std::format("mesh warp depth sampled view {}:{}", slot, view).c_str());
		}
	}

	// Shared mesh topology, built once: half-linear base grid of raw
	// grid params + overscan ring, one copy for all slots/eyes.
	// Per-eye warp (density remap around the gaze center, then
	// displacement) comes from push constants + per-eye targets.
	// The remap concentrates the base quads at the gaze (~1px quads,
	// no foveal reprojection aliasing) and spreads them in the
	// periphery (~4px quads, where the foveated encode crushes detail
	// far below warp-quad scale anyway): ~1/4 the triangles of full.
	static constexpr uint32_t ring_cells = 16;
	const uint32_t quads_w = std::max(2u, target_size.width / 2u);
	const uint32_t quads_h = std::max(2u, target_size.height / 2u);
	std::vector<mesh_vert> verts;
	std::vector<uint32_t> indices;
	build_mesh(quads_w, quads_h, ring_cells, verts, indices);
	mesh_index_count = uint32_t(indices.size());
	mesh_vertices = make_buffer(
	        vk.device, verts.size() * sizeof(mesh_vert), vk::BufferUsageFlagBits::eVertexBuffer, "mesh warp vertices");
	upload_bytes(mesh_vertices, verts.data(), verts.size() * sizeof(mesh_vert));
	mesh_indices = make_buffer(
	        vk.device, indices.size() * sizeof(uint32_t), vk::BufferUsageFlagBits::eIndexBuffer, "mesh warp indices");
	upload_bytes(mesh_indices, indices.data(), indices.size() * sizeof(uint32_t));

	// One-line static topology/footprint record (logged once): the
	// throttled per-window stats below are deltas against these.
	U_LOG_I("mesh warp grid %ux%u base quads + %u-cell ring (%llu verts, %llu tris), image scratch %.1f MB, mesh %.1f MB",
	        quads_w,
	        quads_h,
	        ring_cells,
	        (unsigned long long)verts.size(),
	        (unsigned long long)indices.size() / 3,
	        double(target_size.width) * double(target_size.height) * 8.0 * num_slots * 2 / (1024.0 * 1024.0),
	        double(verts.size() * sizeof(mesh_vert) + indices.size() * sizeof(uint32_t)) / (1024.0 * 1024.0));

	stats_pool = vk::raii::QueryPool{
	        vk.device,
	        vk::QueryPoolCreateInfo{
	                .queryType = vk::QueryType::ePipelineStatistics,
	                .queryCount = num_slots * 2,
	                .pipelineStatistics = vk::QueryPipelineStatisticFlagBits::eInputAssemblyPrimitives |
	                vk::QueryPipelineStatisticFlagBits::eVertexShaderInvocations |
	                vk::QueryPipelineStatisticFlagBits::eClippingPrimitives |
	                vk::QueryPipelineStatisticFlagBits::eFragmentShaderInvocations,
	        },
	};
	vk.name(stats_pool, "mesh warp pipeline statistics");

	auto vert_module = vk.load_shader("mesh_warp_vert");
	auto frag_module = vk.load_shader("mesh_warp_frag");
	ds_layout = make_ds_layout(vk);
	vk::PushConstantRange push_range{
	        .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
	        .offset = 0,
	        .size = sizeof(mesh_warp_push),
	};
	pipe_layout = vk::raii::PipelineLayout{
	        vk.device,
	        vk::PipelineLayoutCreateInfo{
	                .setLayoutCount = 1,
	                .pSetLayouts = &*ds_layout,
	                .pushConstantRangeCount = 1,
	                .pPushConstantRanges = &push_range,
	        },
	};
	vk.name(*pipe_layout, "mesh warp pipeline layout");
	float lambda_x = target_size.width > 0 ? float(foveated_size.width) / float(target_size.width) : 0.5f;
	float lambda_y = target_size.height > 0 ? float(foveated_size.height) / float(target_size.height) : 0.5f;
	auto spc = make_specialization_constants(VkBool32(reverse_z ? 1u : 0u), lambda_x, lambda_y);
	pipeline = make_graphics_pipeline(
	        vk, *pipe_layout, *vert_module, *frag_module, target_size, spc.info(), "mesh warp pipeline");

	// Per (slot, eye): depth sampler + color sampler.
	std::array pool_sizes{
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = num_slots * 4,
	        },
	};
	pool = vk::raii::DescriptorPool{
	        vk.device,
	        vk::DescriptorPoolCreateInfo{
	                .maxSets = num_slots * 2,
	                .poolSizeCount = pool_sizes.size(),
	                .pPoolSizes = pool_sizes.data(),
	                // Matches the fused pool: sets are never freed
	                // individually today, but the flag keeps teardown-time
	                // vkFreeDescriptorSets valid on both pools.
	                .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
	        },
	};
	vk.name(*pool, "mesh warp descriptor pool");
	std::array<vk::DescriptorSetLayout, num_slots * 2> layouts;
	layouts.fill(*ds_layout);
	auto alloc = vk.device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo{
	        .descriptorPool = *pool,
	        .descriptorSetCount = layouts.size(),
	        .pSetLayouts = layouts.data(),
	});
	for (size_t slot = 0; slot < num_slots; ++slot)
	{
		for (int view = 0; view < 2; ++view)
		{
			sets[slot][view] = alloc[slot * 2 + view].release();
			vk.name(sets[slot][view], std::format("mesh warp set {}:{}", slot, view));
		}
	}

	// Fused chain: foveated retained depth + fused mesh + pipeline.
	// Color needs no scratch (direct encoder imageStore).
	for (size_t slot = 0; slot < num_slots; ++slot)
	{
		for (int view = 0; view < 2; ++view)
		{
			fused_depth[slot][view] = make_target(
			        vk, foveated_size, vk::Format::eD32Sfloat,
			        vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
			        std::format("mesh warp fused depth {}:{}", slot, view).c_str());
			fused_view[slot][view] = make_depth_view(
			        vk, fused_depth[slot][view],
			        std::format("mesh warp fused depth attachment view {}:{}", slot, view).c_str());
			fused_sampled_view[slot][view] = make_sampled_depth_view(
			        vk, fused_depth[slot][view],
			        std::format("mesh warp fused depth sampled view {}:{}", slot, view).c_str());
		}
	}
	{
		const uint32_t fqw = std::max(2u, foveated_size.width / 2u);
		const uint32_t fqh = std::max(2u, foveated_size.height / 2u);
		std::vector<mesh_vert> fverts;
		std::vector<uint32_t> findices;
		build_mesh(fqw, fqh, ring_cells, fverts, findices);
		fused_index_count = uint32_t(findices.size());
		fused_vertices = make_buffer(
		        vk.device, fverts.size() * sizeof(mesh_vert), vk::BufferUsageFlagBits::eVertexBuffer, "mesh warp fused vertices");
		upload_bytes(fused_vertices, fverts.data(), fverts.size() * sizeof(mesh_vert));
		fused_indices = make_buffer(
		        vk.device, findices.size() * sizeof(uint32_t), vk::BufferUsageFlagBits::eIndexBuffer, "mesh warp fused indices");
		upload_bytes(fused_indices, findices.data(), findices.size() * sizeof(uint32_t));
		U_LOG_I("mesh warp fused grid %ux%u base quads + %u-cell ring (%llu verts, %llu tris), depth scratch %.1f MB",
		        fqw,
		        fqh,
		        ring_cells,
		        (unsigned long long)fverts.size(),
		        (unsigned long long)findices.size() / 3,
		        double(foveated_size.width) * double(foveated_size.height) * 4.0 * num_slots * 2 / (1024.0 * 1024.0));
	}

	auto fused_vert = vk.load_shader("mesh_warp_fused_vert");
	auto fused_frag = vk.load_shader("mesh_warp_fused_frag");
	fused_ds_layout = make_fused_ds_layout(vk);
	vk::PushConstantRange fused_push_range{
	        .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
	        .offset = 0,
	        .size = sizeof(mesh_warp_push),
	};
	fused_pipe_layout = vk::raii::PipelineLayout{
	        vk.device,
	        vk::PipelineLayoutCreateInfo{
	                .setLayoutCount = 1,
	                .pSetLayouts = &*fused_ds_layout,
	                .pushConstantRangeCount = 1,
	                .pPushConstantRanges = &fused_push_range,
	        },
	};
	vk.name(*fused_pipe_layout, "mesh warp fused pipeline layout");
	auto fused_spc_vert = make_specialization_constants(VkBool32(reverse_z ? 1u : 0u), lambda_x, lambda_y);
	{
		auto spc_alpha0 = make_specialization_constants(int32_t(0));
		fused_pipeline[0] = make_fused_graphics_pipeline(
		        vk, *fused_pipe_layout, *fused_vert, *fused_frag, foveated_size, fused_spc_vert.info(), spc_alpha0.info(), "mesh warp fused pipeline");
	}
	{
		int32_t alpha_w = int32_t(foveated_size.width / 2);
		auto spc_alpha = make_specialization_constants(alpha_w);
		fused_pipeline[1] = make_fused_graphics_pipeline(
		        vk, *fused_pipe_layout, *fused_vert, *fused_frag, foveated_size, fused_spc_vert.info(), spc_alpha.info(), "mesh warp fused pipeline+alpha");
	}

	std::array fused_pool_sizes{
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = num_slots * 4,
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eStorageImage,
	                .descriptorCount = num_slots * 4,
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eStorageBuffer,
	                .descriptorCount = num_slots * 4,
	        },
	};
	fused_pool = vk::raii::DescriptorPool{
	        vk.device,
	        vk::DescriptorPoolCreateInfo{
	                .maxSets = num_slots * 2,
	                .poolSizeCount = fused_pool_sizes.size(),
	                .pPoolSizes = fused_pool_sizes.data(),
	                .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
	        },
	};
	vk.name(*fused_pool, "mesh warp fused descriptor pool");
	std::array<vk::DescriptorSetLayout, num_slots * 2> fused_layouts;
	fused_layouts.fill(*fused_ds_layout);
	auto fused_alloc = vk.device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo{
	        .descriptorPool = *fused_pool,
	        .descriptorSetCount = fused_layouts.size(),
	        .pSetLayouts = fused_layouts.data(),
	});
	for (size_t slot = 0; slot < num_slots; ++slot)
	{
		for (int view = 0; view < 2; ++view)
		{
			fused_sets[slot][view] = fused_alloc[slot * 2 + view].release();
			vk.name(fused_sets[slot][view], std::format("mesh warp fused set {}:{}", slot, view));
		}
	}
}

bool depth_reprojector::reproject(
        vk::raii::Device & device,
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
        const std::array<float, 2> & fov_ab_y)
{
	// Fold the matrix products on the CPU and validate first: nothing
	// is recorded on degenerate input. Same fold as the former compute
	// warp (source clip -> world -> target clip); the vertex shader
	// remaps the GL-style result to Vulkan for gl_Position.
	xrt_matrix_4x4 src_proj, src_view, dst_proj, dst_view;
	xrt_matrix_4x4 render_inv_p, render_inv_v, render_inv_vp, warp_vp;
	if (not frustum_gl(src_fov, src_near_z, src_far_z, src_proj))
		return false;
	math_matrix_4x4_view_from_pose(&src_pose, &src_view);
	math_matrix_4x4_inverse(&src_proj, &render_inv_p);
	math_matrix_4x4_inverse(&src_view, &render_inv_v);
	math_matrix_4x4_multiply(&render_inv_v, &render_inv_p, &render_inv_vp);
	// Same near/far both ends (the packer linearises with the source
	// pair too).
	if (not frustum_gl(dst_fov, src_near_z, src_far_z, dst_proj))
		return false;
	// Degenerate sub-images carry no content: constant/NaN UVs would
	// warp garbage with no crash. Stand down like any degenerate input.
	if (not(color_rect[2] > 0 and color_rect[3] > 0 and depth_rect[2] > 0 and depth_rect[3] > 0))
		return false;
	math_matrix_4x4_view_from_pose(&dst_pose, &dst_view);
	math_matrix_4x4_multiply(&dst_proj, &dst_view, &warp_vp);

	mesh_warp_push pc{};
	math_matrix_4x4_multiply(&warp_vp, &render_inv_vp, &pc.clip_to_target);
	std::memcpy(pc.depth_rect, depth_rect.data(), sizeof(pc.depth_rect));
	pc.depth_flip = flip_depth ? 1.f : 0.f;
	// Density center in unflipped grid space: the row flip (if any)
	// applies downstream of the density remap, so the dense region
	// lands on the gaze either way with no CPU pre-flip.
	pc.density_center[0] = density_center[0];
	pc.density_center[1] = density_center[1];
	pc.fov_ab_x[0] = fov_ab_x[0];
	pc.fov_ab_x[1] = fov_ab_x[1];
	pc.fov_ab_y[0] = fov_ab_y[0];
	pc.fov_ab_y[1] = fov_ab_y[1];
	pc.view_index = uint32_t(view);
	pc.pad1 = 0.f;
	std::memcpy(pc.color_rect, color_rect.data(), sizeof(pc.color_rect));
	pc.color_flip = flip_color ? 1.f : 0.f;
	pc.edge_tolerance = 1e-4f;

	// The layer views change per app frame, so the set is rewritten
	// per warp. Slot-owned: CPU rewrites are unordered by GPU
	// barriers, and slot i is only touched while image i is held.
	vk::DescriptorImageInfo depth_info{
	        .sampler = *depth_sampler,
	        .imageView = src_depth,
	        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	};
	vk::DescriptorImageInfo color_info{
	        .sampler = *color_sampler,
	        .imageView = src_color,
	        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	};
	std::array writes{
	        vk::WriteDescriptorSet{
	                .dstSet = sets[slot][view],
	                .dstBinding = 0,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &depth_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = sets[slot][view],
	                .dstBinding = 1,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &color_info,
	        },
	};
	device.updateDescriptorSets(writes, {});

	// First warp transitions from Undefined; later warps from the
	// steady state (color + retained depth both SHADER_READ_ONLY).
	// Retained depth is STOREd, so every warp after the first carries
	// a reuse barrier.
	const bool ready = warp_ready[slot][view];
	warp_ready[slot][view] = true;
	const auto reuse_stage = ready ? vk::PipelineStageFlagBits2::eComputeShader
	                               : vk::PipelineStageFlagBits2::eTopOfPipe;
	vk::AccessFlags2 color_access = ready ? vk::AccessFlagBits2::eShaderRead : vk::AccessFlags2{};
	vk::AccessFlags2 depth_access = ready ? vk::AccessFlagBits2::eShaderRead : vk::AccessFlags2{};
	const auto color_start = ready ? vk::ImageLayout::eShaderReadOnlyOptimal : vk::ImageLayout::eUndefined;
	const auto depth_start = ready ? vk::ImageLayout::eShaderReadOnlyOptimal : vk::ImageLayout::eUndefined;

	std::array pre_barriers{
	        vk::ImageMemoryBarrier2{
	                .srcStageMask = reuse_stage,
	                .srcAccessMask = color_access,
	                .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
	                .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
	                .oldLayout = color_start,
	                .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
	                .image = target[slot][view],
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eColor,
	                        .levelCount = 1,
	                        .layerCount = 1,
	                },
	        },
	        vk::ImageMemoryBarrier2{
	                .srcStageMask = reuse_stage,
	                .srcAccessMask = depth_access,
	                .dstStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
	                .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
	                .oldLayout = depth_start,
	                .newLayout = vk::ImageLayout::eDepthAttachmentOptimal,
	                .image = retained_depth[slot][view],
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eDepth,
	                        .levelCount = 1,
	                        .layerCount = 1,
	                },
	        },
	};
	cmd.pipelineBarrier2({
	        .imageMemoryBarrierCount = pre_barriers.size(),
	        .pImageMemoryBarriers = pre_barriers.data(),
	});

	// Dynamic rendering, no render pass object (Vulkan 1.3 core).
	// Single MRT = warped color (cleared black-opaque: every pixel the
	// mesh covers is opaque; uncovered clips stay clear). Depth clears
	// to 1.0 (far), so clipped pixels and sky both sample FAR in the
	// packer with no sentinel encoding.
	vk::ClearColorValue clear_color{};
	clear_color.float32[0] = 0.0f;
	clear_color.float32[1] = 0.0f;
	clear_color.float32[2] = 0.0f;
	clear_color.float32[3] = 1.0f;
	std::array color_attachments{
	        vk::RenderingAttachmentInfo{
	                .imageView = *target_view[slot][view],
	                .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
	                .loadOp = vk::AttachmentLoadOp::eClear,
	                .storeOp = vk::AttachmentStoreOp::eStore,
	                .clearValue = clear_color,
	        },
	};
	vk::ClearValue clear_depth{};
	clear_depth.depthStencil = vk::ClearDepthStencilValue{1.0f, 0};
	vk::RenderingAttachmentInfo depth_attachment{
	        .imageView = *retained_view[slot][view],
	        .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
	        .loadOp = vk::AttachmentLoadOp::eClear,
	        .storeOp = vk::AttachmentStoreOp::eStore,
	        .clearValue = clear_depth,
	};
	vk::RenderingInfo rendering{
	        .renderArea = vk::Rect2D{{0, 0}, extent},
	        .layerCount = 1,
	        .colorAttachmentCount = color_attachments.size(),
	        .pColorAttachments = color_attachments.data(),
	        .pDepthAttachment = &depth_attachment,
	};
	cmd.beginRendering(rendering);

	// Viewport/scissor are baked into the pipeline (static, full
	// extent) — nothing dynamic per draw. Push carries the per-eye
	// warp params (folded matrices + rects).
	cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipeline);
	cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipe_layout, 0, sets[slot][view], {});
	cmd.pushConstants<mesh_warp_push>(
	        *pipe_layout,
	        vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
	        0,
	        pc);
	vk::Buffer vb = mesh_vertices;
	vk::Buffer ib = mesh_indices;
	cmd.bindVertexBuffers(0, vb, {vk::DeviceSize(0)});
	cmd.bindIndexBuffer(ib, vk::DeviceSize(0), vk::IndexType::eUint32);
	cmd.beginQuery(*stats_pool, uint32_t(slot * 2 + view), {});
	cmd.drawIndexed(mesh_index_count, 1, 0, 0, 0);
	cmd.endQuery(*stats_pool, uint32_t(slot * 2 + view));
	cmd.endRendering();

	// Warp outputs: color + retained depth both end SHADER_READ_ONLY,
	// ready to feed foveation (color) and the packer (sampled depth).
	std::array out_barriers{
	        vk::ImageMemoryBarrier2{
	                .srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
	                .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
	                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
	                .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
	                .oldLayout = vk::ImageLayout::eColorAttachmentOptimal,
	                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	                .image = target[slot][view],
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eColor,
	                        .levelCount = 1,
	                        .layerCount = 1,
	                },
	        },
	        vk::ImageMemoryBarrier2{
	                .srcStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
	                .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
	                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
	                .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
	                .oldLayout = vk::ImageLayout::eDepthAttachmentOptimal,
	                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	                .image = retained_depth[slot][view],
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eDepth,
	                        .levelCount = 1,
	                        .layerCount = 1,
	                },
	        },
	};
	cmd.pipelineBarrier2({
	        .imageMemoryBarrierCount = out_barriers.size(),
	        .pImageMemoryBarriers = out_barriers.data(),
	});

	return true;
}

std::array<vk::ImageView, 2> depth_reprojector::get_views(int slot)
{
	return {*target_view[slot][0], *target_view[slot][1]};
}

std::array<vk::ImageView, 2> depth_reprojector::get_depth_views(int slot)
{
	return {*depth_sampled_view[slot][0], *depth_sampled_view[slot][1]};
}

std::array<vk::ImageView, 2> depth_reprojector::get_fused_depth_views(int slot)
{
	return {*fused_sampled_view[slot][0], *fused_sampled_view[slot][1]};
}

bool depth_reprojector::reproject_fused(vk::raii::Device & device,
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
                                        int alpha_width)
{
	xrt_matrix_4x4 src_proj, src_view, dst_proj, dst_view;
	xrt_matrix_4x4 render_inv_p, render_inv_v, render_inv_vp, warp_vp;
	if (not frustum_gl(src_fov, src_near_z, src_far_z, src_proj))
		return false;
	math_matrix_4x4_view_from_pose(&src_pose, &src_view);
	math_matrix_4x4_inverse(&src_proj, &render_inv_p);
	math_matrix_4x4_inverse(&src_view, &render_inv_v);
	math_matrix_4x4_multiply(&render_inv_v, &render_inv_p, &render_inv_vp);
	if (not frustum_gl(dst_fov, src_near_z, src_far_z, dst_proj))
		return false;
	if (not(color_rect[2] > 0 and color_rect[3] > 0 and depth_rect[2] > 0 and depth_rect[3] > 0))
		return false;
	// Fused depth target is foveated: the 1:1 pack below requires the
	// fused per-eye size to match the caller's depth-out per-eye size.
	// The caller asserts this too; stand down loudly instead of
	// silently stretching.
	math_matrix_4x4_view_from_pose(&dst_pose, &dst_view);
	math_matrix_4x4_multiply(&dst_proj, &dst_view, &warp_vp);

	mesh_warp_push pc{};
	math_matrix_4x4_multiply(&warp_vp, &render_inv_vp, &pc.clip_to_target);
	std::memcpy(pc.depth_rect, depth_rect.data(), sizeof(pc.depth_rect));
	pc.depth_flip = flip_depth ? 1.f : 0.f;
	pc.density_center[0] = density_center[0];
	pc.density_center[1] = density_center[1];
	pc.fov_ab_x[0] = fov_ab_x[0];
	pc.fov_ab_x[1] = fov_ab_x[1];
	pc.fov_ab_y[0] = fov_ab_y[0];
	pc.fov_ab_y[1] = fov_ab_y[1];
	pc.view_index = uint32_t(view);
	pc.pad1 = 0.f;
	std::memcpy(pc.color_rect, color_rect.data(), sizeof(pc.color_rect));
	pc.color_flip = flip_color ? 1.f : 0.f;
	pc.edge_tolerance = 1e-4f;

	vk::DescriptorImageInfo depth_info{
	        .sampler = *depth_sampler,
	        .imageView = src_depth,
	        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	};
	vk::DescriptorImageInfo color_info{
	        .sampler = *color_sampler,
	        .imageView = src_color,
	        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	};
	vk::DescriptorImageInfo luma_info{
	        .imageView = dst_y,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};
	vk::DescriptorImageInfo chroma_info{
	        .imageView = dst_cbcr,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};
	vk::DescriptorBufferInfo tables_info{
	        .buffer = tables,
	        .range = vk::WholeSize,
	};
	std::array writes{
	        vk::WriteDescriptorSet{
	                .dstSet = fused_sets[slot][view],
	                .dstBinding = 0,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &depth_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = fused_sets[slot][view],
	                .dstBinding = 1,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &color_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = fused_sets[slot][view],
	                .dstBinding = 2,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &luma_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = fused_sets[slot][view],
	                .dstBinding = 3,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &chroma_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = fused_sets[slot][view],
	                .dstBinding = 4,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
	                .pBufferInfo = &tables_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = fused_sets[slot][view],
	                .dstBinding = 5,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
	                .pBufferInfo = &tables_info,
	        },
	};
	device.updateDescriptorSets(writes, {});

	// No color clear (unlike the plain target): full coverage relies on
	// the watertight mesh. w<=0-clipped regions (content behind the
	// target camera on fast rotation) leave UNDEFINED encoder texels
	// where plain shows black — rare, accepted residual; degenerate
	// inputs still stand down to plain/straight above.
	const bool ready = fused_ready[slot][view];
	fused_ready[slot][view] = true;
	const auto reuse_stage = ready ? vk::PipelineStageFlagBits2::eComputeShader
	                               : vk::PipelineStageFlagBits2::eTopOfPipe;
	vk::AccessFlags2 depth_access = ready ? vk::AccessFlagBits2::eShaderRead : vk::AccessFlags2{};
	const auto depth_start = ready ? vk::ImageLayout::eShaderReadOnlyOptimal : vk::ImageLayout::eUndefined;

	std::array pre_barriers{
	        vk::ImageMemoryBarrier2{
	                .srcStageMask = reuse_stage,
	                .srcAccessMask = depth_access,
	                .dstStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
	                .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
	                .oldLayout = depth_start,
	                .newLayout = vk::ImageLayout::eDepthAttachmentOptimal,
	                .image = fused_depth[slot][view],
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eDepth,
	                        .levelCount = 1,
	                        .layerCount = 1,
	                },
	        },
	};
	cmd.pipelineBarrier2({
	        .imageMemoryBarrierCount = pre_barriers.size(),
	        .pImageMemoryBarriers = pre_barriers.data(),
	});

	vk::ClearValue clear_depth{};
	clear_depth.depthStencil = vk::ClearDepthStencilValue{1.0f, 0};
	vk::RenderingAttachmentInfo depth_attachment{
	        .imageView = *fused_view[slot][view],
	        .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
	        .loadOp = vk::AttachmentLoadOp::eClear,
	        .storeOp = vk::AttachmentStoreOp::eStore,
	        .clearValue = clear_depth,
	};
	vk::RenderingInfo rendering{
	        .renderArea = vk::Rect2D{{0, 0}, foveated_extent},
	        .layerCount = 1,
	        .colorAttachmentCount = 0,
	        .pDepthAttachment = &depth_attachment,
	};
	cmd.beginRendering(rendering);

	const vk::Pipeline & fused_pipe = (alpha_width > 0) ? fused_pipeline[1] : fused_pipeline[0];
	cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, fused_pipe);
	cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *fused_pipe_layout, 0, fused_sets[slot][view], {});
	cmd.pushConstants<mesh_warp_push>(
	        *fused_pipe_layout,
	        vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
	        0,
	        pc);
	vk::Buffer vb = fused_vertices;
	vk::Buffer ib = fused_indices;
	cmd.bindVertexBuffers(0, vb, {vk::DeviceSize(0)});
	cmd.bindIndexBuffer(ib, vk::DeviceSize(0), vk::IndexType::eUint32);
	cmd.beginQuery(*stats_pool, uint32_t(slot * 2 + view), {});
	cmd.drawIndexed(fused_index_count, 1, 0, 0, 0);
	cmd.endQuery(*stats_pool, uint32_t(slot * 2 + view));
	cmd.endRendering();

	std::array out_barriers{
	        vk::ImageMemoryBarrier2{
	                .srcStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
	                .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
	                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
	                .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
	                .oldLayout = vk::ImageLayout::eDepthAttachmentOptimal,
	                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	                .image = fused_depth[slot][view],
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eDepth,
	                        .levelCount = 1,
	                        .layerCount = 1,
	                },
	        },
	};
	cmd.pipelineBarrier2({
	        .imageMemoryBarrierCount = out_barriers.size(),
	        .pImageMemoryBarriers = out_barriers.data(),
	});

	return true;
}

void depth_reprojector::reset_stats_queries(int slot, vk::raii::CommandBuffer & cmd)
{
	// Outside any render pass (resets are illegal inside one): the
	// compositor calls this at record start, the begin/end pairs land
	// around each view's draw inside reproject.
	cmd.resetQueryPool(*stats_pool, uint32_t(slot * 2), 2);
}

bool depth_reprojector::poll_stats(int slot, int view, uint64_t out[4])
{
	// Lazy poll like the timestamp queries: the slot fence polled at
	// acquire proves the prior submit retired, so a miss means the
	// GPU is more than a frame behind. Never waits.
	auto [qres, res] = stats_pool.getResults<uint64_t>(
	        uint32_t(slot * 2 + view),
	        1,
	        4 * sizeof(uint64_t),
	        4 * sizeof(uint64_t),
	        vk::QueryResultFlagBits::e64);
	if (qres != vk::Result::eSuccess)
		return false;
	out[0] = res[0];
	out[1] = res[1];
	out[2] = res[2];
	out[3] = res[3];
	return true;
}

} // namespace wivrn
