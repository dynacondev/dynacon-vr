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

uint32_t mesh_divisor_for(const std::string & mesh_density)
{
	if (mesh_density == "full")
		return 1;
	if (mesh_density == "half")
		return 2;
	if (mesh_density == "quarter")
		return 4;
	if (mesh_density == "eighth")
		return 8;
	// Config already validated + normalized (unknown warns and keeps
	// "half" there); fall through to half here, never throw.
	return 2;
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

buffer_allocation make_buffer(
        vk::raii::Device & device,
        vk::DeviceSize size,
        vk::BufferUsageFlags usage,
        const char * name)
{
	// Host-visible, device-preferred: written once (mesh topology at
	// construction, UBOs per warp), read by the GPU every warp. A
	// device-local + staging upload is the perf follow-up if the warp
	// ever dominates GPU time.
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

template <typename T>
void upload_buffer(buffer_allocation & buf, const T & data)
{
	// Maps, copies, flushes if the heap needs it: correct on coherent
	// and non-coherent memory alike.
	vmaCopyMemoryToAllocation(vk_allocator::instance(), &data, buf, 0, sizeof(data));
}

void upload_bytes(buffer_allocation & buf, const void * data, size_t size)
{
	vmaCopyMemoryToAllocation(vk_allocator::instance(), data, buf, 0, size);
}

struct mesh_vert
{
	float uv[2];
};

// Static UV grid mesh, ported from openwarp's BuildMesh: (qw+1)*(qh+1)
// verts, qw*qh*6 indices. The border ring pushes a half-image past
// each edge so edge quads stretch outside the frustum and cover
// outward motion instead of clamping at the screen edge. Border quads
// are wider than bleed_quad assumes (half-image vs one quad), so the
// collapse radius effectively shrinks on the outer ring — harmless
// (clamped, still a valid foreground-min; the ring is motion margin
// only). Row j maps to grid v=j/qh (v=0 is the image's row 0); with
// grid v=j/qh (v=0 is the image's row 0); with the y-up clip + positive
// viewport the output stays GL-ordered, which is what the foveation
// tables and the packer expect. Winding is irrelevant (CULL_NONE).
void build_mesh(uint32_t qw, uint32_t qh, std::vector<mesh_vert> & verts, std::vector<uint32_t> & indices)
{
	verts.resize(size_t(qw + 1) * (qh + 1));
	indices.resize(size_t(qw) * qh * 6);
	for (uint32_t y = 0; y < qh; y++)
	{
		for (uint32_t x = 0; x < qw; x++)
		{
			const size_t offset = (size_t(y) * qw + x) * 6;
			indices[offset + 0] = (y + 0) * (qw + 1) + (x + 0);
			indices[offset + 1] = (y + 1) * (qw + 1) + (x + 0);
			indices[offset + 2] = (y + 0) * (qw + 1) + (x + 1);
			indices[offset + 3] = (y + 0) * (qw + 1) + (x + 1);
			indices[offset + 4] = (y + 1) * (qw + 1) + (x + 0);
			indices[offset + 5] = (y + 1) * (qw + 1) + (x + 1);
		}
	}
	for (uint32_t j = 0; j < qh + 1; j++)
	{
		for (uint32_t i = 0; i < qw + 1; i++)
		{
			mesh_vert & v = verts[size_t(j) * (qw + 1) + i];
			v.uv[0] = float(i) / float(qw);
			v.uv[1] = float(j) / float(qh);
			if (i == 0)
				v.uv[0] = -0.5f;
			if (i == qw)
				v.uv[0] = 1.5f;
			if (j == 0)
				v.uv[1] = -0.5f;
			if (j == qh)
				v.uv[1] = 1.5f;
		}
	}
}

vk::raii::DescriptorSetLayout make_ds_layout(wivrn::vk_bundle & vk)
{
	// binding 0: depth sampler (vertex), binding 1: color sampler
	// (fragment), binding 2: warp UBO (both stages, one shared layout).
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
	                .descriptorType = vk::DescriptorType::eUniformBuffer,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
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
        bool depth_test_enable,
        vk::ColorComponentFlags mrt0_write_mask,
        vk::ColorComponentFlags mrt1_write_mask,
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
	        .depthTestEnable = depth_test_enable ? vk::True : vk::False,
	        .depthWriteEnable = depth_test_enable ? vk::True : vk::False,
	        .depthCompareOp = vk::CompareOp::eLessOrEqual,
	};
	std::array blend_attachments{
	        vk::PipelineColorBlendAttachmentState{
	                .blendEnable = vk::False,
	                .colorWriteMask = mrt0_write_mask,
	        },
	        vk::PipelineColorBlendAttachmentState{
	                .blendEnable = vk::False,
	                .colorWriteMask = mrt1_write_mask,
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
	        vk::Format::eR32Uint,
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

} // namespace

namespace wivrn
{

depth_reprojector::depth_reprojector(vk_bundle & vk, vk::Extent2D target_size, bool reverse_z, const std::string & mesh_density) :
        reverse_z(reverse_z),
        extent(target_size),
        mesh_quads_w(std::max(2u, target_size.width / mesh_divisor_for(mesh_density))),
        mesh_quads_h(std::max(2u, target_size.height / mesh_divisor_for(mesh_density))),
        color_sampler(make_sampler(vk, vk::Filter::eLinear, "mesh warp color sampler")),
        depth_sampler(make_sampler(vk, vk::Filter::eNearest, "mesh warp depth sampler"))
{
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
			enc_depth[slot][view] = make_target(
			        vk, target_size, vk::Format::eR32Uint,
			        vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eStorage,
			        std::format("mesh warp enc depth {}:{}", slot, view).c_str());
			enc_view[slot][view] = make_view(
			        vk, enc_depth[slot][view], vk::Format::eR32Uint,
			        vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eStorage,
			        std::format("mesh warp enc depth view {}:{}", slot, view).c_str());
			transient_depth[slot][view] = make_target(
			        vk, target_size, vk::Format::eD32Sfloat,
			        vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eTransientAttachment,
			        std::format("mesh warp transient depth {}:{}", slot, view).c_str());
			transient_view[slot][view] = make_depth_view(
			        vk, transient_depth[slot][view],
			        std::format("mesh warp transient depth view {}:{}", slot, view).c_str());
			ubo[slot][view] = make_buffer(
			        vk.device, sizeof(mesh_warp_ubo), vk::BufferUsageFlagBits::eUniformBuffer,
			        std::format("mesh warp UBO {}:{}", slot, view).c_str());
		}
	}

	// Mesh topologies, built once: pure UV grids, per-eye warp comes
	// from the UBO + per-eye targets. The color mesh uses the
	// configured density; the depth pre-pass mesh always builds at
	// divisor 1 (full density — depth density is
	// correctness-coupled, so no config key exists for it).
	std::vector<mesh_vert> verts;
	std::vector<uint32_t> indices;
	build_mesh(mesh_quads_w, mesh_quads_h, verts, indices);
	mesh_index_count = uint32_t(indices.size());
	mesh_vertices = make_buffer(
	        vk.device, verts.size() * sizeof(mesh_vert), vk::BufferUsageFlagBits::eVertexBuffer, "mesh warp vertices");
	upload_bytes(mesh_vertices, verts.data(), verts.size() * sizeof(mesh_vert));
	mesh_indices = make_buffer(
	        vk.device, indices.size() * sizeof(uint32_t), vk::BufferUsageFlagBits::eIndexBuffer, "mesh warp indices");
	upload_bytes(mesh_indices, indices.data(), indices.size() * sizeof(uint32_t));
	std::vector<mesh_vert> depth_verts;
	std::vector<uint32_t> depth_indices;
	build_mesh(std::max(2u, target_size.width), std::max(2u, target_size.height), depth_verts, depth_indices);
	depth_mesh_index_count = uint32_t(depth_indices.size());
	depth_mesh_vertices = make_buffer(
	        vk.device, depth_verts.size() * sizeof(mesh_vert), vk::BufferUsageFlagBits::eVertexBuffer, "mesh warp depth vertices");
	upload_bytes(depth_mesh_vertices, depth_verts.data(), depth_verts.size() * sizeof(mesh_vert));
	depth_mesh_indices = make_buffer(
	        vk.device, depth_indices.size() * sizeof(uint32_t), vk::BufferUsageFlagBits::eIndexBuffer, "mesh warp depth indices");
	upload_bytes(depth_mesh_indices, depth_indices.data(), depth_indices.size() * sizeof(uint32_t));

	auto vert_module = vk.load_shader("mesh_warp_vert");
	auto frag_module = vk.load_shader("mesh_warp_frag");
	auto depth_frag_module = vk.load_shader("mesh_warp_depth");
	ds_layout = make_ds_layout(vk);
	pipe_layout = vk::raii::PipelineLayout{
	        vk.device,
	        vk::PipelineLayoutCreateInfo{
	                .setLayoutCount = 1,
	                .pSetLayouts = &*ds_layout,
	        },
	};
	vk.name(*pipe_layout, "mesh warp pipeline layout");
	// One vertex module, two specializations: the color draw keeps
	// the bleed collapse, the depth pre-pass disables it. The depth
	// pre-pass uses the depth-only fragment module (MRT1 + transient
	// only, no color tap) with MRT0 writes masked off; the color draw
	// uses the color fragment module with MRT1 masked off so it never
	// clobbers the fine depth. Both pipelines declare
	// colorAttachmentCount=2 with identical formats (see the rendering
	// instance in reproject) and bake identical static
	// viewport/scissor.
	auto spc_collapse = make_specialization_constants(VkBool32(true));
	auto spc_no_collapse = make_specialization_constants(VkBool32(false));
	const vk::ColorComponentFlags mrt0_full = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
	        vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
	// R32Uint has only R: mask R alone to state intent (extra bits
	// would be ignored, but the symmetric RGBA spelling misleads).
	const vk::ColorComponentFlags mrt1_full = vk::ColorComponentFlagBits::eR;
	color_pipeline = make_graphics_pipeline(
	        vk, *pipe_layout, *vert_module, *frag_module, target_size, spc_collapse.info(), false, mrt0_full, vk::ColorComponentFlags{}, "mesh warp color pipeline");
	depth_pipeline = make_graphics_pipeline(
	        vk, *pipe_layout, *vert_module, *depth_frag_module, target_size, spc_no_collapse.info(), true, vk::ColorComponentFlags{}, mrt1_full, "mesh warp depth pipeline");

	// Per (slot, eye): depth sampler + color sampler + UBO.
	std::array pool_sizes{
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = num_slots * 4,
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eUniformBuffer,
	                .descriptorCount = num_slots * 2,
	        },
	};
	pool = vk::raii::DescriptorPool{
	        vk.device,
	        vk::DescriptorPoolCreateInfo{
	                .maxSets = num_slots * 2,
	                .poolSizeCount = pool_sizes.size(),
	                .pPoolSizes = pool_sizes.data(),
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
        const xrt_fov & dst_fov)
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

	mesh_warp_ubo data{};
	math_matrix_4x4_multiply(&warp_vp, &render_inv_vp, &data.clip_to_target);
	std::memcpy(data.depth_rect, depth_rect.data(), sizeof(data.depth_rect));
	data.depth_flip = flip_depth ? 1.f : 0.f;
	data.src_reverse_z = reverse_z ? 1.f : 0.f;
	std::memcpy(data.color_rect, color_rect.data(), sizeof(data.color_rect));
	data.color_flip = flip_color ? 1.f : 0.f;
	data.edge_tolerance = 1e-4f;
	// One COLOR-mesh quad in depth-UV units: the bleed taps sit on
	// the neighboring vertices. The depth pre-pass specialization
	// ignores edge_tolerance/bleed_quad, so no second value needed.
	data.bleed_quad[0] = depth_rect[2] / float(mesh_quads_w);
	data.bleed_quad[1] = depth_rect[3] / float(mesh_quads_h);
	upload_buffer(ubo[slot][view], data);

	// The layer views change per app frame, so the set is rewritten
	// per warp. Slot-owned: CPU rewrites are unordered by GPU
	// barriers, and slot i is only touched while image i is held.
	vk::DescriptorImageInfo depth_info{
	        .sampler = *depth_sampler,
	        .imageView = src_depth,
	        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	};
	vk::DescriptorBufferInfo ubo_info{
	        .buffer = ubo[slot][view],
	        .range = vk::WholeSize,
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
	        vk::WriteDescriptorSet{
	                .dstSet = sets[slot][view],
	                .dstBinding = 2,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eUniformBuffer,
	                .pBufferInfo = &ubo_info,
	        },
	};
	device.updateDescriptorSets(writes, {});

	// First warp transitions from Undefined; later warps from the
	// steady state (color SHADER_READ_ONLY, enc depth GENERAL). The
	// transient depth is DONT_CARE store, so it always starts
	// Undefined with a CLEAR load.
	const bool ready = warp_ready[slot][view];
	warp_ready[slot][view] = true;
	const auto reuse_stage = ready ? vk::PipelineStageFlagBits2::eComputeShader
	                               : vk::PipelineStageFlagBits2::eTopOfPipe;
	vk::AccessFlags2 color_access = ready ? vk::AccessFlagBits2::eShaderRead : vk::AccessFlags2{};
	vk::AccessFlags2 enc_access = ready ? vk::AccessFlagBits2::eShaderRead : vk::AccessFlags2{};
	const auto color_start = ready ? vk::ImageLayout::eShaderReadOnlyOptimal : vk::ImageLayout::eUndefined;
	const auto enc_start = ready ? vk::ImageLayout::eGeneral : vk::ImageLayout::eUndefined;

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
	                .srcAccessMask = enc_access,
	                .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
	                .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
	                .oldLayout = enc_start,
	                .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
	                .image = enc_depth[slot][view],
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eColor,
	                        .levelCount = 1,
	                        .layerCount = 1,
	                },
	        },
	        vk::ImageMemoryBarrier2{
	                .srcStageMask = vk::PipelineStageFlagBits2::eTopOfPipe,
	                .dstStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests,
	                .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
	                .oldLayout = vk::ImageLayout::eUndefined,
	                .newLayout = vk::ImageLayout::eDepthAttachmentOptimal,
	                .image = transient_depth[slot][view],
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
	// MRT0 = warped color (cleared black-opaque: every pixel the mesh
	// covers is opaque; uncovered clips stay clear), MRT1 =
	// DEPTH_SCALE-encoded target depth (cleared to the sentinel, so
	// clipped pixels read FAR in the packer).
	vk::ClearColorValue clear_color{};
	clear_color.float32[0] = 0.0f;
	clear_color.float32[1] = 0.0f;
	clear_color.float32[2] = 0.0f;
	clear_color.float32[3] = 1.0f;
	vk::ClearColorValue clear_enc{};
	clear_enc.uint32[0] = 0xffffffffu;
	clear_enc.uint32[1] = 0;
	clear_enc.uint32[2] = 0;
	clear_enc.uint32[3] = 0;
	std::array color_attachments{
	        vk::RenderingAttachmentInfo{
	                .imageView = *target_view[slot][view],
	                .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
	                .loadOp = vk::AttachmentLoadOp::eClear,
	                .storeOp = vk::AttachmentStoreOp::eStore,
	                .clearValue = clear_color,
	        },
	        vk::RenderingAttachmentInfo{
	                .imageView = *enc_view[slot][view],
	                .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
	                .loadOp = vk::AttachmentLoadOp::eClear,
	                .storeOp = vk::AttachmentStoreOp::eStore,
	                .clearValue = clear_enc,
	        },
	};
	vk::ClearValue clear_depth{};
	clear_depth.depthStencil = vk::ClearDepthStencilValue{1.0f, 0};
	vk::RenderingAttachmentInfo depth_attachment{
	        .imageView = *transient_view[slot][view],
	        .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
	        .loadOp = vk::AttachmentLoadOp::eClear,
	        .storeOp = vk::AttachmentStoreOp::eDontCare,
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

	// Viewport/scissor are baked into both pipelines (static, full
	// extent) — nothing dynamic per draw. One set + one UBO write
	// cover both draws (bound once: same layout, same set; the
	// depth-only frag ignores the bound descriptors). Depth pre-pass
	// first (full density, COLLAPSE=false, depth-only frag): keeps
	// depth test/write on, establishes the transient occlusion depth
	// and the final MRT1 encoded depth; MRT0 writes are masked off.
	// Color mesh second (configured density, COLLAPSE=true): depth
	// test/write off, writes MRT0 color only (MRT1 masked off so the
	// fine depth survives). No barrier between the draws: the draws
	// touch disjoint color attachments, so there is no cross-draw
	// hazard (masked MRT1 writes are preserved, not clobbered).
	cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipe_layout, 0, sets[slot][view], {});
	cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *depth_pipeline);
	vk::Buffer dvb = depth_mesh_vertices;
	vk::Buffer dib = depth_mesh_indices;
	cmd.bindVertexBuffers(0, dvb, {vk::DeviceSize(0)});
	cmd.bindIndexBuffer(dib, vk::DeviceSize(0), vk::IndexType::eUint32);
	cmd.drawIndexed(depth_mesh_index_count, 1, 0, 0, 0);
	cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *color_pipeline);
	vk::Buffer vb = mesh_vertices;
	vk::Buffer ib = mesh_indices;
	cmd.bindVertexBuffers(0, vb, {vk::DeviceSize(0)});
	cmd.bindIndexBuffer(ib, vk::DeviceSize(0), vk::IndexType::eUint32);
	cmd.drawIndexed(mesh_index_count, 1, 0, 0, 0);
	cmd.endRendering();

	// Warp outputs: color ends SHADER_READ_ONLY, ready to feed
	// foveation; encoded depth ends GENERAL for the packer.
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
	                .srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
	                .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
	                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
	                .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
	                .oldLayout = vk::ImageLayout::eColorAttachmentOptimal,
	                .newLayout = vk::ImageLayout::eGeneral,
	                .image = enc_depth[slot][view],
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eColor,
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
	return {*enc_view[slot][0], *enc_view[slot][1]};
}

} // namespace wivrn
