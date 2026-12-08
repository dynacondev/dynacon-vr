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

#include "warp_reprojector.h"

#include "utils/wivrn_vk_bundle.h"
#include "vk/specialization_constants.h"

#include "math/m_space.h"
#include "util/u_logging.h"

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
// values. So this matrix matches Vulkan-rendered depth buffers; the
// vertex shader remaps the resulting GL-style target clip to Vulkan
// (z 0..1) for gl_Position. Infinite far (typical reverse-Z apps) uses
// the P_inf limit.
bool frustum_gl(const xrt_fov & fov, float near_z, float far_z, xrt_matrix_4x4 & out)
{
	if (not(std::isfinite(near_z)) or not(near_z > 0))
		return false;
	bool inf_far = std::isinf(far_z) and far_z > 0;
	if (not inf_far and (not std::isfinite(far_z) or not(far_z > near_z)))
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
	float fn = inf_far ? -1.0f : -(far_z + near_z) / (far_z - near_z);
	float fn2 = inf_far ? -2.0f * near_z : -2 * far_z * near_z / (far_z - near_z);
	out.v[0] = rl;
	out.v[1] = 0;
	out.v[2] = 0;
	out.v[3] = 0;
	out.v[4] = 0;
	out.v[5] = tb;
	out.v[6] = 0;
	out.v[7] = 0;
	out.v[8] = rl_mid;
	out.v[9] = tb_mid;
	out.v[10] = fn;
	out.v[11] = -1;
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

vk::raii::ImageView make_color_view(
        wivrn::vk_bundle & vk,
        vk::Image image,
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
	                .format = vk::Format::eR8G8B8A8Unorm,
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

// Foveated-density grid in raw s-space: (qw+2R+1)*(qh+2R+1) verts,
// (qw+2R)*(qh+2R)*6 indices. Interior spans [0,1], the ring extends
// whole grid cells beyond each edge (the density remap extrapolates
// monotonically, so the ring stays sealed outside the frustum).
// Frustum-edge verts are exactly 0.0/1.0, which the vertex perimeter
// pin tests. Winding is irrelevant (CULL_NONE).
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
			// ring extends whole cells beyond each edge.
			v.uv[0] = (float(i) - float(ring)) / float(qw);
			v.uv[1] = (float(j) - float(ring)) / float(qh);
		}
	}
}

vk::raii::DescriptorSetLayout make_warp_ds_layout(wivrn::vk_bundle & vk)
{
	// b0 depth sampler (vert + frag: the vertex weld and the fragment
	// bg-collapse sample the same views, same layout — read/read across
	// stages needs no extra sync beyond what the existing vertex + frag
	// color sampling already requires), b1 color sampler (frag).
	std::array bindings{
	        vk::DescriptorSetLayoutBinding{
	                .binding = 0,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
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
	vk.name(*res, "warp set layout");
	return res;
}

vk::raii::Pipeline make_warp_pipeline(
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
	vk::PipelineColorBlendAttachmentState blend_attachment{
	        .blendEnable = vk::False,
	        .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
	        vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
	};
	vk::PipelineColorBlendStateCreateInfo color_blend{
	        .attachmentCount = 1,
	        .pAttachments = &blend_attachment,
	};
	vk::PipelineRenderingCreateInfo rendering{
	        .viewMask = 0,
	        .colorAttachmentCount = 1,
	        .pColorAttachmentFormats = nullptr, // filled below (keep array alive)
	        .depthAttachmentFormat = vk::Format::eD32Sfloat,
	};
	// pColorAttachmentFormats must outlive the create call only.
	vk::Format color_format = vk::Format::eR8G8B8A8Unorm;
	rendering.pColorAttachmentFormats = &color_format;
	rendering.colorAttachmentCount = 1;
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

warp_reprojector::warp_reprojector(vk_bundle & vk, vk::Extent2D render_size, vk::Extent2D foveated_size, bool reverse_z, bool enable_warp) :
        reverse_z(reverse_z),
        warp_enabled(enable_warp),
        extent_(render_size),
        // Color is bilinear (sub-texel motion stays sharp, minified
        // periphery filters); depth is nearest (gathers are explicit).
        color_sampler(make_sampler(vk, vk::Filter::eLinear, "warp color sampler")),
        depth_sampler(make_sampler(vk, vk::Filter::eNearest, "warp depth sampler"))
{
	// Warp disabled: keep the extent (gates read it) but skip scratch +
	// mesh + pipeline. reproject stands down via warp_enabled below.
	if (not enable_warp)
		return;

	for (size_t slot = 0; slot < num_slots; ++slot)
	{
		for (int view = 0; view < 2; ++view)
		{
			color_[slot][view] = make_target(
			        vk, render_size, vk::Format::eR8G8B8A8Unorm,
			        vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
			        std::format("warp color {}:{}", slot, view).c_str());
			color_attach_view[slot][view] = make_color_view(
			        vk, color_[slot][view],
			        vk::ImageUsageFlagBits::eColorAttachment,
			        std::format("warp color attach {}:{}", slot, view).c_str());
			color_sampled_view[slot][view] = make_color_view(
			        vk, color_[slot][view],
			        vk::ImageUsageFlagBits::eSampled,
			        std::format("warp color sampled {}:{}", slot, view).c_str());
			depth_[slot][view] = make_target(
			        vk, render_size, vk::Format::eD32Sfloat,
			        vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
			        std::format("warp depth {}:{}", slot, view).c_str());
			depth_attach_view[slot][view] = make_depth_view(
			        vk, depth_[slot][view],
			        vk::ImageUsageFlagBits::eDepthStencilAttachment,
			        std::format("warp depth attach {}:{}", slot, view).c_str());
			depth_sampled_view[slot][view] = make_depth_view(
			        vk, depth_[slot][view],
			        vk::ImageUsageFlagBits::eSampled,
			        std::format("warp depth sampled {}:{}", slot, view).c_str());
		}
	}
	{
		// Foveated-density grid at stream size: uniform in foveated
		// s-space, defoveated per-eye in-shader to 1px centers (R5:
		// Q comes from the same foveated size the tail uses, so the
		// center-spacing derivation holds exactly). 16-cell overscan
		// ring for motion margin; any future dynamic-resolution path
		// must rebuild the mesh alongside the pipeline.
		static constexpr uint32_t ring_cells = 16;
		std::vector<mesh_vert> verts;
		std::vector<uint32_t> indices;
		build_mesh(foveated_size.width, foveated_size.height, ring_cells, verts, indices);
		index_count_ = uint32_t(indices.size());
		vertices_ = make_buffer(
		        vk.device, verts.size() * sizeof(mesh_vert), vk::BufferUsageFlagBits::eVertexBuffer, "warp vertices");
		upload_bytes(vertices_, verts.data(), verts.size() * sizeof(mesh_vert));
		indices_ = make_buffer(
		        vk.device, indices.size() * sizeof(uint32_t), vk::BufferUsageFlagBits::eIndexBuffer, "warp indices");
		upload_bytes(indices_, indices.data(), indices.size() * sizeof(uint32_t));
		U_LOG_I("warp mesh foveated %ux%u base quads + %u-cell ring (%llu verts, %llu tris), scratch %ux%u",
		        foveated_size.width,
		        foveated_size.height,
		        ring_cells,
		        (unsigned long long)verts.size(),
		        (unsigned long long)indices.size() / 3,
		        render_size.width,
		        render_size.height);
		U_LOG_I("warp bleed: symmetric narrow (vertex-centered) + wide diagonal quadrants");
	}

	auto warp_vert = vk.load_shader("warp_vert");
	auto warp_frag = vk.load_shader("warp_frag");
	ds_layout_ = make_warp_ds_layout(vk);
	vk::PushConstantRange push_range{
	        .stageFlags = vk::ShaderStageFlagBits::eVertex,
	        .offset = 0,
	        .size = sizeof(warp_push),
	};
	pipe_layout_ = vk::raii::PipelineLayout{
	        vk.device,
	        vk::PipelineLayoutCreateInfo{
	                .setLayoutCount = 1,
	                .pSetLayouts = &*ds_layout_,
	                .pushConstantRangeCount = 1,
	                .pPushConstantRanges = &push_range,
	        },
	};
	vk.name(*pipe_layout_, "warp pipeline layout");
	// Session-fixed density lambdas (stream/render per axis) bake in as
	// specialization constants; per-eye (a,b,c) ride the push.
	float lambda_x = foveated_size.width > 0 and render_size.width > 0 ? float(foveated_size.width) / float(render_size.width) : 0.5f;
	float lambda_y = foveated_size.height > 0 and render_size.height > 0 ? float(foveated_size.height) / float(render_size.height) : 0.5f;
	auto vert_spec = make_specialization_constants(VkBool32(reverse_z ? 1u : 0u), lambda_x, lambda_y);
	auto frag_spec = make_specialization_constants(VkBool32(reverse_z ? 1u : 0u));
	pipeline_ = make_warp_pipeline(
	        vk, *pipe_layout_, *warp_vert, *warp_frag, render_size, vert_spec.info(), frag_spec.info(), "warp pipeline");

	std::array pool_sizes{
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eCombinedImageSampler,
	                // +1 set of descriptor headroom to match maxSets.
	                .descriptorCount = num_slots * 4 + 2,
	        },
	};
	pool_ = vk::raii::DescriptorPool{
	        vk.device,
	        vk::DescriptorPoolCreateInfo{
	                .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
	                .maxSets = num_slots * 2 + 1,
	                .poolSizeCount = pool_sizes.size(),
	                .pPoolSizes = pool_sizes.data(),
	        },
	};
	vk.name(*pool_, "warp descriptor pool");
	std::array<vk::DescriptorSetLayout, num_slots * 2> layouts;
	layouts.fill(*ds_layout_);
	auto alloc = vk.device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo{
	        .descriptorPool = *pool_,
	        .descriptorSetCount = layouts.size(),
	        .pSetLayouts = layouts.data(),
	});
	for (size_t slot = 0; slot < num_slots; ++slot)
	{
		for (int view = 0; view < 2; ++view)
		{
			sets_[slot][view] = alloc[slot * 2 + view].release();
			vk.name(sets_[slot][view], std::format("warp set {}:{}", slot, view));
		}
	}
}

std::array<vk::ImageView, 2> warp_reprojector::warped_color_views(int slot)
{
	return {*color_sampled_view[slot][0], *color_sampled_view[slot][1]};
}

std::array<vk::ImageView, 2> warp_reprojector::warped_depth_views(int slot)
{
	return {*depth_sampled_view[slot][0], *depth_sampled_view[slot][1]};
}

bool warp_reprojector::reproject(vk::raii::Device & device,
                                 vk::raii::CommandBuffer & cmd,
                                 int slot,
                                 int view,
                                 vk::ImageView src_color,
                                 vk::ImageView src_depth,
                                 bool flip_src_v,
                                 const foveation::eye_density & density,
                                 const xrt_pose & src_pose,
                                 const xrt_fov & src_fov,
                                 float src_near_z,
                                 float src_far_z,
                                 const xrt_pose & dst_pose,
                                 const xrt_fov & dst_fov)
{
	if (not warp_enabled)
		return false;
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
	if (src_color == vk::ImageView{} or src_depth == vk::ImageView{})
		return false;
	math_matrix_4x4_view_from_pose(&dst_pose, &dst_view);
	math_matrix_4x4_multiply(&dst_proj, &dst_view, &warp_vp);

	warp_push pc{};
	math_matrix_4x4_multiply(&warp_vp, &render_inv_vp, &pc.clip_to_target);
	std::memcpy(pc.density_c, density.c, sizeof(pc.density_c));
	std::memcpy(pc.fov_ab_x, density.ab_x, sizeof(pc.fov_ab_x));
	std::memcpy(pc.fov_ab_y, density.ab_y, sizeof(pc.fov_ab_y));
	pc.flip_src_v = flip_src_v ? 1.0f : 0.0f;
	pc.pad0 = 0.0f;
	// A NaN pose (failed prediction that still returned success) would
	// spray NaNs into gl_Position; stand down to straight instead.
	for (float v : pc.clip_to_target.v)
	{
		if (not std::isfinite(v))
			return false;
	}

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
	                .dstSet = sets_[slot][view],
	                .dstBinding = 0,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &depth_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = sets_[slot][view],
	                .dstBinding = 1,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &color_info,
	        },
	};
	device.updateDescriptorSets(writes, {});

	// No full-coverage assumption on color: the leading-edge
	// disocclusion strip and any w<=0 islands have no quads, so loadOp
	// CLEARs to opaque black — holes read as honest black (which the
	// foveation tail smears and the encoder spends ~nothing on) instead
	// of stale previous-frame slot garbage. Depth clears to far via
	// loadOp — required, not optional: the first LEQUAL test per pixel
	// needs a defined far value. Both are render-pass loadOps, not
	// extra clear passes.
	const bool ready = ready_[slot][view];
	ready_[slot][view] = true;
	const auto reuse_stage = ready ? vk::PipelineStageFlagBits2::eComputeShader
	                               : vk::PipelineStageFlagBits2::eTopOfPipe;
	vk::AccessFlags2 color_access = ready ? vk::AccessFlagBits2::eShaderSampledRead : vk::AccessFlags2{};
	const auto color_start = ready ? vk::ImageLayout::eShaderReadOnlyOptimal : vk::ImageLayout::eUndefined;

	std::array pre_barriers{
	        vk::ImageMemoryBarrier2{
	                .srcStageMask = reuse_stage,
	                .srcAccessMask = color_access,
	                .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
	                .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
	                .oldLayout = color_start,
	                .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
	                .image = color_[slot][view],
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eColor,
	                        .levelCount = 1,
	                        .layerCount = 1,
	                },
	        },
	        vk::ImageMemoryBarrier2{
	                .srcStageMask = reuse_stage,
	                .srcAccessMask = ready ? vk::AccessFlagBits2::eShaderSampledRead : vk::AccessFlags2{},
	                .dstStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
	                .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
	                .oldLayout = ready ? vk::ImageLayout::eShaderReadOnlyOptimal : vk::ImageLayout::eUndefined,
	                .newLayout = vk::ImageLayout::eDepthAttachmentOptimal,
	                .image = depth_[slot][view],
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
	vk::ClearValue clear_color{};
	clear_color.color = vk::ClearColorValue{std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f}};
	vk::RenderingAttachmentInfo color_attachment{
	        .imageView = *color_attach_view[slot][view],
	        .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
	        .loadOp = vk::AttachmentLoadOp::eClear,
	        .storeOp = vk::AttachmentStoreOp::eStore,
	        .clearValue = clear_color,
	};
	vk::RenderingAttachmentInfo depth_attachment{
	        .imageView = *depth_attach_view[slot][view],
	        .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
	        .loadOp = vk::AttachmentLoadOp::eClear,
	        .storeOp = vk::AttachmentStoreOp::eStore,
	        .clearValue = clear_depth,
	};
	vk::RenderingInfo rendering{
	        .renderArea = vk::Rect2D{{0, 0}, extent_},
	        .layerCount = 1,
	        .colorAttachmentCount = 1,
	        .pColorAttachments = &color_attachment,
	        .pDepthAttachment = &depth_attachment,
	};
	cmd.beginRendering(rendering);

	cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipeline_);
	cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipe_layout_, 0, sets_[slot][view], {});
	cmd.pushConstants<warp_push>(
	        *pipe_layout_,
	        vk::ShaderStageFlagBits::eVertex,
	        0,
	        pc);
	vk::Buffer vb = vertices_;
	vk::Buffer ib = indices_;
	cmd.bindVertexBuffers(0, vb, {vk::DeviceSize(0)});
	cmd.bindIndexBuffer(ib, vk::DeviceSize(0), vk::IndexType::eUint32);
	cmd.drawIndexed(index_count_, 1, 0, 0, 0);
	cmd.endRendering();

	std::array out_barriers{
	        vk::ImageMemoryBarrier2{
	                .srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
	                .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
	                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
	                .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
	                .oldLayout = vk::ImageLayout::eColorAttachmentOptimal,
	                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	                .image = color_[slot][view],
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
	                .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
	                .oldLayout = vk::ImageLayout::eDepthAttachmentOptimal,
	                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	                .image = depth_[slot][view],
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

depth_foveate_pack::depth_foveate_pack(vk_bundle & vk) :
        depth_sampler_(make_sampler(vk, vk::Filter::eNearest, "depth pack depth sampler"))
{
	std::array bindings{
	        vk::DescriptorSetLayoutBinding{
	                .binding = 0,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 2,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 3,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 4,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	};
	set_layout_ = vk::raii::DescriptorSetLayout{
	        vk.device,
	        vk::DescriptorSetLayoutCreateInfo{
	                .bindingCount = bindings.size(),
	                .pBindings = bindings.data(),
	        },
	};
	vk.name(*set_layout_, "depth pack set layout");
	vk::PushConstantRange push_range{
	        .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        .offset = 0,
	        .size = sizeof(push),
	};
	pipe_layout_ = vk::raii::PipelineLayout{
	        vk.device,
	        vk::PipelineLayoutCreateInfo{
	                .setLayoutCount = 1,
	                .pSetLayouts = &*set_layout_,
	                .pushConstantRangeCount = 1,
	                .pPushConstantRanges = &push_range,
	        },
	};
	vk.name(*pipe_layout_, "depth pack pipeline layout");
	auto shader = vk.load_shader("depth_foveate_pack");
	pipeline_ = vk::raii::Pipeline{
	        vk.device,
	        nullptr,
	        vk::ComputePipelineCreateInfo{
	                .stage = {
	                        .stage = vk::ShaderStageFlagBits::eCompute,
	                        .module = *shader,
	                        .pName = "main",
	                },
	                .layout = *pipe_layout_,
	        },
	};
	vk.name(*pipeline_, "depth pack pipeline");
	std::array pool_sizes{
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = num_slots * 2 + 1,
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eStorageImage,
	                .descriptorCount = num_slots * 2 + 1,
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eStorageBuffer,
	                .descriptorCount = num_slots + 1,
	        },
	};
	pool_ = vk::raii::DescriptorPool{
	        vk.device,
	        vk::DescriptorPoolCreateInfo{
	                .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
	                .maxSets = num_slots + 1,
	                .poolSizeCount = pool_sizes.size(),
	                .pPoolSizes = pool_sizes.data(),
	        },
	};
	vk.name(*pool_, "depth pack descriptor pool");
	std::array<vk::DescriptorSetLayout, num_slots> layouts;
	layouts.fill(*set_layout_);
	auto alloc = vk.device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo{
	        .descriptorPool = *pool_,
	        .descriptorSetCount = layouts.size(),
	        .pSetLayouts = layouts.data(),
	});
	for (size_t slot = 0; slot < num_slots; ++slot)
	{
		sets_[slot] = alloc[slot].release();
		vk.name(sets_[slot], std::format("depth pack set {}", slot));
	}
}

bool depth_foveate_pack::pack(vk::raii::Device & device,
                              vk::raii::CommandBuffer & cmd,
                              int slot,
                              vk::ImageView depth_l,
                              vk::ImageView depth_r,
                              float near_l,
                              float far_l,
                              float near_r,
                              float far_r,
                              vk::Buffer tables,
                              vk::ImageView dst_y,
                              vk::ImageView dst_cbcr,
                              vk::Extent2D dst_extent)
{
	if (depth_l == vk::ImageView{} or depth_r == vk::ImageView{})
		return false;
	if (dst_extent.width == 0 or dst_extent.height == 0)
		return false;

	vk::DescriptorImageInfo depth_info_l{
	        .sampler = *depth_sampler_,
	        .imageView = depth_l,
	        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	};
	vk::DescriptorImageInfo depth_info_r{
	        .sampler = *depth_sampler_,
	        .imageView = depth_r,
	        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	};
	vk::DescriptorBufferInfo tables_info{
	        .buffer = tables,
	        .range = vk::WholeSize,
	};
	vk::DescriptorImageInfo luma_info{
	        .imageView = dst_y,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};
	vk::DescriptorImageInfo chroma_info{
	        .imageView = dst_cbcr,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};
	std::array writes{
	        vk::WriteDescriptorSet{
	                .dstSet = sets_[slot],
	                .dstBinding = 0,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &depth_info_l,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = sets_[slot],
	                .dstBinding = 1,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &depth_info_r,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = sets_[slot],
	                .dstBinding = 2,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
	                .pBufferInfo = &tables_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = sets_[slot],
	                .dstBinding = 3,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &luma_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = sets_[slot],
	                .dstBinding = 4,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &chroma_info,
	        },
	};
	device.updateDescriptorSets(writes, {});

	push pc{near_l, far_l, near_r, far_r};
	cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline_);
	cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipe_layout_, 0, sets_[slot], {});
	cmd.pushConstants<push>(
	        *pipe_layout_,
	        vk::ShaderStageFlagBits::eCompute,
	        0,
	        pc);
	cmd.dispatch((dst_extent.width + 7) / 8, (dst_extent.height + 7) / 8, 1);
	return true;
}

} // namespace wivrn
