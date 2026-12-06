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

#include "depth_packer.h"

#include "utils/wivrn_vk_bundle.h"

namespace wivrn
{

namespace
{
vk::raii::Sampler make_depth_sampler(wivrn::vk_bundle & vk)
{
	vk::raii::Sampler res{
	        vk.device,
	        vk::SamplerCreateInfo{
	                .magFilter = vk::Filter::eNearest,
	                .minFilter = vk::Filter::eNearest,
	                .mipmapMode = vk::SamplerMipmapMode::eNearest,
	                .addressModeU = vk::SamplerAddressMode::eClampToEdge,
	                .addressModeV = vk::SamplerAddressMode::eClampToEdge,
	                .addressModeW = vk::SamplerAddressMode::eClampToEdge,
	                .minLod = 0.0f,
	                .maxLod = 0.0f,
	        }};
	vk.name(res, "depth pack depth sampler");
	return res;
}
} // namespace

depth_packer::depth_packer(vk_bundle & vk) :
        depth_sampler(make_depth_sampler(vk))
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
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 3,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	        // Shared color foveation tables (per-slot storage buffer,
	        // read-only here): the spans this pack MIN-gathers over.
	        vk::DescriptorSetLayoutBinding{
	                .binding = 4,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	};
	set_layout = vk::raii::DescriptorSetLayout{
	        vk.device,
	        vk::DescriptorSetLayoutCreateInfo{
	                .bindingCount = uint32_t(bindings.size()),
	                .pBindings = bindings.data(),
	        },
	};
	vk.name(*set_layout, "depth pack set layout");

	vk::PushConstantRange push_range{
	        .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        .offset = 0,
	        .size = sizeof(push),
	};
	pipe_layout = vk::raii::PipelineLayout{
	        vk.device,
	        vk::PipelineLayoutCreateInfo{
	                .setLayoutCount = 1,
	                .pSetLayouts = &*set_layout,
	                .pushConstantRangeCount = 1,
	                .pPushConstantRanges = &push_range,
	        },
	};
	vk.name(*pipe_layout, "depth pack pipeline layout");

	auto shader = vk.load_shader("depth_pack");
	pipeline = vk::raii::Pipeline{
	        vk.device,
	        nullptr,
	        vk::ComputePipelineCreateInfo{
	                .stage = {
	                        .stage = vk::ShaderStageFlagBits::eCompute,
	                        .module = *shader,
	                        .pName = "main",
	                },
	                .layout = *pipe_layout,
	        },
	};
	vk.name(*pipeline, "depth pack pipeline");

	std::array pool_sizes{
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = uint32_t(num_slots * 2),
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eStorageImage,
	                .descriptorCount = uint32_t(num_slots * 2),
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eStorageBuffer,
	                .descriptorCount = uint32_t(num_slots),
	        },
	};
	pool = vk::raii::DescriptorPool{
	        vk.device,
	        vk::DescriptorPoolCreateInfo{
	                .maxSets = uint32_t(num_slots),
	                .poolSizeCount = pool_sizes.size(),
	                .pPoolSizes = pool_sizes.data(),
	        },
	};
	vk.name(*pool, "depth pack descriptor pool");

	std::array<vk::DescriptorSetLayout, num_slots> layouts;
	layouts.fill(*set_layout);
	int i = 0;
	for (auto & s: vk.device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo{
	              .descriptorPool = *pool,
	              .descriptorSetCount = layouts.size(),
	              .pSetLayouts = layouts.data(),
	      }))
		sets[i++] = s.release();

	// Fused pack pipeline (no tables): bindings 0/1 depth samplers,
	// 2/3 dst storage images. Same push (near/far per eye).
	std::array fused_bindings{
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
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 3,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	};
	fused_set_layout = vk::raii::DescriptorSetLayout{
	        vk.device,
	        vk::DescriptorSetLayoutCreateInfo{
	                .bindingCount = uint32_t(fused_bindings.size()),
	                .pBindings = fused_bindings.data(),
	        },
	};
	vk.name(*fused_set_layout, "depth pack fused set layout");
	fused_pipe_layout = vk::raii::PipelineLayout{
	        vk.device,
	        vk::PipelineLayoutCreateInfo{
	                .setLayoutCount = 1,
	                .pSetLayouts = &*fused_set_layout,
	                .pushConstantRangeCount = 1,
	                .pPushConstantRanges = &push_range,
	        },
	};
	vk.name(*fused_pipe_layout, "depth pack fused pipeline layout");
	auto fused_shader = vk.load_shader("depth_pack_fused");
	fused_pipeline = vk::raii::Pipeline{
	        vk.device,
	        nullptr,
	        vk::ComputePipelineCreateInfo{
	                .stage = {
	                        .stage = vk::ShaderStageFlagBits::eCompute,
	                        .module = *fused_shader,
	                        .pName = "main",
	                },
	                .layout = *fused_pipe_layout,
	        },
	};
	vk.name(*fused_pipeline, "depth pack fused pipeline");
	std::array fused_pool_sizes{
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = uint32_t(num_slots * 2),
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eStorageImage,
	                .descriptorCount = uint32_t(num_slots * 2),
	        },
	};
	fused_pool = vk::raii::DescriptorPool{
	        vk.device,
	        vk::DescriptorPoolCreateInfo{
	                .maxSets = uint32_t(num_slots),
	                .poolSizeCount = fused_pool_sizes.size(),
	                .pPoolSizes = fused_pool_sizes.data(),
	        },
	};
	vk.name(*fused_pool, "depth pack fused descriptor pool");
	std::array<vk::DescriptorSetLayout, num_slots> fused_layouts;
	fused_layouts.fill(*fused_set_layout);
	int j = 0;
	for (auto & s: vk.device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo{
	              .descriptorPool = *fused_pool,
	              .descriptorSetCount = fused_layouts.size(),
	              .pSetLayouts = fused_layouts.data(),
	      }))
		fused_sets[j++] = s.release();
}

bool depth_packer::pack(vk::raii::Device & device,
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
                        vk::Buffer foveation_tables)
{
	if (slot < 0 or slot >= int(num_slots))
		return false;
	if (not(src_extent.width > 0 and src_extent.height > 0))
		return false;
	if (not(dst_extent.width > 0 and dst_extent.height > 0))
		return false;
	if (not(near_l > 0 and far_l > near_l and near_r > 0 and far_r > near_r))
		return false;
	if (depth_l == vk::ImageView{} or depth_r == vk::ImageView{} or dst_y == vk::ImageView{} or dst_cbcr == vk::ImageView{})
		return false;
	if (foveation_tables == vk::Buffer{})
		return false;

	vk::DescriptorImageInfo depth_l_info{
	        .sampler = *depth_sampler,
	        .imageView = depth_l,
	        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	};
	vk::DescriptorImageInfo depth_r_info{
	        .sampler = *depth_sampler,
	        .imageView = depth_r,
	        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	};
	vk::DescriptorImageInfo dst_info{
	        .imageView = dst_y,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};
	vk::DescriptorImageInfo dst_cbcr_info{
	        .imageView = dst_cbcr,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};
	vk::DescriptorBufferInfo tables_info{
	        .buffer = foveation_tables,
	        .offset = 0,
	        .range = vk::WholeSize,
	};
	std::array writes{
	        vk::WriteDescriptorSet{
	                .dstSet = sets[slot],
	                .dstBinding = 0,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &depth_l_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = sets[slot],
	                .dstBinding = 1,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &depth_r_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = sets[slot],
	                .dstBinding = 2,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &dst_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = sets[slot],
	                .dstBinding = 3,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &dst_cbcr_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = sets[slot],
	                .dstBinding = 4,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
	                .pBufferInfo = &tables_info,
	        },
	};
	device.updateDescriptorSets(writes, {});

	push pc{
	        .near_l = near_l,
	        .far_l = far_l,
	        .near_r = near_r,
	        .far_r = far_r,
	};

	cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
	cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipe_layout, 0, sets[slot], {});
	cmd.pushConstants<push>(*pipe_layout, vk::ShaderStageFlagBits::eCompute, 0, pc);
	cmd.dispatch((dst_extent.width + 7) / 8, (dst_extent.height + 7) / 8, 1);
	return true;
}

bool depth_packer::pack_fused(vk::raii::Device & device,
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
                              vk::Extent2D dst_extent)
{
	if (slot < 0 or slot >= int(num_slots))
		return false;
	if (not(dst_extent.width > 0 and dst_extent.height > 0))
		return false;
	if (not(near_l > 0 and far_l > near_l and near_r > 0 and far_r > near_r))
		return false;
	if (depth_l == vk::ImageView{} or depth_r == vk::ImageView{} or dst_y == vk::ImageView{} or dst_cbcr == vk::ImageView{})
		return false;

	vk::DescriptorImageInfo depth_l_info{
	        .sampler = *depth_sampler,
	        .imageView = depth_l,
	        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	};
	vk::DescriptorImageInfo depth_r_info{
	        .sampler = *depth_sampler,
	        .imageView = depth_r,
	        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	};
	vk::DescriptorImageInfo dst_info{
	        .imageView = dst_y,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};
	vk::DescriptorImageInfo dst_cbcr_info{
	        .imageView = dst_cbcr,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};
	std::array writes{
	        vk::WriteDescriptorSet{
	                .dstSet = fused_sets[slot],
	                .dstBinding = 0,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &depth_l_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = fused_sets[slot],
	                .dstBinding = 1,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = &depth_r_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = fused_sets[slot],
	                .dstBinding = 2,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &dst_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = fused_sets[slot],
	                .dstBinding = 3,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &dst_cbcr_info,
	        },
	};
	device.updateDescriptorSets(writes, {});

	push pc{
	        .near_l = near_l,
	        .far_l = far_l,
	        .near_r = near_r,
	        .far_r = far_r,
	};

	cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *fused_pipeline);
	cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *fused_pipe_layout, 0, fused_sets[slot], {});
	cmd.pushConstants<push>(*fused_pipe_layout, vk::ShaderStageFlagBits::eCompute, 0, pc);
	cmd.dispatch((dst_extent.width + 7) / 8, (dst_extent.height + 7) / 8, 1);
	return true;
}

} // namespace wivrn
