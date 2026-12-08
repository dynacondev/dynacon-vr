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

#include "foveation.h"

#include "driver/xrt_cast.h"
#include "utils/wivrn_vk_bundle.h"
#include "vk/specialization_constants.h"
#include "wivrn_packets.h"

#include "xrt/xrt_defines.h"
#include "xrt/xrt_limits.h"

#include <array>
#include <cmath>
#include <format>
#include <ranges>
#include <stdexcept>
#include <vulkan/vulkan_raii.hpp>
#include <vulkan/vulkan_structs.hpp>
#include <openxr/openxr.h>

#define RENDER_FOVEATION_BUFFER_DIMENSIONS (4096 + 1)

namespace
{
struct ubo_data
{
	uint32_t x[XRT_MAX_VIEWS * RENDER_FOVEATION_BUFFER_DIMENSIONS];
	uint32_t y[XRT_MAX_VIEWS * RENDER_FOVEATION_BUFFER_DIMENSIONS];
};

vk::raii::Sampler make_sampler(wivrn::vk_bundle & vk)
{
	vk::raii::Sampler res(
	        vk.device,
	        vk::SamplerCreateInfo{
	                .magFilter = vk::Filter::eLinear,
	                .minFilter = vk::Filter::eLinear,
	                .mipmapMode = vk::SamplerMipmapMode::eLinear,
	                .addressModeU = vk::SamplerAddressMode::eClampToBorder,
	                .addressModeV = vk::SamplerAddressMode::eClampToBorder,
	                .addressModeW = vk::SamplerAddressMode::eClampToBorder,
	                .borderColor = vk::BorderColor::eFloatOpaqueBlack,
	        });
	vk.name(res, "foveation sampler");
	return res;
}

vk::raii::DescriptorSetLayout make_ds_layout(wivrn::vk_bundle & vk)
{
	std::array bindings{
	        vk::DescriptorSetLayoutBinding{
	                .binding = 0,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = 2,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 1,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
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
	vk::raii::DescriptorSetLayout res{
	        vk.device,
	        vk::DescriptorSetLayoutCreateInfo{
	                .bindingCount = bindings.size(),
	                .pBindings = bindings.data(),
	        },
	};
	vk.name(*res, "foveation descriptor set layout");
	return res;
}

vk::raii::PipelineLayout make_layout(wivrn::vk_bundle & vk, vk::DescriptorSetLayout ds_layout)
{
	vk::raii::PipelineLayout res(vk.device,
	                             vk::PipelineLayoutCreateInfo{
	                                     .setLayoutCount = 1,
	                                     .pSetLayouts = &ds_layout,
	                             });
	vk.name(*res, "foveation pipeline layout");
	return res;
}

std::array<vk::raii::Pipeline, 2> make_pipelines(wivrn::vk_bundle & vk, vk::PipelineLayout layout, int32_t alpha_width)
{
	auto shader = vk.load_shader("foveation");
	auto spc = make_specialization_constants(alpha_width);
	std::array res{
	        vk::raii::Pipeline{
	                vk.device,
	                nullptr,
	                vk::ComputePipelineCreateInfo{
	                        .stage = {
	                                .stage = vk::ShaderStageFlagBits::eCompute,
	                                .module = *shader,
	                                .pName = "main",
	                        },
	                        .layout = layout,
	                },
	        },
	        vk::raii::Pipeline{
	                vk.device,
	                nullptr,
	                vk::ComputePipelineCreateInfo{
	                        .stage = {
	                                .stage = vk::ShaderStageFlagBits::eCompute,
	                                .module = *shader,
	                                .pName = "main",
	                                .pSpecializationInfo = spc,
	                        },
	                        .layout = layout,
	                },
	        },
	};
	vk.name(*res[0], "foveation pipeline");
	vk.name(*res[1], "foveation+alpha pipeline");
	return res;
}

vk::raii::DescriptorPool make_ds_pool(wivrn::vk_bundle & vk)
{
	std::array pool_sizes{
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eCombinedImageSampler,
	                // +1 set of descriptor headroom to match maxSets.
	                .descriptorCount = 4 + 2,
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eStorageImage,
	                .descriptorCount = 4 + 2,
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eStorageBuffer,
	                .descriptorCount = 2 + 1,
	        },
	};
	vk::raii::DescriptorPool res{
	        vk.device,
	        vk::DescriptorPoolCreateInfo{
	                // +1 set of headroom: allocate-once today, but any
	                // future ensure()/rebuild that allocates before
	                // freeing would throw OutOfPoolMemory on zero
	                // headroom (same failure as the client defoveator).
	                .maxSets = 2 + 1,
	                .poolSizeCount = pool_sizes.size(),
	                .pPoolSizes = pool_sizes.data(),
	        },
	};
	vk.name(res, "foveation descriptor pool");
	return res;
}
uint32_t divide_and_round_up(uint32_t a, uint32_t b)
{
	return (a + (b - 1)) / b;
}

vk::raii::Sampler make_pack_depth_sampler(wivrn::vk_bundle & vk)
{
	// Nearest: depth taps are explicit (gathers in the warp, MIN over
	// the span here) — same choice as the old standalone pack pass.
	vk::raii::Sampler res(
	        vk.device,
	        vk::SamplerCreateInfo{
	                .magFilter = vk::Filter::eNearest,
	                .minFilter = vk::Filter::eNearest,
	                .mipmapMode = vk::SamplerMipmapMode::eNearest,
	                .addressModeU = vk::SamplerAddressMode::eClampToEdge,
	                .addressModeV = vk::SamplerAddressMode::eClampToEdge,
	                .addressModeW = vk::SamplerAddressMode::eClampToEdge,
	        });
	vk.name(res, "fused pack depth sampler");
	return res;
}

vk::raii::DescriptorSetLayout make_pack_ds_layout(wivrn::vk_bundle & vk)
{
	// b0-3 mirror foveation (color src, tables, Y, CbCr); b4-6 add the
	// warped depth src pair and the depth SBS staging outputs.
	std::array bindings{
	        vk::DescriptorSetLayoutBinding{
	                .binding = 0,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = 2,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 1,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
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
	        vk::DescriptorSetLayoutBinding{
	                .binding = 4,
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .descriptorCount = 2,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 5,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	        vk::DescriptorSetLayoutBinding{
	                .binding = 6,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .descriptorCount = 1,
	                .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        },
	};
	vk::raii::DescriptorSetLayout res{
	        vk.device,
	        vk::DescriptorSetLayoutCreateInfo{
	                .bindingCount = bindings.size(),
	                .pBindings = bindings.data(),
	        },
	};
	vk.name(*res, "fused foveation+pack descriptor set layout");
	return res;
}

vk::raii::PipelineLayout make_pack_layout(wivrn::vk_bundle & vk, vk::DescriptorSetLayout ds_layout)
{
	// Per-eye near/far for the depth linearise (same 16B shape as the
	// old standalone pack pass).
	vk::PushConstantRange push_range{
	        .stageFlags = vk::ShaderStageFlagBits::eCompute,
	        .offset = 0,
	        .size = sizeof(wivrn::foveation::pack_push),
	};
	vk::raii::PipelineLayout res(vk.device,
	                             vk::PipelineLayoutCreateInfo{
	                                     .setLayoutCount = 1,
	                                     .pSetLayouts = &ds_layout,
	                                     .pushConstantRangeCount = 1,
	                                     .pPushConstantRanges = &push_range,
	                             });
	vk.name(*res, "fused foveation+pack pipeline layout");
	return res;
}

std::array<vk::raii::Pipeline, 2> make_pack_pipelines(wivrn::vk_bundle & vk, vk::PipelineLayout layout, int32_t alpha_width)
{
	auto shader = vk.load_shader("foveation_pack");
	auto spc = make_specialization_constants(alpha_width);
	std::array res{
	        vk::raii::Pipeline{
	                vk.device,
	                nullptr,
	                vk::ComputePipelineCreateInfo{
	                        .stage = {
	                                .stage = vk::ShaderStageFlagBits::eCompute,
	                                .module = *shader,
	                                .pName = "main",
	                        },
	                        .layout = layout,
	                },
	        },
	        vk::raii::Pipeline{
	                vk.device,
	                nullptr,
	                vk::ComputePipelineCreateInfo{
	                        .stage = {
	                                .stage = vk::ShaderStageFlagBits::eCompute,
	                                .module = *shader,
	                                .pName = "main",
	                                .pSpecializationInfo = spc,
	                        },
	                        .layout = layout,
	                },
	        },
	};
	vk.name(*res[0], "fused foveation+pack pipeline");
	vk.name(*res[1], "fused foveation+pack+alpha pipeline");
	return res;
}

vk::raii::DescriptorPool make_pack_ds_pool(wivrn::vk_bundle & vk)
{
	std::array pool_sizes{
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eCombinedImageSampler,
	                // Per set: 2 color + 2 depth. +1 set of headroom.
	                .descriptorCount = 4 * 2 + 4,
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eStorageImage,
	                // Per set: Y + CbCr + depth Y + depth CbCr. +1 set.
	                .descriptorCount = 4 * 2 + 4,
	        },
	        vk::DescriptorPoolSize{
	                .type = vk::DescriptorType::eStorageBuffer,
	                .descriptorCount = 2 + 1,
	        },
	};
	vk::raii::DescriptorPool res{
	        vk.device,
	        vk::DescriptorPoolCreateInfo{
	                // Allocate-once discipline (same as the foveation
	                // pool): sets are never freed individually, so no
	                // eFreeDescriptorSet flag. +1 set of headroom.
	                .maxSets = 2 + 1,
	                .poolSizeCount = pool_sizes.size(),
	                .pPoolSizes = pool_sizes.data(),
	        },
	};
	vk.name(res, "fused foveation+pack descriptor pool");
	return res;
}

} // namespace

// a, b: parameters computed by solve_foveation
// λ: pixel ratio between full size and foveated image (in range ]0,1[)
// c: coordinates in -1,1 range of the full size image where pixel ratio must be 1:1
// x: coordinates in -1,1 range of the foveated image
// result: full size image coordinates in -1,1 range
static double defoveate(double a, double b, double λ, double c, double x)
{
	// In order to save encoding, transmit and decoding time, only a portion of the image is encoded in full resolution.
	// on each axis, foveated coordinates are defined by the following formula.
	return λ / a * tan(a * x + b) + c;
	// a and b are defined such as:
	// edges of the image are not moved
	// f(-1) = -1
	// f( 1) =  1
	// the function also enforces pixel ratio 1:1 at fovea
	// df⁻¹(x)/dx = 1/scale for x = c

	// We then ensure that source and destination pixel grids match by
	// rounding to integer pixel ratios: 1:1, 1:2 etc.
	// Finally, pixel spans are sorted so that we only have increasing
	// ratios going out from the center.
}

static std::tuple<float, float> solve_foveation(float λ, float c)
{
	// Compute a and b for the foveation function such that:
	//   foveate(a, b, scale, c, -1) = -1   (eq. 1)
	//   foveate(a, b, scale, c,  1) =  1   (eq. 2)
	//
	// Use eq. 2 to express a as function of b, then replace in eq. 1
	// equation that needs to be null is:
	auto b = [λ, c](double a) { return atan(a * (1 - c) / λ) - a; };
	auto eq = [λ, c](double a) { return atan(a * (1 - c) / λ) + atan(a * (1 + c) / λ) - 2 * a; }; // (eq. 3)

	// function starts positive, reaches a maximum then decreases to -∞
	double a0 = 0;
	// Find a negative value by computing eq(2^n)
	double a1 = 1;
	while (eq(a1) > 0)
		a1 *= 2;

	// last computed values for f(a0) and f(a1)
	std::optional<double> f_a0;
	double f_a1 = eq(a1);

	int n = 0;
	double a = 0;
	while (std::abs(a1 - a0) > 0.0000001 && n++ < 100)
	{
		if (not f_a0)
		{
			// use binary search
			a = 0.5 * (a0 + a1);
			double val = eq(a);
			if (val > 0)
			{
				a0 = a;
				f_a0 = val;
			}
			else
			{
				a1 = a;
				f_a1 = val;
			}
		}
		else
		{
			// f(a1) is always defined
			// when f(a0) is defined, use secant method
			a = a1 - f_a1 * (a1 - a0) / (f_a1 - *f_a0);
			a0 = a1;
			a1 = a;
			f_a0 = f_a1;
			f_a1 = eq(a);
		}
	}

	return {a, b(a)};
}

static bool is_zero_quat(xrt_quat q)
{
	return q.x == 0 and q.y == 0 and q.z == 0 and q.w == 0;
}

static xrt_vec2 yaw_pitch(xrt_quat q)
{
	if (is_zero_quat(q))
		return xrt_vec2{};

	float sine_theta = std::clamp(-2.0f * (q.y * q.z - q.w * q.x), -1.0f, 1.0f);

	float pitch = std::asin(sine_theta);

	if (std::abs(sine_theta) > 0.99999f)
	{
		float scale = std::copysign(2.0, sine_theta);
		return {scale * std::atan2(-q.z, q.w), pitch};
	}

	return {
	        std::atan2(2.0f * (q.x * q.z + q.w * q.y),
	                   q.w * q.w - q.x * q.x - q.y * q.y + q.z * q.z),
	        pitch};
}

static float angles_to_center(float e, float l, float r)
{
	e = tan(e);
	l = tan(l);
	r = tan(r);
	float res = std::clamp((e - l) / (r - l) * 2 - 1, -1.f, 1.f);
	// If the center isn't in the FoV, fallback to middle of image
	if (std::isnan(res))
		return 0;
	return res;
}

static float convergence_angle(float distance, float eye_x, float gaze_yaw)
{
	float target_x = distance * std::sin(gaze_yaw);
	float target_z = distance * std::cos(gaze_yaw);

	float dx = target_x - eye_x;
	float dz = target_z;

	return std::atan2(dx, dz);
}

static void fill_param_2d(
        float c,
        size_t foveated_dim,
        size_t source_dim,
        std::vector<uint16_t> & out)
{
	float scale = float(foveated_dim) / source_dim;
	auto [a, b] = solve_foveation(scale, c);

	uint16_t last = 0;
	std::vector<uint16_t> left; // index 0: 1:1 ratio, then 2:1 etc.
	std::vector<uint16_t> right;
	for (size_t i = 1; i < foveated_dim; ++i)
	{
		double u = (i * 2.) / foveated_dim - 1;
		auto f = defoveate(a, b, scale, c, u);
		uint16_t n = std::clamp<uint16_t>((f * 0.5 + 0.5) * source_dim + 0.5, 0, source_dim);
		assert(n > last);
		size_t count = n - last;
		auto & vec = u < c ? left : right;
		if (count > vec.size())
			vec.resize(count);
		vec[count - 1]++;
		last = n;
	}
	assert(last < source_dim);
	size_t count = source_dim - last;
	if (count > right.size())
		right.resize(count);
	right[count - 1]++;

	count = std::max(left.size(), right.size());
	out.clear();
	out.resize(count - left.size());
	out.insert(out.end(), left.rbegin(), left.rend());
	if (not right.empty())
		out.back() += right.front();
	if (right.size() > 1)
		out.insert(out.end(), right.begin() + 1, right.end());
	out.resize(count * 2 - 1);
}

namespace wivrn
{

static void fill_ubo(
        std::span<uint32_t> ubo,
        const std::vector<uint16_t> & params,
        bool flip,
        size_t offset,
        size_t size,
        int count);

void foveation::compute_params(int slot)
{
	P & slot_last = this->last[slot];
	auto e = yaw_pitch(gaze);

	if (manual_foveation.enabled)
		e.y = manual_foveation.pitch;

	for (size_t i = 0; i < 2; ++i)
	{
		const auto & fov = slot_last.fovs[i];

		size_t extent_w = std::abs(slot_last.src[i].extent.w);
		if (foveated_size.width < extent_w)
		{
			auto distance = manual_foveation.enabled ? manual_foveation.distance : convergence_distance;
			auto angle_x = convergence_angle(distance, eye_x[i], -e.x);
			auto center = angles_to_center(angle_x, fov.angle_left, fov.angle_right);
			fill_param_2d(center, foveated_size.width, extent_w, params[slot][i].x);
		}
		else
			params[slot][i].x = {uint16_t(extent_w)};

		size_t extent_h = std::abs(slot_last.src[i].extent.h);
		if (foveated_size.height < extent_h)
		{
			auto angle_y = -e.y;
			if (is_zero_quat(gaze) and not manual_foveation.enabled)
			{
				// Natural gaze is not straight forward, adjust the angle
				angle_y += angle_offset;
			}
			auto center = angles_to_center(-angle_y, fov.angle_up, fov.angle_down);
			fill_param_2d(center, foveated_size.height, extent_h, params[slot][i].y);
		}
		else
			params[slot][i].y = {uint16_t(extent_h)};
	}
}

foveation::foveation(wivrn::vk_bundle & bundle, vk::Extent3D foveated_size) :
        foveated_size(foveated_size),
        // normal sight line is between 10° and 15° below horizontal
        // https://apps.dtic.mil/sti/tr/pdf/AD0758339.pdf pages 393-394
        // testing shows 10° looks better
        angle_offset(10 * M_PI / 180),
        convergence_distance(1 /* meter*/),
        sampler(make_sampler(bundle)),
        ds_layout(make_ds_layout(bundle)),
        layout(make_layout(bundle, ds_layout)),
        pipeline(make_pipelines(bundle, layout, foveated_size.width / 2)),
        descriptor_pool(make_ds_pool(bundle)),
        pack_depth_sampler(make_pack_depth_sampler(bundle)),
        pack_ds_layout(make_pack_ds_layout(bundle)),
        pack_layout(make_pack_layout(bundle, pack_ds_layout)),
        pack_pipeline(make_pack_pipelines(bundle, pack_layout, foveated_size.width / 2)),
        pack_pool(make_pack_ds_pool(bundle))
{
	// Table indices are foveated-texel based (W+1 valid entries in a
	// 4097-wide buffer): anything wider reads OOB. Loud fail, never
	// silent corruption.
	if (foveated_size.width > RENDER_FOVEATION_BUFFER_DIMENSIONS - 1 or
	    foveated_size.height > RENDER_FOVEATION_BUFFER_DIMENSIONS - 1)
		throw std::runtime_error(std::format("foveated size {}x{} exceeds foveation table capacity 4096", foveated_size.width, foveated_size.height));
	for (size_t slot = 0; slot < num_slots; ++slot)
	{
		gpu_buffers[slot] = buffer_allocation(
		        bundle.device,
		        {
		                .size = sizeof(ubo_data),
		                .usage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eStorageBuffer,
		        },
		        VmaAllocationCreateInfo{
		                .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		                .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		        },
		        std::format("foveation storage buffer {}", slot));
	}
	std::array<vk::DescriptorSetLayout, num_slots> layouts;
	layouts.fill(*ds_layout);
	auto sets = bundle.device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo{
	        .descriptorPool = descriptor_pool,
	        .descriptorSetCount = layouts.size(),
	        .pSetLayouts = layouts.data(),
	});
	for (size_t slot = 0; slot < num_slots; ++slot)
	{
		descriptor_sets[slot] = sets[slot].release();
		bundle.name(descriptor_sets[slot], std::format("foveation descriptor set {}", slot));
	}
	std::array<vk::DescriptorSetLayout, num_slots> pack_layouts;
	pack_layouts.fill(*pack_ds_layout);
	auto pack_sets_alloc = bundle.device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo{
	        .descriptorPool = pack_pool,
	        .descriptorSetCount = pack_layouts.size(),
	        .pSetLayouts = pack_layouts.data(),
	});
	for (size_t slot = 0; slot < num_slots; ++slot)
	{
		pack_sets[slot] = pack_sets_alloc[slot].release();
		bundle.name(pack_sets[slot], std::format("fused foveation+pack descriptor set {}", slot));
	}
}

void foveation::update_tracking(const from_headset::tracking & tracking)
{
	std::lock_guard lock(mutex);

	const uint8_t orientation_ok = from_headset::pose_flags::orientation_valid | from_headset::pose_flags::orientation_tracked;

	if (tracking.view_flags & XR_VIEW_STATE_POSITION_VALID_BIT)
	{
		eye_x[0] = tracking.views[0].pose.position.x;
		eye_x[1] = tracking.views[1].pose.position.x;
	}

	for (const auto & pose: tracking.device_poses)
	{
		if (pose.device != device_id::EYE_GAZE)
			continue;

		if ((pose.flags & orientation_ok) != orientation_ok)
			return;

		gaze = xrt_cast(pose.pose.orientation);
		return;
	}
}

void foveation::update_foveation_center_override(const from_headset::override_foveation_center & center)
{
	std::lock_guard lock(mutex);
	manual_foveation = center;
}

static void fill_ubo(
        std::span<uint32_t> ubo,
        const std::vector<uint16_t> & params,
        bool flip,
        size_t offset,
        size_t size,
        [[maybe_unused]] int count)
{
	assert(params.size() % 2 == 1);
	const int n_ratio = (params.size() - 1) / 2;
	ubo[0] = offset;
	if (flip)
		ubo[0] += size;
	for (auto [i, n]: std::ranges::enumerate_view(params))
	{
		const int n_source = std::abs(n_ratio - int(i)) + 1;
		for (size_t j = 0; j < n; ++j)
		{
			assert(count > 0);
			if (flip)
				ubo[1] = ubo[0] - n_source;
			else
				ubo[1] = ubo[0] + n_source;
			ubo = ubo.subspan(1);
			--count;
		}
	}
	if (not ubo.empty())
		std::ranges::fill(ubo, ubo[0]);
}

template <typename T>
static bool operator==(const T & a, const T & b)
{
	static_assert(std::has_unique_object_representations_v<T>);
	return std::memcmp(&a, &b, sizeof(T)) == 0;
}
static bool operator==(const xrt_quat & a, const xrt_quat & b)
{
	return a.x == b.x and a.y == b.y and a.z == b.z and a.w == b.w;
}
static bool operator==(const xrt_fov & a, const xrt_fov & b)
{
	return a.angle_left == b.angle_left and a.angle_right == b.angle_right and a.angle_up == b.angle_up and a.angle_down == b.angle_down;
}
void foveation::update_ubo(
        int slot,
        bool flip_y,
        std::array<xrt_rect, 2> src_rect,
        std::array<xrt_fov, 2> src_fov)
{
	// Check if the last value is still valid. The cache is per slot:
	// each slot owns its buffer, so a hit here always describes this
	// slot's buffer contents.
	P & slot_last = this->last[slot];
	std::lock_guard lock(mutex);
	if (slot_last.flip_y == flip_y and
	    slot_last.src[0] == src_rect[0] and
	    slot_last.src[1] == src_rect[1] and
	    slot_last.fovs[0] == src_fov[0] and
	    slot_last.fovs[1] == src_fov[1] and
	    (slot_last.gaze == gaze or manual_foveation.enabled) and // Ignore the gaze if foveation center is overridden
	    std::abs(slot_last.eye_x[0] - eye_x[0]) < 0.0005 and
	    std::abs(slot_last.eye_x[1] - eye_x[1]) < 0.0005 and
	    slot_last.manual_foveation.enabled == manual_foveation.enabled and
	    std::abs(slot_last.manual_foveation.pitch - manual_foveation.pitch) < 0.0005 and
	    std::abs(slot_last.manual_foveation.distance - manual_foveation.distance) < 0.0005)
		return;

	slot_last = {
	        .gaze = gaze,
	        .flip_y = flip_y,
	        .src = {src_rect[0], src_rect[1]},
	        .fovs = {src_fov[0], src_fov[1]},
	        .eye_x = {eye_x[0], eye_x[1]},
	        .manual_foveation = manual_foveation,
	};

	compute_params(slot);

	ubo_data ubo;
	for (size_t view = 0; view < 2; ++view)
	{
		bool flip = false;
		size_t offset, extent;

		if (src_rect[view].extent.w < 0)
		{
			flip = true;
			offset = src_rect[view].offset.w + src_rect[view].extent.w;
			extent = -src_rect[view].extent.w;
		}
		else
		{
			offset = src_rect[view].offset.w;
			extent = src_rect[view].extent.w;
		}
		fill_ubo(std::span(ubo.x + view * RENDER_FOVEATION_BUFFER_DIMENSIONS, RENDER_FOVEATION_BUFFER_DIMENSIONS),
		         params[slot][view].x,
		         flip,
		         offset,
		         extent,
		         foveated_size.width);

		if (src_rect[view].extent.h < 0)
		{
			flip = not flip_y;
			offset = src_rect[view].offset.h + src_rect[view].extent.h;
			extent = -src_rect[view].extent.h;
		}
		else
		{
			flip = flip_y;
			offset = src_rect[view].offset.h;
			extent = src_rect[view].extent.h;
		}
		fill_ubo(std::span(ubo.y + view * RENDER_FOVEATION_BUFFER_DIMENSIONS, RENDER_FOVEATION_BUFFER_DIMENSIONS),
		         params[slot][view].y,
		         flip,
		         offset,
		         extent,
		         foveated_size.height);
	}
	vmaCopyMemoryToAllocation(vk_allocator::instance(), &ubo, gpu_buffers[slot], 0, sizeof(ubo));
}

foveation::density_sample foveation::solve_density(const std::array<xrt_fov, 2> & fovs, vk::Extent2D src_size)
{
	// Snapshot first, solve unlocked: per-commit gaze, no slot state.
	xrt_quat gaze_snapshot;
	float eye_x_snapshot[2];
	from_headset::override_foveation_center manual_snapshot;
	{
		std::lock_guard lock(mutex);
		gaze_snapshot = gaze;
		eye_x_snapshot[0] = eye_x[0];
		eye_x_snapshot[1] = eye_x[1];
		manual_snapshot = manual_foveation;
	}

	auto e = yaw_pitch(gaze_snapshot);
	if (manual_snapshot.enabled)
		e.y = manual_snapshot.pitch;

	density_sample sample{};
	for (size_t i = 0; i < 2; ++i)
	{
		const auto & fov = fovs[i];
		auto distance = manual_snapshot.enabled ? manual_snapshot.distance : convergence_distance;
		auto angle_x = convergence_angle(distance, eye_x_snapshot[i], -e.x);
		float cx = angles_to_center(angle_x, fov.angle_left, fov.angle_right);
		auto angle_y = -e.y;
		if (is_zero_quat(gaze_snapshot) and not manual_snapshot.enabled)
			angle_y += angle_offset;
		float cy = angles_to_center(-angle_y, fov.angle_up, fov.angle_down);

		sample.eye[i].c[0] = cx;
		sample.eye[i].c[1] = cy;

		// Same gate as the tail (compute_params): no solve when the
		// foveated size already covers the source on that axis.
		if (foveated_size.width < src_size.width)
		{
			float scale = float(foveated_size.width) / float(src_size.width);
			auto [a, b] = solve_foveation(scale, cx);
			sample.eye[i].ab_x[0] = a;
			sample.eye[i].ab_x[1] = b;
		}
		if (foveated_size.height < src_size.height)
		{
			float scale = float(foveated_size.height) / float(src_size.height);
			auto [a, b] = solve_foveation(scale, cy);
			sample.eye[i].ab_y[0] = a;
			sample.eye[i].ab_y[1] = b;
		}
	}
	return sample;
}

std::array<to_headset::foveation_parameter, 2> foveation::foveate(
        vk::raii::Device & device,
        vk::raii::CommandBuffer & cmd,
        int slot,
        vk::ImageView y,
        vk::ImageView cbcr,
        bool flip_y,
        std::array<vk::ImageView, 2> src,
        std::array<xrt_rect, 2> src_rect,
        std::array<xrt_fov, 2> src_fov,
        bool alpha)
{
	update_ubo(slot, flip_y, src_rect, src_fov);

	std::array src_image_info{
	        vk::DescriptorImageInfo{
	                .sampler = *sampler,
	                .imageView = src[0],
	                .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	        },
	        vk::DescriptorImageInfo{
	                .sampler = *sampler,
	                .imageView = src[1],
	                .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	        },
	};

	vk::DescriptorBufferInfo ubo_info{
	        .buffer = gpu_buffers[slot],
	        .range = vk::WholeSize,
	};

	vk::DescriptorImageInfo y_info{
	        .imageView = y,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};
	vk::DescriptorImageInfo cbcr_info{
	        .imageView = cbcr,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};

	std::array writes = {
	        vk::WriteDescriptorSet{
	                .dstSet = descriptor_sets[slot],
	                .dstBinding = 0,
	                .descriptorCount = src_image_info.size(),
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = src_image_info.data(),
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = descriptor_sets[slot],
	                .dstBinding = 1,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
	                .pBufferInfo = &ubo_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = descriptor_sets[slot],
	                .dstBinding = 2,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &y_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = descriptor_sets[slot],
	                .dstBinding = 3,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &cbcr_info,
	        },
	};

	device.updateDescriptorSets(writes, {});

	cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline[alpha]);
	cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, descriptor_sets[slot], {});
	cmd.dispatch(divide_and_round_up(foveated_size.width, 8),
	             divide_and_round_up(foveated_size.height, 8),
	             2);

	return params[slot];
}

std::array<to_headset::foveation_parameter, 2> foveation::foveate_and_pack(
        vk::raii::Device & device,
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
        vk::ImageView depth_cbcr)
{
	// Same tables upload as foveate(): color and depth share the spans
	// in one dispatch, so a gaze update landing here skews neither
	// against the other (the old two-dispatch shape had a microseconds
	// window between them).
	update_ubo(slot, flip_y, src_rect, src_fov);

	std::array src_image_info{
	        vk::DescriptorImageInfo{
	                .sampler = *sampler,
	                .imageView = src[0],
	                .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	        },
	        vk::DescriptorImageInfo{
	                .sampler = *sampler,
	                .imageView = src[1],
	                .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	        },
	};

	vk::DescriptorBufferInfo ubo_info{
	        .buffer = gpu_buffers[slot],
	        .range = vk::WholeSize,
	};

	vk::DescriptorImageInfo y_info{
	        .imageView = y,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};
	vk::DescriptorImageInfo cbcr_info{
	        .imageView = cbcr,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};

	std::array depth_image_info{
	        vk::DescriptorImageInfo{
	                .sampler = *pack_depth_sampler,
	                .imageView = warped_depth[0],
	                .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	        },
	        vk::DescriptorImageInfo{
	                .sampler = *pack_depth_sampler,
	                .imageView = warped_depth[1],
	                .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
	        },
	};

	vk::DescriptorImageInfo depth_y_info{
	        .imageView = depth_y,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};
	vk::DescriptorImageInfo depth_cbcr_info{
	        .imageView = depth_cbcr,
	        .imageLayout = vk::ImageLayout::eGeneral,
	};

	std::array writes = {
	        vk::WriteDescriptorSet{
	                .dstSet = pack_sets[slot],
	                .dstBinding = 0,
	                .descriptorCount = src_image_info.size(),
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = src_image_info.data(),
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = pack_sets[slot],
	                .dstBinding = 1,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageBuffer,
	                .pBufferInfo = &ubo_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = pack_sets[slot],
	                .dstBinding = 2,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &y_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = pack_sets[slot],
	                .dstBinding = 3,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &cbcr_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = pack_sets[slot],
	                .dstBinding = 4,
	                .descriptorCount = depth_image_info.size(),
	                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
	                .pImageInfo = depth_image_info.data(),
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = pack_sets[slot],
	                .dstBinding = 5,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &depth_y_info,
	        },
	        vk::WriteDescriptorSet{
	                .dstSet = pack_sets[slot],
	                .dstBinding = 6,
	                .descriptorCount = 1,
	                .descriptorType = vk::DescriptorType::eStorageImage,
	                .pImageInfo = &depth_cbcr_info,
	        },
	};

	device.updateDescriptorSets(writes, {});

	cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pack_pipeline[alpha]);
	cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pack_layout, 0, pack_sets[slot], {});
	cmd.pushConstants<pack_push>(
	        *pack_layout,
	        vk::ShaderStageFlagBits::eCompute,
	        0,
	        pack_push{near_l, far_l, near_r, far_r});
	// Same dispatch as foveate(): SBS x is (ix + iz*half_w) with
	// half_w == foveated width (caller verified stream-vs-SBS sizing),
	// so every foveated texel maps to exactly one SBS texel.
	cmd.dispatch(divide_and_round_up(foveated_size.width, 8),
	             divide_and_round_up(foveated_size.height, 8),
	             2);

	return params[slot];
}
} // namespace wivrn
