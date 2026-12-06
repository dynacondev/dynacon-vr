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
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

// Copyright 2019-2024, Collabora, Ltd.
// Copyright 2025-2026, NVIDIA CORPORATION.

#include "compositor.h"

// Monado includes
#include "driver/xrt_cast.h"
#include "main/comp_frame.h"
#include "util/comp_render_helpers.h"
#include "util/comp_vulkan.h"
#include "util/u_debug.h"
#include "util/u_handles.h"
#include "util/u_time.h"
#include "vk/vk_helpers.h"

#include "driver/configuration.h"
#include "driver/wivrn_session.h"
#include "encoder/video_encoder.h"
#include "inplace_vector.hpp"
#include "math/m_space.h"
#include "utils/method.h"
#include "utils/wivrn_trace.h"

#include <atomic>
#include <format>
#include <string>

#include "xrt/xrt_config_build.h" // IWYU pragma: keep
#ifdef XRT_FEATURE_RENDERDOC
#include "renderdoc_app.h"

static auto renderdoc()
{
	auto x = []() {
		RENDERDOC_API_1_5_0 * rdoc_api = nullptr;
		const char * env = std::getenv("ENABLE_VULKAN_RENDERDOC_CAPTURE");
		if (not env or env != std::string_view("1"))
			return rdoc_api;
		void * mod = dlopen("librenderdoc.so", RTLD_NOW | RTLD_NOLOAD);
		if (mod)
		{
			pRENDERDOC_GetAPI RENDERDOC_GetAPI = (pRENDERDOC_GetAPI)dlsym(mod, "RENDERDOC_GetAPI");
			XRT_MAYBE_UNUSED int ret = RENDERDOC_GetAPI(eRENDERDOC_API_Version_1_5_0, (void **)&rdoc_api);
			assert(ret == 1);
		}
		return rdoc_api;
	};
	static auto res = x();
	return res;
}
#endif

DEBUG_GET_ONCE_LOG_OPTION(log, "XRT_COMPOSITOR_LOG", U_LOGGING_INFO)

namespace details
{
template <auto Method, typename Result, typename... Args>
struct method_trait<Method, Result (wivrn::compositor::*)(Args...)>
{
	static Result magic(xrt_compositor * arg, Args... args)
	{
		return std::invoke(
		        Method,
		        static_cast<wivrn::compositor *>(reinterpret_cast<struct comp_base *>(arg)),
		        args...);
	}
};

} // namespace details

namespace
{
const comp_swapchain_image & get_layer_image(const comp_layer & layer, uint32_t swapchain_index, uint32_t image_index)
{
	return reinterpret_cast<struct comp_swapchain *>(comp_layer_get_swapchain(&layer, swapchain_index))->images[image_index];
}

const comp_swapchain_image & get_layer_depth_image(const comp_layer & layer, uint32_t swapchain_index, uint32_t image_index)
{
	return reinterpret_cast<struct comp_swapchain *>(comp_layer_get_depth_swapchain(&layer, swapchain_index))->images[image_index];
}

// Server config is startup-read: parsed once here, cached in the
// compositor members at construction.
struct reprojection_switches
{
	bool enabled;
	bool source_reverse_z;
};

const reprojection_switches & cached_reprojection_switches()
{
	static const reprojection_switches switches = [] {
		const auto config = wivrn::configuration();
		return reprojection_switches{
		        config.reprojection.enabled,
		        config.reprojection.source_reverse_z,
		};
	}();
	return switches;
}

std::array<vk::Format, 3> image_formats(int bit_depth)
{
	switch (bit_depth)
	{
		case 8:
			return {
			        vk::Format::eR8Unorm,
			        vk::Format::eR8G8Unorm,
			        vk::Format::eG8B8R82Plane420Unorm,
			};
		case 10:
			return {
			        vk::Format::eR16Unorm,
			        vk::Format::eR16G16Unorm,
			        vk::Format::eG10X6B10X6R10X62Plane420Unorm3Pack16,
			};
	}
	throw std::runtime_error(std::format("Unsupported bit depth {}", bit_depth));
}

std::array<wivrn::compositor::image, 2> make_images(wivrn::vk_bundle & vk, std::span<wivrn::encoder_settings> encoders)
{
	auto formats = image_formats(encoders[0].bit_depth);

	vk::StructureChain image_info{
	        vk::ImageCreateInfo{
	                .flags = vk::ImageCreateFlagBits::eExtendedUsage | vk::ImageCreateFlagBits::eMutableFormat,
	                .imageType = vk::ImageType::e2D,
	                .format = formats.back(),
	                .extent = {
	                        .width = encoders[0].width,
	                        .height = encoders[0].height,
	                        .depth = 1,
	                },
	                .mipLevels = 1,
	                .arrayLayers = 3, // left, right then alpha
	                .samples = vk::SampleCountFlagBits::e1,
	                .usage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc,
	        },
	        vk::ImageFormatListCreateInfo{
	                .viewFormatCount = formats.size(),
	                .pViewFormats = formats.data(),
	        },
	};
#if WIVRN_USE_VULKAN_ENCODE
	if (
	        std::get<vk::PhysicalDeviceVideoMaintenance1FeaturesKHR>(vk.feat).videoMaintenance1 and
	        std::ranges::contains(
	                encoders,
	                wivrn::encoder_vulkan,
	                &wivrn::encoder_settings::encoder_name))
	{
		image_info.get().flags |= vk::ImageCreateFlagBits::eVideoProfileIndependentKHR;
		image_info.get().usage |= vk::ImageUsageFlagBits::eVideoEncodeSrcKHR;
	}
#endif

	auto make_image = [&](int i) {
		vk::ImageViewUsageCreateInfo usage{
		        .usage = vk::ImageUsageFlagBits::eStorage,
		};
		image_allocation image{
		        vk.device,
		        image_info.get(),
		        VmaAllocationCreateInfo{.usage = VMA_MEMORY_USAGE_AUTO},
		        std::format("compositor YCbCr image {}", i),
		};
		vk::Image vk_image{image};
		return wivrn::compositor::image{
		        .image{std::move(image)},
		        .view_y{
		                vk.device,
		                {
		                        .pNext = &usage,
		                        .image = vk_image,
		                        .viewType = vk::ImageViewType::e2DArray,
		                        .format = formats[0],
		                        .subresourceRange = {
		                                .aspectMask = vk::ImageAspectFlagBits::ePlane0,
		                                .levelCount = 1,
		                                .layerCount = image_info.get().arrayLayers,
		                        },
		                },
		        },
		        .view_cbcr{
		                vk.device,
		                {
		                        .pNext = &usage,
		                        .image = vk_image,
		                        .viewType = vk::ImageViewType::e2DArray,
		                        .format = formats[1],
		                        .subresourceRange = {
		                                .aspectMask = vk::ImageAspectFlagBits::ePlane1,
		                                .levelCount = 1,
		                                .layerCount = image_info.get().arrayLayers,
		                        },
		                },
		        }};
	};

	return {make_image(0), make_image(1)};
}

// Virtual-depth staging (stream 3): SBS YCbCr, depth packed into
// layer 3 so encoder backends keep indexing baseArrayLayer == stream_idx.
// 10-bit (2mm/LSB luma + neutral chroma), independent of the color
// bit depth. Own image (not a 4th layer of the color image): different
// extent and formats.
std::array<wivrn::compositor::depth_image, 2> make_depth_images(wivrn::vk_bundle & vk, const wivrn::encoder_settings & depth_settings)
{
	auto formats = image_formats(depth_settings.bit_depth);

	vk::StructureChain image_info{
	        vk::ImageCreateInfo{
	                .flags = vk::ImageCreateFlagBits::eExtendedUsage | vk::ImageCreateFlagBits::eMutableFormat,
	                .imageType = vk::ImageType::e2D,
	                .format = formats.back(),
	                .extent = {
	                        .width = depth_settings.width,
	                        .height = depth_settings.height,
	                        .depth = 1,
	                },
	                .mipLevels = 1,
	                .arrayLayers = 4, // depth lives in layer 3
	                .samples = vk::SampleCountFlagBits::e1,
	                // STORAGE (pack Y + chroma stores) + TRANSFER_SRC (encoder copy-out,
	                // like the color image).
	                .usage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc,
	        },
	        vk::ImageFormatListCreateInfo{
	                .viewFormatCount = formats.size(),
	                .pViewFormats = formats.data(),
	        },
	};
#if WIVRN_USE_VULKAN_ENCODE
	if (
	        std::get<vk::PhysicalDeviceVideoMaintenance1FeaturesKHR>(vk.feat).videoMaintenance1 and
	        depth_settings.encoder_name == wivrn::encoder_vulkan)
	{
		image_info.get().flags |= vk::ImageCreateFlagBits::eVideoProfileIndependentKHR;
		image_info.get().usage |= vk::ImageUsageFlagBits::eVideoEncodeSrcKHR;
	}
#endif

	auto make_image = [&](int i) {
		image_allocation image{
		        vk.device,
		        image_info.get(),
		        VmaAllocationCreateInfo{.usage = VMA_MEMORY_USAGE_AUTO},
		        std::format("depth SBS image {}", i),
		};
		vk::Image raw{image};
		vk::ImageViewUsageCreateInfo usage{
		        .usage = vk::ImageUsageFlagBits::eStorage,
		};
		vk::raii::ImageView view_y{
		        vk.device,
		        {
		                .pNext = &usage,
		                .image = raw,
		                .viewType = vk::ImageViewType::e2D,
		                .format = formats[0],
		                .subresourceRange = {
		                        .aspectMask = vk::ImageAspectFlagBits::ePlane0,
		                        .levelCount = 1,
		                        .baseArrayLayer = 3,
		                        .layerCount = 1,
		                },
		        },
		};
		vk::raii::ImageView view_cbcr{
		        vk.device,
		        {
		                .pNext = &usage,
		                .image = raw,
		                .viewType = vk::ImageViewType::e2D,
		                .format = formats[1],
		                .subresourceRange = {
		                        .aspectMask = vk::ImageAspectFlagBits::ePlane1,
		                        .levelCount = 1,
		                        .baseArrayLayer = 3,
		                        .layerCount = 1,
		                },
		        },
		};
		return wivrn::compositor::depth_image{
		        .image = std::move(image),
		        .out_y = std::move(view_y),
		        .out_cbcr = std::move(view_cbcr),
		};
	};

	return {make_image(0), make_image(1)};
}

vk::raii::Semaphore make_semaphore(wivrn::vk_bundle & vk)
{
	vk::raii::Semaphore res{
	        vk.device,
	        vk::StructureChain{
	                vk::SemaphoreCreateInfo{},
	                vk::SemaphoreTypeCreateInfo{
	                        .semaphoreType = vk::SemaphoreType::eTimeline,
	                },
	        }
	                .get(),
	};
	vk.name(res, "compositor semaphore");
	return res;
}

vk::Extent3D render_extent(const wivrn::from_headset::headset_info_packet & info)
{
	return {
	        .width = info.render_eye_width,
	        .height = info.render_eye_height,
	        .depth = 1,
	};
}

// Warp grid: full render size, never the stream staging size. The warp
// must preserve the app's detail (the foveation step runs after) —
// sizing it at stream res silently pins warped display to transport
// res even when the game renders full res.
vk::Extent2D warp_extent(const wivrn::from_headset::headset_info_packet & info)
{
	const auto re = render_extent(info);
	return {re.width, re.height};
}

} // namespace

namespace wivrn
{

void compositor::timings::add(float us)
{
	int index = this->index;
	this->index = (this->index + 1) % values.size();
	values[index] = us;
}

xrt_result_t compositor::predict_frame(int64_t * out_frame_id,
                                       int64_t * out_wake_time_ns,
                                       int64_t * out_predicted_gpu_time_ns,
                                       int64_t * out_predicted_display_time_ns,
                                       int64_t * out_predicted_display_period_ns)
{
	int64_t frame_id = -1;
	int64_t wake_up_time_ns = 0;
	int64_t present_slop_ns = 0;
	int64_t desired_present_time_ns = 0;
	int64_t predicted_display_time_ns = 0;
	pacer.predict(
	        frame_id,
	        wake_up_time_ns,
	        desired_present_time_ns,
	        present_slop_ns,
	        predicted_display_time_ns);

	frame.waited.id = frame_id;
	frame.waited.desired_present_time_ns = desired_present_time_ns;
	frame.waited.present_slop_ns = present_slop_ns;
	frame.waited.predicted_display_time_ns = predicted_display_time_ns;

	*out_frame_id = frame_id;
	*out_wake_time_ns = wake_up_time_ns;
	*out_predicted_gpu_time_ns = desired_present_time_ns; // Not quite right but close enough.
	*out_predicted_display_time_ns = predicted_display_time_ns;
	*out_predicted_display_period_ns = pacer.get_frame_duration();
	return XRT_SUCCESS;
}

xrt_result_t compositor::mark_frame(int64_t frame_id,
                                    xrt_compositor_frame_point point,
                                    int64_t when_ns)
{
	switch (point)
	{
		case XRT_COMPOSITOR_FRAME_POINT_WOKE:
			trace::instant_feedback("wake_up", when_ns, frame_id);
			return XRT_SUCCESS;
		default:
			assert(false);
	}
	return XRT_ERROR_VULKAN;
}

xrt_result_t compositor::layer_commit(xrt_graphics_sync_handle_t sync_handle)
{
	u_graphics_sync_unref(&sync_handle);

	// Reprojection triage (logging only, no behavior change): 5 s
	// window counting commits, warped vs straight frames, silent
	// commit-path drops, inter-commit gaps over ~1.5x the display
	// period, and CPU wall time of the warp block below.
	static std::atomic<uint64_t> triage_win_start_ns{0};
	static std::atomic<uint64_t> triage_commits{0};
	static std::atomic<uint64_t> triage_warped{0};
	static std::atomic<uint64_t> triage_straight{0};
	// Straight-frame attribution (logging only, no behavior change):
	// no_depth = color-only fast path, i.e. no depth layer arrived
	// (the xrizer-plain case); disabled = depth arrived but
	// reprojection off; multilayer = squash path (layer_count != 1
	// or non-projection type); multilayer_depth = subset of those
	// that carried depth (warp stood down); predict = pose
	// prediction failed; size = fused/encoder/depth/app size mismatch;
	// config = layer flip_y or norm_rect the fused gather bakes in;
	// degenerate = reproject() rejected a view (non-finite pose,
	// bad frustum, NaN matrix).
	static std::atomic<uint64_t> triage_straight_no_depth{0};
	static std::atomic<uint64_t> triage_straight_disabled{0};
	static std::atomic<uint64_t> triage_straight_multilayer{0};
	static std::atomic<uint64_t> triage_straight_multilayer_depth{0};
	static std::atomic<uint64_t> triage_straight_predict{0};
	static std::atomic<uint64_t> triage_straight_size{0};
	static std::atomic<uint64_t> triage_straight_config{0};
	static std::atomic<uint64_t> triage_straight_degenerate{0};
	static std::atomic<uint64_t> triage_pack_standdown{0};
	static std::atomic<uint64_t> triage_drop_busy{0};
	static std::atomic<uint64_t> triage_drop_acquire{0};
	static std::atomic<uint64_t> triage_gap_over{0};
	static std::atomic<uint64_t> triage_gap_worst_ns{0};
	static std::atomic<uint64_t> triage_drop_present{0};
	static std::atomic<uint64_t> triage_query_miss{0};
	// Present outcomes per stream (left, right, alpha, depth): totals
	// below stay comparable to history, the depth triplet isolates
	// virtual-depth drops from color behavior.
	static std::array<std::atomic<uint64_t>, 4> triage_presented{{{0}, {0}, {0}, {0}}};
	static std::array<std::atomic<uint64_t>, 4> triage_skipped_idr{{{0}, {0}, {0}, {0}}};
	static std::array<std::atomic<uint64_t>, 4> triage_skipped_busy{{{0}, {0}, {0}, {0}}};
	static std::atomic<uint64_t> triage_last_frame_id{0};
	static std::atomic<uint64_t> triage_fid_stall{0};
	static std::atomic<uint64_t> triage_warp_ns_sum{0};
	static std::atomic<uint64_t> triage_warp_ns_max{0};
	static std::atomic<uint64_t> triage_warp_samples{0};
	static std::atomic<uint64_t> triage_last_commit_ns{0};

	uint64_t triage_now_ns = uint64_t(os_monotonic_get_ns());
	uint64_t triage_last_ns = triage_last_commit_ns.exchange(triage_now_ns, std::memory_order_relaxed);
	triage_commits.fetch_add(1, std::memory_order_relaxed);
	uint64_t triage_start_ns = triage_win_start_ns.load(std::memory_order_relaxed);
	if (triage_start_ns == 0)
	{
		triage_win_start_ns.store(triage_now_ns, std::memory_order_relaxed);
		triage_start_ns = triage_now_ns;
	}
	if (triage_last_ns != 0)
	{
		uint64_t triage_gap_ns = triage_now_ns - triage_last_ns;
		uint64_t triage_limit_ns = pacer.get_frame_duration() + pacer.get_frame_duration() / 2;
		if (triage_gap_ns > triage_limit_ns)
		{
			triage_gap_over.fetch_add(1, std::memory_order_relaxed);
			if (triage_gap_ns > triage_gap_worst_ns.load(std::memory_order_relaxed))
				triage_gap_worst_ns.store(triage_gap_ns, std::memory_order_relaxed);
		}
	}
	if (triage_now_ns - triage_start_ns > 5'000'000'000ull and
	    triage_win_start_ns.compare_exchange_strong(triage_start_ns, triage_now_ns, std::memory_order_relaxed))
	{
		uint64_t triage_n_commits = triage_commits.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_warped = triage_warped.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_straight = triage_straight.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_straight_no_depth = triage_straight_no_depth.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_straight_disabled = triage_straight_disabled.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_straight_multilayer = triage_straight_multilayer.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_straight_multilayer_depth = triage_straight_multilayer_depth.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_straight_predict = triage_straight_predict.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_straight_size = triage_straight_size.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_straight_config = triage_straight_config.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_straight_degenerate = triage_straight_degenerate.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_pack_standdown = triage_pack_standdown.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_drop_busy = triage_drop_busy.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_drop_acquire = triage_drop_acquire.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_gap_over = triage_gap_over.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_gap_worst_ns = triage_gap_worst_ns.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_drop_present = triage_drop_present.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_query_miss = triage_query_miss.exchange(0, std::memory_order_relaxed);
		// Per-stream snapshot first (depth triplet), then totals, so the
		// depth breakdown survives the drain.
		uint64_t triage_n_stream_presented[4]{}, triage_n_stream_idr[4]{}, triage_n_stream_busy[4]{};
		for (int i = 0; i < 4; ++i)
		{
			triage_n_stream_presented[i] = triage_presented[i].exchange(0, std::memory_order_relaxed);
			triage_n_stream_idr[i] = triage_skipped_idr[i].exchange(0, std::memory_order_relaxed);
			triage_n_stream_busy[i] = triage_skipped_busy[i].exchange(0, std::memory_order_relaxed);
		}
		uint64_t triage_n_presented = triage_n_stream_presented[0] + triage_n_stream_presented[1] + triage_n_stream_presented[2] + triage_n_stream_presented[3];
		uint64_t triage_n_skipped_idr = triage_n_stream_idr[0] + triage_n_stream_idr[1] + triage_n_stream_idr[2] + triage_n_stream_idr[3];
		uint64_t triage_n_skipped_busy = triage_n_stream_busy[0] + triage_n_stream_busy[1] + triage_n_stream_busy[2] + triage_n_stream_busy[3];
		uint64_t triage_n_fid_stall = triage_fid_stall.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_enc_data = video_encoder::encode_data_frames.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_enc_empty = video_encoder::encode_empty_frames.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_sender_max = video_encoder::sender_max_depth.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_sender_empty = video_encoder::sender_empty_spans.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_wedge = video_encoder::wedge_timeouts.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_warp_ns_sum = triage_warp_ns_sum.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_warp_ns_max = triage_warp_ns_max.exchange(0, std::memory_order_relaxed);
		uint64_t triage_n_warp_samples = triage_warp_samples.exchange(0, std::memory_order_relaxed);
		double triage_warp_avg_us = triage_n_warp_samples ? double(triage_n_warp_ns_sum) / double(triage_n_warp_samples) / 1000.0 : 0.0;
		float triage_warp_gpu_max_us = warp_gpu_window_max_us;
		warp_gpu_window_max_us = 0;
		// GPU stage + pipeline-statistics window (commit thread only,
		// plain members drained like the max above).
		double triage_warp_draw_sum = warp_gpu_window_sum_us;
		uint64_t triage_warp_draw_n = warp_gpu_window_samples;
		warp_gpu_window_sum_us = 0;
		warp_gpu_window_samples = 0;
		double triage_fov_sum = foveate_gpu_window_sum_us;
		float triage_fov_max = foveate_gpu_window_max_us;
		uint64_t triage_fov_n = foveate_gpu_window_samples;
		foveate_gpu_window_sum_us = 0;
		foveate_gpu_window_max_us = 0;
		foveate_gpu_window_samples = 0;
		double triage_pack_sum = pack_gpu_window_sum_us;
		float triage_pack_max = pack_gpu_window_max_us;
		uint64_t triage_pack_n = pack_gpu_window_samples;
		pack_gpu_window_sum_us = 0;
		pack_gpu_window_max_us = 0;
		pack_gpu_window_samples = 0;
		uint64_t triage_vs = stats_vs_sum;
		uint64_t triage_iaprim = stats_iaprim_sum;
		uint64_t triage_clip = stats_clip_sum;
		uint64_t triage_fs = stats_fs_sum;
		uint64_t triage_stats_n = stats_window_samples;
		uint64_t triage_stats_miss = stats_miss_window;
		stats_vs_sum = stats_iaprim_sum = stats_clip_sum = stats_fs_sum = 0;
		stats_window_samples = stats_miss_window = 0;
		U_LOG_I("reprojection triage (5 s): commits %llu warped %llu straight %llu straight_detail no_depth %llu disabled %llu multilayer %llu multilayer_depth %llu predict %llu size %llu config %llu degenerate %llu pack_standdown %llu drop_busy %llu drop_acquire %llu gap_over %llu gap_worst_ms %.2f warp_cpu_avg_us %.1f warp_cpu_max_us %.1f warp_samples %llu warp_gpu_max_us %.1f drop_present %llu query_miss %llu wedge %llu presented %llu skipped_idr %llu skipped_busy %llu depth_presented %llu depth_idr %llu depth_busy %llu enc_data %llu enc_empty %llu sender_max %llu sender_empty %llu fid_stall %llu",
		        (unsigned long long)triage_n_commits,
		        (unsigned long long)triage_n_warped,
		        (unsigned long long)triage_n_straight,
		        (unsigned long long)triage_n_straight_no_depth,
		        (unsigned long long)triage_n_straight_disabled,
		        (unsigned long long)triage_n_straight_multilayer,
		        (unsigned long long)triage_n_straight_multilayer_depth,
		        (unsigned long long)triage_n_straight_predict,
		        (unsigned long long)triage_n_straight_size,
		        (unsigned long long)triage_n_straight_config,
		        (unsigned long long)triage_n_straight_degenerate,
		        (unsigned long long)triage_n_pack_standdown,
		        (unsigned long long)triage_n_drop_busy,
		        (unsigned long long)triage_n_drop_acquire,
		        (unsigned long long)triage_n_gap_over,
		        double(triage_n_gap_worst_ns) / 1000000.0,
		        triage_warp_avg_us,
		        double(triage_n_warp_ns_max) / 1000.0,
		        (unsigned long long)triage_n_warp_samples,
		        double(triage_warp_gpu_max_us),
		        (unsigned long long)triage_n_drop_present,
		        (unsigned long long)triage_n_query_miss,
		        (unsigned long long)triage_n_wedge,
		        (unsigned long long)triage_n_presented,
		        (unsigned long long)triage_n_skipped_idr,
		        (unsigned long long)triage_n_skipped_busy,
		        (unsigned long long)triage_n_stream_presented[3],
		        (unsigned long long)triage_n_stream_idr[3],
		        (unsigned long long)triage_n_stream_busy[3],
		        (unsigned long long)triage_n_enc_data,
		        (unsigned long long)triage_n_enc_empty,
		        (unsigned long long)triage_n_sender_max,
		        (unsigned long long)triage_n_sender_empty,
		        (unsigned long long)triage_n_fid_stall);
		if (triage_n_gap_over)
		{
			U_LOG_W("reprojection triage: %llu commit gaps over 1.5x period in 5 s window, worst %.2f ms",
			        (unsigned long long)triage_n_gap_over,
			        double(triage_n_gap_worst_ns) / 1000000.0);
		}
		// Warp GPU + pipeline-statistics breakdown (5 s): per-stage GPU
		// times split the warp_draw (both eye draws) from the foveation
		// dispatch and the pack + encoder-barrier tail; the stats are
		// per-eye-draw invocation counts (vs/fs = vertex/fragment
		// bound, iaprim = submitted tris, clip = surviving tris).
		U_LOG_I("warp stats (5 s): warped %llu warp_draw_avg_us %.1f warp_draw_max_us %.1f foveate_avg_us %.1f foveate_max_us %.1f pack_avg_us %.1f pack_max_us %.1f stats_miss %llu vs_avg %.0f iaprim_avg %.0f clip_avg %.0f fs_avg %.0f",
		        (unsigned long long)triage_warp_draw_n,
		        triage_warp_draw_n ? triage_warp_draw_sum / double(triage_warp_draw_n) : 0.0,
		        double(triage_warp_gpu_max_us),
		        triage_fov_n ? triage_fov_sum / double(triage_fov_n) : 0.0,
		        double(triage_fov_max),
		        triage_pack_n ? triage_pack_sum / double(triage_pack_n) : 0.0,
		        double(triage_pack_max),
		        (unsigned long long)triage_stats_miss,
		        triage_stats_n ? double(triage_vs) / double(triage_stats_n) : 0.0,
		        triage_stats_n ? double(triage_iaprim) / double(triage_stats_n) : 0.0,
		        triage_stats_n ? double(triage_clip) / double(triage_stats_n) : 0.0,
		        triage_stats_n ? double(triage_fs) / double(triage_stats_n) : 0.0);
	}

	// Move waited frame to rendering frame, clear waited.
	comp_frame_move_and_clear_locked(&frame.rendering, &frame.waited);

	U_LOG_IFL_D(log_level, "frame %ld commit %d layers", frame.rendering.id, layer_accum.layer_count);

	if (encode_request >= 0) // encoders have not picked up the previous frame
	{
		triage_drop_busy.fetch_add(1, std::memory_order_relaxed);
		comp_frame_clear_locked(&frame.rendering);
		return XRT_SUCCESS;
	}
	if (not session.connected() or not session.get_offset())
	{
		comp_frame_clear_locked(&frame.rendering);
		return XRT_SUCCESS;
	}

	int slot = acquire_image();
	if (slot < 0)
	{
		triage_drop_acquire.fetch_add(1, std::memory_order_relaxed);
		comp_frame_clear_locked(&frame.rendering);
		return XRT_SUCCESS;
	}

	// GPU-completion gate for this slot's prior submit: on all-skip
	// frames no encoder waits on the submit semaphore, so the worker
	// clears busy with the submit potentially still pending. Never
	// park the commit thread: drop like a busy slot (the GPU is more
	// than a frame behind).
	if (vk.device.waitForFences(*slot_fences[slot], true, 0) != vk::Result::eSuccess)
	{
		images[slot].busy = false;
		triage_drop_acquire.fetch_add(1, std::memory_order_relaxed);
		comp_frame_clear_locked(&frame.rendering);
		return XRT_SUCCESS;
	}

	// Lazy timestamp read for this slot: these queries describe the last
	// submit that used it, whose completion is implied by image slot
	// having recycled *and* the submit fence below polling signalled —
	// so the poll almost always hits and never parks.
	// A miss means the GPU is more than a frame behind: count it (it
	// doubles as the wedge detector), never wait for it. Polls before
	// the resetQueryPool below, which would discard the results.
	if (query_armed[slot])
	{
		auto [qres, ts] = query_pools[slot].getResults<uint64_t>(
		        0,
		        5,
		        5 * sizeof(uint64_t),
		        sizeof(uint64_t),
		        vk::QueryResultFlagBits::e64);
		if (qres == vk::Result::eSuccess)
		{
			static const auto period = vk.physical_device.getProperties().limits.timestampPeriod;
			squasher_times.add((ts[1] - ts[0]) * period / 1e3);
			float warp_gpu_us = (ts[2] - ts[1]) * period / 1e3;
			warp_times.add(warp_gpu_us);
			float foveate_gpu_us = (ts[3] - ts[2]) * period / 1e3;
			// Warped frames skip standalone foveate (fused path writes
			// direct), so their window is ~0 idle: only accumulate
			// straight frames or the average mixes idle with busy.
			// warped_frame still describes the measured submit here
			// (overwritten below when this slot commits again).
			if (not images[slot].warped_frame)
				foveation_times.add(foveate_gpu_us);
			float pack_gpu_us = (ts[4] - ts[3]) * period / 1e3;
			pack_times.add(pack_gpu_us);
			// foveation runs on straight submits; warp draws + pack tail
			// only on warped ones (images[slot] still describes the
			// retired submit here — the record below overwrites it
			// after). The warped-frame foveate window is ~0 idle, so
			// each window only accumulates its own frame kind.
			if (images[slot].warped_frame)
			{
				if (warp_gpu_us > warp_gpu_window_max_us)
					warp_gpu_window_max_us = warp_gpu_us;
				if (pack_gpu_us > pack_gpu_window_max_us)
					pack_gpu_window_max_us = pack_gpu_us;
				warp_gpu_window_sum_us += warp_gpu_us;
				warp_gpu_window_samples++;
				pack_gpu_window_sum_us += pack_gpu_us;
				pack_gpu_window_samples++;
				for (int view = 0; view < 2; ++view)
				{
					uint64_t st[4]{};
					if (reprojector.poll_stats(slot, view, st))
					{
						stats_iaprim_sum += st[0];
						stats_vs_sum += st[1];
						stats_clip_sum += st[2];
						stats_fs_sum += st[3];
						stats_window_samples++;
					}
					else
						stats_miss_window++;
				}
			}
			else
			{
				foveate_gpu_window_sum_us += foveate_gpu_us;
				if (foveate_gpu_us > foveate_gpu_window_max_us)
					foveate_gpu_window_max_us = foveate_gpu_us;
				foveate_gpu_window_samples++;
			}
		}
		else
			triage_query_miss.fetch_add(1, std::memory_order_relaxed);
	}

#ifdef XRT_FEATURE_RENDERDOC
	if (auto r = renderdoc())
		r->StartFrameCapture(NULL, NULL);
#endif

	auto & view_info = images[slot].view_info;
	images[slot].frame_index = frame.rendering.id;
	view_info = {
	        .display_time = session.get_offset().to_headset(frame.rendering.predicted_display_time_ns),
	        .alpha = layer_accum.data.env_blend_mode == XRT_BLEND_MODE_ALPHA_BLEND,
	};

	trace::instant_feedback("begin", frame.rendering.id, os_monotonic_get_ns());

	// Per-slot frame context: everything this commit records or uploads
	// lives in this slot, owned until image slot recycles (the submit
	// fence, polled at acquire, proves the prior submit retired). Only
	// this slot's pool is reset; the other slot may still execute.
	auto & cmd = cmds[slot];
	auto & query_pool = query_pools[slot];
	cmd_pools[slot].reset();
	cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});

	cmd.resetQueryPool(*query_pool, 0, 5);
	cmd.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, *query_pool, 0);
	// Stats-pool reset rides alongside: outside any render pass (the
	// begin/end pairs land around each view's warp draw).
	reprojector.reset_stats_queries(slot, cmd);

	bool flip_y = false;
	std::array<vk::ImageView, 2> src;
	std::array<xrt_rect, 2> src_rect;
	std::array<xrt_fov, 2> src_fov;

	// Depth reprojection inputs, valid only when has_depth_src is set
	// by the single-layer fast path below. Depth always travels paired
	// with its color (or the layer is plain PROJECTION): no freshness
	// tracking, no retained store.
	std::array<vk::ImageView, 2> src_depth{};
	std::array<std::array<float, 4>, 2> src_color_nrect{};
	std::array<std::array<float, 4>, 2> src_depth_nrect{};
	std::array<float, 2> src_near_z{1, 1};
	std::array<float, 2> src_far_z{1000, 1000};
	std::array<xrt_pose, 2> src_pose{};
	bool has_depth_src = false;
	// Straight attribution inputs (logging only): which path this
	// commit took and whether prediction succeeded.
	bool triage_fast_path = false;
	bool triage_squash_has_depth = false;
	bool triage_dst_ok = true;

	// Latest predicted warp target, filled by the entry point below and
	// consumed by the foveation reroute when a warp recorded.
	std::array<xrt_pose, 2> dst_pose{};
	std::array<xrt_fov, 2> dst_fov{};

	beman::inplace_vector::inplace_vector<vk::ImageMemoryBarrier2, 3> image_barriers;

	// Check if we can pass a layer directly to foveation
	if (layer_accum.layer_count == 1 and
	    (layer_accum.layers[0].data.type == XRT_LAYER_PROJECTION or
	     layer_accum.layers[0].data.type == XRT_LAYER_PROJECTION_DEPTH))
	{
		const auto & layer = layer_accum.layers[0];
		has_depth_src = layer.data.type == XRT_LAYER_PROJECTION_DEPTH;
		triage_fast_path = true;
		for (int view = 0; view < 2; ++view)
		{
			const auto & data = (layer.data.type == XRT_LAYER_PROJECTION ? layer.data.proj.v : layer.data.depth.v)[view];
			src[view] = get_image_view(
			        &get_layer_image(layer, view, data.sub.image_index),
			        layer.data.flags,
			        data.sub.array_index);
			src_rect[view] = data.sub.rect;
			src_fov[view] = data.fov;
			flip_y = layer.data.flip_y;
			view_info.pose[view] = xrt_cast(data.pose);
			view_info.fov[view] = xrt_cast(data.fov);
			src_pose[view] = data.pose;
			view_info.app_w[view] = static_cast<uint16_t>(data.sub.rect.extent.w);
			view_info.app_h[view] = static_cast<uint16_t>(data.sub.rect.extent.h);
			const auto & cnr = data.sub.norm_rect;
			src_color_nrect[view] = {cnr.x, cnr.y, cnr.w, cnr.h};
			if (has_depth_src)
			{
				const auto & dvd = layer.data.depth.d[view];
				src_depth[view] = get_image_view(
				        &get_layer_depth_image(layer, view, dvd.sub.image_index),
				        layer.data.flags,
				        dvd.sub.array_index);
				const auto & dnr = dvd.sub.norm_rect;
				src_depth_nrect[view] = {dnr.x, dnr.y, dnr.w, dnr.h};
				src_near_z[view] = dvd.near_z;
				src_far_z[view] = dvd.far_z;
				view_info.app_depth_w[view] = static_cast<uint16_t>(dvd.sub.rect.extent.w);
				view_info.app_depth_h[view] = static_cast<uint16_t>(dvd.sub.rect.extent.h);
			}
		}
		view_info.app_layers = 1;
	}
	else
	{
		// no fast-path, squash layers. A depth layer here means the
		// warp stands down for this commit (throttled note).
		bool squash_has_depth = false;
		for (uint32_t li = 0; li < layer_accum.layer_count; ++li)
			squash_has_depth = squash_has_depth or layer_accum.layers[li].data.type == XRT_LAYER_PROJECTION_DEPTH;
		triage_squash_has_depth = squash_has_depth;
		if (squash_has_depth)
		{
			static std::atomic<uint64_t> last_stand_down_ns{0};
			uint64_t now_ns = uint64_t(os_monotonic_get_ns());
			if (now_ns - last_stand_down_ns.load(std::memory_order_relaxed) > 5'000'000'000ull)
			{
				last_stand_down_ns.store(now_ns, std::memory_order_relaxed);
				U_LOG_W("depth reprojection standing down: %u layers (need exactly 1), serving straight",
				        layer_accum.layer_count);
			}
		}
		std::array<xrt_pose, 2> poses;
		const auto extent = images[0].image.info().extent;
		std::tie(poses, src_fov, src_rect) = squasher.do_layers(
		        vk.device,
		        cmd,
		        slot,
		        session.get_hmd(),
		        pacer.get_frame_duration(),
		        frame.rendering,
		        layer_accum,
		        xrt_rect{.extent{.w = int(extent.width), .h = int(extent.height)}});

		src = squasher.get_views();

		for (int view = 0; view < 2; ++view)
		{
			view_info.pose[view] = xrt_cast(poses[view]);
			view_info.fov[view] = xrt_cast(src_fov[view]);
			// Squashed canvas sizes, not one app frame: the GUI marks
			// these with the layer count instead of traffic lights.
			view_info.app_w[view] = static_cast<uint16_t>(src_rect[view].extent.w);
			view_info.app_h[view] = static_cast<uint16_t>(src_rect[view].extent.h);
		}
		view_info.app_layers = static_cast<uint8_t>(layer_accum.layer_count);

		image_barriers.push_back(
		        vk::ImageMemoryBarrier2{
		                .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
		                .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
		                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
		                .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
		                .oldLayout = vk::ImageLayout::eGeneral,
		                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
		                .image = squasher.get_image(),
		                .subresourceRange = {
		                        .aspectMask = vk::ImageAspectFlagBits::eColor,
		                        .levelCount = 1,
		                        .layerCount = 2,
		                },
		        });
	}

	// NOTE: the warp block lives below (after q1) so the timestamp
	// queries bracket squash / warp / foveation in GPU order.

	// App-submitted sizes, on change only: what the game actually
	// rendered into its swapchains vs what we requested (render_eye).
	// The client mirrors these in the Diagnostics tab; the log is the
	// server-side record (no headset needed). Single-threaded commit
	// path: plain statics are safe here. Integer compare first:
	// std::format heap-allocates and this runs per commit.
	{
		const auto & req = session.get_info();
		static bool last_fast = false;
		static bool last_has_depth = false;
		static uint16_t last_w[2]{}, last_h[2]{};
		static uint16_t last_dw[2]{}, last_dh[2]{};
		static uint8_t last_layers = 0;
		static uint16_t last_rw = 0, last_rh = 0;
		bool same = last_fast == triage_fast_path
		        and last_has_depth == has_depth_src
		        and last_layers == view_info.app_layers
		        and last_rw == req.render_eye_width
		        and last_rh == req.render_eye_height
		        and last_w[0] == view_info.app_w[0] and last_h[0] == view_info.app_h[0]
		        and last_w[1] == view_info.app_w[1] and last_h[1] == view_info.app_h[1]
		        and last_dw[0] == view_info.app_depth_w[0] and last_dh[0] == view_info.app_depth_h[0]
		        and last_dw[1] == view_info.app_depth_w[1] and last_dh[1] == view_info.app_depth_h[1];
		if (not same)
		{
			last_fast = triage_fast_path;
			last_has_depth = has_depth_src;
			last_layers = view_info.app_layers;
			last_rw = req.render_eye_width;
			last_rh = req.render_eye_height;
			for (int view = 0; view < 2; ++view)
			{
				last_w[view] = view_info.app_w[view];
				last_h[view] = view_info.app_h[view];
				last_dw[view] = view_info.app_depth_w[view];
				last_dh[view] = view_info.app_depth_h[view];
			}
			std::string cur;
			if (triage_fast_path)
			{
				if (has_depth_src)
					cur = std::format("color L {}x{} R {}x{} depth L {}x{} R {}x{}, requested {}x{}",
					                  view_info.app_w[0], view_info.app_h[0],
					                  view_info.app_w[1], view_info.app_h[1],
					                  view_info.app_depth_w[0], view_info.app_depth_h[0],
					                  view_info.app_depth_w[1], view_info.app_depth_h[1],
					                  req.render_eye_width, req.render_eye_height);
				else
					cur = std::format("color L {}x{} R {}x{} no depth submitted, requested {}x{}",
					                  view_info.app_w[0], view_info.app_h[0],
					                  view_info.app_w[1], view_info.app_h[1],
					                  req.render_eye_width, req.render_eye_height);
			}
			else
			{
				cur = std::format("squashed {} layers, requested {}x{}",
				                  unsigned(view_info.app_layers),
				                  req.render_eye_width, req.render_eye_height);
			}
			U_LOG_I("app submitted %s", cur.c_str());
		}
	}

	image_barriers.push_back(
	        vk::ImageMemoryBarrier2{
	                // Fused warp writes the encoder image from the fragment
	                // stage (imageStore); straight foveate writes from compute.
	                // One barrier covers both.
	                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eFragmentShader,
	                .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
	                .oldLayout = vk::ImageLayout::eUndefined,
	                .newLayout = vk::ImageLayout::eGeneral,
	                .image = images[slot].image,
	                .subresourceRange = {
	                        .aspectMask = vk::ImageAspectFlagBits::eColor,
	                        .levelCount = 1,
	                        .layerCount = images[slot].image.info().arrayLayers,
	                },
	        });

	cmd.pipelineBarrier2({
	        .imageMemoryBarrierCount = uint32_t(image_barriers.size()),
	        .pImageMemoryBarriers = image_barriers.data(),
	});
	image_barriers.clear();

	cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *query_pool, 1);

	// Depth reprojection entry point (mesh warp): a single depth layer
	// warps from its own generation pose/images to the latest predicted
	// pose, at most once per commit. Position matters: this records
	// after q1 so the queries bracket squash / warp / foveation / pack
	// in GPU order. On a recorded warp the foveation call below reads
	// the warp output with the dst poses; otherwise the frame flows straight
	// unchanged.
	bool warped = false;
	// Whether the fused pre-gates (sizes, flip, rects) passed, hoisted
	// for the triage split below: gate failures are already counted as
	// size/config at their sites, so the terminal else counts only true
	// reproject() rejects as degenerate. Defaults false so any path
	// that never reaches the gates cannot pollute degenerate.
	bool fused_gates_passed = false;
	std::array<to_headset::foveation_parameter, 2> fused_params{};
	bool triage_time_warp = has_depth_src and depth_reprojection_enabled;
	uint64_t triage_warp_start_ns = triage_time_warp ? uint64_t(os_monotonic_get_ns()) : 0;
	if (has_depth_src and depth_reprojection_enabled)
	{
		// Both planes travel the same import chain, so they share one
		// row-order decision. Live evidence (v2): a hardcoded depth
		// flip here rendered warped frames vertically mirrored, so
		// this follows the color plane — do not "fix" per-plane.
		const bool flip_color = !flip_y;
		const bool flip_depth = !flip_y;

		// Latest predicted target: fresh tracker poses/FOV at this
		// tick's display time. get_view_poses returns head-relative eye
		// offsets plus the head-in-world relation (Monado device
		// contract): compose world-space targets here.
		xrt_space_relation head{};
		bool dst_ok = session.get_hmd().get_view_poses(
		        nullptr,
		        frame.rendering.predicted_display_time_ns,
		        XRT_VIEW_TYPE_STEREO,
		        2,
		        &head,
		        dst_fov.data(),
		        dst_pose.data()) == XRT_SUCCESS;
		triage_dst_ok = dst_ok;
		if (dst_ok)
		{
			for (int view = 0; view < 2; ++view)
			{
				xrt_relation_chain xrc{};
				xrt_space_relation rel = XRT_SPACE_RELATION_ZERO;
				m_relation_chain_push_pose_if_not_identity(&xrc, &dst_pose[view]);
				m_relation_chain_push_relation(&xrc, &head);
				m_relation_chain_resolve(&xrc, &rel);
				dst_pose[view] = rel.pose;
			}
			// Preset true: the per-eye loop below ANDs each result
			// in, so any single degenerate view serves the whole
			// frame straight (earlier views' scratch writes are
			// harmless — scratch only).
			//
			// Single solve feeding both wire tables and mesh density:
			// warp-target rects/frustums, GL-ordered. Consumed directly
			// below; no standalone foveate on warped frames.
			const auto warp_ext = reprojector.target_extent();
			const std::array<xrt_rect, 2> warp_rect_for_tables{
			        xrt_rect{.offset = {.w = 0, .h = 0}, .extent = {.w = int(warp_ext.width), .h = int(warp_ext.height)}},
			        xrt_rect{.offset = {.w = 0, .h = 0}, .extent = {.w = int(warp_ext.width), .h = int(warp_ext.height)}},
			};
			const auto warped_sample = foveation.begin_warped_frame(slot, warp_rect_for_tables, dst_fov);
			// Fused warp writes color direct to the encoder image and
			// depth to the foveated retained target. Sizes must match:
			// per-eye foveated == encoder per-eye, depth SBS == 2x
			// foveated, and app layer == warp target (tables spans are
			// warp-target texel units re-centered at the warped source;
			// 1:1 only when layer == target). Mismatch stands down to
			// straight loudly, never silently stretching.
			bool fused_ok = true;
			{
				const auto fused_ext = reprojector.fused_extent();
				const auto enc_ext = images[slot].image.info().extent;
				if (fused_ext.width != enc_ext.width or fused_ext.height != enc_ext.height)
				{
					static std::atomic<uint64_t> last_ns{0};
					uint64_t now_ns = uint64_t(os_monotonic_get_ns());
					if (now_ns - last_ns.load(std::memory_order_relaxed) > 5'000'000'000ull)
					{
						last_ns.store(now_ns, std::memory_order_relaxed);
						U_LOG_W("warp standing down to straight: fused %ux%u vs encoder %ux%u",
						        fused_ext.width, fused_ext.height, enc_ext.width, enc_ext.height);
					}
					// First failure wins: several size gates can trip on
					// one commit, but the commit stands down once.
					if (fused_ok)
						triage_straight_size.fetch_add(1, std::memory_order_relaxed);
					fused_ok = false;
				}
				if (settings[3].enabled)
				{
					const auto depth_ext = depth_images[0].image.info().extent;
					if (fused_ext.width * 2 != depth_ext.width or fused_ext.height != depth_ext.height)
					{
						static std::atomic<uint64_t> last_ns{0};
						uint64_t now_ns = uint64_t(os_monotonic_get_ns());
						if (now_ns - last_ns.load(std::memory_order_relaxed) > 5'000'000'000ull)
						{
							last_ns.store(now_ns, std::memory_order_relaxed);
							U_LOG_W("warp standing down to straight: fused per-eye %ux%u vs depth SBS %ux%u",
							        fused_ext.width, fused_ext.height, depth_ext.width, depth_ext.height);
						}
						if (fused_ok)
							triage_straight_size.fetch_add(1, std::memory_order_relaxed);
						fused_ok = false;
					}
				}
				for (int view = 0; view < 2 && fused_ok; ++view)
				{
					const int app_w = int(view_info.app_w[view]);
					const int app_h = int(view_info.app_h[view]);
					if (app_w != int(warp_ext.width) or app_h != int(warp_ext.height))
					{
						static std::atomic<uint64_t> last_ns{0};
						uint64_t now_ns = uint64_t(os_monotonic_get_ns());
						if (now_ns - last_ns.load(std::memory_order_relaxed) > 5'000'000'000ull)
						{
							last_ns.store(now_ns, std::memory_order_relaxed);
							U_LOG_W("warp standing down to straight: app %dx%d vs warp target %ux%u (eye %d)",
							        app_w, app_h, warp_ext.width, warp_ext.height, view);
						}
						triage_straight_size.fetch_add(1, std::memory_order_relaxed);
						fused_ok = false;
					}
				}
				// The fused fragment gathers absolute table spans
				// (flip_y=true baked upload, full-target rects) with no
				// per-layer rect/flip remap, so anything else must stand
				// down loudly instead of rendering misregistered.
				if (fused_ok and not flip_y)
				{
					static std::atomic<uint64_t> last_ns{0};
					uint64_t now_ns = uint64_t(os_monotonic_get_ns());
					if (now_ns - last_ns.load(std::memory_order_relaxed) > 5'000'000'000ull)
					{
						last_ns.store(now_ns, std::memory_order_relaxed);
						U_LOG_W("warp standing down to straight: layer flip_y=false, fused needs GL-ordered");
					}
					triage_straight_config.fetch_add(1, std::memory_order_relaxed);
					fused_ok = false;
				}
				auto nrect_full = [](const std::array<float, 4> & r) {
					return std::abs(r[0]) < 1e-5f and std::abs(r[1]) < 1e-5f and
					       std::abs(r[2] - 1.0f) < 1e-5f and std::abs(r[3] - 1.0f) < 1e-5f;
				};
				for (int view = 0; view < 2 && fused_ok; ++view)
				{
					if (not nrect_full(src_color_nrect[view]) or
					    (has_depth_src and not nrect_full(src_depth_nrect[view])))
					{
						static std::atomic<uint64_t> last_ns{0};
						uint64_t now_ns = uint64_t(os_monotonic_get_ns());
						if (now_ns - last_ns.load(std::memory_order_relaxed) > 5'000'000'000ull)
						{
							last_ns.store(now_ns, std::memory_order_relaxed);
							U_LOG_W("warp standing down to straight: non-full norm_rect (eye %d)", view);
						}
						triage_straight_config.fetch_add(1, std::memory_order_relaxed);
						fused_ok = false;
					}
				}
			}
			fused_gates_passed = fused_ok;
			warped = false;
			if (fused_ok)
			{
				bool ok = true;
				for (int view = 0; view < 2 && ok; ++view)
				{
					const std::array<float, 2> ab_x{warped_sample.ab_x[view][0], warped_sample.ab_x[view][1]};
					const std::array<float, 2> ab_y{warped_sample.ab_y[view][0], warped_sample.ab_y[view][1]};
					ok = reprojector.reproject_fused(
					        vk.device,
					        cmd,
					        slot,
					        view,
					        src[view],
					        src_depth[view],
					        src_color_nrect[view],
					        src_depth_nrect[view],
					        flip_color,
					        flip_depth,
					        src_pose[view],
					        src_fov[view],
					        src_near_z[view],
					        src_far_z[view],
					        dst_pose[view],
					        dst_fov[view],
					        warped_sample.density_centers[view],
					        ab_x,
					        ab_y,
					        foveation.tables_buffer(slot),
					        images[slot].view_y,
					        images[slot].view_cbcr,
					        view_info.alpha ? int(reprojector.fused_extent().width / 2) : 0);
				}
				if (ok)
				{
					warped = true;
					fused_params = warped_sample.params;
				}
				else
				{
					static std::atomic<uint64_t> last_ns{0};
					uint64_t now_ns = uint64_t(os_monotonic_get_ns());
					if (now_ns - last_ns.load(std::memory_order_relaxed) > 5'000'000'000ull)
					{
						last_ns.store(now_ns, std::memory_order_relaxed);
						U_LOG_W("fused warp degenerate view, standing down to straight");
					}
					warped = false;
				}
			}
		}
	}
	// Remember for the encoder size triage (present path below).
	images[slot].warped_frame = warped;
	if (triage_time_warp)
	{
		uint64_t triage_warp_ns = uint64_t(os_monotonic_get_ns()) - triage_warp_start_ns;
		triage_warp_ns_sum.fetch_add(triage_warp_ns, std::memory_order_relaxed);
		triage_warp_samples.fetch_add(1, std::memory_order_relaxed);
		if (triage_warp_ns > triage_warp_ns_max.load(std::memory_order_relaxed))
			triage_warp_ns_max.store(triage_warp_ns, std::memory_order_relaxed);
	}
	if (warped)
		triage_warped.fetch_add(1, std::memory_order_relaxed);
	else
	{
		triage_straight.fetch_add(1, std::memory_order_relaxed);
		if (not has_depth_src)
		{
			if (triage_fast_path)
				triage_straight_no_depth.fetch_add(1, std::memory_order_relaxed);
			else
			{
				triage_straight_multilayer.fetch_add(1, std::memory_order_relaxed);
				if (triage_squash_has_depth)
					triage_straight_multilayer_depth.fetch_add(1, std::memory_order_relaxed);
			}
		}
		else if (not depth_reprojection_enabled)
			triage_straight_disabled.fetch_add(1, std::memory_order_relaxed);
		else if (not triage_dst_ok)
			triage_straight_predict.fetch_add(1, std::memory_order_relaxed);
		else if (not fused_gates_passed)
		{
			// Pre-gate stand-down (sizes, flip, rects): already counted
			// as size/config at the gate sites above. Degenerate below
			// is now only true reproject() rejects.
		}
		else
			triage_straight_degenerate.fetch_add(1, std::memory_order_relaxed);
	}

	if (session.get_info().eye_gaze)
	{
		auto now = os_monotonic_get_ns();
		session.add_tracking_request(device_id::EYE_GAZE, frame.rendering.desired_present_time_ns, now, now);
	}
	cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *query_pool, 2);

	if (warped)
	{
		// The fused warp already wrote foveated color direct (and
		// uploaded the tables pre-warp), so it skips standalone
		// foveate and reuses the single-solve params for the wire.
		for (int view = 0; view < 2; ++view)
		{
			view_info.pose[view] = xrt_cast(dst_pose[view]);
			view_info.fov[view] = xrt_cast(dst_fov[view]);
		}
		view_info.foveation = fused_params;
	}
	else
	{
		view_info.foveation = foveation.foveate(
		        vk.device,
		        cmd,
		        slot,
		        images[slot].view_y,
		        images[slot].view_cbcr,
		        flip_y,
		        src,
		        src_rect,
		        src_fov,
		        view_info.alpha);
	}
	cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *query_pool, 3);

	// Virtual-depth pack (stream 3): per-texel 1:1 from the foveated
	// retained depth (same variable rate as color). Linearise +
	// quantize 2mm/LSB into the SBS staging image (layer 3). Runs only
	// on warped frames with valid near/far; otherwise
	// images[slot].has_depth stays false and the worker never touches
	// the depth encoder (strict pairing: no stale virtual depth on
	// the client).
	images[slot].has_depth = false;
	if (warped and settings[3].enabled)
	{
		auto & depth = depth_images[slot];

		// Same shape as the color top-of-commit barrier: contents are
		// fully overwritten every packed frame (Y + CbCr both by the
		// pack dispatch below), so Undefined discards and
		// no first-use tracking is needed. Single eColor barrier (both
		// planes): dst covers the compute pack.
		std::array depth_pre{
		        vk::ImageMemoryBarrier2{
		                .srcStageMask = vk::PipelineStageFlagBits2::eTopOfPipe,
		                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
		                .dstAccessMask = vk::AccessFlagBits2::eShaderWrite,
		                .oldLayout = vk::ImageLayout::eUndefined,
		                .newLayout = vk::ImageLayout::eGeneral,
		                .image = depth.image,
		                .subresourceRange = {
		                        .aspectMask = vk::ImageAspectFlagBits::eColor,
		                        .levelCount = 1,
		                        .baseArrayLayer = 3,
		                        .layerCount = 1,
		                },
		        },
		};
		cmd.pipelineBarrier2({
		        .imageMemoryBarrierCount = depth_pre.size(),
		        .pImageMemoryBarriers = depth_pre.data(),
		});

		// Neutral chroma used to ride a clearColorImage here, but that
		// call is illegal on YCbCr-conversion planes
		// (VUID-02498 aspect, VUID-01545 format — the driver silently
		// dropped it, leaving Plane 1 zero-filled and lifting every
		// decoded pixel by +335 codes under 709-full). The pack
		// dispatch writes neutral 0.5 through the out_cbcr view instead.

		// Per-texel 1:1 from the fused retained depth (same variable
		// rate as color by construction), no tables gather.
		bool packed = false;
		{
			const auto fused_depth_views = reprojector.get_fused_depth_views(slot);
			// 1:1 correspondence: fused per-eye must match depth-out
			// per-eye, else the SBS halves would silently stretch.
			const auto fused_ext = reprojector.fused_extent();
			const auto depth_sbs = vk::Extent2D{depth_images[0].image.info().extent.width, depth_images[0].image.info().extent.height};
			if (fused_ext.width * 2 != depth_sbs.width or fused_ext.height != depth_sbs.height)
			{
				static std::atomic<uint64_t> last_ns{0};
				uint64_t now_ns = uint64_t(os_monotonic_get_ns());
				if (now_ns - last_ns.load(std::memory_order_relaxed) > 5'000'000'000ull)
				{
					last_ns.store(now_ns, std::memory_order_relaxed);
					U_LOG_W("pack standing down: fused per-eye %ux%u vs depth SBS %ux%u",
					        fused_ext.width, fused_ext.height, depth_sbs.width, depth_sbs.height);
				}
				triage_pack_standdown.fetch_add(1, std::memory_order_relaxed);
			}
			else
			{
				packed = packer.pack_fused(
				        vk.device,
				        cmd,
				        slot,
				        fused_depth_views[0],
				        fused_depth_views[1],
				        src_near_z[0],
				        src_far_z[0],
				        src_near_z[1],
				        src_far_z[1],
				        *depth.out_y,
				        *depth.out_cbcr,
				        depth_sbs);
			}
		}
		if (packed)
		{
			auto & depth_enc = encoders[3];
			// Mirrors the color encoder handoff: single eColor barrier
			// over the layer the backend reads, so the release range
			// matches the backend acquire's eColor range. src covers
			// the pack's storage writes (Y + CbCr planes).
			if (depth_enc->need_transfer or depth_enc->target_queue == vk.queue.family_index)
			{
				std::array depth_post{
				        vk::ImageMemoryBarrier2{
				                .srcStageMask = vk::PipelineStageFlagBits2KHR::eComputeShader,
				                .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
				                .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
				                .dstAccessMask = vk::AccessFlagBits2::eMemoryRead,
				                .oldLayout = vk::ImageLayout::eGeneral,
				                .newLayout = depth_enc->target_layout,
				                .srcQueueFamilyIndex = vk.queue.family_index,
				                .dstQueueFamilyIndex = depth_enc->target_queue,
				                .image = depth.image,
				                .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
				                                     .baseMipLevel = 0,
				                                     .levelCount = 1,
				                                     .baseArrayLayer = 3,
				                                     .layerCount = 1},
				        },
				};
				cmd.pipelineBarrier2({
				        .imageMemoryBarrierCount = depth_post.size(),
				        .pImageMemoryBarriers = depth_post.data(),
				});
			}
			images[slot].has_depth = true;
		}
	}
	// Carried on the color frame's view_info (and the depth frame's):
	// lets the client tell "no depth by design" from "depth expected
	// but missing" (wire loss or pairing miss). Set after the pack
	// block above, before the encoder handoff below.
	images[slot].view_info.depth_expected = images[slot].has_depth;

	for (auto & encoder: encoders)
	{
		if (not encoder)
			continue; // depth backend skipped when settings[3] disabled
		if (encoder->stream_idx == 2 and not view_info.alpha)
			continue;
		if (encoder->stream_idx == 3)
			continue; // virtual depth: separate image, wired in depth commit
		else if (encoder->need_transfer or encoder->target_queue == vk.queue.family_index)
		{
			image_barriers.push_back(
			        vk::ImageMemoryBarrier2{
			                // Fused warp writes from fragment, straight
			                // foveate from compute: cover both producers.
			                .srcStageMask = vk::PipelineStageFlagBits2KHR::eComputeShader | vk::PipelineStageFlagBits2::eFragmentShader,
			                .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
			                .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
			                .dstAccessMask = vk::AccessFlagBits2::eMemoryRead,
			                // For a queue-family ownership transfer in EXCLUSIVE
			                // sharing mode, the release barrier's old/new layout
			                // must match the encoder-side acquire. newLayout is
			                // the encoder's target_layout; per the VkImageMemoryBarrier2
			                // spec the layout transition is executed exactly once
			                // between the queues, so this single QFOT barrier covers
			                // both the queue-family transfer and the layout
			                // transition the encoder needs.
			                .oldLayout = vk::ImageLayout::eGeneral,
			                .newLayout = encoder->target_layout,
			                .srcQueueFamilyIndex = vk.queue.family_index,
			                .dstQueueFamilyIndex = encoder->target_queue,
			                .image = images[slot].image,
			                .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
			                                     .baseMipLevel = 0,
			                                     .levelCount = 1,
			                                     .baseArrayLayer = encoder->stream_idx,
			                                     .layerCount = 1},
			        });
		}
	}

	cmd.pipelineBarrier2({
	        .imageMemoryBarrierCount = uint32_t(image_barriers.size()),
	        .pImageMemoryBarriers = image_barriers.data(),
	});
	cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *query_pool, 4);

	cmd.end();

	const vk::SemaphoreSubmitInfo sem_info{
	        .semaphore = *sem,
	        .value = ++sem_value,
	        // Fused warp writes color from the fragment stage; the
	        // encoder wait must order after both fragment and compute
	        // writes (signal scope, not just in-CB barriers).
	        .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
	};

	{
		vk::CommandBufferSubmitInfo cmd_info{
		        .commandBuffer = cmd,
		};
		std::unique_lock lock{vk.queue.mutex};
		vk.device.resetFences(*slot_fences[slot]);
		vk.queue.queue.submit2(vk::SubmitInfo2{
		        .commandBufferInfoCount = 1,
		        .pCommandBufferInfos = &cmd_info,
		        .signalSemaphoreInfoCount = 1,
		        .pSignalSemaphoreInfos = &sem_info,
		},
		*slot_fences[slot]);
	}
	query_armed[slot] = true;

	pacer.mark_timing_point(COMP_TARGET_TIMING_POINT_SUBMIT_END, frame.rendering.id, os_monotonic_get_ns());
	auto info = pacer.present_to_info(frame.rendering.desired_present_time_ns);

	// Frame-ID sanity: the IDR wait-timeout (100 frames) can only fire
	// while this advances. A stall here would make IDR suppression
	// infinite-silent — count it so that theory stays falsifiable.
	{
		uint64_t prev_fid = triage_last_frame_id.exchange(info.frame_id, std::memory_order_relaxed);
		if (prev_fid != 0 and info.frame_id <= prev_fid)
			triage_fid_stall.fetch_add(1, std::memory_order_relaxed);
	}

	for (auto & encoder: encoders)
	{
		if (not encoder)
			continue; // depth backend skipped when settings[3] disabled
		if (encoder->stream_idx == 2 and not view_info.alpha)
			continue;
		auto count_present = [&](video_encoder::present_outcome outcome) {
			switch (outcome)
			{
				case video_encoder::present_outcome::presented:
					triage_presented[encoder->stream_idx].fetch_add(1, std::memory_order_relaxed);
					break;
				case video_encoder::present_outcome::skipped_idr:
					triage_skipped_idr[encoder->stream_idx].fetch_add(1, std::memory_order_relaxed);
					break;
				case video_encoder::present_outcome::skipped_busy:
					triage_skipped_busy[encoder->stream_idx].fetch_add(1, std::memory_order_relaxed);
					break;
			}
		};
		// Non-blocking handoff, fully partitioned per stream: presented
		// vs IDR-wait vs backpressure. A throw must not strand image
		// slot either: count the drop and continue, the worker still
		// recycles the image.
		// Depth (stream 3) presents from its own staging image, only when
		// this frame was packed (strict pairing: no depth, no present).
		// A disabled depth stream never presents.
		if (encoder->stream_idx == 3)
		{
			if (not settings[3].enabled or not images[slot].has_depth)
				continue;
			try
			{
				count_present(encoder->present_image(depth_images[slot].image, sem_info, info.frame_id));
			}
			catch (std::exception & e)
			{
				U_LOG_W("present error: %s", e.what());
				triage_drop_present.fetch_add(1, std::memory_order_relaxed);
			}
			continue;
		}
		try
		{
			count_present(encoder->present_image(images[slot].image, sem_info, info.frame_id));
		}
		catch (std::exception & e)
		{
			U_LOG_W("present error: %s", e.what());
			triage_drop_present.fetch_add(1, std::memory_order_relaxed);
		}
	}

	auto j = encode_request.exchange(slot);
	encode_request.notify_all();
	assert(j == -1);

#ifdef XRT_FEATURE_RENDERDOC
	if (auto r = renderdoc())
		r->EndFrameCapture(NULL, NULL);
#endif

	comp_frame_clear_locked(&frame.rendering);

	// Decoupled: no GPU-progress waits on the commit thread. This slot is
	// owned until image slot recycles; the per-slot submit fence
	// (polled, never waited, at acquire) is what proves the prior
	// submit retired — the encoder semaphore/fifo chain alone does not
	// cover all-skip frames. Queries read lazily at the next acquire,
	// and overload sheds via drop_busy/drop_acquire/drop_present — so
	// nothing here needs completion. A slow GPU delays this frame's
	// encode, never the next tick. (Garbage collection below needs no
	// completion either: it only pops the app-governed destroy stack.)

	// Now is a good point to garbage collect.
	comp_swapchain_shared_garbage_collect(&cscs);

	return XRT_SUCCESS;
}

xrt_result_t compositor::get_display_refresh_rate(float * hz)
{
	auto settings = session.get_settings();
	// there should not be rounding errors, hz must be one of the available refresh rates
	*hz = frame_rate * settings->fps_divider;
	assert(std::ranges::contains(session.get_info().available_refresh_rates, *hz));
	return XRT_SUCCESS;
}

xrt_result_t compositor::request_display_refresh_rate(float hz)
{
	requested_refresh_rate = hz;
	U_LOG_I("request refresh rate: %fHz", hz);
	if (hz > 0)
	{
		try
		{
			session.send_control(to_headset::refresh_rate_change{.hz = hz});
		}
		catch (std::exception & e)
		{
			U_LOG_W("refresh rate change failed: %s", e.what());
		}
	}
	return XRT_SUCCESS;
}

xrt_result_t compositor::get_view_config(
        xrt_compositor_native * self,
        xrt_view_type view_type,
        xrt_view_config * out_view_config)
{
	const auto & session = reinterpret_cast<compositor *>(self)->session;
	const auto extent = render_extent(session.get_info());
	switch (view_type)
	{
		case XRT_VIEW_TYPE_MONO:
			return XRT_ERROR_UNSUPPORTED_VIEW_TYPE;
		case XRT_VIEW_TYPE_STEREO:
			*out_view_config = {
			        .view_type = XRT_VIEW_TYPE_STEREO,
			        .view_count = 2,
			        .views = {}};
			for (auto & view: std::span(out_view_config->views, out_view_config->view_count))
			{
				view = {
				        .recommended = {
				                .width_pixels = extent.width,
				                .height_pixels = extent.height,
				                .sample_count = 1,
				        },
				        .max = {
				                .width_pixels = extent.width * 2u,
				                .height_pixels = extent.height * 2u,
				                .sample_count = 1,
				        },
				};
			}
			return XRT_SUCCESS;
		case XRT_VIEW_TYPE_QUAD:
			return XRT_ERROR_UNSUPPORTED_VIEW_TYPE;
	}
	return XRT_ERROR_UNSUPPORTED_VIEW_TYPE;
}

int compositor::acquire_image()
{
	for (auto [i, image]: std::ranges::enumerate_view(images))
	{
		if (not image.busy.exchange(true))
			return i;
	}
	return -1;
}

void compositor::encoder_work(std::stop_token tok)
{
	while (not tok.stop_requested())
	{
		auto req = encode_request.exchange(-1);
		if (req < 0)
		{
			encode_request.wait(req);
			wivrn::trace::cpu_instant(wivrn::trace::cpu_track::compositor, "encoder_work wake", 0, 0);
			continue;
		}

		assert(req < images.size());
		auto & image = images[req];

		wivrn::trace::scope trace_iter(wivrn::trace::cpu_track::compositor, 0, image.frame_index, "encoder_work iter");

		// Per-encoder errors: one encoder throwing must not stall the
		// others' encode_slot while their present_slot already advanced
		// (that would reuse a backend slot still in flight). image.busy
		// still clears below in all cases.
		for (auto & encoder: encoders)
		{
			if (not encoder)
				continue; // depth backend skipped when settings[3] disabled
			// Depth (stream 3) encodes from its own staging image, only
			// when this frame was packed (has_depth doubles as
			// "present was attempted": the encode consumes the
			// presented/skipped slot in lockstep, like color). A
			// disabled depth stream never encodes.
			if (encoder->stream_idx == 3)
			{
				if (not settings[3].enabled or not image.has_depth)
					continue;
				try
				{
					encoder->note_frame_kind(image.frame_index, image.warped_frame);
					encoder->encode(session, image.view_info, image.frame_index);
				}
				catch (std::exception & e)
				{
					U_LOG_W("encode error: %s", e.what());
				}
				continue;
			}
			if (encoder->stream_idx < 2 or image.view_info.alpha)
			{
				try
				{
					encoder->note_frame_kind(image.frame_index, image.warped_frame);
					encoder->encode(session, image.view_info, image.frame_index);
				}
				catch (std::exception & e)
				{
					U_LOG_W("encode error: %s", e.what());
				}
			}
		}
		image.busy = false;
	}
}

void compositor::send_video_stream_description()

{
	to_headset::video_stream_description desc{
	        .width = uint16_t(images[0].image.info().extent.width),
	        .height = uint16_t(images[0].image.info().extent.height),
	        // Advertised even when the depth stream is disabled (the
	        // client sizes an idle decoder); a disabled stream simply
	        // never sends frames, and depth_expected stays false.
	        .depth_width = settings[3].width,
	        .depth_height = settings[3].height,
	        .frame_rate = settings[0].fps,
	};
	get_display_refresh_rate(&desc.refresh_rate);
	static_assert(std::tuple_size_v<decltype(settings)> == std::tuple_size_v<decltype(desc.codec)>);
	std::ranges::transform(settings, desc.codec.begin(), &encoder_settings::codec);
	session.send_control(std::move(desc));
}

compositor::compositor(wivrn_session & session) :
        comp_base{
                .base = {
                        .base = {
                                .info{},
                                .begin_session = method_pointer<&compositor::begin_session>,
                                .end_session = method_pointer<&compositor::end_session>,
                                .predict_frame = method_pointer<&compositor::predict_frame>,
                                .mark_frame = method_pointer<&compositor::mark_frame>,
                                .begin_frame = method_pointer<&compositor::begin_frame>,
                                .discard_frame = method_pointer<&compositor::discard_frame>,
                                .layer_commit = method_pointer<&compositor::layer_commit>,
                                .get_display_refresh_rate = method_pointer<&compositor::get_display_refresh_rate>,
                                .request_display_refresh_rate = method_pointer<&compositor::request_display_refresh_rate>,
                                .destroy = method_pointer<&compositor::destroy>,
                        },
                },
        },
        log_level(debug_get_log_option_log()),
        session(session),
        settings(get_encoder_settings(vk, session)),
        images{make_images(vk, settings)},
        sem{make_semaphore(vk)},
        frame_rate(settings[0].fps),
        pacer(U_TIME_1S_IN_NS / frame_rate),
        squasher(vk, render_extent(session.get_info())),
        foveation(vk, images[0].image.info().extent),
        reprojector(
                vk,
                warp_extent(session.get_info()),
                vk::Extent2D{images[0].image.info().extent.width, images[0].image.info().extent.height},
                cached_reprojection_switches().source_reverse_z,
                cached_reprojection_switches().enabled),
        packer(vk),
        depth_reprojection_enabled(cached_reprojection_switches().enabled)
        // depth_images left default-constructed (empty) here and filled
        // below only when settings[3].enabled: no Vulkan depth staging
        // when the depth stream is disabled. All depth paths are guarded
        // by settings[3].enabled; advertisement uses settings[3]
        // width/height only, so idle sizing still works.
{
	// Depth staging (stream 3) only when enabled: skip the Vulkan image
	// allocation entirely when the depth stream is disabled.
	if (settings[3].enabled)
		depth_images = make_depth_images(vk, settings[3]);
	// Per-slot frame context: one pool+buffer+query pool+fence per
	// compositor image, so the commit for images[slot] only ever resets
	// and records its own slot while the other slot may still execute.
	for (size_t slot = 0; slot < num_frame_slots; ++slot)
	{
		cmd_pools[slot] = vk::raii::CommandPool(
		        vk.device,
		        vk::CommandPoolCreateInfo{
		                .flags = vk::CommandPoolCreateFlagBits::eTransient,
		                .queueFamilyIndex = vk.queue.family_index,
		        });
		vk.name(cmd_pools[slot], std::format("compositor command pool {}", slot));
		cmds[slot] = std::move(vk.device.allocateCommandBuffers(
		        {.commandPool = *cmd_pools[slot], .commandBufferCount = 1})[0]);
		query_pools[slot] = vk::raii::QueryPool(
		        vk.device,
		        vk::QueryPoolCreateInfo{
		                .queryType = vk::QueryType::eTimestamp,
		                // q0 top, q1 post-squash, q2 post-warp, q3
		                // post-foveation, q4 submit tail (pack + barriers).
		                .queryCount = 5,
		        });
		vk.name(query_pools[slot], std::format("compositor query pool {}", slot));
		slot_fences[slot] = vk::raii::Fence(
		        vk.device,
		        vk::FenceCreateInfo{
		                .flags = vk::FenceCreateFlagBits::eSignaled,
		        });
		vk.name(slot_fences[slot], std::format("compositor submit fence {}", slot));
	}
	comp_base * c_base = this;
	// Ensure we can safely cast pointers
	assert(intptr_t(&base) == intptr_t(this));
	auto res = vk_init_from_given(
	        &c_base->vk,
	        (PFN_vkGetInstanceProcAddr)vk.instance.getProcAddr("vkGetInstanceProcAddr"),
	        *vk.instance,
	        *vk.physical_device,
	        *vk.device,
	        vk.queue.family_index,
	        0,
	        vk.has_device_ext(VK_KHR_EXTERNAL_FENCE_FD_EXTENSION_NAME),
	        vk.has_device_ext(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME),
	        std::get<vk::PhysicalDeviceVulkan12Features>(vk.feat).timelineSemaphore,
	        true, // in Vulkan 1.2
	        vk.has_instance_ext(VK_EXT_DEBUG_UTILS_EXTENSION_NAME),
	        log_level);
	vk::detail::resultCheck(vk::Result(res), "vk_init_from_given");

	c_base->vk.version = vk_bundle::api_version;
	// vk_init_from_given can't enable calibrated timestamps; do it here.
#ifdef VK_EXT_calibrated_timestamps
	c_base->vk.has_EXT_calibrated_timestamps = vk.has_device_ext(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
#endif

	// Share monado's vk_bundle so gpu_timestamp_pool reuses its calibration cache.
	wivrn::trace::set_calibration_source(&c_base->vk);

	// vk_init_from_given assumes a graphics queue was provided
	c_base->vk.graphics_queue = nullptr;

	// Monado submits to the main queue from IPC client threads under
	// main_queue->mutex: our own submissions must take the same lock.
	vk::detail::resultCheck(vk::Result(vk_init_mutex(&c_base->vk)), "vk_init_mutex");
	if (c_base->vk.main_queue)
		vk.queue.mutex.share(c_base->vk.main_queue->mutex.mutex);

	{
		comp_vulkan_formats formats{};
		comp_vulkan_formats_check(&c_base->vk, &formats);
		comp_vulkan_formats_copy_to_info(&formats, &base.base.info);
		comp_vulkan_formats_log(log_level, &formats);
	}

	comp_base_init(this);

	// Tie the lifetimes of swapchains to Vulkan.
	xrt_result_t xret = comp_swapchain_shared_init(&cscs, &c_base->vk);
	if (xret != XRT_SUCCESS)
		throw std::runtime_error("comp_swapchain_shared_init failed");

	print_encoders(settings);
	for (auto [i, s]: std::ranges::enumerate_view(settings))
	{
		// Skip the depth backend when disabled: no encoder instance,
		// encoders[3] stays nullptr. print_encoders above still marks
		// it (disabled) from settings, and the bitrate-zero reclaim in
		// get_encoder_settings is untouched.
		if (i == 3 and not this->settings[3].enabled)
		{
			encoders[i] = nullptr;
			continue;
		}
		encoders[i] = video_encoder::create(vk, s, i);
	}
	send_video_stream_description();

	u_var_add_root(this, "Compositor", false);
	u_var_add_f32_timing(this, &squasher_times.var, "layers processing");
	u_var_add_f32_timing(this, &foveation_times.var, "foveation");
	u_var_add_f32_timing(this, &warp_times.var, "warp");
	u_var_add_f32_timing(this, &pack_times.var, "pack");
	U_LOG_I("depth reprojection %s (source-reverse-z %s)",
	        depth_reprojection_enabled ? "enabled" : "disabled",
	        cached_reprojection_switches().source_reverse_z ? "true" : "false");

	// Start the thread after everything is initialized
	encoder_thread = std::jthread{[&](std::stop_token t) { encoder_work(t); }};
}

compositor::~compositor()
{
	u_var_remove_root(this);
	encoder_thread.request_stop();
	encode_request = -2;
	encode_request.notify_all();
	comp_base * c_base = this;
	comp_swapchain_shared_garbage_collect(&cscs);
	comp_swapchain_shared_destroy(&cscs, &c_base->vk);
	comp_base_fini(this);
}

xrt_system_compositor_info compositor::sys_info() const
{
	const auto & info = session.get_info();
	auto [prop, dev_id] = vk.physical_device.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceIDProperties>();
	xrt_system_compositor_info res{
	        .view_type_count = 1,
	        .view_types = {
	                XRT_VIEW_TYPE_STEREO,
	        },
	        .max_layers = squasher.max_layers(prop.properties),
	        .supported_blend_modes = {
	                XRT_BLEND_MODE_OPAQUE,
	                XRT_BLEND_MODE_ALPHA_BLEND,
	        },
	        .supported_blend_mode_count = uint8_t(1 + info.passthrough),
	        .refresh_rate_count = std::min<uint32_t>(info.available_refresh_rates.size(), std::size(res.refresh_rates_hz)),
	        .supports_fov_mutable = true,
	};

	std::ranges::copy(dev_id.deviceUUID, res.compositor_vk_deviceUUID.data);
	std::ranges::copy(dev_id.deviceUUID, res.client_vk_deviceUUID.data);
	std::ranges::copy(std::span(info.available_refresh_rates).subspan(0, res.refresh_rate_count), res.refresh_rates_hz);
	return res;
}

void compositor::set_bitrate(uint32_t bitrate)
{
	for (auto & encoder: encoders)
	{
		if (not encoder)
			continue; // depth backend skipped when disabled
		encoder->set_bitrate(bitrate);
	}
}

void compositor::set_framerate(float hz)
{
	if (frame_rate.exchange(hz) == hz)
		return;
	U_LOG_IFL_D(log_level, "Framerate change from %.0f to %.0f", frame_rate.load(), hz);
	pacer.set_frame_duration(U_TIME_1S_IN_NS / hz);
	for (auto & encoder: encoders)
	{
		if (not encoder)
			continue; // depth backend skipped when disabled
		encoder->set_framerate(hz);
	}
}

void compositor::update_tracking(const from_headset::tracking & tracking)
{
	foveation.update_tracking(tracking);
}

void compositor::update_foveation_center_override(const from_headset::override_foveation_center & center)
{
	foveation.update_foveation_center_override(center);
}

void compositor::resume()
{
	for (auto & encoder: encoders)
	{
		if (not encoder)
			continue; // depth backend skipped when disabled
		encoder->reset();
	}
	send_video_stream_description();
}

void compositor::on_feedback(const from_headset::feedback & feedback, const clock_offset & o)
{
	uint8_t stream = feedback.stream_index;
	if (stream >= encoders.size() or not encoders[stream])
		return; // disabled depth stream has no backend
	encoders[stream]->on_feedback(feedback);
	if (not o)
		return;
	pacer.on_feedback(feedback, o);
}

} // namespace wivrn
