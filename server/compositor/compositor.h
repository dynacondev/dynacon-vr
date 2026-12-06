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

#pragma once

#include "util/comp_base.h"
#include "util/u_logging.h"

#include "encoder/encoder_settings.h"
#include "depth_packer.h"
#include "depth_reprojector.h"
#include "foveation.h"
#include "layer_squasher.h"
#include "pacer.h"
#include "utils/wivrn_vk_bundle.h"

#include "main/comp_compositor.h"

#include <array>
#include <atomic>
#include <memory>
#include <thread>

namespace wivrn
{

class wivrn_session;
class video_encoder;

class compositor : public comp_base
{
public:
	struct image
	{
		std::atomic<bool> busy = false;
		image_allocation image;
		vk::raii::ImageView view_y;
		vk::raii::ImageView view_cbcr;
		to_headset::video_stream_data_shard::view_info_t view_info{};
		uint64_t frame_index;
		// Set at commit for the encoder size triage (warped content
		// defeats inter-frame prediction differently than repeats).
		bool warped_frame = false;
		// Fused warp+foveate path (color direct to encoder, depth to
		// the foveated retained target): skips standalone foveate and
		// uses the simplified pack. Plain warped frames keep the
		// warp→foveate→pack chain.
		bool fused_frame = false;
		bool has_fused = false;
		// Set when the depth pack + present was attempted for this frame
		// (warped with valid near/far): the worker must call the depth
		// encoder even on present skips (skip bookkeeping is per-encoder).
		bool has_depth = false;
	};

	// Virtual-depth staging for stream 3: foveated SBS YCbCr at
	// color-equivalent per-eye size, depth in layer 3 (so encoder
	// backends keep indexing baseArrayLayer 3). Paired 1:1 with the
	// color slots above (shared busy lifetime).
	struct depth_image
	{
		image_allocation image;
		// 2D views on layer 3: pack target (Y) + neutral-chroma store (CbCr).
		vk::raii::ImageView out_y = nullptr;
		vk::raii::ImageView out_cbcr = nullptr;
	};

private:
	struct timings
	{
		std::array<float, 50> values{};
		int index = 0;
		u_var_timing var{
		        .values = {
		                .data = values.data(),
		                .index_ptr = &index,
		                .length = int(values.size()),
		        },
		        .range = 1000,
		        .dynamic_rescale = true,
		        .unit = "µs",
		};

		void add(float us);
	};

	const u_logging_level log_level;
	timings squasher_times;
	timings foveation_times;
	timings warp_times;
	timings pack_times;
	float warp_gpu_window_max_us = 0;
	// Throttled perf-triage window accumulators (commit thread only:
	// written in the lazy query poll, drained in the 5 s triage log).
	// warp_* cover the warp draws (warped submits only); foveate_* the
	// foveation dispatch (every submit); pack_* the depth pack +
	// encoder-barrier tail (warped submits only); stats_* the per-eye
	// pipeline statistics (warped submits only).
	double warp_gpu_window_sum_us = 0;
	uint64_t warp_gpu_window_samples = 0;
	double foveate_gpu_window_sum_us = 0;
	float foveate_gpu_window_max_us = 0;
	uint64_t foveate_gpu_window_samples = 0;
	double pack_gpu_window_sum_us = 0;
	float pack_gpu_window_max_us = 0;
	uint64_t pack_gpu_window_samples = 0;
	uint64_t stats_vs_sum = 0;
	uint64_t stats_iaprim_sum = 0;
	uint64_t stats_clip_sum = 0;
	uint64_t stats_fs_sum = 0;
	uint64_t stats_window_samples = 0;
	uint64_t stats_miss_window = 0;
	wivrn_session & session;
	vk_bundle vk;
	static constexpr size_t num_frame_slots = 2;
	std::array<vk::raii::CommandPool, num_frame_slots> cmd_pools{nullptr, nullptr};
	std::array<vk::raii::QueryPool, num_frame_slots> query_pools{nullptr, nullptr};
	// Set once the slot's first submit has recorded timestamps: avoids
	// counting a poll-miss on a pool that was never written.
	std::array<bool, num_frame_slots> query_armed = {};

	std::array<encoder_settings, 4> settings;

	std::array<image, num_frame_slots> images;
	std::array<vk::raii::CommandBuffer, num_frame_slots> cmds{nullptr, nullptr};
	// Per-slot submit fence (created signalled): the worker clears
	// busy without waiting on all-skip frames (no encoder waits on the
	// submit semaphore then), so the fence — polled at acquire, never
	// waited on — is the only proof the slot's prior submit retired.
	std::array<vk::raii::Fence, num_frame_slots> slot_fences{nullptr, nullptr};
	vk::raii::Semaphore sem;
	uint64_t sem_value = 0;

	std::atomic<float> requested_refresh_rate;
	std::atomic<float> frame_rate;
	wivrn::pacer pacer;

	layer_squasher squasher;
	wivrn::foveation foveation;
	depth_reprojector reprojector;
	depth_packer packer;

	// Cached at construction: server config is startup-read.
	const bool depth_reprojection_enabled;
	const bool use_fused_warp;

	// Depth staging images (stream 3), one per color slot.
	std::array<depth_image, num_frame_slots> depth_images;

	std::array<std::unique_ptr<video_encoder>, 4> encoders;

#ifdef __cpp_lib_atomic_lock_free_type_aliases
	using status_type = std::atomic_signed_lock_free;
#else
	using status_type = std::atomic_int8_t;
#endif
	status_type encode_request{-1}; // id of the image to encode
	std::jthread encoder_thread;

	struct
	{
		comp_frame waited{.id = -1};
		comp_frame rendering{.id = -1};
	} frame;

	xrt_result_t begin_session(const xrt_begin_session_info * info)
	{
		return XRT_SUCCESS;
	};
	xrt_result_t end_session()
	{
		return XRT_SUCCESS;
	};

	xrt_result_t predict_frame(int64_t * out_frame_id,
	                           int64_t * out_wake_time_ns,
	                           int64_t * out_predicted_gpu_time_ns,
	                           int64_t * out_predicted_display_time_ns,
	                           int64_t * out_predicted_display_period_ns);

	xrt_result_t mark_frame(int64_t frame_id,
	                        xrt_compositor_frame_point point,
	                        int64_t when_ns);

	xrt_result_t begin_frame(int64_t frame_id)
	{
		return XRT_SUCCESS;
	}
	xrt_result_t discard_frame(int64_t frame_id)
	{
		return XRT_SUCCESS;
	};

	xrt_result_t layer_commit(xrt_graphics_sync_handle_t sync_handle);

	xrt_result_t get_display_refresh_rate(float * out_display_refresh_rate_hz);

public:
	xrt_result_t request_display_refresh_rate(float display_refresh_rate_hz);

	static xrt_result_t get_view_config(xrt_compositor_native *,
	                                    xrt_view_type view_type,
	                                    xrt_view_config * out_view_config);

private:
	void destroy()
	{
		// do nothing, actually owned by wivrn_session object
	}

	int acquire_image();

	void encoder_work(std::stop_token);

	void send_video_stream_description();

public:
	using base_t = xrt_compositor;
	compositor(wivrn_session &);
	~compositor();

	xrt_system_compositor_info sys_info() const;

	int64_t get_frame_duration() const
	{
		return pacer.get_frame_duration();
	}

	float get_requested_refresh_rate() const
	{
		return requested_refresh_rate;
	}

	float get_framerate() const
	{
		return frame_rate;
	}
	void set_framerate(float hz);

	void set_bitrate(uint32_t);
	void update_tracking(const from_headset::tracking &);
	void update_foveation_center_override(const from_headset::override_foveation_center &);

	void resume();

	void on_feedback(const from_headset::feedback &, const clock_offset &);
};

} // namespace wivrn
