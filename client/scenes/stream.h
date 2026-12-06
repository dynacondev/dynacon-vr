/*
 * WiVRn VR streaming
 * Copyright (C) 2022  Guillaume Meunier <guillaume.meunier@centraliens.net>
 * Copyright (C) 2022  Patrick Nicolas <patricknicolas@laposte.net>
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

#pragma once

#include "app_launcher.h"
#include "application.h"
#include "audio/audio.h"
#include "configuration.h"
#include "decoder/shard_accumulator.h"
#include "kiosk_planes.h"
#include "render/debug_lines.h"
#include "render/depth_overlay.h"
#include "render/feather_mask.h"
#include "render/imgui_impl.h"
#include "render/passthrough_mesh.h"
#include "render/union_merge.h"
#include "scene.h"
#include "scenes/input_profile.h"
#include "stream_defoveator.h"
#include "utils/thread_safe.h"
#include "wifi_lock.h"
#include "wivrn_client.h"
#include "wivrn_packets.h"
#include "xr/board_solver.h"
#include "xr/environment_depth.h"
#include "xr/fiducial_filter.h"
#include "xr/hand_tracker.h"
#include "xr/boundary.h"
#include "xr/marker_tracker.h"
#include "xr/space.h"
#include <array>
#include <deque>
#include <cstddef>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <shared_mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace scenes
{
class stream : public scene_impl<stream>, public std::enable_shared_from_this<stream>
{
public:
	enum class state
	{
		initializing,
		streaming,
		stalled,
		shutdown,
	};
	static const size_t image_buffer_size = 3;

	app_launcher apps;

private:
	static const size_t view_count = 2;
	// left, right, alpha, virtual depth SBS (stream 3, tolerant (±1)
	// frame_idx pairing with color, null when the color frame had no
	// depth warp)
	static const size_t decoder_count = view_count + 2;
	static const uint8_t depth_stream_index = 3;

	struct accumulator_images
	{
		std::unique_ptr<wivrn::shard_accumulator> decoder;
		// latest frames, rolling buffer
		std::array<std::shared_ptr<wivrn::shard_accumulator::blit_handle>, image_buffer_size> latest_frames;

		std::shared_ptr<wivrn::shard_accumulator::blit_handle> frame(uint64_t id) const;
		bool empty() const;
	};

	wifi_lock::wifi wifi;

	// for frames inside accumulator images
	std::mutex frames_mutex;
	std::array<std::shared_ptr<wivrn::shard_accumulator::blit_handle>, decoder_count> common_frame(XrTime display_time);

	std::unique_ptr<wivrn_session> network_session;
	std::thread network_thread;
	thread_safe<to_headset::tracking_control> tracking_control{};
	std::array<std::atomic<interaction_profile>, 3> interaction_profiles; // left hand, right hand, gamepad
	std::atomic<bool> interaction_profile_changed = false;
	std::atomic<XrTime> scheduled_derived_pose = 0; // Tracking thread will compute derived pose when time is reached
	std::atomic<bool> recenter_requested = false;
	std::atomic<bool> hid_forwarding = false;
	std::atomic<XrDuration> display_time_phase = 0;
	std::atomic<XrDuration> display_time_period = 0;
	XrTime last_display_time = 0;
	std::atomic<XrDuration> real_display_period = 0;
	std::optional<std::thread> tracking_thread;

	std::shared_mutex decoder_mutex;
	std::optional<to_headset::video_stream_description> video_stream_description;
	std::array<accumulator_images, decoder_count> decoders; // Locked by decoder_mutex

	std::optional<stream_defoveator> defoveator;

	vk::raii::Fence fence = nullptr;
	vk::raii::CommandBuffer command_buffer = nullptr;
	// Split-submit mask submission (masks record+submit before the
	// video wait so GPU mask work overlaps CPU network stalls; the
	// compositor joins via swapchain release, so no semaphore is
	// needed). Single slot: reused when its fence reads signaled,
	// otherwise the frame falls back to inline recording. Results
	// feed the mask spans (q0 start, q1 after first group, q2 end,
	// q3/q4 merge bracket).
	vk::raii::Fence mask_fence = nullptr;
	vk::raii::CommandBuffer mask_command_buffer = nullptr;
	vk::raii::QueryPool mask_query_pool = nullptr;
	// True when the freshest mask numbers live in the mask pool (last
	// mask submission went async); false selects the main pool
	// (inline frame or nothing submitted yet).
	bool mask_results_in_mask_pool = false;

	struct haptics_action
	{
		XrAction action;
		XrPath path;
		float amplitude;
	};
	std::unordered_multimap<device_id, haptics_action> haptics_actions;
	std::vector<std::tuple<device_id, XrAction, XrActionType>> input_actions;

	std::atomic<state> state_ = state::initializing;

	void set_state(state new_state)
	{
		state prev = state_;
		if (prev == state::shutdown)
			return;

		state_.compare_exchange_strong(prev, new_state);
	}

	xr::swapchain swapchain;
	// Retained shared mask-pipeline cache: keeps the driver cache built
	// by warm_pipelines() alive from first video frame until session end
	// (renderers alone can't retain it — they don't exist yet at warm
	// time, and the lookup map holds weak refs only).
	std::shared_ptr<vk::raii::PipelineCache> mask_pipe_cache;

	std::optional<audio> audio_handle;

	std::optional<xr::hand_tracker> left_hand;
	std::optional<xr::hand_tracker> right_hand;
	std::optional<input_profile> input;
	static inline const uint32_t layer_controllers = 1 << 0;
	static inline const uint32_t layer_rays = 1 << 1;
	// Engine trails render only in the below-GUI pass so they can never
	// cover the overlay panels.
	static inline const uint32_t layer_trails = 1 << 2;

	// Size of the composition layer used for the controllers
	uint32_t width;
	uint32_t height;

	std::optional<imgui_context> imgui_ctx;
	ImTextureID wivrn_logo = 0; // wordmark logo shown in the top bar, like the lobby
	struct gui_toast
	{
		std::string content;
		bool is_urgent = false;
	};

	static bool is_interactable(stream_tab);
	bool is_gui_interactable() const;

	// settings sub-page, client-only: the wire stream_tab stays settings
	enum class settings_page
	{
		video,
		audio,
		streaming,
		post_processing,
		devices,
		tracking,
		passthrough,
		diagnostics,
		theme,
		system,
	};
	settings_page current_settings_page = settings_page::video;

	// Tab currently being displayed
	stream_tab gui_status = stream_tab::hidden;
	// Tab that we will switch to if button is pressed
	stream_tab stored_gui_status = stream_tab::applications;
	// Tab that will be displayed on next render()
	std::atomic<stream_tab> next_gui_status = stream_tab::hidden;
	float dimming = 0;

	thread_safe<std::optional<gui_toast>> gui_toast;
	std::atomic<XrTime> gui_status_last_change;

	thread_safe<std::queue<std::string>> stream_error_queue;

	std::atomic<bool> server_restart_requested_{false};

	XrAction kiosk_chord_left_action = XR_NULL_HANDLE;
	XrAction kiosk_chord_right_action = XR_NULL_HANDLE;
	XrAction recenter_left = XR_NULL_HANDLE;
	XrAction recenter_right = XR_NULL_HANDLE;
	XrAction gui_distance_left = XR_NULL_HANDLE;
	XrAction gui_distance_right = XR_NULL_HANDLE;
	XrAction settings_adjust = XR_NULL_HANDLE;
	XrAction foveation_distance = XR_NULL_HANDLE;
	XrAction foveation_ok = XR_NULL_HANDLE;
	XrAction foveation_cancel = XR_NULL_HANDLE;

	// Position of the GUI relative to the view space, in view space axes, used when the GUI is not interactable
	glm::vec3 head_gui_position{-0.1, -0.3, -1.2}; // Shift 10cm left by default so that the stats are centered accounting for the tab list
	glm::quat head_gui_orientation{1, 0, 0, 0};

	// Position of the GUI relative to the world space, in world space axes, used when the GUI is interactable
	glm::vec3 world_gui_position;
	glm::quat world_gui_orientation;

	bool override_foveation_enable;
	float override_foveation_pitch; // The pitch is the opposite as the height displayed in the GUI
	float override_foveation_distance;

	// Which controller is used for recentering and position of the GUI relative to the controller, in controller axes, during recentering
	std::optional<std::tuple<xr::spaces, glm::vec3, glm::quat>> recentering_context;
	void update_gui_position(xr::spaces controller, float predicted_display_period);

	// Keep a reference to the resources needed to blit the images until vkWaitForFences
	std::array<std::shared_ptr<wivrn::shard_accumulator::blit_handle>, decoder_count> current_blit_handles;

	// Video stall detection (render thread only). When the decoders stop
	// delivering frames the compositor keeps submitting an empty layer,
	// which reads as unexplained grey: surface an explicit toast instead.
	// ever_received_video latches on the first displayed frame so a slow
	// first frame doesn't false-positive.
	XrTime video_starved_since = 0;
	bool video_stall_toasted = false;
	bool ever_received_video = false;
	void update_video_stall_status(bool starved);

	XrTime running_application_req = 0;
	thread_safe<to_headset::running_applications> running_applications;

	// Kiosk "Waiting for Simulation" overlay: shown while connected with no
	// video flowing. The video decoders are the only signal — a frame on
	// the video path within the holdoff means a simulation is streaming,
	// no app list, no latches (those go stale across server-side session
	// churn while video keeps flowing). Render thread only.
	bool stream_kiosk_shown = false;
	// predictedDisplayTime of the last frame that took the video path (both
	// decoder queues non-empty); the kiosk returns 2s after this goes stale
	XrTime last_video_t = 0;
	// Video-absent gap that re-shows the kiosk and re-arms the startup
	// fade (shared: the fade mirrors the kiosk signal but ignores
	// kiosk-mode / GUI state so it works with the kiosk off).
	static constexpr XrDuration video_gap_holdoff = 2'000'000'000LL; // 2s
	XrTime last_stream_kiosk_toggle = 0;
	bool stream_chord_held = false;
	std::optional<wivrn::kiosk_planes> kiosk_planes_;
	void update_stream_kiosk(XrTime predicted_display_time);

	// Fiducial tracking markers (Quest only, see docs/configuration.md).
	// Latest map from the server; model files cached under
	// application::get_config_path() / "fiducial_models" / <hash>.glb.
	thread_safe<to_headset::fiducial_map> fiducial_map;
	struct fiducial_download
	{
		uint32_t chunk_count = 0;
		std::unordered_map<uint32_t, std::vector<std::byte>> chunks;
	};
	// Guarded by network thread only (all handlers run there)
	std::unordered_map<std::string, fiducial_download> fiducial_downloads;
	static std::filesystem::path fiducial_model_path(const std::string & hash);

	// One runtime tracker per distinct (marker size, static) group, shared
	// across fiducials (the marker size is context-global, payloads match
	// client-side). Synced from the map every frame; stale trackers are
	// destroyed. Render thread only (all trackers run there).
	std::map<std::string, xr::marker_tracker> fiducial_trackers;
	std::string last_tracker_key; // group fingerprint; re-sync on change
	std::string last_frame_key;   // map fingerprint for the fused poses; reset on change
	// Set once: the runtime hides spatial tracking without its grant.
	bool marker_support_logged = false;

	// One board hypothesis (vote) per (fiducial, marker, entity):
	// observed tag pose plus the marker's size, offset and latch time.
	// ALL markers of a fiducial vote; board_solver fuses each fiducial's
	// votes into one pose. Rebuilt every frame; render thread only.
	struct fiducial_vote
	{
		std::string fiducial_id;
		std::string payload;
		XrPosef observed{{0, 0, 0, 1}, {0, 0, 0}};
		XrExtent2Df extents{0, 0}; // measured tag bounds (gizmo boxes, cutout windows)
		float tag_size_m = 0;
		std::array<float, 3> offset_pos{0, 0, 0}; // EFFECTIVE marker->board
		std::array<float, 4> offset_quat{0, 0, 0, 1}; // xyzw (authored tag-in-board, inverted at assembly)
		XrTime latch_time = 0; // track (re)latch time, 0 = unknown (settled)
		XrTime time = 0; // sighting time (vote dedupe: newest wins)
		bool novel = false; // fresh detector output (filter ingests these)
	};
	std::vector<fiducial_vote> fiducial_votes;

	// Fused board pose per fiducial id: live solution when votes exist,
	// held (frozen) otherwise. The robust-Euro filter smooths the fused
	// poses over time; consumers read pose, never the ephemeral
	// sightings. Render thread only.
	struct board_fused
	{
		XrPosef pose{{0, 0, 0, 1}, {0, 0, 0}};
		XrTime time = 0; // last live solution (stale age = now - time)
		bool live = false; // solved this frame
		float rms_mm = 0, rms_deg = 0;
		double solve_us = 0;
		int lm_iters = 0;
		int tags_visible = 0, tags_used = 0;
		bool single = true;
		std::vector<xr::board_tag_stat> tag_stats;
		std::vector<xr::board_vote> last_votes; // accepted-solve inputs, same order as tag_stats
		xr::fiducial_filter filter; // post-resolution temporal smoothing
		std::string tuning_key; // filter tuning source; re-configure on change
		uint64_t samples_ingested = 0;
		XrTime last_predicted = 0; // last advance time (advance dt source)
		// Resume reseat (headset remount): armed on user-presence loss,
		// cleared on the first post-resume ingest. While armed the object
		// placement below holds its last pose instead of following the
		// stale fiducial, gliding to truth once sighted again.
		bool needs_reseat = false;
	};
	std::map<std::string /*fiducial id*/, board_fused> board_poses;
	// Warm starts for the solver (fiducial id -> last smoothed pose).
	// Solver init only, not output smoothing.
	std::map<std::string, XrPosef> board_warm_start;

	// Single fused placement per object. Objects persist once placed
	// (map wipe excepted): the pose follows the first referenced
	// fiducial with a pose, live or held, every frame.
	struct fused_placement
	{
		bool placed = false; // any fused solution ever
		XrPosef world_pose{{0, 0, 0, 1}, {0, 0, 0}};
		XrVector3f world_scale{1, 1, 1};
		XrTime last_solve = 0; // last live frame (stale age)
	};
	struct passthrough_object_state
	{
		to_headset::passthrough_object def; // snapshot from the map
		// Model geometry, uploaded once per content hash.
		passthrough_mesh::triangle_soup soup;
		std::string soup_hash;
		bool soup_ready = false;
		size_t vertex_count = 0;
		size_t triangle_count = 0;
		std::string status = "waiting for fiducial map";
		fused_placement fused;
		// Boundary-zone display state (3d-boundary(-reversed) only):
		// last per-frame signed distance / opacity / verdict. Render
		// thread only, refreshed with the fused placements above.
		bool boundary_valid = false;
		bool boundary_inside = false;
		float boundary_signed_m = 0;
		float boundary_opacity = 1;
	};
	std::map<std::string /*object id*/, passthrough_object_state> passthrough_objects;

	stream(std::string server_name, scene & parent_scene);

	bool forward_hid_input(from_headset::hid::input_t, bool device_enabled);

public:
	~stream();

	static std::shared_ptr<stream> create(
	        std::unique_ptr<wivrn_session> session,
	        float guessed_fps,
	        std::string server_name,
	        scene & parent_scene);

	void render(const XrFrameState &) override;
	void on_focused() override;
	void on_unfocused() override;
	void on_xr_event(const xr::event &) override;

	// The server owns the display rate while streaming (video description +
	// XR-app requests): preferred-rate restores stand down.
	bool manages_refresh_rate() const override
	{
		return true;
	}

	bool on_input_key_down(uint8_t key_code) override;
	bool on_input_key_up(uint8_t key_code) override;
	bool on_input_mouse_move(float x, float y) override;
	bool on_input_button_down(uint8_t button) override;
	bool on_input_button_up(uint8_t button) override;
	bool on_input_scroll(float h, float v) override;

	void operator()(to_headset::crypto_handshake &&) {};
	void operator()(to_headset::pin_check_2 &&) {};
	void operator()(to_headset::pin_check_4 &&) {};
	void operator()(to_headset::handshake &&) {};
	void operator()(to_headset::server_message &&);
	void operator()(to_headset::video_stream_data_shard &&);
	void operator()(to_headset::haptics &&);
	void operator()(to_headset::timesync_query &&);
	void operator()(to_headset::tracking_control &&);
	void operator()(to_headset::feature_control &&);
	void operator()(to_headset::audio_stream_description &&);
	void operator()(to_headset::video_stream_description &&);
	void operator()(to_headset::refresh_rate_change &&);
	void operator()(to_headset::stream_tab_change &&);
	void operator()(to_headset::application_list &&);
	void operator()(to_headset::application_icon &&);
	void operator()(to_headset::running_applications &&);
	void operator()(to_headset::fiducial_map &&);
	void operator()(to_headset::fiducial_model_chunk &&);
	void operator()(audio_data &&);

	void push_blit_handle(wivrn::shard_accumulator * decoder, std::shared_ptr<wivrn::shard_accumulator::blit_handle> handle);

	void send_feedback(const wivrn::from_headset::feedback & feedback);

	state current_state() const
	{
		return state_;
	}

	// Whether the server mirrors forwarded input devices to uinput. The gamepad is also exposed
	// through OpenXR regardless, so this only affects forwarded keyboard and mouse.
	bool hid_forwarding_enabled() const
	{
		return hid_forwarding;
	}

	// Set when the server announces a restart for this headset: the
	// lobby should automatically reconnect (bounded) instead of
	// dropping to the server list.
	bool consume_server_restart_request()
	{
		return server_restart_requested_.exchange(false);
	}

	void exit();
	void start_application(std::string appid);

	static meta & get_meta_scene();
	std::optional<std::string> pop_stream_error();

private:
	void process_packets();
	void tracking();
	void read_actions();

	void on_interaction_profile_changed(const XrEventDataInteractionProfileChanged &);
	void send_derived_pose();

	void setup(const to_headset::video_stream_description &);
	void setup_reprojection_swapchain(uint32_t width, uint32_t height);

	vk::raii::QueryPool query_pool = nullptr;
	bool query_pool_filled = false;

	// Used for plots
	uint64_t bytes_received = 0;
	uint64_t bytes_sent = 0;
	float bandwidth_rx = 0;
	float bandwidth_tx = 0;
	// Per-stream payload bytes (network thread, indexed by
	// stream_item_idx): smoothed into per-stream bitrates below.
	std::array<std::atomic<uint64_t>, decoder_count> stream_rx_bytes{};
	std::array<float, decoder_count> stream_bandwidth_rx{};
	// Previous network-thread totals, for the per-stream delta in
	// accumulate_metrics (member, not static: reset on new session).
	std::array<uint64_t, decoder_count> stream_rx_last{};

	// Per-frame passthrough accumulators (milliseconds / counts), filled
	// by update_fiducial_passthrough and the mask record loop below, then
	// sampled by accumulate_metrics into global_metrics.
	double fid_detect_ms = 0, fid_solve_ms = 0, fid_place_ms = 0;
	int fid_votes = 0, fid_tags = 0;
	double mask_raster_ms = 0, mask_erode_ms = 0, mask_blur_ms = 0, mask_gizmo_ms = 0, mask_depth_ms = 0;
	int mask_draws = 0;
	// Union-merge split timings (milliseconds, CPU record cost):
	// common-layer base, merge record, verdict (tables + pass), finish
	// (apply). Assigned per merge block (zeroed when the merge sits out).
	double um_base_ms = 0, um_merge_ms = 0, um_verdict_ms = 0, um_finish_ms = 0;
	// Split-query guard: true when the last recorded mask phase wrote
	// the um split queries (qmerge+2..+4) — i.e. the merge actually
	// recorded with a paired verdict. Read (one frame delayed, like
	// mask_results_in_mask_pool) before interpreting the split spans.
	bool merge_um_split_ready = false;
	// Frame-phase waits (milliseconds): fence wait at frame top,
	// draw_gui, and render_end (end_frame IPC). Assigned
	// unconditionally on the render path each frame, so no reset needed.
	double fence_wait_ms = 0, submit_ms = 0, gui_ms = 0;
	// draw_gui phases (measured inside draw_gui itself): ImGui build
	// (new_frame through End) vs end_frame record + layer submit.
	// gui_ms above stays the total for plot continuity.
	double gui_build_ms = 0, gui_submit_ms = 0;
	// Sticky warn flag for the bounded video-swapchain wait (same
	// pattern as the mask groups' wait_warned).
	bool video_wait_warned = false;

	struct gpu_timestamps
	{
		float gpu_time = 0;
		// Query plan (all stamps written unconditionally at fixed
		// command-buffer points, TopOfPipe except the closing one):
		// q0 frame top, q1 frame end (BottomOfPipe), q2 after
		// defoveate, q3 at mask-phase start, q4 after the first
		// recorded group (fallback: right after the group loop, so
		// the poll range is valid on group-less frames). Spans:
		// frame = q1-q0, defoveate = q2-q0, gizmos = q3-q2,
		// mask = q1-q3, mask first-group = q4-q3, mask rest = q1-q4.
		// q5/q6 merge bracket (inline mask frames only;
		// async frames stamp the same span in mask-pool q3/q4).
		// TopOfPipe stamps don't drain prior fragment work, so a late
		// producer inflates the *following* span — read spikes by
		// span, not as exact per-pass costs.
		// Merge-split taps (union_merge qmerge+2/+3/+4 = after layer
		// base, after verdict pass, after merge subpass): inline
		// main-pool q7/q8/q9, async mask-pool q5/q6/q7. Written only
		// when the merge recorded with a paired verdict (guarded by
		// merge_um_split_ready); merge-end reuses q6 (inline) / q4
		// (async). The merge-record span (q8-q7 inline) stays dark.
		float defoveate_gpu_time = 0;
		float gizmo_gpu_time = 0;
		float mask_gpu_time = 0;
		// Mask split (q4, written after the first recorded group):
		// first-group = q4-q3, rest = q1-q4. Localizes GPU outliers
		// to one group's chain (per-pass cost) vs the whole span
		// (preemption/contention inflates both halves together).
		float mask_first_gpu_time = 0;
		float mask_rest_gpu_time = 0;
		// Merge span: async = mask-pool q3/q4, inline =
		// main-pool q5/q6. Layer raster + verdict RP + fold (merge +
		// apply). Stamped
		// unconditionally (zero span when the merge sits out) so the
		// poll range never covers an unwritten query. Read spikes by
		// span (TopOfPipe caveat).
		float merge_gpu_time = 0;
		// Union-merge split spans (seconds, TopOfPipe): written only
		// when the merge recorded with a paired verdict (guarded by
		// merge_um_split_ready, zeroed otherwise). qmerge+2 after the
		// layer base, +3 after the verdict pass, +4 after the merge
		// subpass. layer = q+2 - merge-start, verdict = q+3 - q+2,
		// apply = merge-end - q+4. The merge subpass (q+4 - q+3)
		// stays dark.
		float um_layer_gpu = 0;
		float um_verdict_gpu = 0;
		float um_apply_gpu = 0;
	};

	// Last successfully polled GPU timestamps: the query readback is a
	// poll (no eWait), so skip-frames (only q0 written) carry these
	// over instead of stalling.
	gpu_timestamps last_gpu_timestamps;

	struct global_metric
	{
		float gpu_time;
		float cpu_time = 0;
		float bandwidth_rx = 0;
		float bandwidth_tx = 0;
		// Per video stream, bits/s smoothed (left, right, alpha, depth).
		float stream_rx_l = 0, stream_rx_r = 0, stream_rx_a = 0, stream_rx_d = 0;
		// Passthrough timings (seconds, sampled per frame): fiducial
		// detection/tracking, board solve + smoothing, placement +
		// instance updates, then mask raster/erode/blur, gizmos and the
		// mask GPU span. Counts are unitless.
		float track_ms = 0;
		float solve_ms = 0;
		float place_ms = 0;
		float mask_raster_ms = 0;
		float mask_erode_ms = 0;
		float mask_blur_ms = 0;
		float gizmo_ms = 0;
		float mask_gpu_ms = 0;
		float defoveate_gpu_ms = 0;
		float gizmo_gpu_ms = 0;
		float mask_first_gpu_ms = 0;
		float mask_rest_gpu_ms = 0;
		float merge_gpu_ms = 0;
		float um_layer_gpu_ms = 0;
		float um_verdict_gpu_ms = 0;
		float um_apply_gpu_ms = 0;
		float um_base_ms = 0;
		float um_merge_ms = 0;
		float um_verdict_ms = 0;
		float um_finish_ms = 0;
		// Frame-phase waits (seconds): fence wait at frame top, GUI,
		// and render_end submit (end_frame IPC). Names CPU stalls the
		// section timers above can't see.
		float fence_wait_ms = 0;
		float submit_ms = 0;
		float gui_ms = 0;
		float gui_build_ms = 0;
		float gui_submit_ms = 0;
		float feat_votes = 0;
		float feat_tags = 0;
		float mask_draws = 0;
	};

	struct plot
	{
		std::string title;
		struct subplot
		{
			std::string title;
			float scenes::stream::global_metric::* data;
		};
		std::vector<subplot> subplots;
		const char * unit;
	};

	static const inline int size_gpu_timestamps = 1 + sizeof(gpu_timestamps) / sizeof(float);

	struct decoder_metric
	{
		// All times are in seconds relative to encode_begin
		float encode_begin;
		float encode_end;
		float send_begin;
		float send_end;
		float received_first_packet;
		float received_last_packet;
		float sent_to_decoder;
		float received_from_decoder;
		float blitted;
		float displayed;
		float predicted_display;
	};

	std::vector<global_metric> global_metrics{300};
	std::vector<std::vector<decoder_metric>> decoder_metrics;
	std::vector<float> axis_scale;
	XrTime last_metric_time = 0;
	int metrics_offset = 0;

	// Used for compact view
	float compact_bandwidth_rx = 0;
	float compact_bandwidth_tx = 0;
	float compact_cpu_time = 0;
	float compact_gpu_time = 0;

	// Mask stacks grouped by feather-px: every group reveals the flat
	// feed through the single merged alpha layer below. Render thread
	// only.
	struct mask_group
	{
		float feather_px = 24;
		std::unique_ptr<feather_mask_renderer> renderer;
		// Dedicated member swapchain (explicit acquire/release pairing,
		// never the shared pool).
		xr::swapchain swapchain;
		bool wait_warned = false; // image-wait timeout already reported
		XrExtent2Di extent{0, 0}; // submitted size (quarter for feather/debug/hidden groups)
		bool active = false; // submitting this frame
		// Acquired swapchain image this frame (-1 = none): lets the
		// merge borrow the recorded image + its array view
		// after the record loop. Set on acquire, cleared on
		// wait-timeout / record-throw / release.
		int image_index = -1;
		bool had_draws = false; // draws present last frame (edge forensics)
		XrTime last_draws_log = 0; // throttle for the edge log below
		// Uploaded object soups by object id (hash compare avoids
		// re-upload; renderer mirrors).
		std::map<std::string, std::string> mesh_hashes;
	};
	// Mask stacks grouped by feather-px (exact float equality groups
	// identical parsed values). Iteration order is feather-ascending.
	// Every group feeds the merge below; nothing submits per-group.
	std::map<float, mask_group> mask_groups;
	// Local debug cutout group: QR windows punched at full
	// alpha. Standalone member, not in the map: debug never keys off
	// server feather values. Claimed while cutouts exist and no group
	// does (real groups punch cutouts themselves), and promoted to the
	// boundary-veil carrier while the veil is active with no group to
	// carry its floor (boundary-only / all-culled configs). Empty
	// draws (clear-only record, feather-0 identity path); the submit-time bias lifts the
	// cleared image to a uniform floor.
	mask_group debug_group;
	// Set when the record phase built marker-window cutouts this frame
	// (they punch camera with no geometry to map it onto, so the flat
	// feed must stay submitted). Read by the submit phase below.
	bool cutouts_punched = false;

	// Hidden passthrough objects (3d-passthrough-hidden): hard-edged cutout
	// on a dedicated mask layer. The mask reuses the feather renderer on
	// the hidden path (direct raster, no blur chain) but lives outside mask_groups:
	// its own swapchain, never feathered, never cut by reversed draws
	// (hidden always wins). Merged like every other input at submit.
	// Render thread only.
	// NOTE: hidden_group.feather_px (and debug_group.feather_px)
	// intentionally untouched (stale defaults): the hidden record and
	// the debug record pass explicit literals instead.
	mask_group hidden_group;
	// Merge (single submitted alpha layer for the flat feed):
	// MAX-combines every active contributor (feather groups +
	// debug + hidden) into the owned merged target, then the VR
	// verdict gates it (common depth layer vs virtual depth) into the
	// acquired submit image. merge_image is the acquired target
	// (-1 = none); merge_this_frame is evaluated ONCE at record time
	// (contributor activity, not submit_flat/cutouts_punched) and read
	// back at submit, so record and submit cannot disagree. Render
	// thread only.
	std::unique_ptr<union_merge_renderer> merge_renderer;
	int merge_image = -1;
	bool merge_this_frame = false;
	// Common depth-layer working buffers (positives only, rebuilt every
	// mask frame): per-object MVPs on the server color-eye timebase +
	// upload hashes for the merge-owned mesh store. Capacity survives
	// clear(). Render thread only.
	std::vector<union_merge_renderer::geom_draw> layer_draws;
	std::map<std::string, std::string> layer_mesh_hashes;
	// Sensor-copy working buffers (rebuilt every mask frame when a depth
	// volume is placed): hidden occluders (all placed, no proximity gate)
	// + depth-volume back walls, same timebase as layer_draws.
	// Capacity survives clear(). Render thread only.
	std::vector<union_merge_renderer::geom_draw> copy_occluder_draws;
	std::vector<union_merge_renderer::geom_draw> copy_volume_draws;
	std::map<std::string, std::string> copy_occluder_hashes;
	std::map<std::string, std::string> copy_volume_hashes;
	// Depth reveal tuning (Passthrough-tab sliders, session-only,
	// applied live): dilate radius in quarter-res texels (known-occluder
	// widening, 0 = off) and sensor-compare bias in meters (added to
	// the whole copy before the test).
	int depth_dilate_px = 8;
	float depth_bias_m = -0.01f;
	// One-shot log when the VR verdict first engages (virt paired).
	bool vr_occlusion_logged = false;
	// Passthrough-tab toggle: VR depth testing on/off. Off skips both
	// halves of the depth test (the rastered common layer CLEAR/draws
	// and the depth-stream side of the verdict, which then submits
	// merged directly) while the MAX merge + apply + submit stay
	// intact. Session-only, render-thread only, default on.
	bool vr_depth_test = true;
	// Layout gate for the async verdict sample (see depth block): the
	// fused verdict samples the decoder SBS image as GENERAL. The
	// frame-top transition executes on the main command buffer, which
	// the async mask submission can precede — so the verdict only
	// samples when the image was already GENERAL before this frame's
	// transition (steady state), or on the inline path where the
	// barrier executes first in the same command buffer. Transition
	// frames submit merged directly (neutral, fail-open).
	bool depth_verdict_safe = false;
	// Per-frame hidden working buffers (filled by the shared silhouette
	// build in the mask phase; capacity survives clear()). Render thread
	// only.
	struct hidden_silhouette_draw
	{
		std::string mesh;
		std::array<glm::mat4, 2> mvp;
		std::array<std::array<float, 4>, 2> px; // full-res x0,y0,x1,y1 per eye
		// World-space mesh AABB for the CPU proximity pre-gate (P0):
		// silhouettes fully outside every sphere are dropped before any
		// acquire/record. bounds_known=false (upload pending) keeps the
		// draw conservatively.
		glm::vec3 world_min{0}, world_max{0};
		bool bounds_known = false;
	};
	std::vector<hidden_silhouette_draw> hidden_silhouettes;
	std::vector<feather_mask_renderer::hidden_draw> hidden_mask_draws;
	// Per-frame proximity spheres + body cylinders (model already
	// placed): rebuilt when the mask phase builds draws below; the mask
	// record renders them into the feather-owned proximity field.
	// Capacity survives clear(). Render thread only.
	std::vector<std::array<glm::mat4, 2>> proximity_spheres;
	std::vector<std::array<glm::mat4, 2>> proximity_cylinders;
	// Tracked-hand soup for the sensor heightfield (3d-depth-passthrough):
	// CPU-skinned FB hand meshes (lobby quality) in world space at the
	// video-frame time, rastered into the sync-eye splat transient right
	// after the sensor splat (same LESS test). Static topology per mesh
	// fetch (indices rebuilt on fetch only); positions re-skinned every
	// frame into a host-visible vertex buffer (cutout_verts idiom).
	// Render thread only.
	struct hand_soup_topology
	{
		std::vector<XrVector3f> bind_positions;
		std::vector<XrVector4sFB> blend_indices;
		std::vector<XrVector4f> blend_weights;
		std::vector<int16_t> indices;
		std::vector<glm::mat4> inv_bind; // inverse(bind pose), static per fetch
		bool ready = false;
	};
	std::array<hand_soup_topology, view_count> hand_soup_topo; // 0 = left, 1 = right
	buffer_allocation hand_soup_verts;   // host-visible vec3 positions (both hands)
	buffer_allocation hand_soup_indices; // host-visible uint16 (both hands, static)
	uint32_t hand_soup_index_count = 0;
	uint32_t hand_soup_vert_cap = 0; // allocated vertex capacity (verts)
	bool hand_soup_valid = false;    // at least one hand skinned this frame
	// Persistent skinning scratch (no per-frame heap churn,
	// verdict_map_scratch precedent).
	std::vector<glm::vec3> hand_soup_pos_scratch;
	std::vector<uint16_t> hand_soup_idx_scratch;
	// The proximity palms borrow the GUI hand trackers (shared handles,
	// per-frame positions — never culled): set from hidden_known at
	// frame top so the GUI pair survives its interactability reset
	// while a hidden map is live. No dedicated trackers (handle churn
	// bought nothing: locate cost is per call, not per handle).
	bool hidden_wants_hands = false;
	// One-shot log when hidden objects exist but the runtime has no mask
	// path (no alpha blend: hidden stays unrevealed, never flashes).
	bool hidden_nomask_warned = false;

	// Global boundary-veil state (3d-boundary(-reversed) zones):
	// scene opacity from the headset distance to placed zone meshes
	// (verdict: inside ANY normal AND outside ALL reversed; unplaced
	// zones ignored, fail-open to game). boundary_s = 1 means no
	// effect (no zones, or fully inside). veil = s < ~1 with a placed
	// zone: the submit lifts the flat mask's floor by (1 - s).
	// Render thread only; refreshed in update_fiducial_passthrough,
	// consumed one frame stale by record/submit like the placements.
	float boundary_s = 1;
	bool boundary_veil = false;
	bool boundary_any = false; // any boundary object placed
	XrTime last_boundary_log = 0; // heartbeat throttle for the fade line

	// Full flat passthrough until the named fiducial locks (first live
	// solve latches, never reset on loss; cleared on map change). Empty
	// target disables. Armed only when the target matches a fiducial id
	// in the map. While waiting (armed && !locked) the veil is forced to
	// fullscreen via the same floor lift, no geometry involved. On lock
	// the veil fades to normal over passthrough-fade-time seconds
	// (smoothstep, min-combined with boundary zones so zones still hold
	// passthrough independently). Render thread only.
	std::string until_lock_target;
	bool until_lock_found = false;
	float until_lock_fade_s = 2.0f;
	XrTime until_lock_time = 0; // latch time; 0 = not fading
	bool until_lock_fading = false;
	// Video (re)start fade: fullscreen passthrough whenever the feed
	// resumes after a gap, fading to normal over startup-fade-time
	// (smoothstep, min-combined into boundary_s so a starting feed
	// always wins while fading). Re-arms on the same gap as the
	// waiting kiosk (video absent > holdoff) but independent of
	// kiosk-mode, so first connect and stop->start both fade with
	// the kiosk off. Render thread only.
	float startup_fade_s = 2.0f;
	XrTime startup_time = 0; // fade start; 0 = never
	bool startup_fading = false;
	// Origin alignment (alignment -> local-origin): render thread derives
	// the correction from the resolved board pose every frame, tracking
	// thread applies it to outgoing poses. configured = map carries a
	// local-origin (height offset bypassed, recenter suppressed);
	// active = locked at least once (correction holds last value on
	// loss, identity before lock). Render thread only writes fresh
	// solutions (holds last on loss), tracking thread reads.
	struct alignment_correction
	{
		bool configured = false;
		bool active = false;
		// A: reported = A * raw (STAGE). Identity when inactive.
		XrPosef correction{{0, 0, 0, 1}, {0, 0, 0}};
		std::string fiducial;
		XrTime last_update = 0; // last frame the correction advanced
	};
	thread_safe<alignment_correction> alignment;
	// Headset presence (XR_EXT_user_presence, render thread only): true
	// while worn. Loss arms a soft filter reseat per fiducial (see
	// handle_user_presence); transitions only, repeats ignored.
	bool user_present = true;
	void handle_user_presence(bool present);

	// QR debug gizmos (Passthrough tab, session-scoped, render thread
	// only). Raw sighting poses while visible with a 3s stale fade;
	// the orange set re-projects fused poses with authored offsets.
	bool debug_overlays = false; // master toggle
	bool debug_matched = true;   // green: configured payload
	bool debug_unmatched = true; // red: anything else sighted
	bool debug_axes = true;      // RGB XYZ tripod on sighted tags
	bool debug_corrected = true; // orange: fused-corrected tag boxes
	bool debug_origin = true;    // larger tripod + center square at board origins
	bool debug_smoothed = true;  // twin tripod (smaller, cyan square) at the smoothed pose
	float debug_opacity = 0.5f;  // overlay alpha, 0..1
	// Marker window cutout, mm past the marker edge punched through
	// the flat mask (-1 = disabled). Gated on the master toggle.
	int debug_window_mm = 50;
	size_t dbg_tris = 0, dbg_boxes = 0; // last recorded debug counts
	std::unique_ptr<debug_lines_renderer> gizmo_lines;

	// Debug visualization selector (Passthrough tab, session-scoped,
	// render thread only): fullscreen false-color viz as ONE transparent
	// projection layer above passthrough/video, below the GUI. Sensor =
	// runtime D16 (green = nearZ, red = farZ). The VR/layer/verdict modes
	// isolate the occlusion comparison (green->red over 0..2.046m, virt
	// far past 1020 black, layer far saturates red, absent black;
	// verdict red = VR wins incl. far-vs-far, green = passthrough). The
	// raster-vs-sensor mode validates the composited layer against the
	// live sensor depth (green = agree, red ramp = |layer - sensor|
	// over 0..2m, no-data black). Vr_raster overlays the raster ramp on
	// the VR depth ramp wherever a window is present (shared ramp: same
	// wall, different color = the paths disagree by that distance). All
	// modes share the opacity below.
	// Sensor provider cost is bound to its mode (off = zero cost).
	std::unique_ptr<depth_overlay_renderer> depth_overlay;
	std::unique_ptr<xr::environment_depth> env_depth;
	bool env_depth_probed = false;   // supported() queried once, cached below
	bool env_depth_supported = false;
	debug_viz_mode debug_viz = debug_viz_mode::none;
	bool debug_viz_show_vr = false; // viz background: VR video instead of passthrough
	float debug_depth_opacity = 0.3f; // overlay alpha, 0..1 (all modes)
	// Pause the sensor stream: freeze the last acquired sensor frame
	// (rolling buffer of depth 1, updated only while a sensor-driven
	// viz mode is active) and keep submitting it instead of fresh
	// acquires. Lets head motion drive the runtime rotation-warp from
	// a fixed capture pose for careful reprojection inspection.
	bool debug_pause_sensor = false;
	xr::environment_depth::frame frozen_depth{};
	std::array<XrPosef, view_count> frozen_capture_pose{};
	bool frozen_have_capture_pose = false;
	bool frozen_depth_valid = false;
	// Custom forward-splat warp of the sensor depth into the predicted
	// display view (CPU copy of the runtime timewarp): per-eye rigid
	// capture->display splatted with hardware depth test, then tapped
	// by the sensor / raster-vs-sensor viz. Off = direct tap + runtime
	// warp (today's behavior) for A/B.
	bool debug_custom_splat = true;
	// Per-texel flow correction (device-validated): the depth content
	// is ~20ms newer than its capture timestamp, so the warp shifts each
	// texel forward along its display-eye image velocity by a fixed 20ms
	// of the latest sensor-sample finite-difference velocity.
	// Translation flow ~ v/Z per texel depth, rotation flow uniform,
	// zero along the rotation axis.
	struct flow_sample
	{
		XrTime t = 0;
		std::array<XrPosef, view_count> pose{};
	};
	std::deque<flow_sample> flow_samp_history{}; // oldest front; cap 2 (newest pair only)
	std::string depth_status;         // UI status line, refreshed per frame
	// Status rebuild gate: the human readout strings are rebuilt at
	// most every 250ms (a fmt::format heap churn per frame otherwise),
	// immediately on viz-mode change. Suffix sites in the same frame
	// chain through (first call per frame stamps, later calls ride).
	// Render thread only.
	bool status_rebuild_due(XrTime now);
	// Splat warp params (capture->target rigid + frustum tangents +
	// flow): shared by the viz custom-splat and the depth heightfield.
	// FROM is the headset pose at capture (or the acquire-time depth
	// pose fallback); TO is the target eye pose (predicted display for
	// viz, sync/video eye for depth). near/far ride the depth frame;
	// opacity rides the viz slider (depth callers pass their own).
	// Returns false on degenerate quats (caller sits the splat out).
	// Render thread only.
	bool build_splat_warp(const std::array<XrPosef, view_count> & from_pose,
	                      const std::array<XrPosef, view_count> & to_pose,
	                      const std::array<XrFovf, view_count> & sens_fov,
	                      const std::array<XrFovf, view_count> & disp_fov,
	                      float near_z, float far_z, float opacity,
	                      depth_overlay_renderer::splat_warp_params & out);
	// Fullscreen flat passthrough under the viz (same lift as the
	// boundary veil). True from the toggle frame for sensor (pre-probe
	// optimistic so the canvas exists when the probe lands; runtimes
	// without depth support drop out once probing reports unsupported)
	// and whenever a VR/layer/verdict viz is active. Show-VR suppresses
	// the viz-forced part only (boundary/effects veils still hold).
	bool depth_fullscreen_passthrough() const
	{
		if (debug_viz == debug_viz_mode::none or debug_viz_show_vr)
			return false;
		if (debug_viz == debug_viz_mode::sensor)
			return not env_depth_probed or env_depth_supported;
		return true;
	}

	// Stale-hold multiplier for debug visuals: full presence on fresh
	// data, smooth 3s fade-out on hold. Returns 0 (gone) .. 1 (fresh).
	static constexpr double kStaleFadeS = 3.0;
	static float stale_hold(XrTime now, XrTime last_seen)
	{
		if (last_seen == 0)
			return 0;
		double t = std::clamp((now - last_seen) * 1e-9 / kStaleFadeS, 0.0, 1.0);
		return (float)(1.0 - t * t * (3 - 2 * t));
	}

	void accumulate_metrics(XrTime predicted_display_time, const std::array<std::shared_ptr<wivrn::shard_accumulator::blit_handle>, decoder_count> & blit_handles, const gpu_timestamps & timestamps);
	void gui_performance_metrics();
	void gui_compact_view();
	void gui_settings(float predicted_display_period);
	void gui_bitrate_settings(float predicted_display_period);
	void gui_foveation_settings(float predicted_display_period);
	void gui_applications();
	void gui_toasts();
	void gui_kiosk_waiting();
	void gui_passthrough();
	void gui_fiducial_status();
	void gui_diagnostics();

	// Diagnostics resolutions snapshot (render thread only): filled in
	// render() each frame, read by gui_diagnostics(). Only copied ints
	// are GUI-visible: video_stream_description lives on the network
	// thread, and extents/foveation are render() locals. Requested sizes
	// are written once in create() (read-only after).
	struct diagnostics_snapshot
	{
		bool has_desc = false;
		uint16_t desc_w = 0, desc_h = 0;
		uint16_t desc_depth_w = 0, desc_depth_h = 0;
		XrExtent2Di last_extents[2]{{0, 0}, {0, 0}};
		wivrn::to_headset::foveation_parameter last_foveation[2]{};
		bool has_frames = false;
		uint16_t req_render_w = 0, req_render_h = 0;
		uint16_t req_stream_w = 0, req_stream_h = 0;
		// App-submitted sizes, copied from the color view_info each video
		// frame (ungated ints). app_layers: 1 = fast path, N = squashed
		// N layers, 0 = unset (has_app false).
		bool has_app = false;
		uint16_t app_w[2]{}, app_h[2]{};
		uint16_t app_depth_w[2]{}, app_depth_h[2]{};
		uint8_t app_layers = 0;
	};
	// Snapshot arrays assume stereo; fail loudly if that ever changes.
	static_assert(view_count == 2, "diagnostics_snapshot assumes stereo");
	diagnostics_snapshot diag;
	void draw_gui(XrTime predicted_display_time, XrDuration predicted_display_period, std::span<const XrView> live_views = {});

	// Eager USE_SCENE runtime-permission request (Android): manifest presence
	// makes the spatial extensions enumerable, but tracking data needs the
	// user grant. Process-once; the result feeds the status-tab hint.
	void request_spatial_permissions();
	void sync_fiducial_trackers(const to_headset::fiducial_map & map);
	void update_fiducial_passthrough(XrTime predicted_display_time, XrTime sync_display_time);
	// update_boundary_fade: per-frame scene opacity from placed boundary
	// zones (head point in world space). Writes boundary_s/veil/any plus
	// the per-object display state; render thread only.
	void update_boundary_fade(glm::vec3 head_pos, bool have_head, XrTime now);
	bool guard_k1_jump(const std::string & fid, const xr::board_solution & sol,
	                   const std::optional<XrPosef> & warm, XrTime now, double & dt_out);
	void log_board_tuning(const std::string & fid, const std::vector<xr::board_vote> & bv,
	                      const xr::board_solution & sol, const board_fused & bp,
	                      double horizon_ms, XrTime now, double dt,
	                      bool have_head, glm::vec3 head_pos);
};
} // namespace scenes
