#pragma once

#include "app_pacer.h"
#include "body_tracker.h"
#include "clock_offset.h"
#include "compositor/compositor.h"
#include "connection.h"
#include "controller.h"
#include "eye_tracker.h"
#include "fb_face2_tracker.h"
#include "gamepad.h"
#include "hmd.h"
#include "ipc.h"
#include "packets.h"
#include "tracking_control.h"
#include "uinput.h"
#include "utils/thread_safe.h"
#include "xrt/xrt_results.h"
#include "xrt/xrt_system.h"
#include "xrt/xrt_system_context.h"
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

struct b_system;
struct ipc_server;
struct xrt_space_overseer;
struct xrt_system_compositor;
union xrt_session_event;

namespace dcvr {
class dcvr_eye_tracker;
class dcvr_fb_face2_tracker;
class dcvr_body_tracker;
struct audio_device;

// monado main: teardown is unified via xrt_system_context; the session
// registers itself as an xrt_system_node instead of implementing
// xrt_system_devices::destroy.
class dcvr_session : public xrt_system_devices, public xrt_system_node {
  std::unique_ptr<dcvr_connection> connection;
  from_headset::headset_info_packet headset_info;
  // run-time editable settings
  thread_safe<from_headset::settings_changed> settings;

  dcvr::compositor compositor;
  pacing_app_factory app_pacers;

  b_system& xrt_system;
  ipc_server* mnd_ipc_server;
  xrt_space_overseer* space_overseer;
  xrt_system_compositor* system_compositor;

  std::mutex roles_mutex;
  xrt_system_roles roles{
      .generation_id = 1,
      .left = -1,
      .right = -1,
      .gamepad = -1,
  };

  tracking_control control;

  dcvr_hmd hmd;
  dcvr_controller left_controller;
  int32_t left_controller_index;
  dcvr_controller right_controller;
  int32_t right_controller_index;
  dcvr_controller left_hand_interaction;
  int32_t left_hand_interaction_index;
  dcvr_controller right_hand_interaction;
  int32_t right_hand_interaction_index;
  std::optional<dcvr_eye_tracker> eye_tracker;
  std::optional<dcvr_gamepad> gamepad_device;
  std::optional<dcvr_fb_face2_tracker> fb_face2_tracker;
  std::optional<dcvr_body_tracker> body_tracker;
  std::optional<dcvr_uinput> uinput_handler;
  bool gamepad_connected = false;  // network thread only

  clock_offset_estimator offset_est;
  std::atomic<XrDuration> tracking_latency;  // production to reception time

  std::unique_ptr<audio_device> audio_handle;

  // when sessions shall be destroyed, key is client id, value is timestamp
  thread_safe<std::map<uint32_t, int64_t>> session_loss;

  std::jthread net_thread;
  std::jthread worker_thread;

  thread_safe<std::exception_ptr> net_exception;

  dcvr_session(std::unique_ptr<dcvr_connection> connection, b_system&);

 public:
  using base_t = xrt_system_devices;
  ~dcvr_session();

  static xrt_result_t create_session(std::unique_ptr<dcvr_connection> connection,
                                     b_system& system,
                                     xrt_system_devices** out_xsysd,
                                     xrt_space_overseer** out_xspovrs,
                                     xrt_system_compositor** out_xsysc);

  void start(ipc_server*);
  void stop();

  void request_stop();
  void quit_if_no_client();

  clock_offset get_offset();
  bool connected();
  const from_headset::headset_info_packet& get_info() const {
    return headset_info;
  };

  float default_fps();

  locked<from_headset::settings_changed> get_settings() {
    return settings.lock();
  }

  dcvr_hmd& get_hmd() {
    return hmd;
  }

  void add_tracking_request(device_id, int64_t at_ns, int64_t produced_ns, int64_t now);
  void add_tracking_request(device_id, int64_t at_ns, int64_t produced_ns);

  void operator()(from_headset::crypto_handshake&&) {}
  void operator()(from_headset::pin_check_1&&) {}
  void operator()(from_headset::pin_check_3&&) {}
  void operator()(from_headset::headset_info_packet&&);
  void operator()(const from_headset::settings_changed&);
  void operator()(from_headset::handshake&&) {}
  void operator()(const from_headset::tracking&);
  void operator()(from_headset::derived_pose&&);
  void operator()(from_headset::hand_tracking&&);
  void operator()(from_headset::meta_body&&);
  void operator()(from_headset::meta_body_skeleton&&);
  void operator()(from_headset::inputs&&);
  void operator()(from_headset::hid::input&& e);
  void operator()(from_headset::timesync_response&&);
  void operator()(from_headset::feedback&&);
  void operator()(from_headset::battery&&);
  void operator()(from_headset::visibility_mask_changed&&);
  void operator()(from_headset::session_state_changed&&);
  void operator()(from_headset::user_presence_changed&&);
  void operator()(from_headset::refresh_rate_changed&&);
  void operator()(from_headset::stream_tab_changed&&);
  void operator()(from_headset::override_foveation_center&&);
  void operator()(const from_headset::get_running_applications&);
  void operator()(const from_headset::set_active_application&);
  void operator()(const from_headset::stop_application&);
  void operator()(from_headset::fiducial_model_request&&);
  void operator()(audio_data&&);

  void operator()(to_monado::stop&&);
  void operator()(to_monado::disconnect&&);
  void operator()(to_monado::set_bitrate&&);
  void operator()(to_headset::stream_tab_change&&);

  bool has_stream() {
    return connection->has_stream();
  }
  template <typename T>
  void send_stream(T&& packet) {
    try {
      connection->send_stream(std::forward<T>(packet));
    } catch (std::exception& e) {
      *net_exception.lock() = std::current_exception();
      throw;
    }
  }

  template <typename T>
  void send_control(T&& packet) {
    try {
      connection->send_control(std::forward<T>(packet));
    } catch (std::exception& e) {
      *net_exception.lock() = std::current_exception();
      throw;
    }
  }

  xrt_result_t push_event(const xrt_session_event&);

  void set_foveated_size(uint32_t width, uint32_t height);

 private:
  void run_net(std::stop_token stop);
  void run_worker(std::stop_token stop);
  void reconnect(std::stop_token stop, bool first);

  void pause_session();
  void resume_session();

  // nullopt for id stops all apps
  void stop_application(std::optional<uint32_t> id, int64_t timeout_ns);

  // Sends to_headset::fiducial_map from configuration().fiducials
  void send_fiducial_map();

  void update_client_states(bool visible, bool focused);
  void poll_session_loss();

  // checks if a headset is usable with this session
  std::pair<bool, std::optional<std::string>> validate_headset_info(const from_headset::headset_info_packet& info);

  // xrt_system implementation
  xrt_result_t get_roles(xrt_system_roles* out_roles);
  xrt_result_t feature_inc(xrt_device_feature_type type);
  xrt_result_t feature_dec(xrt_device_feature_type type);

  // xrt_system_node implementation (two-phase system teardown)
  void node_break_apart();
  void node_destroy();
};

}  // namespace dcvr
