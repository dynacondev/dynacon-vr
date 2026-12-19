#include "controller.h"

#include <array>
#include <format>
#include <magic_enum.hpp>
#include <numbers>
#include <optional>
#include <stdexcept>

#include "configuration.h"
#include "driver/xrt_cast.h"
#include "math/m_api.h"
#include "os/os_time.h"
#include "util/u_device_id.h"
#include "util/u_logging.h"
#include "utils/method.h"
#include "dcvr_config.h"
#include "session.h"
#include "xrt/xrt_defines.h"

namespace dcvr {

namespace {
enum dcvr_controller_input_index {
  DCVR_CONTROLLER_INPUT_INVALID = -1,
  DCVR_CONTROLLER_AIM_POSE,
  DCVR_CONTROLLER_GRIP_POSE,
  DCVR_CONTROLLER_PALM_POSE,
  DCVR_CONTROLLER_HAND_TRACKING_LEFT,
  DCVR_CONTROLLER_HAND_TRACKING_RIGHT = DCVR_CONTROLLER_HAND_TRACKING_LEFT,

  DCVR_CONTROLLER_MENU_CLICK,         // /user/hand/XXXX/input/menu/click
  DCVR_CONTROLLER_MENU_TOUCH,         // /user/hand/XXXX/input/menu/touch
  DCVR_CONTROLLER_SYSTEM_CLICK,       // /user/hand/XXXX/input/system/click
  DCVR_CONTROLLER_SYSTEM_TOUCH,       // /user/hand/XXXX/input/system/touch
  DCVR_CONTROLLER_VIEW_CLICK,         // /user/hand/left/input/view/click
  DCVR_CONTROLLER_VIEW_TOUCH,         // /user/hand/left/input/view/touch
  DCVR_CONTROLLER_A_CLICK,            // /user/hand/right/input/a/click
  DCVR_CONTROLLER_A_TOUCH,            // /user/hand/right/input/a/touch
  DCVR_CONTROLLER_B_CLICK,            // /user/hand/right/input/b/click
  DCVR_CONTROLLER_B_TOUCH,            // /user/hand/right/input/b/touch
  DCVR_CONTROLLER_X_CLICK,            // /user/hand/XXXX/input/x/click
  DCVR_CONTROLLER_X_TOUCH,            // /user/hand/XXXX/input/x/touch
  DCVR_CONTROLLER_Y_CLICK,            // /user/hand/XXXX/input/y/click
  DCVR_CONTROLLER_Y_TOUCH,            // /user/hand/XXXX/input/y/touch
  DCVR_CONTROLLER_DPAD_UP_CLICK,      // /user/hand/XXXX/input/dpad_up/click
  DCVR_CONTROLLER_DPAD_UP_TOUCH,      // /user/hand/XXXX/input/dpad_up/touch
  DCVR_CONTROLLER_DPAD_LEFT_CLICK,    // /user/hand/XXXX/input/dpad_left/click
  DCVR_CONTROLLER_DPAD_LEFT_TOUCH,    // /user/hand/XXXX/input/dpad_left/touch
  DCVR_CONTROLLER_SQUEEZE_CLICK,      // /user/hand/XXXX/input/squeeze/click
  DCVR_CONTROLLER_SQUEEZE_FORCE,      // /user/hand/XXXX/input/squeeze/force
  DCVR_CONTROLLER_SQUEEZE_TOUCH,      // /user/hand/XXXX/input/squeeze/touch
  DCVR_CONTROLLER_SQUEEZE_VALUE,      // /user/hand/XXXX/input/squeeze/value
  DCVR_CONTROLLER_TRIGGER_CLICK,      // /user/hand/XXXX/input/trigger/click
  DCVR_CONTROLLER_TRIGGER_VALUE,      // /user/hand/XXXX/input/trigger/value
  DCVR_CONTROLLER_TRIGGER_TOUCH,      // /user/hand/XXXX/input/trigger/touch
  DCVR_CONTROLLER_TRIGGER_PROXIMITY,  // /user/hand/XXXX/input/trigger/proximity
  DCVR_CONTROLLER_TRIGGER_CURL,       // /user/hand/XXXX/input/trigger/curl_fb
  DCVR_CONTROLLER_TRIGGER_SLIDE,      // /user/hand/XXXX/input/trigger/slide_fb
  DCVR_CONTROLLER_TRIGGER_FORCE,      // /user/hand/XXXX/input/trigger/force
  DCVR_CONTROLLER_BUMPER_CLICK,       // /user/hand/XXXX/input/bumper/click
  DCVR_CONTROLLER_BUMPER_TOUCH,       // /user/hand/XXXX/input/bumper/touch
  DCVR_CONTROLLER_THUMBSTICK,         // /user/hand/XXXX/input/thumbstick/{x,y}
  DCVR_CONTROLLER_THUMBSTICK_CLICK,   // /user/hand/XXXX/input/thumbstick/click
  DCVR_CONTROLLER_THUMBSTICK_TOUCH,   // /user/hand/XXXX/input/thumbstick/touch
  DCVR_CONTROLLER_THUMBREST_TOUCH,    // /user/hand/XXXX/input/thumbrest/touch
  DCVR_CONTROLLER_THUMBREST_FORCE,    // /user/hand/XXXX/input/thumbrest/force
  DCVR_CONTROLLER_THUMB_PROXIMITY,    // /user/hand/XXXX/input/thumb_resting_surfaces/proximity
  DCVR_CONTROLLER_TRACKPAD,           // /user/hand/XXXX/input/trackpad/{x,y}
  DCVR_CONTROLLER_TRACKPAD_CLICK,     // /user/hand/XXXX/input/trackpad/click
  DCVR_CONTROLLER_TRACKPAD_FORCE,     // /user/hand/XXXX/input/trackpad/force
  DCVR_CONTROLLER_TRACKPAD_TOUCH,     // /user/hand/XXXX/input/trackpad/touch
  DCVR_CONTROLLER_STYLUS_FORCE,       // /user/hand/XXXX/input/stylus_fb/force

  // XR_EXT_hand_interaction
  DCVR_CONTROLLER_PINCH_POSE,          // /user/hand/XXXX/input/pinch_ext/pose
  DCVR_CONTROLLER_PINCH_VALUE,         // /user/hand/XXXX/input/pinch_ext/value
  DCVR_CONTROLLER_PINCH_READY,         // /user/hand/XXXX/input/pinch_ext/ready_ext
  DCVR_CONTROLLER_POKE_POSE,           // /user/hand/XXXX/input/poke_ext/pose
  DCVR_CONTROLLER_AIM_ACTIVATE_VALUE,  // /user/hand/XXXX/input/aim_activate_ext/value
  DCVR_CONTROLLER_AIM_ACTIVATE_READY,  // /user/hand/XXXX/input/aim_activate_ext/ready_ext
  DCVR_CONTROLLER_GRASP_VALUE,         // /user/hand/XXXX/input/grasp_ext/value
  DCVR_CONTROLLER_GRASP_READY,         // /user/hand/XXXX/input/ready_ext/value

  DCVR_CONTROLLER_INPUT_COUNT
};

enum class dcvr_input_type {
  BOOL,
  FLOAT,
  VEC2_X,
  VEC2_Y,
  POSE,
};

struct input_data {
  dcvr_controller_input_index index;
  dcvr_input_type type;
  xrt_device_type device;
};

input_data map_input(device_id id) {
  switch (id) {
    case device_id::HEAD:
    case device_id::EYE_GAZE:
    case device_id::LEFT_CONTROLLER_HAPTIC:
    case device_id::RIGHT_CONTROLLER_HAPTIC:
    case device_id::LEFT_TRIGGER_HAPTIC:
    case device_id::RIGHT_TRIGGER_HAPTIC:
    case device_id::LEFT_THUMB_HAPTIC:
    case device_id::RIGHT_THUMB_HAPTIC:
      break;
    case device_id::LEFT_GRIP:
      return {DCVR_CONTROLLER_GRIP_POSE, dcvr_input_type::POSE, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_GRIP:
      return {DCVR_CONTROLLER_GRIP_POSE, dcvr_input_type::POSE, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_AIM:
      return {DCVR_CONTROLLER_AIM_POSE, dcvr_input_type::POSE, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_AIM:
      return {DCVR_CONTROLLER_AIM_POSE, dcvr_input_type::POSE, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_PALM:
      return {DCVR_CONTROLLER_PALM_POSE, dcvr_input_type::POSE, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_PALM:
      return {DCVR_CONTROLLER_PALM_POSE, dcvr_input_type::POSE, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_X_CLICK:
      return {DCVR_CONTROLLER_X_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_X_TOUCH:
      return {DCVR_CONTROLLER_X_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_Y_CLICK:
      return {DCVR_CONTROLLER_Y_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_Y_TOUCH:
      return {DCVR_CONTROLLER_Y_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_X_CLICK:
      return {DCVR_CONTROLLER_X_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_X_TOUCH:
      return {DCVR_CONTROLLER_X_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_Y_CLICK:
      return {DCVR_CONTROLLER_Y_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_Y_TOUCH:
      return {DCVR_CONTROLLER_Y_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::A_CLICK:
      return {DCVR_CONTROLLER_A_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::A_TOUCH:
      return {DCVR_CONTROLLER_A_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::B_CLICK:
      return {DCVR_CONTROLLER_B_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::B_TOUCH:
      return {DCVR_CONTROLLER_B_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::DPAD_UP_CLICK:
      return {DCVR_CONTROLLER_DPAD_UP_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::DPAD_UP_TOUCH:
      return {DCVR_CONTROLLER_DPAD_UP_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::DPAD_LEFT_CLICK:
      return {DCVR_CONTROLLER_DPAD_LEFT_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::DPAD_LEFT_TOUCH:
      return {DCVR_CONTROLLER_DPAD_LEFT_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_MENU_CLICK:
      return {DCVR_CONTROLLER_MENU_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_MENU_CLICK:
      return {DCVR_CONTROLLER_MENU_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_MENU_TOUCH:
      return {DCVR_CONTROLLER_MENU_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_SYSTEM_TOUCH:
      return {DCVR_CONTROLLER_SYSTEM_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::VIEW_CLICK:
      return {DCVR_CONTROLLER_VIEW_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::VIEW_TOUCH:
      return {DCVR_CONTROLLER_VIEW_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_SYSTEM_CLICK:
      return {DCVR_CONTROLLER_SYSTEM_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_SYSTEM_TOUCH:
      return {DCVR_CONTROLLER_SYSTEM_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_BUMPER_CLICK:
      return {DCVR_CONTROLLER_BUMPER_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_BUMPER_TOUCH:
      return {DCVR_CONTROLLER_BUMPER_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_BUMPER_CLICK:
      return {DCVR_CONTROLLER_BUMPER_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_BUMPER_TOUCH:
      return {DCVR_CONTROLLER_BUMPER_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_SQUEEZE_VALUE:
      return {DCVR_CONTROLLER_SQUEEZE_VALUE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_SQUEEZE_VALUE:
      return {DCVR_CONTROLLER_SQUEEZE_VALUE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_TRIGGER_VALUE:
      return {DCVR_CONTROLLER_TRIGGER_VALUE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_TRIGGER_VALUE:
      return {DCVR_CONTROLLER_TRIGGER_VALUE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_TRIGGER_TOUCH:
      return {DCVR_CONTROLLER_TRIGGER_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_TRIGGER_TOUCH:
      return {DCVR_CONTROLLER_TRIGGER_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_THUMBSTICK_X:
      return {DCVR_CONTROLLER_THUMBSTICK, dcvr_input_type::VEC2_X, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_THUMBSTICK_X:
      return {DCVR_CONTROLLER_THUMBSTICK, dcvr_input_type::VEC2_X, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_THUMBSTICK_Y:
      return {DCVR_CONTROLLER_THUMBSTICK, dcvr_input_type::VEC2_Y, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_THUMBSTICK_Y:
      return {DCVR_CONTROLLER_THUMBSTICK, dcvr_input_type::VEC2_Y, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_THUMBSTICK_CLICK:
      return {DCVR_CONTROLLER_THUMBSTICK_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_THUMBSTICK_CLICK:
      return {DCVR_CONTROLLER_THUMBSTICK_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_THUMBSTICK_TOUCH:
      return {DCVR_CONTROLLER_THUMBSTICK_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_THUMBSTICK_TOUCH:
      return {DCVR_CONTROLLER_THUMBSTICK_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_THUMBREST_TOUCH:
      return {DCVR_CONTROLLER_THUMBREST_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_THUMBREST_TOUCH:
      return {DCVR_CONTROLLER_THUMBREST_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_SQUEEZE_CLICK:
      return {DCVR_CONTROLLER_SQUEEZE_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_SQUEEZE_CLICK:
      return {DCVR_CONTROLLER_SQUEEZE_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_SQUEEZE_FORCE:
      return {DCVR_CONTROLLER_SQUEEZE_FORCE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_SQUEEZE_FORCE:
      return {DCVR_CONTROLLER_SQUEEZE_FORCE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_SQUEEZE_TOUCH:
      return {DCVR_CONTROLLER_SQUEEZE_TOUCH, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_SQUEEZE_TOUCH:
      return {DCVR_CONTROLLER_SQUEEZE_TOUCH, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_TRIGGER_CLICK:
      return {DCVR_CONTROLLER_TRIGGER_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_TRIGGER_CLICK:
      return {DCVR_CONTROLLER_TRIGGER_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_TRIGGER_PROXIMITY:
      return {DCVR_CONTROLLER_TRIGGER_PROXIMITY, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_TRIGGER_PROXIMITY:
      return {DCVR_CONTROLLER_TRIGGER_PROXIMITY, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_THUMB_PROXIMITY:
      return {DCVR_CONTROLLER_THUMB_PROXIMITY, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_THUMB_PROXIMITY:
      return {DCVR_CONTROLLER_THUMB_PROXIMITY, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_TRACKPAD_X:
      return {DCVR_CONTROLLER_TRACKPAD, dcvr_input_type::VEC2_X, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_TRACKPAD_X:
      return {DCVR_CONTROLLER_TRACKPAD, dcvr_input_type::VEC2_X, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_TRACKPAD_Y:
      return {DCVR_CONTROLLER_TRACKPAD, dcvr_input_type::VEC2_Y, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_TRACKPAD_Y:
      return {DCVR_CONTROLLER_TRACKPAD, dcvr_input_type::VEC2_Y, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_TRACKPAD_CLICK:
      return {DCVR_CONTROLLER_TRACKPAD_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_TRACKPAD_CLICK:
      return {DCVR_CONTROLLER_TRACKPAD_CLICK, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_TRACKPAD_TOUCH:
      return {DCVR_CONTROLLER_TRACKPAD_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_TRACKPAD_TOUCH:
      return {DCVR_CONTROLLER_TRACKPAD_TOUCH, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_TRACKPAD_FORCE:
      return {DCVR_CONTROLLER_TRACKPAD_FORCE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_TRACKPAD_FORCE:
      return {DCVR_CONTROLLER_TRACKPAD_FORCE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_TRIGGER_CURL:
      return {DCVR_CONTROLLER_TRIGGER_CURL, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_TRIGGER_SLIDE:
      return {DCVR_CONTROLLER_TRIGGER_SLIDE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_TRIGGER_FORCE:
      return {DCVR_CONTROLLER_TRIGGER_FORCE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_THUMBREST_FORCE:
      return {DCVR_CONTROLLER_THUMBREST_FORCE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_STYLUS_FORCE:
      return {DCVR_CONTROLLER_STYLUS_FORCE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_TRIGGER_CURL:
      return {DCVR_CONTROLLER_TRIGGER_CURL, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_TRIGGER_SLIDE:
      return {DCVR_CONTROLLER_TRIGGER_SLIDE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_TRIGGER_FORCE:
      return {DCVR_CONTROLLER_TRIGGER_FORCE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_THUMBREST_FORCE:
      return {DCVR_CONTROLLER_THUMBREST_FORCE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_STYLUS_FORCE:
      return {DCVR_CONTROLLER_STYLUS_FORCE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    // XR_EXT_hand_interaction
    case device_id::LEFT_PINCH_POSE:
      return {DCVR_CONTROLLER_PINCH_POSE, dcvr_input_type::POSE, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_PINCH_VALUE:
      return {DCVR_CONTROLLER_PINCH_VALUE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_PINCH_READY:
      return {DCVR_CONTROLLER_PINCH_READY, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_PINCH_POSE:
      return {DCVR_CONTROLLER_PINCH_POSE, dcvr_input_type::POSE, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_PINCH_VALUE:
      return {DCVR_CONTROLLER_PINCH_VALUE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_PINCH_READY:
      return {DCVR_CONTROLLER_PINCH_READY, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_POKE:
      return {DCVR_CONTROLLER_POKE_POSE, dcvr_input_type::POSE, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_POKE:
      return {DCVR_CONTROLLER_POKE_POSE, dcvr_input_type::POSE, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_AIM_ACTIVATE_VALUE:
      return {DCVR_CONTROLLER_AIM_ACTIVATE_VALUE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_AIM_ACTIVATE_READY:
      return {DCVR_CONTROLLER_AIM_ACTIVATE_READY, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_AIM_ACTIVATE_VALUE:
      return {DCVR_CONTROLLER_AIM_ACTIVATE_VALUE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_AIM_ACTIVATE_READY:
      return {DCVR_CONTROLLER_AIM_ACTIVATE_READY, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::LEFT_GRASP_VALUE:
      return {DCVR_CONTROLLER_GRASP_VALUE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::LEFT_GRASP_READY:
      return {DCVR_CONTROLLER_GRASP_READY, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER};
    case device_id::RIGHT_GRASP_VALUE:
      return {DCVR_CONTROLLER_GRASP_VALUE, dcvr_input_type::FLOAT, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    case device_id::RIGHT_GRASP_READY:
      return {DCVR_CONTROLLER_GRASP_READY, dcvr_input_type::BOOL, XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER};
    default:
      break;
  }

  throw std::range_error("bad input id " + std::string(magic_enum::enum_name(id)));
}

xrt_binding_input_pair simple_input_binding[] = {
    {XRT_INPUT_SIMPLE_SELECT_CLICK, XRT_INPUT_TOUCH_TRIGGER_VALUE},
    {XRT_INPUT_SIMPLE_MENU_CLICK, XRT_INPUT_TOUCH_MENU_CLICK},
    {XRT_INPUT_SIMPLE_GRIP_POSE, XRT_INPUT_TOUCH_GRIP_POSE},
    {XRT_INPUT_SIMPLE_AIM_POSE, XRT_INPUT_TOUCH_AIM_POSE},
    {XRT_INPUT_HAND_PINCH_POSE, XRT_INPUT_HAND_PINCH_POSE},
    {XRT_INPUT_HAND_POKE_POSE, XRT_INPUT_HAND_POKE_POSE},
};

xrt_binding_output_pair simple_output_binding[] = {
    {XRT_OUTPUT_NAME_SIMPLE_VIBRATION, XRT_OUTPUT_NAME_TOUCH_HAPTIC},
};

xrt_binding_input_pair touch_plus_input_binding[] = {
    {XRT_INPUT_TOUCH_PLUS_X_CLICK, XRT_INPUT_TOUCH_X_CLICK},
    {XRT_INPUT_TOUCH_PLUS_X_TOUCH, XRT_INPUT_TOUCH_X_TOUCH},
    {XRT_INPUT_TOUCH_PLUS_Y_CLICK, XRT_INPUT_TOUCH_Y_CLICK},
    {XRT_INPUT_TOUCH_PLUS_Y_TOUCH, XRT_INPUT_TOUCH_Y_TOUCH},
    {XRT_INPUT_TOUCH_PLUS_MENU_CLICK, XRT_INPUT_TOUCH_MENU_CLICK},
    {XRT_INPUT_TOUCH_PLUS_A_CLICK, XRT_INPUT_TOUCH_A_CLICK},
    {XRT_INPUT_TOUCH_PLUS_A_TOUCH, XRT_INPUT_TOUCH_A_TOUCH},
    {XRT_INPUT_TOUCH_PLUS_B_CLICK, XRT_INPUT_TOUCH_B_CLICK},
    {XRT_INPUT_TOUCH_PLUS_B_TOUCH, XRT_INPUT_TOUCH_B_TOUCH},
    {XRT_INPUT_TOUCH_PLUS_SYSTEM_CLICK, XRT_INPUT_TOUCH_SYSTEM_CLICK},
    {XRT_INPUT_TOUCH_PLUS_SQUEEZE_VALUE, XRT_INPUT_TOUCH_SQUEEZE_VALUE},
    {XRT_INPUT_TOUCH_PLUS_TRIGGER_TOUCH, XRT_INPUT_TOUCH_TRIGGER_TOUCH},
    {XRT_INPUT_TOUCH_PLUS_TRIGGER_PROXIMITY, XRT_INPUT_TOUCH_TRIGGER_PROXIMITY},
    {XRT_INPUT_TOUCH_PLUS_TRIGGER_VALUE, XRT_INPUT_TOUCH_TRIGGER_VALUE},
    {XRT_INPUT_TOUCH_PLUS_TRIGGER_FORCE, XRT_INPUT_TOUCH_PLUS_TRIGGER_FORCE},
    {XRT_INPUT_TOUCH_PLUS_THUMBSTICK_CLICK, XRT_INPUT_TOUCH_THUMBSTICK_CLICK},
    {XRT_INPUT_TOUCH_PLUS_THUMBSTICK_TOUCH, XRT_INPUT_TOUCH_THUMBSTICK_TOUCH},
    {XRT_INPUT_TOUCH_PLUS_THUMBSTICK, XRT_INPUT_TOUCH_THUMBSTICK},
    {XRT_INPUT_TOUCH_PLUS_THUMBREST_TOUCH, XRT_INPUT_TOUCH_THUMBREST_TOUCH},
    {XRT_INPUT_TOUCH_PLUS_GRIP_POSE, XRT_INPUT_TOUCH_GRIP_POSE},
    {XRT_INPUT_TOUCH_PLUS_AIM_POSE, XRT_INPUT_TOUCH_AIM_POSE},
    {XRT_INPUT_TOUCH_PLUS_THUMB_PROXIMITY, XRT_INPUT_TOUCH_THUMB_PROXIMITY},
    {XRT_INPUT_TOUCH_PLUS_TRIGGER_CURL, XRT_INPUT_TOUCH_PRO_TRIGGER_CURL},
    {XRT_INPUT_TOUCH_PLUS_TRIGGER_SLIDE, XRT_INPUT_TOUCH_PRO_TRIGGER_SLIDE},
    {XRT_INPUT_HAND_PINCH_POSE, XRT_INPUT_HAND_PINCH_POSE},
    {XRT_INPUT_HAND_POKE_POSE, XRT_INPUT_HAND_POKE_POSE},
};

xrt_binding_output_pair touch_plus_output_binding[] = {
    {XRT_OUTPUT_NAME_TOUCH_PLUS_HAPTIC, XRT_OUTPUT_NAME_TOUCH_HAPTIC},
};

xrt_binding_profile controller_binding_profiles[] = {
    {
        .name = XRT_DEVICE_SIMPLE_CONTROLLER,
        .inputs = simple_input_binding,
        .input_count = std::size(simple_input_binding),
        .outputs = simple_output_binding,
        .output_count = std::size(simple_output_binding),
    },
    {
        .name = XRT_DEVICE_TOUCH_PLUS_CONTROLLER,
        .inputs = touch_plus_input_binding,
        .input_count = std::size(touch_plus_input_binding),
        .outputs = touch_plus_output_binding,
        .output_count = std::size(touch_plus_output_binding),
    },
};

xrt_binding_input_pair hand_interaction_simple_input_binding[] = {
    {XRT_INPUT_SIMPLE_SELECT_CLICK, XRT_INPUT_HAND_PINCH_VALUE},
    {XRT_INPUT_SIMPLE_GRIP_POSE, XRT_INPUT_HAND_GRIP_POSE},
    {XRT_INPUT_SIMPLE_AIM_POSE, XRT_INPUT_HAND_AIM_POSE},
};

xrt_binding_profile hand_interaction_binding_profiles[] = {
    {
        .name = XRT_DEVICE_SIMPLE_CONTROLLER,
        .inputs = hand_interaction_simple_input_binding,
        .input_count = std::size(hand_interaction_simple_input_binding),
        .outputs = nullptr,
        .output_count = 0,
    },
};
}  // namespace

dcvr_controller::dcvr_controller(xrt_device_name name,
                                   int hand_id,
                                   xrt_device* hmd,
                                   dcvr::dcvr_session* cnx) : xrt_device{
                                                                    .id = u_device_id_generate(),
                                                                    .name = name,
                                                                    .device_type = hand_id == 0 ? XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER : XRT_DEVICE_TYPE_RIGHT_HAND_CONTROLLER,
                                                                    .hmd = nullptr,
                                                                    .tracking_origin = hmd->tracking_origin,
                                                                    .binding_profile_count = name != XRT_DEVICE_EXT_HAND_INTERACTION ? std::size(controller_binding_profiles) : std::size(hand_interaction_binding_profiles),
                                                                    .binding_profiles = name != XRT_DEVICE_EXT_HAND_INTERACTION ? controller_binding_profiles : hand_interaction_binding_profiles,
                                                                    .input_count = DCVR_CONTROLLER_INPUT_COUNT,
                                                                    .supported = {
                                                                        .orientation_tracking = true,
                                                                        .position_tracking = true,
                                                                        .hand_tracking = name != XRT_DEVICE_EXT_HAND_INTERACTION and cnx->get_info().hand_tracking,
                                                                    },
                                                                    .update_inputs = method_pointer<&dcvr_controller::update_inputs>,
                                                                    .get_tracked_pose = method_pointer<&dcvr_controller::get_tracked_pose>,
                                                                    .get_hand_tracking = method_pointer<&dcvr_controller::get_hand_tracking>,
                                                                    .set_output = method_pointer<&dcvr_controller::set_output>,
                                                                    .destroy = [](xrt_device*) {},
                                                                },
                                                                grip(hand_id == 0 ? device_id::LEFT_GRIP : device_id::RIGHT_GRIP),
                                                                aim(hand_id == 0 ? device_id::LEFT_AIM : device_id::RIGHT_AIM),
                                                                palm(hand_id == 0 ? device_id::LEFT_PALM : device_id::RIGHT_PALM),
                                                                pinch_ext(hand_id == 0 ? device_id::LEFT_PINCH_POSE : device_id::RIGHT_PINCH_POSE),
                                                                poke_ext(hand_id == 0 ? device_id::LEFT_POKE : device_id::RIGHT_POKE),
                                                                joints(hand_id),
                                                                inputs_array(input_count, xrt_input{}),
                                                                cnx(cnx) {
  inputs = inputs_array.data();

  // Setup input.
#define SET_INPUT(VENDOR, NAME)                                         \
  do {                                                                  \
    inputs[DCVR_CONTROLLER_##NAME].name = XRT_INPUT_##VENDOR##_##NAME; \
    inputs[DCVR_CONTROLLER_##NAME].active = true;                      \
  } while (0)

  if (auto grip_surface = configuration().grip_surface) {
    std::array<float, 3> angles = grip_surface.value();
    float deg_2_rad = std::numbers::pi / 180.0;
    xrt_vec3 rotation_angles{angles[0] * deg_2_rad, angles[1] * deg_2_rad, angles[2] * deg_2_rad};
    xrt_pose offset = XRT_POSE_IDENTITY;
    math_quat_from_euler_angles(&rotation_angles, &offset.orientation);

    palm.set_derived(&grip, offset, true);
  } else if (not cnx->get_info().palm_pose) {
    palm.set_derived(&grip, XRT_POSE_IDENTITY, false);
  }

  if (name != XRT_DEVICE_EXT_HAND_INTERACTION) {
    SET_INPUT(TOUCH, AIM_POSE);
    SET_INPUT(TOUCH, GRIP_POSE);
    SET_INPUT(GENERIC, PALM_POSE);
    SET_INPUT(HAND, PINCH_POSE);
    SET_INPUT(HAND, POKE_POSE);
    if (hand_id == 0) {
      inputs[DCVR_CONTROLLER_HAND_TRACKING_LEFT].name = XRT_INPUT_HT_UNOBSTRUCTED_LEFT;
      inputs[DCVR_CONTROLLER_HAND_TRACKING_LEFT].active = true;
      SET_INPUT(TOUCH, MENU_CLICK);
      SET_INPUT(TOUCH, X_CLICK);
      SET_INPUT(TOUCH, Y_CLICK);
      SET_INPUT(TOUCH, X_TOUCH);
      SET_INPUT(TOUCH, Y_TOUCH);
    } else {
      inputs[DCVR_CONTROLLER_HAND_TRACKING_RIGHT].name = XRT_INPUT_HT_UNOBSTRUCTED_RIGHT;
      inputs[DCVR_CONTROLLER_HAND_TRACKING_RIGHT].active = true;

      SET_INPUT(TOUCH, SYSTEM_CLICK);
      SET_INPUT(TOUCH, A_CLICK);
      SET_INPUT(TOUCH, B_CLICK);
      SET_INPUT(TOUCH, A_TOUCH);
      SET_INPUT(TOUCH, B_TOUCH);
    }
    SET_INPUT(TOUCH, SQUEEZE_VALUE);
    SET_INPUT(TOUCH, TRIGGER_VALUE);
    SET_INPUT(TOUCH, TRIGGER_TOUCH);
    SET_INPUT(TOUCH, TRIGGER_PROXIMITY);
    // Touch Plus maps curl/slide through the Touch Pro input names.
    SET_INPUT(TOUCH_PRO, TRIGGER_CURL);
    SET_INPUT(TOUCH_PRO, TRIGGER_SLIDE);
    SET_INPUT(TOUCH_PLUS, TRIGGER_FORCE);
    SET_INPUT(TOUCH, THUMBSTICK);
    SET_INPUT(TOUCH, THUMBSTICK_CLICK);
    SET_INPUT(TOUCH, THUMBSTICK_TOUCH);
    SET_INPUT(TOUCH, THUMBREST_TOUCH);
    SET_INPUT(TOUCH, THUMB_PROXIMITY);

    outputs_array = {
        {.name = XRT_OUTPUT_NAME_TOUCH_HAPTIC},
    };

    output_count = outputs_array.size();
    outputs = outputs_array.data();
  } else {
    SET_INPUT(HAND, AIM_POSE);
    SET_INPUT(HAND, GRIP_POSE);
    SET_INPUT(GENERIC, PALM_POSE);
    SET_INPUT(HAND, PINCH_POSE);
    SET_INPUT(HAND, PINCH_VALUE);
    SET_INPUT(HAND, PINCH_READY);
    SET_INPUT(HAND, POKE_POSE);
    SET_INPUT(HAND, AIM_ACTIVATE_VALUE);
    SET_INPUT(HAND, AIM_ACTIVATE_READY);
    SET_INPUT(HAND, GRASP_VALUE);
    SET_INPUT(HAND, GRASP_READY);
  }

#undef SET_INPUT
  inputs_staging = inputs_array;

  auto name_str = std::format("DCVR {} {}", hand_id == 0 ? "left" : "right", name != XRT_DEVICE_EXT_HAND_INTERACTION ? "controller" : "hand interaction");
  // Print name.
  strcpy(str, name_str.c_str());
  strcpy(serial, name_str.c_str());
}

xrt_result_t dcvr_controller::update_inputs() {
  std::lock_guard _{mutex};
  inputs_array = inputs_staging;
  return XRT_SUCCESS;
}

void dcvr_controller::set_inputs(const from_headset::inputs& inputs, const clock_offset& clock_offset) {
  std::lock_guard lock{mutex};
  for (auto& input : inputs_staging) {
    switch (XRT_GET_INPUT_TYPE(input.name)) {
      case XRT_INPUT_TYPE_VEC1_ZERO_TO_ONE:
      case XRT_INPUT_TYPE_VEC1_MINUS_ONE_TO_ONE:
      case XRT_INPUT_TYPE_VEC2_MINUS_ONE_TO_ONE:
      case XRT_INPUT_TYPE_VEC3_MINUS_ONE_TO_ONE:
      case XRT_INPUT_TYPE_BOOLEAN:
        input.active = false;
      case XRT_INPUT_TYPE_POSE:
      case XRT_INPUT_TYPE_HAND_TRACKING:
      case XRT_INPUT_TYPE_FACE_TRACKING:
      case XRT_INPUT_TYPE_BODY_TRACKING:
        break;
    }
  }

  for (const auto& input : inputs.values) {
    U_LOG_D("dcvr_controller(%s) recv %s = %f",
            device_type == XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER ? "left" : "right",
            std::string(magic_enum::enum_name(input.id)).c_str(),
            input.value);
    // Gamepad inputs are handled by dcvr_gamepad
    if (input.id >= device_id::GAMEPAD_MENU_CLICK)
      continue;
    int64_t last_change_time = input.last_change_time ? clock_offset.from_headset(input.last_change_time) : 0;
    auto [index, type, device] = map_input(input.id);
    if (device != device_type)
      continue;
    assert(index > 0 and index < input_count);
    inputs_staging[index].timestamp = last_change_time;
    inputs_staging[index].active = true;
    switch (type) {
      case dcvr_input_type::BOOL:
        inputs_staging[index].value.boolean = (input.value != 0);
        break;
      case dcvr_input_type::FLOAT:
        inputs_staging[index].value.vec1.x = input.value;
        break;
      case dcvr_input_type::VEC2_X:
        inputs_staging[index].value.vec2.x = input.value;
        break;
      case dcvr_input_type::VEC2_Y:
        inputs_staging[index].value.vec2.y = input.value;
        break;
      case dcvr_input_type::POSE:
        // Pose should not be in the inputs array
        U_LOG_W("Unexpected input id %d", int(input.id));
    }
  }
}

xrt_result_t dcvr_controller::get_tracked_pose(xrt_input_name name, int64_t at_timestamp_ns, xrt_space_relation* res) {
  XrTime production_timestamp;
  device_id device;
  XrTime now = os_monotonic_get_ns();
  auto target_ns = std::min(at_timestamp_ns, now + max_extrapolation_ns);
  switch (name) {
    case XRT_INPUT_TOUCH_AIM_POSE:
    case XRT_INPUT_HAND_AIM_POSE:
      std::tie(production_timestamp, *res, device) = aim.get_pose_at(target_ns);
      break;
    case XRT_INPUT_TOUCH_GRIP_POSE:
    case XRT_INPUT_HAND_GRIP_POSE:
      std::tie(production_timestamp, *res, device) = grip.get_pose_at(target_ns);
      break;
    case XRT_INPUT_GENERIC_PALM_POSE:
      std::tie(production_timestamp, *res, device) = palm.get_pose_at(target_ns);
      break;
    case XRT_INPUT_HAND_PINCH_POSE:
      std::tie(production_timestamp, *res, device) = pinch_ext.get_pose_at(target_ns);
      break;
    case XRT_INPUT_HAND_POKE_POSE:
      std::tie(production_timestamp, *res, device) = poke_ext.get_pose_at(target_ns);
      break;
    default:
      U_LOG_XDEV_UNSUPPORTED_INPUT(this, u_log_get_global_level(), name);
      return XRT_ERROR_INPUT_UNSUPPORTED;
  }
  cnx->add_tracking_request(device, at_timestamp_ns, production_timestamp, now);
  return XRT_SUCCESS;
}

xrt_result_t dcvr_controller::get_hand_tracking(xrt_input_name name, int64_t desired_timestamp_ns, xrt_hand_joint_set* out_value, int64_t* out_timestamp_ns) {
  switch (name) {
    case XRT_INPUT_HT_UNOBSTRUCTED_LEFT:
    case XRT_INPUT_HT_UNOBSTRUCTED_RIGHT: {
      *out_timestamp_ns = desired_timestamp_ns;
      XrTime production_timestamp;
      std::tie(production_timestamp, *out_value) = joints.get_at(desired_timestamp_ns);
      cnx->add_tracking_request(joints.hand_id == 0 ? device_id::LEFT_HAND : device_id::RIGHT_HAND, desired_timestamp_ns, production_timestamp);
      return XRT_SUCCESS;
    }

    default:
      U_LOG_XDEV_UNSUPPORTED_INPUT(this, u_log_get_global_level(), name);
      return XRT_ERROR_INPUT_UNSUPPORTED;
  }
}

void dcvr_controller::set_derived_pose(const from_headset::derived_pose& derived) {
  auto list = [this](device_id id) -> pose_list* {
    for (auto item : {&grip, &aim, &palm, &pinch_ext, &poke_ext}) {
      if (item->device == id)
        return item;
    }
    return nullptr;
  };
  auto source = list(derived.source);
  auto target = list(derived.target);
  if (source and target)
    target->set_derived(source, xrt_cast(derived.relation));
}

void dcvr_controller::update_tracking(const from_headset::tracking& tracking, const clock_offset& offset) {
  aim.update_tracking(tracking, offset);
  grip.update_tracking(tracking, offset);
  palm.update_tracking(tracking, offset);
  pinch_ext.update_tracking(tracking, offset);
  poke_ext.update_tracking(tracking, offset);
}

void dcvr_controller::update_hand_tracking(const from_headset::hand_tracking& tracking, const clock_offset& offset) {
  joints.update_tracking(tracking, offset);
}

xrt_result_t dcvr_controller::set_output(xrt_output_name name, const xrt_output_value* value) {
  if (name != XRT_OUTPUT_NAME_TOUCH_HAPTIC)
    return XRT_ERROR_OUTPUT_UNSUPPORTED;
  const bool left = device_type == XRT_DEVICE_TYPE_LEFT_HAND_CONTROLLER;
  device_id id = left ? device_id::LEFT_CONTROLLER_HAPTIC : device_id::RIGHT_CONTROLLER_HAPTIC;

  try {
    cnx->send_stream(to_headset::haptics{
        .id = id,
        .duration = std::chrono::nanoseconds(value->vibration.duration_ns),
        .frequency = value->vibration.frequency,
        .amplitude = value->vibration.amplitude});
  } catch (...) {
    return XRT_ERROR_OUTPUT_REQUEST_FAILURE;
  }
  return XRT_SUCCESS;
}

void dcvr_controller::reset_history() {
  grip.reset();
  aim.reset();
  palm.reset();
  pinch_ext.reset();
  poke_ext.reset();
}

}  // namespace dcvr
