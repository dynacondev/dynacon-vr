#pragma once

#include <cstdint>
#include <mutex>
#include <variant>

#include "packets.h"

namespace dcvr {

class idr_handler {
 public:
  virtual ~idr_handler();
  virtual void on_feedback(const from_headset::feedback&) = 0;
  virtual void reset() = 0;
  virtual bool should_skip(uint64_t frame_id, uint8_t stream_idx) = 0;
};

// handler for unknown P-frames
// any lost frame triggers an I-frame
// skip frames until th I frame is received
class default_idr_handler : public idr_handler {
  std::mutex mutex;
  struct need_idr {};
  struct wait_idr_feedback {
    uint64_t idr_id;
  };
  struct running {
    uint64_t last_ack;
  };
  std::variant<need_idr, wait_idr_feedback, running> state;
  std::vector<uint64_t> non_ref_frames{512, uint64_t(-1)};

 public:
  enum class frame_type {
    i,
    p,
  };

  void on_feedback(const from_headset::feedback&) override;
  void reset() override;
  bool should_skip(uint64_t frame_id, uint8_t stream_idx) override;
  void set_non_ref(uint64_t frame_index);
  bool is_non_ref_frame(uint64_t frame_index);
  frame_type get_type(uint64_t frame_index, uint8_t stream_idx);
};
}  // namespace dcvr
