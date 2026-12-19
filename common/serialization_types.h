#pragma once

#include <cstdint>
#include <memory>

namespace dcvr {

// Intended to be the last element of a serializable type
// contains the data referenced by spans
struct data_holder {
  std::shared_ptr<uint8_t[]> c;
};

}  // namespace dcvr
