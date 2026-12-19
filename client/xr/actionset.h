#pragma once

#include <openxr/openxr.h>

#include <string>
#include <vector>

#include "utils/handle.h"

namespace xr {
class instance;

class actionset : public utils::handle<XrActionSet, xrDestroyActionSet> {
  instance* inst;

 public:
  actionset() = default;
  actionset(instance& inst, const std::string& name, const std::string& localized_name, uint32_t priority = 0);
  actionset(actionset&&) = default;
  actionset& operator=(actionset&&) = default;

  XrAction create_action(XrActionType type, const std::string& name, const std::string& localized_name, const std::vector<std::string>& subactionpaths = {});

  XrAction create_action(XrActionType type, const std::string& name, const std::vector<std::string>& subactionpaths = {}) {
    return create_action(type, name, name, subactionpaths);
  }
};
}  // namespace xr
