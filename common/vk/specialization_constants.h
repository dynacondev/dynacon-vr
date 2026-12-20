#pragma once

#include <vulkan/vulkan.hpp>

#include <array>
#include <cstdint>
#include <tuple>
#include <type_traits>

template <typename... Args>
class specialization_constants {
  // Decay: callers may pass lvalues (e.g. named float locals), which
  // would deduce to reference types. Storing references would make
  // the offset table garbage (address-of-referent minus address-of-
  // tuple) and hand the driver pointers instead of values — a
  // release-only driver fault. Values are always what we want.
  std::tuple<std::decay_t<Args>...> values;
  std::array<vk::SpecializationMapEntry, sizeof...(Args)> entries;
  vk::SpecializationInfo info_;

  specialization_constants(specialization_constants&&) = delete;
  specialization_constants(const specialization_constants&) = delete;
  specialization_constants& operator=(const specialization_constants&) = delete;
  specialization_constants& operator=(specialization_constants&&) = delete;

  template <uint32_t i = sizeof...(Args) - 1>
  void fill_entries() {
    entries[i] = vk::SpecializationMapEntry{
        .constantID = i,
        .offset = uint32_t(uintptr_t(std::addressof(std::get<i>(values))) - uintptr_t(std::addressof(values))),
        .size = sizeof(std::get<i>(values)),
    };
    if constexpr (i > 0)
      fill_entries<i - 1>();
  }

 public:
  specialization_constants(Args&&... args) : values(std::forward<Args>(args)...),
                                             info_{
                                                 .mapEntryCount = uint32_t(entries.size()),
                                                 .pMapEntries = entries.data(),
                                                 .dataSize = sizeof(values),
                                                 .pData = &values,
                                             } {
    if constexpr (sizeof...(Args) == 1) {
      info_.dataSize = sizeof(std::get<0>(values));
      info_.pData = &std::get<0>(values);
      entries = {vk::SpecializationMapEntry{
          .size = info_.dataSize,
      }};
    } else
      fill_entries();
  }

  operator vk::SpecializationInfo*() {
    return &info_;
  }

  vk::SpecializationInfo* info() {
    return &info_;
  }

  template <uint32_t i>
  auto& data() {
    return std::get<i>(values);
  }
};

template <typename... Args>
specialization_constants<Args...> make_specialization_constants(Args&&... args) {
  return specialization_constants<Args...>(std::forward<Args>(args)...);
}
