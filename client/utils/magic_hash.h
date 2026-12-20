#pragma once

#include <vulkan/vulkan.hpp>

#include <bit>
#include <boost/pfr/core.hpp>
#include <type_traits>

namespace utils {
template <typename T>
struct is_vk_flags : std::false_type {};

template <typename T>
struct is_vk_flags<vk::Flags<T>> : std::true_type {};

template <typename T>
struct is_std_vector : std::false_type {};

template <typename T, typename Allocator>
struct is_std_vector<std::vector<T, Allocator>> : std::true_type {};

template <typename T>
struct magic_hash {
  std::size_t operator()(const T& info) const noexcept {
    size_t h = 0;

    boost::pfr::for_each_field(info, [&](const auto& member) {
      using U = std::remove_cvref_t<decltype(member)>;

      if constexpr (is_vk_flags<U>::value) {
        using V = U::MaskType;
        std::hash<V> hasher;
        h = std::rotl(h, 5) ^ hasher(static_cast<V>(member));
      } else if constexpr (is_std_vector<U>::value) {
        std::hash<typename U::value_type> hasher;
        for (const auto& i : member)
          h = std::rotl(h, 5) ^ hasher(i);
      } else {
        std::hash<U> hasher;
        h = std::rotl(h, 5) ^ hasher(member);
      }
    });

    return h;
  }
};
}  // namespace utils
