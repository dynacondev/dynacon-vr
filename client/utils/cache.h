#pragma once

#include <concepts>
#include <memory>
#include <unordered_map>

#include "utils/thread_safe.h"

namespace utils {
template <typename Key, typename Asset, typename Loader>
class cache {
  Loader loader_;

  thread_safe<std::unordered_map<Key, std::shared_ptr<Asset>>> entries;

 public:
  template <typename... Args>
  cache(Args&&... args) : loader_(std::forward<Args>(args)...) {}

  template <typename... Args>
    requires std::invocable<Loader, Args...>
  std::shared_ptr<Asset> load(const Key& key, Args&&... args) {
    auto _ = entries.lock();

    auto iter = _->find(key);
    if (iter != _->end())
      return iter->second;

    return _->emplace(key, loader_(std::forward<Args>(args)...)).first->second;
  }

  template <typename... Args>
  std::shared_ptr<Asset> load_uncached(Args&&... args) {
    return loader_(std::forward<Args>(args)...);
  }

  void clear() {
    auto _ = entries.lock();
    _->clear();
  }

  void remove(const Key& key) {
    auto _ = entries.lock();
    _->erase(key);
  }

  Loader& loader() {
    return loader_;
  }

  const Loader& loader() const {
    return loader_;
  }
};
}  // namespace utils
