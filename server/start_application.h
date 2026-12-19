#pragma once

#include <glib.h>
#include <sys/types.h>

#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace dcvr {

class children_manager {
 public:
  virtual ~children_manager();

  virtual void start_application(const std::vector<std::string>&, const std::optional<std::string>& path = {}) = 0;
  void start_application(const std::string&, const std::optional<std::string>& path = {});

  virtual bool running() const = 0;

  virtual void stop() = 0;
};

// Start applications using fork+exec
class forked_children : public children_manager {
  struct watches {
    guint child = 0;
    guint kill = 0;
  };
  std::unordered_map<pid_t, watches> children;
  std::function<void()> state_changed_cb;

 public:
  forked_children(std::function<void()> state_changed_cb);
  virtual ~forked_children();

  void start_application(const std::vector<std::string>&, const std::optional<std::string>& path) override;

  // true if any unit started by this object is still running
  bool running() const override;

  void stop() override;
};

void display_child_status(int wstatus, const std::string& name);
}  // namespace dcvr
