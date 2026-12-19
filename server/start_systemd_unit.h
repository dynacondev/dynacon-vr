#pragma once

#include <gio/gio.h>

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "start_application.h"
#include "systemd_manager.h"
#include "systemd_unit.h"

namespace dcvr {

// Start applications in transient units
class systemd_units_manager : public children_manager {
  struct deleter {
    void operator()(systemdManager*);
    void operator()(unitUnit*);
  };
  GDBusConnection* connection;
  std::unique_ptr<systemdManager, deleter> proxy;
  std::unordered_map<std::string, std::string> jobs;
  std::unordered_set<std::unique_ptr<unitUnit, deleter>> units;

  std::function<void()> state_changed_cb;

 public:
  systemd_units_manager(GDBusConnection* connection, std::function<void()> state_changed_cb);

  // create and start the transient unit
  void start_application(const std::vector<std::string>&, const std::optional<std::string>& path) override;

  // true if any unit started by this object is still running
  bool running() const override;

  void stop() override;

 private:
  static void on_job_removed(
      systemdManagerProxy* proxy,
      guint32 id,
      gchar* job,
      gchar* unit,
      gchar* result,
      void* self);

  static void on_unit_result(
      unitUnit* proxy,
      const GParamSpec* pspec,
      void* self);
};
}  // namespace dcvr
