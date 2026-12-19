#include "sleep_inhibitor.h"

#include <gio/gio.h>
#include <glib.h>
#include <unistd.h>

#include <iostream>

sleep_inhibitor::sleep_inhibitor() {
  GError* error = nullptr;
  GDBusProxy* proxy = g_dbus_proxy_new_for_bus_sync(
      G_BUS_TYPE_SYSTEM,
      G_DBUS_PROXY_FLAGS_NONE,
      nullptr,
      "org.freedesktop.login1",
      "/org/freedesktop/login1",
      "org.freedesktop.login1.Manager",
      nullptr,
      &error);

  if (error) {
    std::cerr << "Cannot create DBus proxy for org.freedesktop.login1: " << error->message << std::endl;
    g_error_free(error);
    return;
  }

  GUnixFDList* fd_list;

  GVariant* output = g_dbus_proxy_call_with_unix_fd_list_sync(
      proxy,
      "Inhibit",
      g_variant_new(
          "(ssss)",
          "sleep:idle",                 // What
          "DCVR",                      // Who
          "A DCVR session is active",  // Why
          "block"),                     // Mode
      G_DBUS_CALL_FLAGS_NONE,
      -1,        // timeout_msec
      nullptr,   // fd_list
      &fd_list,  // out_fd_list
      nullptr,   // cancellable
      &error);

  if (error) {
    std::cerr << "Cannot inhibit sleep: " << error->message << std::endl;
    g_error_free(error);
    return;
  }

  int fd_index;
  g_variant_get(output, "(h)", &fd_index);

  int fd_count;
  int* fds = g_unix_fd_list_steal_fds(fd_list, &fd_count);

  if (fd_index < fd_count)
    fd = fds[fd_index];

  g_free(fds);

  g_variant_unref(output);
  g_object_unref(fd_list);
}

sleep_inhibitor::~sleep_inhibitor() {
  if (fd >= 0)
    close(fd);
}
