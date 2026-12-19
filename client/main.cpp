#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/types.h>

#include "application.h"
#include "scenes/lobby.h"
#include "spdlog/async.h"
#include "spdlog/spdlog.h"
#include "version.h"

#ifdef __ANDROID__
#include <android/native_window.h>
#include <android_native_app_glue.h>

#include "spdlog/sinks/android_sink.h"
#else
#include "spdlog/sinks/stdout_color_sinks.h"
#endif

#ifdef __ANDROID__
void real_main(android_app* native_app)
#else
void real_main()
#endif
{
  if (dcvr::is_tag)
    spdlog::info("Starting DCVR version {}", dcvr::display_version());
  else
    spdlog::info("Starting DCVR version {} ({})", dcvr::display_version(), dcvr::git_commit);
  try {
    application_info info;
#ifdef __ANDROID__
    info.native_app = native_app;
#endif
    info.name = "DCVR";
    info.version = VK_MAKE_VERSION(1, 0, 0);
    application app(info);

    app.push_scene<scenes::lobby>();

    app.run();
  } catch (std::exception& e) {
    spdlog::error("Caught exception: \"{}\"", e.what());
  } catch (...) {
    spdlog::error("Caught unknown exception");
  }

#ifdef __ANDROID__
  ANativeActivity_finish(native_app->activity);

  // Read all pending events.
  while (!native_app->destroyRequested) {
    int events;
    struct android_poll_source* source;

    while (ALooper_pollOnce(100, nullptr, &events, (void**)&source) >= 0) {
      // Process this event.
      if (source != nullptr)
        source->process(native_app, source);
    }
  }
  // Flush the async log queue before exiting (exit() skips static
  // destructors, so the tail would otherwise be lost).
  spdlog::shutdown();
  exit(0);
#endif
}

#ifdef __ANDROID__
void android_main(android_app* native_app) {
  // Async logging: every log call (including the render thread's
  // per-frame tuning lines) only enqueues; the logcat/IPC write
  // happens on this worker. That removes logd backpressure stalls
  // from all time-critical threads. Queue is deep (8192) and the
  // policy blocks rather than drops, so no diagnostic is lost in
  // practice; a wedged logd would show as multi-second log gaps.
  spdlog::init_thread_pool(8192, 1);
  static auto logger = std::make_shared<spdlog::async_logger>(
      "DCVR",
      std::make_shared<spdlog::sinks::android_sink_mt>("DCVR"),
      spdlog::thread_pool(),
      spdlog::async_overflow_policy::block);

  spdlog::set_default_logger(logger);

  real_main(native_app);
}
#else
int main(int argc, char* argv[]) {
  spdlog::init_thread_pool(8192, 1);
  static auto logger = std::make_shared<spdlog::async_logger>(
      "DCVR",
      std::make_shared<spdlog::sinks::stdout_color_sink_mt>(),
      spdlog::thread_pool(),
      spdlog::async_overflow_policy::block);
  spdlog::set_default_logger(logger);

  char* loglevel = getenv("DCVR_LOGLEVEL");
  if (loglevel) {
    if (!strcasecmp(loglevel, "trace"))
      spdlog::set_level(spdlog::level::trace);
    else if (!strcasecmp(loglevel, "debug"))
      spdlog::set_level(spdlog::level::debug);
    else if (!strcasecmp(loglevel, "info"))
      spdlog::set_level(spdlog::level::info);
    else if (!strcasecmp(loglevel, "warning"))
      spdlog::set_level(spdlog::level::warn);
    else if (!strcasecmp(loglevel, "error"))
      spdlog::set_level(spdlog::level::err);
    else if (!strcasecmp(loglevel, "critical"))
      spdlog::set_level(spdlog::level::critical);
    else if (!strcasecmp(loglevel, "off"))
      spdlog::set_level(spdlog::level::off);
    else
      spdlog::warn("Invalid value for DCVR_LOGLEVEL environment variable");
  }

  real_main();
}
#endif
