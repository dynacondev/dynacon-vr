// Smoke test for the hermetic Perfetto SDK (v51.0 http_files). Mirrors
// server/utils/wivrn_trace.cpp: categories + tracks + an in-process tracing
// session that starts and stops without a daemon, GPU, or host install.
#include <perfetto.h>

#include <cassert>

PERFETTO_DEFINE_CATEGORIES(
    perfetto::Category("smoke").SetDescription("Build smoke test"));

PERFETTO_TRACK_EVENT_STATIC_STORAGE();

int main() {
  perfetto::TracingInitArgs args;
  args.backends |= perfetto::kInProcessBackend;
  perfetto::Tracing::Initialize(args);
  perfetto::TrackEvent::Register();

  perfetto::Track track(1);
  TRACE_EVENT_BEGIN("smoke", "span", perfetto::Track(track));
  TRACE_EVENT_END("smoke", perfetto::Track(track));

  auto session = perfetto::Tracing::NewTrace(perfetto::kInProcessBackend);
  assert(session);
  session->Setup(perfetto::TraceConfig());
  session->StartBlocking();
  session->StopBlocking();
  return 0;
}
