#pragma once

// Shared foveation-run expansion: compact per-eye runs -> direct
// packed-index map, baking the loop->render scale. Used by the verdict
// (SUBxSUB taps per loop pixel) and the VR-depth debug viz (1 tap per
// viz pixel). Identical math in both: out[u] covers render pixels
// [u*render/merge, (u+1)*render/merge), uniformly floored.

#include <algorithm>
#include <cstdint>
#include <vector>

inline void expand_foveation_axis(const std::vector<uint16_t>& runs, int render_n, int merge_n, int packed_n, uint32_t* out) {
  if (render_n <= 0 or merge_n <= 0) {
    for (int u = 0; u < merge_n; ++u)
      out[u] = 0;
    return;
  }
  if (runs.empty()) {
    for (int u = 0; u < merge_n; ++u)
      out[u] = packed_n > 0 ? (uint32_t)std::min<int64_t>((int64_t)u * packed_n / merge_n, packed_n - 1) : 0;
    return;
  }
  // Direct map: render pixel -> packed texel.
  std::vector<uint32_t> r2p;
  r2p.reserve((size_t)render_n);
  const int n_ratio = (int)(runs.size() - 1) / 2;
  uint32_t packed = 0;
  for (size_t i = 0; i < runs.size() and (int) r2p.size() < render_n; ++i) {
    int ratio = std::abs(n_ratio - (int)i) + 1;
    for (uint16_t k = 0; k < runs[i] and (int) r2p.size() < render_n; ++k) {
      for (int r = 0; r < ratio and (int) r2p.size() < render_n; ++r)
        r2p.push_back(packed + k);
    }
    packed += runs[i];
  }
  while ((int)r2p.size() < render_n)
    r2p.push_back(r2p.empty() ? 0 : r2p.back());
  const uint32_t packed_max = packed_n > 0 ? (uint32_t)packed_n - 1 : 0;
  for (int u = 0; u < merge_n; ++u) {
    int64_t r = (int64_t)u * render_n / merge_n;
    uint32_t v = r2p[(size_t)std::min<int64_t>(r, render_n - 1)];
    // Clamp to the packed range: the runs should tile exactly it,
    // but an overrun here would read the other eye's half (eye 0)
    // or ClampToEdge texels (eye 1) — silent wrong depth.
    out[u] = packed_n > 0 ? std::min(v, packed_max) : 0;
  }
}
