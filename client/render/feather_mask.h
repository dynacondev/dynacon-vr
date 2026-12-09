/*
 * WiVRn VR streaming
 * Copyright (C) 2026  Guillaume Meunier <guillaume.meunier@centraliens.net>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#pragma once

// Feathered passthrough window mask.
//
// Per frame (both eyes): rasterize the calibrated mesh silhouette binary
// at quarter resolution into intermediate A, separable Gaussian blur H into
// B and V upscale into the submitted quarter-res swapchain image (the
// compositor's bilinear step is the final upscale, free). The blur
// decouples feather width from shape resolution: opaque interiors stay
// pixel-exact while the band is genuinely smooth (robust to the
// compositor sampling with or without filtering). Fixed 5-tap kernel
// (sigma 2, tails truncated); feather-px maps to tap spread, clamped
// 0..32 (spread = f/48 at quarter res; f=0 runs the same path with an
// identity blur and keeps the AA band).
//
// Feathering is internal-only: a separable box-min erosion runs on the
// blur input, so the blur band lands inside the silhouette instead of
// straddling it — exact inset for any feather width (two 1D min passes
// compose a (2r+1)^2 box, r = ceil bleed). Reversed cuts erode
// consistently with fills (coverage erosion grows holes, shrinks fills).
//
// Swapchain images only allow COLOR_ATTACHMENT output, which is why the
// silhouette is a raster pass and not a buffer copy.

#include <openxr/openxr.h>

#include <algorithm>
#include <array>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <vulkan/vulkan_raii.hpp>

#include "render/passthrough_mesh.h"
#include "vk/allocation.h"

class feather_mask_renderer {
 public:
  feather_mask_renderer(vk::raii::Device& device,
                        vk::raii::PhysicalDevice& physical_device,
                        vk::Format format);

  // Shared driver pipeline cache (one per device): every renderer
  // compiles identical pipelines, so the first build populates the
  // cache and the rest hit it (~85ms once per session, not per group).
  // Held by each renderer, so the cache outlives its users but dies
  // with the last one (no shutdown-order hazard). Render-thread only.
  static std::shared_ptr<vk::raii::PipelineCache> pipeline_cache(vk::raii::Device& device);
  // Force a first build now (e.g. at first video swapchain, before any
  // map exists) instead of paying driver compiles on the first visible
  // frame. A throwaway renderer populates the cache above.
  static void warm_pipelines(vk::raii::Device& device, vk::raii::PhysicalDevice& physical_device, vk::Format format);

  // (Re)upload one object's mesh buffers under its key. Synchronous
  // (device idle on replace); call when idle, e.g. on map change, not
  // per frame. Empty soup erases the entry.
  void set_mesh(const std::string& key, const passthrough_mesh::triangle_soup& soup);
  void remove_mesh(const std::string& key);
  // Model-space AABB for frustum skip (nullopt = unknown key: keep the
  // draw). Computed once at upload; the draws filter in stream.cpp
  // consults it before acquire, so fully-culled groups cost nothing.
  std::optional<std::pair<glm::vec3, glm::vec3>> mesh_bounds(const std::string& key) const;

  // Borrowed submitted-image array view (both layers) for the
  // merge pass: the just-recorded image's multiview color
  // view, sampled (not rendered) by the merge. Built for every
  // recorded image alongside the framebuffers, so any image a group
  // recorded this frame has one. Null when unknown (retired image
  // or never recorded): the caller must skip the input loudly,
  // never silently. Same borrowed lifetime as the mesh buffers
  // above (dies with reset_targets(), waitIdle'd upstream).
  vk::ImageView submitted_view_array(vk::Image image) const;

  // One silhouette draw: which uploaded mesh, per-eye transforms, and
  // the first-acquisition fade opacity (presence 0..1 for both
  // polarities; the renderer pushes 1 - fade as the cut strength for
  // reversed draws). Reversed draws (3d-passthrough-reversed) cut the
  // mask instead of filling it, depth-tested against the positives so a
  // distant negative behind a nearer window never cuts it. Callers must
  // sort positives before reversed (the renderer resolves polarity in
  // two passes, but within-polarity order is draw order as before).
  // Split-union note: depth testing is per-group (per union), so a
  // reversed cut only resolves against the positives in its own union.
  // Cross-union occlusion is accepted as rare (documented tradeoff:
  // reversed meshes upload into every union but test independently).
  struct instance_draw {
    std::string mesh;
    std::array<glm::mat4, 2> mvp;
    float opacity = 1;
    bool reverse = false;
  };

  // Feather spread from feather-px (shared with the scene only for
  // diagnostics): clamped 0..32, spread = f/48 at quarter res. Single
  // source of truth for the blur/erode mapping.
  static float spread_for_feather(float feather_px) {
    float f = std::clamp(feather_px, 0.f, 32.f);
    return f / 48.f;
  }

  // Per-record host-side cost breakdown (steady_clock, milliseconds).
  // Filled when record() gets a non-null out-pointer; all zeros on
  // early-out paths. Permanent diagnostics: the stream scene sums these
  // per frame into the Statistics plots and a periodic logcat line.
  // GPU cost per group comes from timestamp brackets the caller writes
  // around record() (one group = one blur stack = the GPU unit of
  // interest); CPU sections here identify the host-hot stage.
  struct mask_stage_cpu {
    double raster_ms = 0;  // Stage 1 silhouettes at quarter res
    double erode_ms = 0;   // separable box-min erosion (H+V, any radius)
    double blur_ms = 0;    // blur H+V (spread-scaled single kernel)
    double punch_ms = 0;   // marker-window cutout punch
    double depth_ms = 0;   // sensor reveal MAX pass (3d-depth-passthrough, 0 when off)
    double total_ms = 0;   // whole record() body, incl. target setup
    size_t draws = 0;      // drawIndexed calls: silhouettes (one per MV
                           // broadcast)
    float box_frac = 1;    // scissor-box area fraction (0-1) at working
                           // res; 1 = fullscreen fallback. Diagnostic for
                           // cull effectiveness (log only, no plot).
  };

  // Record silhouettes + blur chain for both eyes into the layers of an
  // acquired swapchain image. No-op when no mesh is set. The image must
  // be unused (UNDEFINED is fine); it is left in COLOR_ATTACHMENT_OPTIMAL
  // for the compositor. extent sizes the intermediates (full working);
  // out_extent is the submitted quarter-res image (V writes quarter pixels,
  // the compositor upscales on submit). Feather maps to blur spread as
  // documented; rasterize=false clears only.
  // Cutouts are world-space quads (two triangles each) punched crisp
  // through the finished mask at full alpha (mask 1 = reality), sharing
  // one view-only MVP. Optional sensor reveal (depth_reveal above,
  // null = off) ORs the sensor test into the working alpha (binary)
  // before the blur chain.
  // Sensor reveal for 3d-depth-passthrough (optional, null = off):
  // resampled sensor heightfield + merged copy (borrowed views,
  // same-frame use only — same discipline as submitted_view_array
  // above) plus the config bias. When set, record() runs the reveal
  // pass (single sensor<copy+bias test ORed into the working alpha)
  // right after the silhouette raster and before the
  // erode/blur chain, so the reveal feathers with the group. The
  // write-back twin (sensor depths into the shared layer) is a
  // union_merge pass the scene records after this returns.
  struct depth_reveal {
    vk::ImageView sensor_view = nullptr;  // R16F array, sync-eye grid, hands in
    vk::ImageView copy_view = nullptr;    // R16F array, same grid
    float bias = 0;
  };

  void record(vk::raii::CommandBuffer& cmd,
              vk::Image image,
              vk::Extent2D extent,
              const std::vector<instance_draw>& draws,
              bool rasterize,
              float feather_px,
              const std::vector<std::array<glm::vec3, 6>>& cutouts,
              const std::array<glm::mat4, 2>& cutout_mvp,
              mask_stage_cpu* cpu_stats,
              vk::Extent2D out_extent,
              const depth_reveal* reveal = nullptr);

  // Hidden proximity record (3d-passthrough-hidden): hard-edged
  // near-field reveal, submit-merged into the single merged layer.
  // Dedicated path beside record()
  // (shared logic untouched): RP1 rasters the proximity shapes
  // (spheres + body cylinders) into a
  // depth field, RP2 rasters the silhouettes with a depth test against
  // it, so only in-radius fragments write mask. Quarter-res working +
  // submit; direct raster (no blur/erode ever).
  // spheres/cylinders: one MVP pair per proximity volume (model =
  // translate(center) * scale(radius) for spheres, translate(column
  // center) * scale(r, depth/2, r) for the head-hung body columns),
  // stream-built so this stays timebase-free. Safety theorem baked
  // in: LESS accumulates the furthest proximity exit (max distance),
  // OVER-reveal (front-of-shape imprecision, accepted); GREATER here
  // would under-reveal (unsafe miss) and is forbidden.
  // The proximity field is a feather-owned D24S8 2-layer image (one
  // raster per frame): RP1 renders into it, RP2 tests the silhouettes
  // against it. Extent always equals the mask working extent (both
  // (re)created from the same quarter-res in the scene prewarm).
  // One draw per silhouette: which uploaded mesh, per-eye transforms,
  // opacity, and the full-res pixel bounds per eye (scaled to the mask
  // extent for a per-draw scissor — two MV begins total here: the
  // proximity field (spheres plus body cylinders) then the silhouettes,
  // one draw per item each).
  struct hidden_draw {
    std::string mesh;
    std::array<glm::mat4, 2> mvp;
    float opacity = 1;
    std::array<std::array<float, 4>, 2> px;  // full-res x0,y0,x1,y1 per eye
  };
  struct hidden_cpu {
    double raster_ms = 0;
    int draws = 0;
  };
  // Ensure the hidden proximity field image for an extent (idempotent,
  // change-gated). Public so the scene can create it in the prewarm
  // (ahead of the mask record that renders into it); waitIdle inside
  // on rebuild. Returns true when (re)created: the sphere
  // framebuffers built in ensure_hidden bake the new views, so the
  // scene must reset_targets() on rebuild.
  bool ensure_hidden_field(vk::Extent2D extent);

  void record_hidden(vk::raii::CommandBuffer& cmd,
                     vk::Image image,
                     vk::Extent2D extent,
                     const std::vector<hidden_draw>& draws,
                     const std::vector<std::array<glm::mat4, 2>>& spheres,
                     const std::vector<std::array<glm::mat4, 2>>& cylinders,
                     hidden_cpu* cpu_stats,
                     const std::array<vk::Extent2D, 2>& full_extents);

  bool has_mesh() const {
    return not meshes.empty();
  }

  // Drop cached framebuffers/views (swapchain recreated: old image
  // handles are dead and driver handle recycling could otherwise alias
  // a stale framebuffer onto a new image). Band framebuffers bake
  // retired image views too.
  void reset_targets() {
    targets.clear();
    hidden_targets.clear();
    band_r8_fbs.clear();
  }

  // Ensure quarter-res intermediates for an extent (idempotent,
  // change-gated). Public so the scene can warm targets at map
  // arrival, before first draws; record() calls it too (same gate,
  // no double work).
  void ensure_targets(vk::Extent2D extent);

 private:
  vk::raii::Device& device;
  vk::raii::PhysicalDevice& physical_device;
  vk::Format format;
  std::shared_ptr<vk::raii::PipelineCache> pipe_cache;

  vk::raii::RenderPass renderpass_mv{nullptr};
  vk::raii::RenderPass raster_r8_renderpass_mv{nullptr};
  vk::raii::RenderPass raster_r8_depth_renderpass_mv{nullptr};
  vk::raii::PipelineLayout silhouette_mv_layout{nullptr};
  // RGBA silhouette pipe for the marker cutout punch only (submit
  // target is RGBA8; blend-off overwrite). All silhouette raster
  // runs at quarter res through the R8 pipes below.
  vk::raii::Pipeline pipeline_mv{nullptr};
  vk::raii::Pipeline raster_r8_pipeline_mv{nullptr};
  vk::raii::Pipeline raster_r8_depth_pipeline_mv{nullptr};
  vk::raii::Pipeline raster_r8_reverse_pipeline_mv{nullptr};
  vk::raii::Pipeline raster_r8_mark_pipeline_mv{nullptr};
  // Explicit silhouette band (closed-volume dynamic AA, quarter res):
  // per-edge instanced quads (sil_band_mv.vert + sil_band_mv.frag
  // outer / sil_band_inner_mv.frag inner, 4 verts/edge as a triangle
  // strip, nearest-edge-wins blend (outer MAX, inner MIN), stencil-gated two-draw partition, no
  // depth test anywhere, cull-none), evaluated per eye from the
  // calling view's MVP. R8 pipe renders the quarter-res working
  // intermediates under band_r8_depth_rp (dedicated stencil-carrying
  // LOAD twin: Pass 1 marked coverage, the band tests stencil +
  // front-triangle clip and overwrites color). Depth LOAD/STOREs are DONT_CARE (nothing reads
  // working depth — the next use is a CLEAR with initialLayout
  // UNDEFINED, which legally discards); stencil LOADs the mark;
  // color LOAD/STOREs. Push-only layout
  // (140B: MVP pair + opacity + viewport size), no descriptors.
  vk::raii::PipelineLayout band_layout{nullptr};
  // Band draw set (no depth test anywhere, no bias, no tuning;
  // order-independent nearest-edge-wins: outer MAX, inner MIN):
  // outer paints background-only pixels (stencil == 0); inner paints
  // single-covered own-surface pixels (stencil == 1 AND inside the
  // edge's front triangle — deterministic clip, depth-free).
  // Overlaps (2+) paint in neither, so over/under-lap interiors keep
  // binary; occluded and front-over-behind quads fail the clip, so
  // step overhangs and hidden back edges keep binary; true rims ramp
  // both halves. Grazing-fold residual (accepted): at near-tangent
  // folds of curved surfaces, several non-adjacent front-facing rings
  // cover the same inner-quarter pixel, so the count reads 2+ and the
  // inner draw keeps binary — outer-only AA there. The count cannot
  // distinguish same-object folds (want ramp) from cross-object
  // overlaps (want binary) without surface identity, and depth cannot
  // either (both have real gaps); any relaxation re-opens the
  // over/under-lap seam. Fail-safe solid, confined to near-tangent
  // slivers. R8 only (quarter-res working target).
  vk::raii::Pipeline band_r8_outer_pipeline{nullptr};
  vk::raii::Pipeline band_r8_inner_pipeline{nullptr};
  vk::raii::RenderPass band_r8_depth_rp{nullptr};
  // Band LOAD framebuffers: one per color image, creation-only
  // (never replace a live entry — the async mask CB may still
  // reference it on inline-fallback frames while the previous async
  // submit is in flight; the single-slot triple/reveal precedent is
  // unsafe here because swapchain images cycle every frame). The
  // same image always bakes the same extent/views (swapchain images
  // are fixed-size; working images are recreated only in the
  // waitIdle'd ensure_targets), so keying on the image suffices.
  // Cleared only under waitIdle: reset_targets (callers waitIdle
  // except for band-empty inactive groups) and ensure_targets
  // (working images recreated).
  std::unordered_map<VkImage, vk::raii::Framebuffer> band_r8_fbs;
  // All raster paths are multiview now (silhouette, hidden, cutout);
  // no per-eye raster renderpasses or pipelines remain. The marker
  // cutout re-begins the submit framebuffer_mv under
  // cutout_load_renderpass (LOAD twin of the V-upscale pass) with
  // pipeline_mv at opacity 1.

  // Separable Gaussian blur V upscale (fullscreen triangle, sampled
  // input): RGBA8 into the submitted swapchain image. R8 work (erode
  // H/V, blur H) lives inside triple_rp below. Multiview (viewMask =
  // both eyes): one fullscreen draw broadcasts to both layers.
  vk::raii::RenderPass blur_renderpass_mv{nullptr};
  // PATCH (not root fix): morphological closing (dilate radius 1 +
  // erode radius r+1) hides residual exactly-1-texel dark pinholes
  // (0-in-1) from rasterizer fixed-point vs fp32 edge-equation divorce
  // and T-junction residuals. It does NOT fix the underlying coverage
  // divorce — bit-exact ownership (triangle-ID gate + full bake closure)
  // remains the proper root solution (prototyped, reverted for risk).
  // Closing is fail-safe (over-reveal, never a hole) and net-zero on
  // straight edges/monotonic AA ramps; sub-pixel gaps <1px working
  // fill instead of pinholing (accepted).
  // Merged dilate/erode/blur chain (one renderpass, 5
  // subpasses): sampler reads across subpasses keep tile residency
  // without input attachments (neighborhood taps need real
  // sampling). Fixed [A,B] pair: same formats, same
  // load/store/initial/final pattern (loadOp is not
  // part of renderpass compatibility anyway). Order: dilate H/V
  // (box-max radius 1: closing half filling exactly 1-texel dark
  // holes), erode H/V (box-min radius r+1, net feather inset r
  // preserved), blur-H. All taps land on exact texel centers
  // (nearest sampler); blur keeps linear for fractional taps.
  vk::raii::RenderPass triple_rp{nullptr};
  vk::raii::PipelineLayout blur_layout{nullptr};
  // Fullscreen pipeline (multiview: one draw broadcasts to both
  // eyes). The _mv fragment twin reads each view's layer.
  vk::raii::Pipeline blur_pipeline_mv{nullptr};
  // Separable box-min erosion for internal-only feathering: two 1D
  // min passes (H then V, radius = ceil bleed + 1, the +1 restoring
  // the inset after the closing dilate) compose an exact
  // (2r+1)^2 box. Same fullscreen vertex shader/layout as blur
  // (24-byte push). Erode runs in triple subpasses 2/3 (dilate in
  // 0/1, blur-H in 4, subpass index baked in). Dilate is the
  // closing half: box-max radius 1 (fills 1-texel holes, preserves
  // straight edges/ramps, fail-safe over-reveal).
  vk::raii::Pipeline triple_erode_0{nullptr};
  vk::raii::Pipeline triple_erode_1{nullptr};
  vk::raii::Pipeline triple_dilate_0{nullptr};
  vk::raii::Pipeline triple_dilate_1{nullptr};
  vk::raii::Pipeline triple_blur_h{nullptr};
  vk::raii::DescriptorSetLayout descriptor_layout{nullptr};
  vk::raii::DescriptorPool descriptor_pool{nullptr};
  // One set per pass: descriptor updates are host-side writes
  // that complete before submit, so every draw would otherwise read the
  // LAST update (all passes sampling the final image, i.e. unwritten
  // data). Distinct sets make each binding stable across the frame.
  // Index: 0 = triple blur-H, 2 = blur-V upscale; 5 = dilate-H,
  // 6 = dilate-V; 7 = erode-H, 8 = erode-V. Sets 1, 3-4 are unused
  // (kept so the pool size and set indices stay stable).
  // One set per pass (not
  // per eye): the multiview passes sample the array view, so no
  // per-eye slots exist. Dilate/erode need two sets each because
  // their H and V passes sample different images in the same command
  // buffer (one host-side write per set per frame, like the rest).
  std::vector<vk::raii::DescriptorSet> descriptor_sets;
  vk::raii::Sampler sampler{nullptr};
  // Point sampler for the dilate/erode passes only: taps land on exact
  // texel centers (integer offsets), where LINEAR == NEAREST
  // mathematically but executes the full bilinear path per tap.
  // Blur keeps the linear sampler (its fractional taps deliberately
  // exploit hardware bilinear).
  vk::raii::Sampler sampler_nearest{nullptr};

  // Depth reveal (3d-depth-passthrough): single test MAX-blended over
  // the quarter-res working alpha (binary) ahead of the erode/blur chain
  // (the blend unit does the OR — no work tap, which would be a
  // feedback loop; R8 MIN-blend precedent from the reversed raster
  // proves the blend path). R8 LOAD RP for the quarter-res working
  // target; ping-ponged sets (async mask CB may still read the other,
  // merge precedent); 4B bias push.
  // Reversed cuts raster as usual first; the reveal MAXes over them
  // (physical visibility wins, hidden-wins-reversed precedent).
  vk::raii::RenderPass reveal_r8_rp{nullptr};
  vk::raii::DescriptorSetLayout reveal_layout{nullptr};
  vk::raii::DescriptorPool reveal_pool{nullptr};
  std::vector<vk::raii::DescriptorSet> reveal_sets;
  bool reveal_parity = false;
  vk::raii::PipelineLayout reveal_pipeline_layout{nullptr};
  vk::raii::Pipeline reveal_r8_pipeline{nullptr};  // MAX over R8 working target
  // Cached LOAD framebuffer for the R8 working target under
  // reveal_r8_rp (creation-only, keyed like triple_fb below).
  vk::raii::Framebuffer reveal_fb{nullptr};
  vk::Image reveal_fb_src = VK_NULL_HANDLE;

  // Blur intermediates (quarter mask resolution, own images: full usage
  // control, unlike swapchain images). Recreated when the extent changes.
  struct blur_target {
    image_allocation image;
    // Multiview sampling target: 2D-array view over both layers
    // (view mask routes both eyes). The _mv fullscreen passes read
    // via view_array (sampler2DArray indexed by gl_ViewIndex).
    vk::raii::ImageView view_array{nullptr};
    // Multiview raster target: same array view under the raster MV pass.
    vk::raii::Framebuffer raster_fb_mv{nullptr};
    // Depth-tested raster companions (D24S8, same extent as the color
    // target above): depth image shared by both layers. Built for
    // the raster source (A) only; the triple-scratch target (B)
    // leaves these null.
    image_allocation depth_image;
    vk::raii::ImageView depth_view_array{nullptr};
    // Multiview depth companion: one layers=1 color+depth FB under the raster MV depth pass.
    vk::raii::Framebuffer raster_depth_fb_mv{nullptr};
  };
  blur_target target_a;
  blur_target target_b;
  // Merged-triple framebuffer (one renderpass, both layers): built
  // lazily on first record — the (src, tmp) image pair is fixed (A,B),
  // so no rebuilds after that. Creation-only (never destroys live
  // targets), hence no waitIdle.
  vk::raii::Framebuffer triple_fb{nullptr};
  vk::Image triple_src = VK_NULL_HANDLE;
  vk::Image triple_tmp = VK_NULL_HANDLE;
  vk::Extent2D targets_extent{0, 0};

  // Marker cutout LOAD pass (RGBA8 multiview): LOAD twin of the
  // V-upscale pass above; the cutout punch re-begins the submit
  // framebuffer_mv under it (loadOp is not part of render-pass
  // compatibility, so the framebuffer is shared).
  vk::raii::RenderPass cutout_load_renderpass{nullptr};
  void update_source(vk::ImageView view, uint32_t set, bool nearest = false,
                     vk::ImageLayout layout = vk::ImageLayout::eShaderReadOnlyOptimal);

  // One uploaded mesh per object in the group. Staging is per mesh and
  // shared-read (uploads are rare, map-change only); the pending copy
  // applies at the start of the next record().
  struct mesh_buffers {
    buffer_allocation vertex_buffer;
    buffer_allocation index_buffer;
    uint32_t index_count = 0;
    buffer_allocation staging_buffer;
    struct upload_sizes {
      vk::DeviceSize vertex_bytes = 0;
      vk::DeviceSize index_bytes = 0;
    };
    std::optional<upload_sizes> pending_upload;
    // Explicit silhouette loop (closed-volume dynamic AA): inline
    // positions per edge (a/b/c0/c1, c1==c0 = forced emit),
    // built once at map load, drawn instanced (4 verts/edge)
    // by the band pass. Dies with the entry like the buffers
    // above; meshes without triangles carry none.
    buffer_allocation edge_buffer;
    uint32_t edge_count = 0;
    buffer_allocation edge_staging_buffer;
    std::optional<vk::DeviceSize> edge_pending_upload;
    glm::vec3 aabb_min{0}, aabb_max{0};
  };
  std::map<std::string, mesh_buffers> meshes;
  void flush_upload(vk::raii::CommandBuffer& cmd, mesh_buffers& mesh);

  // Marker window-cutout quads (two world-space triangles each, batched
  // per record with one upload + firstVertex draws, unmapped to flush).
  // Grown on demand; created lazily on first cutout use.
  buffer_allocation cutout_verts;

  // Hidden proximity path (record_hidden): own renderpasses (sphere
  // depth-only + color-with-depth-LOAD), own pipelines (proximity fill +
  // silhouette-with-proximity-test, same mask_mv.vert/mask_mv.frag modules),
  // own unit-sphere + unit-cylinder verts. Created lazily on first record_hidden.
  vk::raii::RenderPass hidden_sphere_rp{nullptr};
  vk::raii::RenderPass hidden_color_rp{nullptr};
  vk::raii::Pipeline hidden_sphere_pipe{nullptr};
  vk::raii::Pipeline hidden_silhouette_pipe{nullptr};
  // (silhouette_mv_layout above, built in the ctor, serves the hidden
  // pipes too — identical 132B range, one layout for all MV mask pipes).
  buffer_allocation hidden_sphere_verts_;
  uint32_t hidden_sphere_vert_count = 0;
  // Body-column twin of the sphere verts: closed unit cylinder
  // (radius 1, y in [-1,1]), drawn with the same depth-only pipe.
  buffer_allocation hidden_cylinder_verts_;
  uint32_t hidden_cylinder_vert_count = 0;
  // Feather-owned hidden proximity field (D24S8 2-layer image + array view
  // the proximity framebuffer below bakes against; P4: one proximity raster
  // per frame). (Re)created by ensure_hidden_field (waitIdle'd scene
  // prewarm); reset_targets() on rebuild.
  image_allocation hidden_sphere_depth_;
  vk::raii::ImageView hidden_sphere_view_array_{nullptr};
  vk::Extent2D hidden_sphere_extent_{0, 0};
  // Per-swapchain-image multiview framebuffers for the two hidden
  // passes (color + proximity-depth, layers=1 each, view mask routes
  // both eyes); dropped by
  // reset_targets() with the rest (swapchain recreate = waitIdle'd
  // upstream).
  struct hidden_frame_targets {
    vk::Extent2D extent{0, 0};
    vk::raii::ImageView view_array{nullptr};            // color, both layers
    vk::raii::Framebuffer framebuffer{nullptr};         // color MV, layers=1
    vk::raii::Framebuffer sphere_framebuffer{nullptr};  // sphere MV, layers=1
  };
  std::unordered_map<VkImage, hidden_frame_targets> hidden_targets;
  void ensure_hidden(vk::Image image, vk::Extent2D extent);
  bool hidden_ready = false;  // lazy RPs/pipes/proximity verts (first record_hidden)

  // Framebuffer + view per swapchain image (images cycle; entries for
  // retired swapchains are dropped via reset_targets()).
  struct frame_targets {
    vk::Extent2D extent;
    // Multiview submit target: array view (both layers) + layers=1
    // framebuffer under blur_renderpass_mv. All output is multiview
    // (V upscale, cutout punch — the cutout re-begins this
    // framebuffer under cutout_load_renderpass).
    vk::raii::ImageView view_array{nullptr};
    vk::raii::Framebuffer framebuffer_mv{nullptr};
    frame_targets(vk::Extent2D extent_,
                  vk::raii::ImageView view_array_ = nullptr,
                  vk::raii::Framebuffer framebuffer_mv_ = nullptr) : extent(extent_),
                                                                     view_array(std::move(view_array_)),
                                                                     framebuffer_mv(std::move(framebuffer_mv_)) {
    }
  };
  std::unordered_map<VkImage, frame_targets> targets;
  // D24S8 depth image + array view at an extent (depth-test-only raster:
  // never sampled, device-local). Backs the intermediate raster
  // companions in ensure_targets.
  struct depth_entry {
    image_allocation image;
    vk::ImageView view_array{nullptr};
  };
  depth_entry make_depth_entry(vk::Extent2D extent);
};
