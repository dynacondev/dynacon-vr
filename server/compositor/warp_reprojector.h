/*
 * WiVRn VR streaming
 * Copyright (C) 2026  Patrick Nicolas <patricknicolas@laposte.net>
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
 * along with this program.  If not, see <https://www.gnu.org/>.
 */

#pragma once

#include <array>
#include <vulkan/vulkan_raii.hpp>

#include "foveation.h"
#include "vk/allocation.h"
#include "xrt/xrt_defines.h"

// Push mirror of server/compositor/shaders/warp_vert.vert.
// The clip->clip product is folded on the CPU (one mat4-vector per
// vertex instead of two). Column-major on both sides:
// xrt_matrix_4x4::v copies straight across. reverse-Z and the density
// lambdas ride pipeline specialization constants, not this block.
// (a,b,c) ride the push (per-eye, per-commit): the mesh is a shared
// uniform grid in foveated s-space, defoveated per-eye in-shader.
// 96 bytes, under the 128-byte Vulkan minimum guarantee.
struct warp_push {
  xrt_matrix_4x4 clip_to_target;  // vert: warp matrix. Frag: unused.
  float density_c[2];             // NDC center (cx, cy), tables-solve convention
  float fov_ab_x[2];              // (a,b) foveation shape, x axis, this eye (0,0 = identity)
  float fov_ab_y[2];              // (a,b) foveation shape, y axis, this eye
  float flip_src_v;               // 1 = mirror V tap (Vulkan-stored source)
  float pad0;
};
static_assert(sizeof(warp_push) == 96);

namespace wivrn {
struct vk_bundle;

// Baseline mesh reprojection: every commit carrying depth warps the
// layer's own color+depth from its generation pose to the latest
// predicted pose, at full render resolution. The mesh is a shared
// uniform grid in foveated s-space (sized at the stream size, plus an
// overscan ring), defoveated per-eye in-shader through the same
// (a,b,lambda,c) the color foveation tables are solved from — 1px
// centers at the gaze point, sparse periphery. One graphics pass per
// eye into full-res scratch (color RGBA8 + retained D32F, no output
// fold); the existing foveation compute runs after on the scratch,
// unchanged.
//
// Per-vertex narrow 3x3 depth MIN (foreground-bias collapse) + LEQUAL
// retained depth: foreground reprojects exactly, background triangles
// stretch behind it to fill disocclusions. Perimeter verts pin to the
// frustum edge so edge motion smears instead of opening holes; FAR
// stays FAR (min-clamped, never wrapped); w<=0 clips (no mirror).
// Per-fragment background collapse: stretched interiors (which
// interpolate a fg->bg ramp the rasterizer cannot step) vote a 3x3
// source neighborhood around their own tap — uniform regions reproduce
// the rasterizer depth exactly via the (z/w, 1/w) guide quotient,
// stretched interiors take the background extreme. Center-keyed, so
// depth follows the displayed color texel.
//
// Fixed owned scratch per (slot, eye) — not a pool, no acquire/release.
// No color clear: full coverage relies on the watertight mesh (color
// loadOp DONT_CARE). Depth clears to far via loadOp (required for the
// first LEQUAL test, free with the render pass). The mesh is shared
// across slots/eyes. Per-warp descriptor rewrites land in the commit's
// slot, so overlapping submits never share CPU-written state (the safety
// story is slot ownership via image-busy lifetime, not the commit tail).
class warp_reprojector {
 public:
  warp_reprojector(vk_bundle& vk, vk::Extent2D render_size, vk::Extent2D foveated_size, bool reverse_z, bool enable_warp);

  // Full-res warp size (== render size, never the stream size). The
  // mesh grid is foveated_size (== stream size): uniform in foveated
  // s-space, defoveated per-eye in-shader to 1px centers.
  vk::Extent2D extent() const {
    return extent_;
  }

  // Records the warp for one eye into cmd. density carries the
  // per-eye foveated shape (a,b,c) solved for the dst frustums;
  // flip_src_v mirrors the V tap when the layer is Vulkan-stored so
  // the scratch is always GL-layout and the foveation tail runs
  // flip_y=true. Returns false on degenerate input (caller falls back
  // to straight: nothing recorded).
  bool reproject(vk::raii::Device& device,
                 vk::raii::CommandBuffer& cmd,
                 int slot,
                 int view,
                 vk::ImageView src_color,
                 vk::ImageView src_depth,
                 bool flip_src_v,
                 const foveation::eye_density& density,
                 const xrt_pose& src_pose,
                 const xrt_fov& src_fov,
                 float src_near_z,
                 float src_far_z,
                 const xrt_pose& dst_pose,
                 const xrt_fov& dst_fov);

  // Scratch views for the foveation tail (valid once reproject recorded
  // this slot this commit): color sampled views feed foveate(), depth
  // sampled views feed the depth pack.
  std::array<vk::ImageView, 2> warped_color_views(int slot);
  std::array<vk::ImageView, 2> warped_depth_views(int slot);

 private:
  const bool reverse_z;
  // False when reprojection is disabled in config: scratch, mesh,
  // pipelines and sets are skipped (extent kept — gates read it
  // unconditionally). reproject stands down immediately.
  const bool warp_enabled;
  const vk::Extent2D extent_;

  vk::raii::Sampler color_sampler = nullptr;
  vk::raii::Sampler depth_sampler = nullptr;

  static constexpr size_t num_slots = 2;

  // Full-res warp scratch per (slot, eye): color RGBA8 + retained D32F.
  std::array<std::array<image_allocation, 2>, num_slots> color_;
  std::array<std::array<image_allocation, 2>, num_slots> depth_;
  std::array<std::array<vk::raii::ImageView, 2>, num_slots> color_attach_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
  std::array<std::array<vk::raii::ImageView, 2>, num_slots> color_sampled_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
  std::array<std::array<vk::raii::ImageView, 2>, num_slots> depth_attach_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
  std::array<std::array<vk::raii::ImageView, 2>, num_slots> depth_sampled_view{{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};
  // First use after (re)creation starts UNDEFINED (color) / needs the
  // depth CLEAR loadOp arm below; reuse tracks SHADER_READ_ONLY.
  std::array<std::array<bool, 2>, num_slots> ready_ = {};

  buffer_allocation vertices_;
  buffer_allocation indices_;
  uint32_t index_count_ = 0;
  vk::raii::DescriptorSetLayout ds_layout_ = nullptr;
  vk::raii::PipelineLayout pipe_layout_ = nullptr;
  vk::raii::Pipeline pipeline_ = nullptr;
  vk::raii::DescriptorPool pool_ = nullptr;
  // Per-(slot, eye): b0 depth sampler (vert + frag), b1 color sampler (frag).
  // Rewritten per warp.
  std::array<std::array<vk::DescriptorSet, 2>, num_slots> sets_;
};

// Downsamples the full-res warped depth to the foveated virtual-depth
// SBS staging image (stream 3, layer 3): per-foveated-texel MIN over the
// shared foveation-table span (foreground-preserving), then linearise +
// quantize 2mm/LSB (0-1020 valid, 1023 = far). Reads the same per-slot
// tables buffer foveation uploads for color — valid only after foveate()
// ran this slot this commit (it owns the upload).
class depth_foveate_pack {
 public:
  depth_foveate_pack(vk_bundle& vk);

  // Records the pack into cmd. Returns false on degenerate input
  // (nothing recorded). dst_y/dst_cbcr must be GENERAL on entry;
  // depth inputs must be SHADER_READ_ONLY_OPTIMAL. dst_extent is the
  // full SBS staging size (per-eye halves) and drives the dispatch.
  bool pack(vk::raii::Device& device,
            vk::raii::CommandBuffer& cmd,
            int slot,
            vk::ImageView depth_l,
            vk::ImageView depth_r,
            float near_l,
            float far_l,
            float near_r,
            float far_r,
            vk::Buffer tables,
            vk::ImageView dst_y,
            vk::ImageView dst_cbcr,
            vk::Extent2D dst_extent);

 private:
  struct push {
    float near_l, far_l;
    float near_r, far_r;
  };
  static_assert(sizeof(push) == 16);

  static constexpr size_t num_slots = 2;
  vk::raii::Sampler depth_sampler_ = nullptr;
  vk::raii::DescriptorSetLayout set_layout_ = nullptr;
  vk::raii::PipelineLayout pipe_layout_ = nullptr;
  vk::raii::Pipeline pipeline_ = nullptr;
  vk::raii::DescriptorPool pool_ = nullptr;
  std::array<vk::DescriptorSet, num_slots> sets_;
};
}  // namespace wivrn
