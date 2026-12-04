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

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan_raii.hpp>

#include "vk/allocation.h"
#include "xr/swapchain.h"
#include "decoder/decoder.h"

// Fullscreen environment-depth visualizer: samples the runtime's D16
// depth array texture and false-colors it green (nearZ) to red (farZ).
// Composited as ONE transparent projection layer (standard alpha blend,
// above passthrough/video, below the GUI) so maxLayerCount discipline
// holds. Own swapchain, CLEAR-on-UNDEFINED every frame. The shader
// samples the depth image directly per eye layer: no reprojection, no
// history, no smoothing — a pure debug view. Render thread only.
namespace xr
{
class instance;
class session;
} // namespace xr

// Debug visualization selector (Passthrough tab, session-scoped,
// render thread only). None = off. Sensor = existing runtime D16
// false-color. Vr_depth = VR depth stream (SBS, green->red over
// 0..2.046m, far past 1020 black). Layer = composited common depth
// layer of placed passthrough objects before the verdict (same
// 0..2.046m ramp, far >2.041m saturates red, absent FAR black).
// Verdict = final VR-vs-passthrough comparison (red = VR wins incl.
// far-vs-far, green = passthrough, no-window black). Raster_vs_sensor
// validates the composited layer against the live sensor depth
// (green = agree, red ramp = |layer - sensor| over 0..2m, no-data
// black). Vr_raster overlays the composited raster ramp on the VR
// depth ramp wherever a window is present (shared ramp: same wall,
// different color = the paths disagree by that distance). All modes
// share the global opacity below.
enum class debug_viz_mode
{
	none = 0,
	sensor,
	vr_depth,
	layer,
	verdict,
	raster_vs_sensor,
	vr_raster,
};

inline const char *
debug_viz_mode_name(debug_viz_mode m)
{
	switch (m)
	{
		case debug_viz_mode::none:
			return "None";
		case debug_viz_mode::sensor:
			return "Depth Sensor";
		case debug_viz_mode::vr_depth:
			return "VR Depth";
		case debug_viz_mode::layer:
			return "Composited Depth";
		case debug_viz_mode::verdict:
			return "VR vs Passthrough";
		case debug_viz_mode::raster_vs_sensor:
			return "Raster vs Sensor";
		case debug_viz_mode::vr_raster:
			return "VR + Raster";
	}
	return "None";
}

class depth_overlay_renderer
{
public:
	// Pass-2 colorize params: near/far planes plus the global opacity.
	// Ride the fragment push block (16 B with the eye, viz_push below),
	// not a UBO: only the splat pass-1 keeps a UBO (272 B vertex block).
	// Only the sensor, raster-vs-sensor and splat-colorize shaders read
	// near/far (the isolation ramps are hardcoded 0..2.046m in-shader); every pass-2
	// shader declares the identical push block so the shared set layouts
	// stay valid for all pass-2 pipelines.
	struct viz_params
	{
		float near_z = 0.1f;
		float far_z = 10.f;
		float opacity = 0.3f;
	};

	// Fragment push block shared by every pass-2 viz shader (16 B).
	// Byte-identical declaration required in all of them (multiview
	// lesson: never pair mismatched push blocks across a shared layout).
	struct viz_push
	{
		int32_t eye = 0;
		float near_z = 0.1f;
		float far_z = 10.f;
		float opacity = 0.3f;
	};

	// Unwarp tables input for the VR-depth viz paths (vr_depth +
	// vr_raster virt tap): per-frame foveation runs plus the render
	// (warp grid) and packed (per-eye SBS half) dims. Declared up here
	// so both record_virt and record_vr_raster below can use it.
	struct virt_unwarp_input
	{
		const std::array<wivrn::to_headset::foveation_parameter, 2> * foveation = nullptr;
		uint16_t render_w = 0, render_h = 0;
		uint16_t packed_w = 0, packed_h = 0;
	};

	explicit depth_overlay_renderer(vk::raii::Device & device);

	// (Re)create swapchain + targets + pipelines for format/size.
	// waitIdle inside on rebuild; no-op when unchanged.
	void ensure(xr::instance & inst, xr::session & sess, vk::Format format, int w, int h);

	bool ready() const
	{
		return (bool)swapchain_;
	}

	// Acquire + wait (100ms); -1 on timeout (pairing-safe: the untouched
	// acquisition is released inside, skip the frame).
	int acquire();

	// Record the fullscreen viz into both eye layers of the acquired
	// image, sampling depth_view (runtime D16 2-layer array) with params.
	void record(vk::raii::CommandBuffer & cmd, size_t image_index,
	            const std::array<vk::Extent2D, 2> & extents,
	            vk::ImageView depth_view,
	            const viz_params & params);

	// Composited-layer viz (R16F linear meters, 2-layer array, quarter
	// merge res): green->red over 0..2.046m to match VR depth, FAR
	// (>=65000) black. Null view records opaque black (no merge yet).
	void record_layer(vk::raii::CommandBuffer & cmd, size_t image_index,
	                  const std::array<vk::Extent2D, 2> & extents,
	                  vk::Image layer_image, vk::ImageView layer_view,
	                  const viz_params & params);

	// Verdict viz (R8 binary + R16F layer for the no-window mask):
	// red = VR wins, green = passthrough, layer FAR black. Null views
	// record opaque black.
	void record_verdict(vk::raii::CommandBuffer & cmd, size_t image_index,
	                    const std::array<vk::Extent2D, 2> & extents,
	                    vk::Image verdict_image, vk::ImageView verdict_view,
	                    vk::Image layer_image, vk::ImageView layer_view,
	                    const viz_params & params);

	// Raster-vs-sensor validation viz (R16F layer + runtime D16 sensor
	// for the same eye UV): green = agree, red ramp = |layer - sensor|
	// over 0..2m, no-data (layer FAR / sensor no-return) black. Null
	// views record opaque black. Sensor needs no barrier (runtime hands
	// it ready to sample, like the sensor path); layer rides the
	// cross-CB read barrier.
	void record_raster_sensor(vk::raii::CommandBuffer & cmd, size_t image_index,
	                          const std::array<vk::Extent2D, 2> & extents,
	                          vk::Image layer_image, vk::ImageView layer_view,
	                          vk::ImageView sensor_view,
	                          const viz_params & params);

	// VR-depth viz with the raster ramp pasted on top wherever a window
	// is present (shared 0..2.046m ramp, far past 1020 black, no-window
	// pixels keep the VR color). Null virt view records opaque black;
	// null layer falls back to plain VR depth. YCbCr views ride the
	// immutable-sampler path (verdict pattern: handle-generation
	// sampler baked immutable, waitIdle'd rebuild). Same viz unwarp
	// tables as record_virt above.
	void record_vr_raster(vk::raii::CommandBuffer & cmd, size_t image_index,
	                      const std::array<vk::Extent2D, 2> & extents,
	                      vk::ImageView virt_view, vk::Sampler virt_sampler,
	                      const wivrn::decoder::ycbcr_definition & ycbcr,
	                      vk::Image layer_image, vk::ImageView layer_view,
	                      const viz_params & params, const virt_unwarp_input & unwarp);

	// Forward-splat warp params (std140): per-eye rotation rows
	// (R = Qc^-1 * Qd), sensor/display frustum tangents, near/far,
	// the capture->display translation in display-eye space, and a
	// per-texel flow displacements. Read by
	// the splat vertex shader. 272 bytes.
	struct splat_warp_params
	{
		float rot_rows[2][3][4]; // [eye][row]: xyz = rotation row, w unused
		float sens_tan[2][4];    // [eye]: sensor frustum tangents L, R, U, D
		float disp_tan[2][4];    // [eye]: display (target) frustum tangents
		float near_z = 0.1f;
		float far_z = 10.f;
		float opacity = 0.3f;
		float pad = 0; // explicit std140 pad: keeps trans 16-aligned
		float trans[2][4]; // [eye]: xyz = qd^-1 * (pc - pd); w unused
		float flow_lin[2][4]; // [eye]: translational flow displacement, display-eye frame
		float flow_ang[2][4]; // [eye]: angular flow displacement (axis*angle), display-eye frame
	};

	// Push block for the splat vertex shader (eye + sensor dims for the
	// gl_VertexIndex -> texel mapping). The pass-2 fragment shaders use
	// the standard 4-byte eye push like all viz frags. 12 bytes.
	struct splat_push
	{
		int32_t eye = 0;
		int32_t sens_w = 0;
		int32_t sens_h = 0;
	};

	// Sensor viz through the forward splat (sensor_splat.vert +
	// sensor_splat.frag -> splat_colorize.frag): each sensor texel
	// splats into the predicted view with hardware depth test, then the
	// transient depth image is false-colored. Pass 2 reuses the base
	// 1-image set (splat transient sampled in place of the sensor view).
	void record_sensor_splat(vk::raii::CommandBuffer & cmd, size_t image_index,
	                         const std::array<vk::Extent2D, 2> & extents,
	                         vk::ImageView depth_view,
	                         const splat_warp_params & params,
	                         int sens_w, int sens_h);

	// Sync-eye heightfield fill for 3d-depth-passthrough (no viz
	// overlay): splat pass 1 only (sensor mesh warped capture->sync
	// with hardware depth test into the owned R16F transient), ordered
	// for a same-CB tap. The caller rasters tracked-hand soup into the
	// same transient next (same depth test), then samples it via
	// heightfield_view() in the feather reveal and the shared-layer
	// write-back (callers use their own NEAREST samplers — feather
	// sampler_nearest, merge sampler_nearest). Requires ensure() first
	// (the transient lives there); no swapchain acquire needed.
	// Tracked-hand soup splatted into the same transient (3d-depth-passthrough):
	// CPU-skinned FB hand meshes (lobby quality) in world space at the
	// video-frame time, drawn with the same depth test + mapping as the
	// sensor splat so hands and sensor share one nearest-wins resolve.
	// Plain floats (no glm dependency): view is column-major 4x4
	// (world->sync-eye), tan is L,R,U,D, near_far meters.
	struct hand_splat
	{
		vk::Buffer verts = nullptr;   // vec3 positions, world space
		vk::Buffer indices = nullptr; // uint16 triangle list
		uint32_t index_count = 0;
		float view[2][16]{};
		float tan[2][4]{};
		float near_far[2]{0.1f, 10.f};
	};
	void fill_sync_heightfield(vk::raii::CommandBuffer & cmd,
	                           vk::ImageView depth_view,
	                           const splat_warp_params & params,
	                           int sens_w, int sens_h,
	                           const hand_splat * hands = nullptr);
	vk::ImageView heightfield_view() const;

	// Raster-vs-sensor with the splatted sensor tap
	// (sensor_splat.* -> splat_compare.frag): layer tapped directly by
	// output UV (no pose involved), sensor via the transient splat
	// image. Pass 2 reuses the shared two-image set (splat transient in
	// place of the direct sensor view).
	void record_raster_splat(vk::raii::CommandBuffer & cmd, size_t image_index,
	                         const std::array<vk::Extent2D, 2> & extents,
	                         vk::Image layer_image, vk::ImageView layer_view,
	                         vk::ImageView sensor_view,
	                         const splat_warp_params & params,
	                         int sens_w, int sens_h);
	// VR-depth viz (decoder SBS, single image, GENERAL): green->red
	// over 0..2.046m, far past 1020 black. Null view records opaque
	// black. YCbCr views ride the immutable-sampler path (verdict
	// pattern: handle-generation sampler baked immutable, waitIdle'd
	// rebuild). The foveated packing is unwarped through per-frame
	// CPU-expanded tables (same convention as the verdict, SUB=1);
	// without unwarp the viz would show the packed domain stretched
	// linear (warped center).
	void record_virt(vk::raii::CommandBuffer & cmd, size_t image_index,
	                 const std::array<vk::Extent2D, 2> & extents,
	                 vk::ImageView virt_view, vk::Sampler virt_sampler,
	                 const wivrn::decoder::ycbcr_definition & ycbcr,
	                 const viz_params & params, const virt_unwarp_input & unwarp);

	// Release the acquired image (after submit, before endFrame).
	void release();

	xr::swapchain & swapchain()
	{
		return swapchain_;
	}

private:
	void init_pipelines(vk::Format format);
	// Shared fullscreen-triangle draw for every pass-2 viz record: binds
	// (when have_data), pushes the 16 B viz_push per eye, sets viewport
	// + scissor, and draws into both eye layers (transparent clear, or
	// opaque black at opacity when have_data is false and no draw).
	void draw_viz_eyes(vk::raii::CommandBuffer & cmd, vk::PipelineLayout layout, vk::Pipeline pipeline,
	                   vk::DescriptorSet set, const std::array<vk::Extent2D, 2> & extents, size_t image_index,
	                   const viz_params & params, bool have_data, vk::DescriptorSet table_set = {});
	// Fullscreen-triangle pass-2 pipeline against an explicit layout
	// (base 1-image, two-image, or converted immutable): shared vertex
	// input/assembly/viewport/raster/multisample/blend/dynamic state,
	// only the fragment module differs.
	vk::raii::Pipeline make_pass2_pipeline(const char * frag_name, vk::PipelineLayout layout);

	vk::raii::Device * device = nullptr;

	vk::raii::PipelineLayout pipeline_layout{nullptr};
	vk::raii::RenderPass renderpass{nullptr};
	vk::raii::Pipeline pipeline{nullptr}; // sensor viz (D16 false-color)
	vk::raii::Pipeline layer_pipeline{nullptr}; // composited R16F viz
	vk::raii::Pipeline splat_colorize_pipeline{nullptr}; // splat pass-2 sensor ramp
	vk::raii::Pipeline virt_plain_pipeline{nullptr}; // VR-depth viz, plain (unconverted) views
	vk::raii::DescriptorSetLayout set_layout{nullptr}; // 1-image shape, shared by all above
	vk::raii::DescriptorPool descriptor_pool{nullptr};
	vk::raii::DescriptorSet descriptor_set{nullptr};
	vk::raii::Sampler sampler{nullptr};
	// Two-image state (verdict R8 + layer, layer + sensor, layer + splat,
	// virt + layer): one layout/pool/set/pipeline-layout shared by the
	// verdict, raster-sensor, splat-compare and plain vr_raster pipelines
	// below (same 2-image shape, one mode recorded per frame).
	vk::raii::DescriptorSetLayout twoimg_layout{nullptr};
	vk::raii::DescriptorPool twoimg_pool{nullptr};
	vk::raii::DescriptorSet twoimg_set{nullptr};
	vk::raii::PipelineLayout twoimg_pipeline_layout{nullptr};
	vk::raii::Pipeline verdict_pipeline{nullptr}; // VR-vs-passthrough viz
	vk::raii::Pipeline raster_sensor_pipeline{nullptr}; // direct raster-vs-sensor viz
	vk::raii::Pipeline splat_compare_pipeline{nullptr}; // splat pass-2 raster compare
	vk::raii::Pipeline vr_raster_plain_pipeline{nullptr}; // VR+raster viz, plain views
	// Splat pass-1 state (own layout: vertex-stage image + UBO; own pool,
	// set, pipeline layout with the vertex push block, pipeline
	// (TRIANGLE_LIST indexed mesh, depth test LESS + write, no blend);
	// own renderpass with color + depth). Declaration order matters:
	// layout outlives sets (reverse destruction).
	vk::raii::DescriptorSetLayout splat_layout{nullptr};
	vk::raii::DescriptorPool splat_pool{nullptr};
	vk::raii::DescriptorSet splat_set{nullptr};
	// Fill-dedicated ping-pong state (mask-phase heightfield vs viz
	// splat across command buffers, async frames): alternating set/UBO
	// per fill call so host writes never race in-flight GPU reads.
	// Merge descriptor precedent.
	std::vector<vk::raii::DescriptorSet> splat_fill_sets;
	std::array<buffer_allocation, 2> splat_fill_ubo;
	bool splat_fill_parity = false;
	vk::raii::PipelineLayout splat_pipeline_layout{nullptr};
	vk::raii::Pipeline splat_pipeline{nullptr};
	vk::raii::RenderPass splat_renderpass{nullptr};
	// Tracked-hand draws into the same transient (3d-depth-passthrough):
	// LOAD twin of the splat RP (same attachments, loadOp not in
	// compatibility) so the sensor splat survives; position-only vertex
	// input, push-only layout (96B VERT, inside the Vulkan minimum), same
	// frag as the sensor splat (flat background depth + discard).
	vk::raii::RenderPass splat_load_rp{nullptr};
	vk::raii::PipelineLayout hand_pipeline_layout{nullptr};
	vk::raii::Pipeline hand_pipeline{nullptr};
	// Splat transient targets: owned R16F planar-depth image + D16 depth
	// image (VMA, 2 layers each) at quarter-screen-linear (half the
	// overlay per axis): still supersampled vs the ~320-class sensor
	// grid for sub-texel reprojection, at a quarter of the overlay
	// fill. Rebuilt in ensure() with the overlay size.
	image_allocation splat_image;
	image_allocation splat_depth_image;
	vk::raii::ImageView splat_view_array{nullptr}; // 2-layer R16F sampled view (pass 2)
	struct splat_target
	{
		vk::raii::ImageView view{nullptr};      // 1-layer R16F view (pass-1 FB)
		vk::raii::ImageView depth_view{nullptr}; // 1-layer D16 view (pass-1 FB)
		vk::raii::Framebuffer framebuffer{nullptr};
	};
	std::array<splat_target, 2> splat_targets;
	vk::Extent2D splat_extent_{0, 0};
	// Splat warp UBO (splat_warp_params, 272 B): the only viz UBO (the
	// pass-2 colorize params ride the fragment push block). Written per
	// splat record + flushed (non-coherent pattern, see upload).
	buffer_allocation splat_ubo;
	void upload_splat_params(buffer_allocation & ubo, const splat_warp_params & params);
	// Pass 1 shared by both splat records: splat the sensor mesh into
	// the transient R16F image (flat-splat, depth-tested). Leaves the
	// temp ready for a same-CB barrier to SHADER_READ_ONLY.
	// Index buffer over the sensor texel grid (two TL-first triangles
	// per quad; TL-first order is load-bearing for the flat background
	// depth, whose provoking vertex is always the first). A no-data
	// corner is skipped, so quads survive on their remaining valid
	// corners; only all-invalid windows discard. Res-keyed (sensor dims
	// arrive per frame); rebuilt waitIdle'd on change.
	buffer_allocation splat_index;
	int32_t splat_idx_w = 0;
	int32_t splat_idx_h = 0;
	void ensure_splat_index(int sens_w, int sens_h);
	void splat_pass1(vk::raii::CommandBuffer & cmd,
	                 vk::ImageView depth_view,
	                 int sens_w, int sens_h,
	                 vk::DescriptorSet set,
	                 buffer_allocation & ubo);
	// Pass-1 shared by both splat records: upload warp params, splat
	// the sensor mesh into the transient R16F image, then order the
	// write before the same-CB pass-2 tap.
	void splat_pass1_and_barrier(vk::raii::CommandBuffer & cmd,
	                             vk::ImageView sensor_view,
	                             const splat_warp_params & params,
	                             int sens_w, int sens_h);
	void ensure_splat_targets();
	// VR+raster converted state (decoder SBS sampler2D immutable + R16F
	// layer + plain sampling): built on demand for converted views only.
	// Plain views use vr_raster_plain_pipeline on the shared two-image
	// layout (no per-definition objects). The converted layout bakes the
	// paired handle's generation sampler as immutable (VUID-02738,
	// verdict pattern). waitIdle'd rebuild, rare. Declaration order
	// matters: layout outlives sets (reverse destruction). Non-owning
	// alias: refreshed on every rebuild before any bind; a generation
	// change rebuilds before the next bind (handle comparison in
	// ensure_vr_raster_layout).
	vk::Sampler vr_raster_immutable_src{nullptr};
	wivrn::decoder::ycbcr_definition vr_raster_ycbcr_built{};
	// Converted YCbCr state builder shared by the VR-depth (1-image)
	// and VR+raster (2-image) converted paths; with_layer selects the
	// member family. waitIdle'd caller only. def by value: retire
	// resets the tracked member the tail-call aliases pass by ref.
	void create_converted_state(wivrn::decoder::ycbcr_definition def, vk::Sampler generation_sampler, bool with_layer);
	// Tear down one converted family (dependency order); also resets
	// its built-definition/immutable-sampler tracking.
	void retire_converted_state(bool with_layer);
	void ensure_vr_raster_layout(const wivrn::decoder::ycbcr_definition & def, vk::Sampler generation_sampler);
	vk::raii::DescriptorSetLayout vr_raster_layout{nullptr};
	vk::raii::DescriptorPool vr_raster_pool{nullptr};
	vk::raii::DescriptorSet vr_raster_set{nullptr};
	vk::raii::PipelineLayout vr_raster_pipeline_layout{nullptr};
	vk::raii::Pipeline vr_raster_pipeline{nullptr};
	// VR-depth converted state (decoder SBS sampler2D immutable): built
	// on demand for converted views only. Plain views use
	// virt_plain_pipeline on the shared 1-image layout (no
	// per-definition objects). The converted layout bakes the paired
	// handle's generation sampler as immutable (VUID-02738, verdict
	// pattern). waitIdle'd rebuild, rare. Declaration order matters:
	// layout outlives sets (reverse destruction). Non-owning alias:
	// refreshed on every rebuild before any bind; a generation change
	// rebuilds before the next bind (handle comparison in
	// ensure_virt_layout).
	vk::Sampler virt_immutable_src{nullptr};
	wivrn::decoder::ycbcr_definition virt_ycbcr_built{};
	void ensure_virt_layout(const wivrn::decoder::ycbcr_definition & def, vk::Sampler generation_sampler);
	vk::raii::DescriptorSetLayout virt_layout{nullptr};
	vk::raii::DescriptorPool virt_pool{nullptr};
	vk::raii::DescriptorSet virt_set{nullptr};
	vk::raii::PipelineLayout virt_pipeline_layout{nullptr};
	vk::raii::Pipeline virt_pipeline{nullptr};
	// Viz unfoveation tables (VR-depth + VR+raster virt taps): one
	// shared set=1 family bound alongside the four virt pipelines
	// (plain/converted x depth/raster) whose layouts all list it.
	// Layout: t[0]=W, t[1]=H, then [x0(W)][x1(W)][y0(H)][y1(H)]
	// uint32s at the viz loop size (SUB=1: one packed texel per viz
	// pixel). CPU-expanded per viz record with the same helper as the
	// verdict; empty runs degrade to the old linear map. Sized in
	// ensure() for the max viz loop ((w+1)/2); records use the prefix.
	vk::raii::DescriptorSetLayout viz_fovea_layout{nullptr};
	vk::raii::DescriptorPool viz_fovea_pool{nullptr};
	vk::raii::DescriptorSet viz_fovea_set{nullptr};
	buffer_allocation viz_fovea_tables;
	vk::DeviceSize viz_fovea_bytes = 0;
	std::vector<uint32_t> viz_fovea_scratch;
	// Expand + upload + write the viz tables for a record at loop
	// size W/H (uses the extents[0] eye size; both eyes share it).
	// Returns the set to bind as set 1 (null when unavailable, in
	// which case the caller must not draw with a table-reading pipe).
	vk::DescriptorSet update_viz_fovea_tables(int W, int H, const virt_unwarp_input & unwarp);

	xr::swapchain swapchain_;
	vk::Format format_ = vk::Format::eUndefined;
	vk::Extent2D extent_{0, 0};

	struct target
	{
		vk::raii::ImageView view{nullptr};
		vk::raii::Framebuffer framebuffer{nullptr};
	};
	// [image][eye], parallel to the swapchain image list.
	std::vector<std::array<target, 2>> targets;
};
