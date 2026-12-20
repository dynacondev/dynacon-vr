#pragma once

#include <vulkan/vulkan.hpp>

#include <optional>
#include <vector>

namespace vk {
class pipeline_builder {
 public:
  vk::PipelineCreateFlags flags = {};

  std::vector<vk::PipelineShaderStageCreateInfo> Stages;

  std::vector<vk::VertexInputBindingDescription> VertexBindingDescriptions;
  std::vector<vk::VertexInputAttributeDescription> VertexAttributeDescriptions;

  std::optional<vk::PipelineInputAssemblyStateCreateInfo> InputAssemblyState;
  std::optional<vk::PipelineTessellationStateCreateInfo> TessellationState;

  std::vector<vk::Viewport> Viewports = {};
  std::vector<vk::Rect2D> Scissors = {};

  std::optional<vk::PipelineRasterizationStateCreateInfo> RasterizationState;
  std::optional<vk::PipelineMultisampleStateCreateInfo> MultisampleState;
  std::optional<vk::PipelineDepthStencilStateCreateInfo> DepthStencilState;

  vk::PipelineColorBlendStateCreateInfo ColorBlendState;
  std::vector<vk::PipelineColorBlendAttachmentState> ColorBlendAttachments;

  std::vector<vk::DynamicState> DynamicStates;

  // Automatically filled
  vk::PipelineVertexInputStateCreateInfo VertexInputState;
  vk::PipelineViewportStateCreateInfo ViewportState;
  vk::PipelineDynamicStateCreateInfo DynamicState;

  vk::PipelineLayout layout;
  vk::RenderPass renderPass = {};
  uint32_t subpass = {};
  vk::Pipeline basePipelineHandle;
  int32_t basePipelineIndex = {};

  operator vk::GraphicsPipelineCreateInfo() {
    VertexInputState.setVertexBindingDescriptions(VertexBindingDescriptions);
    VertexInputState.setVertexAttributeDescriptions(VertexAttributeDescriptions);

    ViewportState.setViewports(Viewports);
    ViewportState.setScissors(Scissors);

    ColorBlendState.setAttachments(ColorBlendAttachments);

    DynamicState.setDynamicStates(DynamicStates);

    return GraphicsPipelineCreateInfo{
        .flags = flags,
        .stageCount = (uint32_t)Stages.size(),
        .pStages = Stages.data(),
        .pVertexInputState = &VertexInputState,
        .pInputAssemblyState = InputAssemblyState ? &*InputAssemblyState : nullptr,
        .pTessellationState = TessellationState ? &*TessellationState : nullptr,
        .pViewportState = &ViewportState,
        .pRasterizationState = RasterizationState ? &*RasterizationState : nullptr,
        .pMultisampleState = MultisampleState ? &*MultisampleState : nullptr,
        .pDepthStencilState = DepthStencilState ? &*DepthStencilState : nullptr,
        .pColorBlendState = &ColorBlendState,
        .pDynamicState = &DynamicState,
        .layout = layout,
        .renderPass = renderPass,
        .subpass = subpass,
        .basePipelineHandle = basePipelineHandle,
        .basePipelineIndex = basePipelineIndex,
    };
  }
};
}  // namespace vk
