#pragma once

#include <ffnvcodec/dynlink_cuda.h>
#include <ffnvcodec/dynlink_loader.h>
#include <ffnvcodec/nvEncodeAPI.h>

#include <memory>

class video_encoder_nvenc_shared_state {
 public:
  struct deleter {
    void operator()(CudaFunctions* fn);
    void operator()(NvencFunctions* fn);
  };

  static std::shared_ptr<video_encoder_nvenc_shared_state> get();
  std::unique_ptr<CudaFunctions, deleter> cuda_fn;
  std::unique_ptr<NvencFunctions, deleter> nvenc_fn;
  NV_ENCODE_API_FUNCTION_LIST fn = {};
  CUcontext cuda = nullptr;

  video_encoder_nvenc_shared_state();
  ~video_encoder_nvenc_shared_state();

  video_encoder_nvenc_shared_state(const video_encoder_nvenc_shared_state&) = delete;
  video_encoder_nvenc_shared_state& operator=(const video_encoder_nvenc_shared_state&) = delete;
  video_encoder_nvenc_shared_state(video_encoder_nvenc_shared_state&&) = delete;
  video_encoder_nvenc_shared_state& operator=(video_encoder_nvenc_shared_state&&) = delete;
};
