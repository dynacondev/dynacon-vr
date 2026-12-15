// Smoke test for the hermetic KTX-Software source build (static libktx).
// Mirrors client/render/image_loader.cpp's lifecycle (create + destroy) but
// stays GPU-free: no VkDevice, no upload, NO_STORAGE allocation.
#include <ktx.h>

#include <cassert>
#include <cstring>

int main() {
  // Library linkage: error-string table.
  assert(std::strcmp(ktxErrorString(KTX_SUCCESS), "Operation succeeded.") == 0);

  // Empty 4x4 RGBA8 2D texture, no storage — create + destroy only.
  ktxTextureCreateInfo create_info{};
  create_info.vkFormat = 37;  // VK_FORMAT_R8G8B8A8_UNORM
  create_info.baseWidth = 4;
  create_info.baseHeight = 4;
  create_info.baseDepth = 1;
  create_info.numDimensions = 2;
  create_info.numLevels = 1;
  create_info.numLayers = 1;
  create_info.numFaces = 1;
  create_info.isArray = KTX_FALSE;
  create_info.generateMipmaps = KTX_FALSE;

  ktxTexture2* texture = nullptr;
  assert(ktxTexture2_Create(&create_info, KTX_TEXTURE_CREATE_NO_STORAGE, &texture) == KTX_SUCCESS);
  assert(texture != nullptr);
  ktxTexture_Destroy(ktxTexture(texture));
  return 0;
}
