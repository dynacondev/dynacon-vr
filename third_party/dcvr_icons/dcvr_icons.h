/*
 * Icon loading as PNG bytes (Rust png/zip crates + ported ICO decoders, built
 * as //third_party/dcvr_icons:icons). Replaces the libpng/libarchive debs.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Loads the best icon (highest bpp, then largest area) from ICO / ZIP / PNG
 * data and returns it as PNG bytes in *out/*out_len (owned by this library,
 * release with dcvr_icons_free). Dimensions land in *width/*height/*bpp.
 *
 * Returns 0 on success; on failure returns non-zero and dcvr_icons_last_error
 * describes it. An empty icon set (e.g. a ZIP without usable PNGs) is a
 * failure.
 */
int dcvr_icons_best_png(const uint8_t* data, size_t data_len, uint32_t* width, uint32_t* height, uint32_t* bpp,
                        uint8_t** out, size_t* out_len);

/*
 * Encodes straight-alpha RGBA8888 pixels (width*height*4 bytes) as PNG;
 * *out/*out_len as above. Used by the SVG path in //common, replacing
 * libpng's png_image_write_to_memory.
 */
int dcvr_icons_encode_png(uint32_t width, uint32_t height, const uint8_t* rgba, uint8_t** out, size_t* out_len);

/* Last error message (empty string when the last call succeeded). */
const char* dcvr_icons_last_error(void);

/* Releases a buffer returned by this library. */
void dcvr_icons_free(uint8_t* buf);

#ifdef __cplusplus
}
#endif
