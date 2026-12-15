#include <cassert>

#include "ft2build.h"
#include "hb.h"
#include FT_FREETYPE_H

namespace {

void check_freetype() {
  FT_Library library;
  assert(FT_Init_FreeType(&library) == 0);
  FT_Int major = 0;
  FT_Int minor = 0;
  FT_Int patch = 0;
  FT_Library_Version(library, &major, &minor, &patch);
  assert(major >= 2);
  assert(FT_Done_FreeType(library) == 0);
}

void check_harfbuzz() {
  hb_buffer_t* buffer = hb_buffer_create();
  assert(buffer != nullptr);
  assert(hb_buffer_allocation_successful(buffer) != 0);
  hb_buffer_set_direction(buffer, HB_DIRECTION_LTR);
  hb_buffer_add_utf8(buffer, "hello", -1, 0, -1);
  assert(hb_buffer_get_length(buffer) == 5);
  hb_buffer_destroy(buffer);
}

}  // namespace

int main() {
  check_freetype();
  check_harfbuzz();
  return 0;
}
