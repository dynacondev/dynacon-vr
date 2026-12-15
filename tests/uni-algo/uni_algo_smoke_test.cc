#include <cassert>
#include <string>

#include "uni_algo/case.h"
#include "uni_algo/ranges_grapheme.h"

namespace {

void check_case() {
  std::string lower = una::cases::to_lowercase_utf8("HeLLo");
  assert(lower == "hello");
  std::string upper = una::cases::to_uppercase_utf8("HeLLo");
  assert(upper == "HELLO");
}

void check_grapheme() {
  std::string_view text = "a\u0308b";
  std::size_t count = 0;
  for (std::string_view g : text | una::views::grapheme::utf8) {
    (void)g;
    ++count;
  }
  assert(count == 2);
}

}  // namespace

int main() {
  check_case();
  check_grapheme();
  return 0;
}
