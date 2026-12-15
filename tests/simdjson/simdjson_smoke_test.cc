#include <cassert>

#include "simdjson.h"

namespace {

void check_dom() {
  const std::string doc = R"({"servers": [{"name": "a"}, {"name": "b"}]})";
  simdjson::dom::parser parser;
  simdjson::dom::element root = parser.parse(doc);
  int count = 0;
  for (simdjson::dom::object obj : simdjson::dom::array(root["servers"])) {
    auto v = obj["name"];
    assert(v.is_string());
    ++count;
  }
  assert(count == 2);
}

}  // namespace

int main() {
  check_dom();
  return 0;
}
