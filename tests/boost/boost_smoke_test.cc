#include <cassert>
#include <string>

#include "boost/iostreams/device/mapped_file.hpp"
#include "boost/pfr.hpp"
#include "boost/url/parse.hpp"
#include "boost/url/url.hpp"

namespace {

struct Point {
  int x;
  int y;
};

void check_pfr() {
  static_assert(boost::pfr::tuple_size_v<Point> == 2);
  Point p{3, 4};
  assert(boost::pfr::get<0>(p) == 3);
  assert(boost::pfr::get<1>(p) == 4);
  int sum = 0;
  boost::pfr::for_each_field(p, [&](auto v) { sum += v; });
  assert(sum == 7);
}

void check_url() {
  auto r = boost::urls::parse_uri("wivrn+tcp://example.local:9757/?foo=bar");
  assert(r.has_value());
  assert(r->scheme() == "wivrn+tcp");
  boost::urls::url base("wivrn://host/base/");
  auto resolved = base.resolve(boost::urls::url_view("other"));
  assert(!resolved.has_error());
}

void check_iostreams() {
  boost::iostreams::mapped_file_source in;
  assert(!in.is_open());
}

}  // namespace

int main() {
  check_pfr();
  check_url();
  check_iostreams();
  return 0;
}
