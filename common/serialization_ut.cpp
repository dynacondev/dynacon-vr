#include "serialization.h"

using namespace dcvr;

namespace {
template <typename T>
constexpr uint64_t hash(T s) {
  return details::hash_context{}.feed(s);
}

static_assert(hash("test") == 0xf9e6e6ef197c2b25);
static_assert(hash(1234) == 0x1fabbdf10314a21d);
static_assert(hash(-1234) == 0x77fa1c9653db5a84);
static_assert(hash(0) == 0xaf63ad4c86019caf);

static_assert(serialization_type_hash<bool>(0) == hash("uint8"));
static_assert(serialization_type_hash<int>(0) == hash("int32"));
static_assert(serialization_type_hash<float>(0) == hash("float32"));
static_assert(serialization_type_hash<double>(0) == hash("float64"));
static_assert(serialization_type_hash<std::chrono::nanoseconds>(0) == hash("duration<int64,1/1000000000>"));
static_assert(serialization_type_hash<std::optional<int>>(0) == hash("optional<int32>"));
static_assert(serialization_type_hash<std::vector<int>>(0) == hash("vector<int32>"));
static_assert(serialization_type_hash<std::array<int, 42>>(0) == hash("array<int32,42>"));
static_assert(serialization_type_hash<std::string>(0) == hash("string"));
static_assert(serialization_type_hash<std::variant<int, float>>(0) == hash("variant<int32,float32>"));

struct test {
  int x;
  float y;
};
static_assert(serialization_type_hash<test>(0) == hash("structure{int32,float32}"));

enum test_enum : uint32_t {
  foo,
  bar,
  foobar = 42
};
static_assert(serialization_type_hash<test_enum>(0) == hash("enum32{foo=0,bar=1,foobar=42}"));
}  // namespace
