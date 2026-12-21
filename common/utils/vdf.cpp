#include "vdf.h"

#include <boost/iostreams/device/mapped_file.hpp>
#include <iostream>

namespace {

void consume_whitespace(const char*& pos, const char* end) {
  for (; pos != end; ++pos) {
    if (not std::isspace(*pos))
      return;
  }
  throw std::runtime_error("malformed VDF file");
}

dcvr::vdf::string read_string(const char*& pos, const char* end) {
  consume_whitespace(pos, end);

  const bool quoted = *pos == '"';
  if (quoted)
    ++pos;

  const char* begin = pos;

  for (; pos != end; ++pos) {
    if (*pos == '\\') {
      ++pos;
      if (pos == end)
        break;
      continue;
    }

    if (quoted) {
      if (*pos == '"')
        return {std::string_view(begin, pos++)};
    } else {
      if (std::isspace(*pos) or *pos == '{' or *pos == '}')
        return {std::string_view(begin, pos)};
    }
  }
  throw std::runtime_error("malformed string in VDF file");
}

std::variant<dcvr::vdf::string, std::vector<dcvr::vdf::keyvalue>> read_value(const char*& pos, const char* end);

dcvr::vdf::keyvalue read_key_value(const char*& pos, const char* end) {
  return dcvr::vdf::keyvalue{
      .key = read_string(pos, end),
      .value = read_value(pos, end),
  };
}

std::vector<dcvr::vdf::keyvalue> read_dict(const char*& pos, const char* end) {
  consume_whitespace(pos, end);
  if (*pos != '{')
    throw std::runtime_error("malformed VDF file");
  ++pos;

  std::vector<dcvr::vdf::keyvalue> res;
  while (true) {
    consume_whitespace(pos, end);
    if (*pos == '}') {
      ++pos;
      return res;
    }
    res.push_back(read_key_value(pos, end));
  }

  throw std::runtime_error("malformed dict in VDF file");
}

std::variant<dcvr::vdf::string, std::vector<dcvr::vdf::keyvalue>> read_value(const char*& pos, const char* end) {
  consume_whitespace(pos, end);

  if (*pos == '{')
    return read_dict(pos, end);
  else
    return read_string(pos, end);
}

}  // namespace

bool dcvr::vdf::string::operator==(const char* b) const {
  const char* a = data.begin();
  for (; a != data.end(); ++a, ++b) {
    if (*b == '\0')
      return false;
    if (*a == '\\') {
      ++a;
      // This should be taken care of by the parser
      assert(a != data.end());
    }

    if (std::tolower(*b) != std::tolower(*a))
      return false;
  }
  return *b == '\0';
}

dcvr::vdf::root::root(const std::filesystem::path& file) {
  boost::iostreams::mapped_file in{file};
  opaque = in;

  const char* pos = in.begin();
  key = read_string(pos, in.end());
  value = read_value(pos, in.end());
}

void dump(const dcvr::vdf::keyvalue& kv, int depth) {
  for (int i = 0; i < depth; ++i)
    std::cout << '\t';
  std::cout << '"' << kv.key.data << "\": ";
  struct V {
    int depth;
    void operator()(const dcvr::vdf::string& s) {
      std::cout << '"' << s.data << '"';
    }
    void operator()(const std::vector<dcvr::vdf::keyvalue>& kv) {
      std::cout << '{' << std::endl;
      for (const auto& i : kv) {
        dump(i, depth + 1);
        if (&i != &kv.back())
          std::cout << ',';
        std::cout << std::endl;
      }
      for (int i = 0; i < depth; ++i)
        std::cout << '\t';
      std::cout << "}";
    }
  };
  std::visit(V{depth}, kv.value);
}

#ifdef DCVR_BUILD_TEST
void dump(const dcvr::vdf::root& kv) {
  std::cout << '{';
  dump(kv, 0);
  std::cout << '}';
}

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    dcvr::vdf::root doc{argv[i]};
    dump(doc);
  }
}
#endif
