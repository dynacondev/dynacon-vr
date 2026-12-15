#include <cassert>
#include <cstring>

#include "curl/curl.h"
#include "curl/easy.h"

namespace {

void check_libcurl() {
  const char* version = curl_version();
  assert(version != nullptr);
  assert(std::strlen(version) > 0);
  CURL* handle = curl_easy_init();
  assert(handle != nullptr);
  const char* msg = curl_easy_strerror(CURLE_OK);
  assert(msg != nullptr);
  curl_easy_cleanup(handle);
}

}  // namespace

int main() {
  check_libcurl();
  return 0;
}
