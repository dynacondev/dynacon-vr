#include "mdns_publisher.h"

#include <dcvr_mdns.h>

#include <stdexcept>
#include <vector>

namespace dcvr {

mdns_publisher::mdns_publisher(const std::string& name, std::string type, int port, const std::map<std::string, std::string>& txt) {
  // Keep the strings alive while the C ABI reads the array.
  std::vector<std::string> entries;
  for (const auto& [key, value] : txt)
    entries.push_back(key + "=" + value);

  std::vector<const char*> c_entries;
  c_entries.reserve(entries.size() + 1);
  for (const auto& entry : entries)
    c_entries.push_back(entry.c_str());
  c_entries.push_back(nullptr);

  if (dcvr_mdns_publish(name.c_str(), type.c_str(), port, c_entries.data()) != 0)
    throw std::runtime_error{"Cannot start the mDNS publisher for " + type};
}

mdns_publisher::~mdns_publisher() {
  dcvr_mdns_shutdown();
}

}  // namespace dcvr
