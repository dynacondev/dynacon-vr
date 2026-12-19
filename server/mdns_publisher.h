#pragma once

#include <map>
#include <string>

namespace dcvr {

// Publishes the server as a DNS-SD service via the Rust mdns-sd responder
// (//third_party/dcvr_mdns). Replaces the old avahi-client publisher: the
// responder runs on its own thread in this process — no avahi daemon, no
// dbus hop — and service-name conflicts are resolved by the responder itself
// (RFC 6762 §9), replacing the old avahi_alternative_service_name dance.
// Construction throws on failure, keeping the old publisher's contract.
class mdns_publisher {
 public:
  mdns_publisher(const std::string& name, std::string type, int port, const std::map<std::string, std::string>& txt = {});
  mdns_publisher(const mdns_publisher&) = delete;
  mdns_publisher& operator=(const mdns_publisher&) = delete;
  ~mdns_publisher();
};

}  // namespace dcvr
