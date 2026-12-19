#pragma once

#include <functional>
#include <memory>
#include <stop_token>

namespace dcvr {
class TCP;
class dcvr_session;
std::unique_ptr<dcvr::TCP> accept_connection(dcvr_session& cnx, std::stop_token stop, std::function<void(dcvr_session&)> tick = {});
}  // namespace dcvr
