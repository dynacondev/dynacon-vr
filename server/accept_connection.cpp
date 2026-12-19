#include "accept_connection.h"

#include <sys/poll.h>

#include "driver/configuration.h"
#include "driver/session.h"
#include "util/u_logging.h"
#include "utils/overloaded.h"
#include "ipc.h"
#include "sockets.h"

std::unique_ptr<dcvr::TCP> dcvr::accept_connection(dcvr_session& cnx, std::stop_token stop, std::function<void(dcvr_session&)> tick) {
  dcvr_ipc_socket_monado->send(from_monado::headset_disconnected{});

  dcvr::TCPListener listener(configuration().port);

  pollfd fds[2]{
      {.fd = listener.get_fd(), .events = POLLIN},
      {.fd = dcvr_ipc_socket_monado->get_fd(), .events = POLLIN},
  };

  while (not stop.stop_requested()) {
    if (poll(fds, std::size(fds), 100) < 0) {
      perror("poll");
      return {};
    }

    if (fds[0].revents & POLLIN) {
      dcvr_ipc_socket_monado->send(from_monado::headset_connected{});
      return std::make_unique<dcvr::TCP>(listener.accept().first);
    }

    if (fds[1].revents & POLLIN) {
      auto packet = receive_from_main();
      if (packet)
        std::visit(utils::overloaded{
                       [&cnx](to_monado::stop) {
                         // gets handled in dcvr_session::reconnect since we return nullptr
                         U_LOG_I("Received stop packet during reconnect, stopping");
                         cnx.request_stop();
                       },
                       [](auto&&) {
                         // Ignore request when no headset is connected
                       },
                   },
                   *packet);
    }

    if (tick)
      tick(cnx);
  }

  return {};
}
