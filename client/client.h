#pragma once

#include <poll.h>

#include <chrono>

#include "crypto.h"
#include "packets.h"
#include "sockets.h"

using namespace dcvr;

class handshake_error : public std::exception {
  std::string message;

 public:
  const char* what() const noexcept override;
  handshake_error(std::string_view message);
};

class dcvr_session {
 public:
  using control_socket_t = typed_socket<TCP, to_headset::packets, from_headset::packets>;
  using stream_socket_t = typed_socket<UDP, to_headset::packets, from_headset::packets>;

 private:
  control_socket_t control;
  stream_socket_t stream;

  std::atomic<uint64_t> bytes_sent_ = 0;
  std::atomic<uint64_t> bytes_received_ = 0;

  template <typename T>
  void handshake(T address, bool tcp_only, crypto::key& headset_keypair, std::function<std::string(int fd)> pin_enter);

 public:
  std::variant<in_addr, in6_addr> address;

  dcvr_session(sockaddr_in6 address, bool tcp_only, crypto::key& headset_keypair, std::function<std::string(int fd)> pin_enter);
  dcvr_session(sockaddr_in address, bool tcp_only, crypto::key& headset_keypair, std::function<std::string(int fd)> pin_enter);
  dcvr_session(const dcvr_session&) = delete;
  dcvr_session& operator=(const dcvr_session&) = delete;

  template <typename T>
  void send_control(T&& packet) {
    bytes_sent_ += control.send(std::forward<T>(packet));
  }

  template <typename T>
  void send_stream(T&& packet) {
    if (stream)
      bytes_sent_ += stream.send(std::forward<T>(packet));
    else
      bytes_sent_ += control.send(std::forward<T>(packet));
  }

  template <typename T>
  int poll(T&& visitor, std::chrono::milliseconds timeout) {
    pollfd fds[2] = {};
    fds[0].events = POLLIN;
    fds[0].fd = stream.get_fd();
    fds[1].events = POLLIN;
    fds[1].fd = control.get_fd();

    while (auto packet = stream.receive_pending(&bytes_received_))
      std::visit(std::forward<T>(visitor), std::move(*packet));
    while (auto packet = control.receive_pending(&bytes_received_))
      std::visit(std::forward<T>(visitor), std::move(*packet));

    int r = ::poll(fds, std::size(fds), timeout.count());
    if (r < 0)
      throw std::system_error(errno, std::system_category());

    if (fds[0].revents & (POLLHUP | POLLERR))
      throw std::runtime_error("Error on stream socket");

    if (fds[1].revents & (POLLHUP | POLLERR))
      throw std::runtime_error("Error on control socket");

    if (fds[0].revents & POLLIN) {
      auto packet = stream.receive(&bytes_received_);
      if (packet) {
        std::visit(std::forward<T>(visitor), std::move(*packet));
      }
    }

    if (fds[1].revents & POLLIN) {
      auto packet = control.receive(&bytes_received_);
      if (packet)
        std::visit(std::forward<T>(visitor), std::move(*packet));
    }

    return r;
  }

  uint64_t bytes_received() const {
    return bytes_received_;
  }

  uint64_t bytes_sent() const {
    return bytes_sent_;
  }
};
