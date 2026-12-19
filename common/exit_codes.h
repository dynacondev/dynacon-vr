#pragma once

#include <stdlib.h>

namespace dcvr_exit_code {
enum {
  success = EXIT_SUCCESS,
  unknown_error = EXIT_FAILURE,
  cannot_create_pipe,
  cannot_create_socketpair,
  cannot_connect_to_avahi,
};
}
