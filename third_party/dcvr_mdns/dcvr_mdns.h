/*
 * DNS-SD service publishing over multicast mDNS (Rust mdns-sd responder,
 * built as //third_party/dcvr_mdns:mdns). No system mDNS daemon involved.
 */

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Publishes a DNS-SD service. `instance_name` is the advertised service
 * instance (the server's configured hostname); `service_type` is the bare
 * type (e.g. "_dcvr._tcp"); `txt` is a NULL-terminated array of "key=value"
 * C strings (may be NULL).
 *
 * Returns 0 on success, negative on failure. Only one service is published
 * at a time; call dcvr_mdns_shutdown() before publishing again.
 */
int dcvr_mdns_publish(const char* instance_name, const char* service_type, uint16_t port, const char* const* txt);

/* Unpublishes the service and stops the responder. Idempotent. */
void dcvr_mdns_shutdown(void);

#ifdef __cplusplus
}
#endif
