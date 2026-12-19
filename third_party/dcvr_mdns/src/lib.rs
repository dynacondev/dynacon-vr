//! DNS-SD service publisher C ABI for the DynaconVR server.
//!
//! Wraps the `mdns-sd` crate: the mDNS responder runs on its own thread and
//! answers multicast queries straight from this process — no system mDNS
//! daemon (avahi) is involved. Service-name conflicts are resolved by the
//! responder itself (RFC 6762 §9 automatic rename), replacing the old
//! avahi_alternative_service_name dance.

use std::ffi::{c_char, CStr};
use std::sync::Mutex;
use std::time::Duration;

use mdns_sd::{Receiver, ServiceDaemon, ServiceInfo, UnregisterStatus};

struct Publisher {
    daemon: ServiceDaemon,
    fullname: String,
}

static PUBLISHER: Mutex<Option<Publisher>> = Mutex::new(None);

/// Publishes a DNS-SD service over multicast mDNS.
///
/// `instance_name` is the advertised service instance (the server's
/// configured hostname, as before); the SRV hostname is derived from it as
/// `<instance>.local.`. `service_type` is the bare type (e.g. `_dcvr._tcp`).
/// `txt` is a NULL-terminated array of `key=value` strings (may be NULL).
///
/// Returns 0 on success, negative on failure. Only one service is published
/// at a time; call [`dcvr_mdns_shutdown`] before publishing again.
///
/// # Safety
/// `instance_name` and `service_type` must be valid NULL-terminated UTF-8 C
/// strings, and every `txt` entry a valid NULL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn dcvr_mdns_publish(
    instance_name: *const c_char,
    service_type: *const c_char,
    port: u16,
    txt: *const *const c_char,
) -> i32 {
    let instance = match str_from_c(instance_name) {
        Some(s) => s,
        None => return -1,
    };
    let ty = match str_from_c(service_type) {
        Some(s) => s,
        None => return -1,
    };

    let mut properties: Vec<(String, String)> = Vec::new();
    if !txt.is_null() {
        let mut entry = txt;
        while !(*entry).is_null() {
            if let Some(kv) = str_from_c(*entry) {
                match kv.split_once('=') {
                    Some((key, value)) => properties.push((key.to_string(), value.to_string())),
                    None => properties.push((kv.to_string(), String::new())),
                }
            }
            entry = entry.add(1);
        }
    }

    // Full service type as mDNS wants it ("<type>.local.").
    let ty_domain = if ty.ends_with(".local.") {
        ty
    } else {
        format!("{ty}.local.")
    };
    let host_name = format!("{instance}.local.");

    let mut publisher = PUBLISHER.lock().unwrap();
    if publisher.is_some() {
        return -2; // already published; call dcvr_mdns_shutdown() first
    }

    let daemon = match ServiceDaemon::new() {
        Ok(daemon) => daemon,
        Err(e) => {
            eprintln!("dcvr-mdns: cannot start mDNS responder: {e}");
            return -3;
        }
    };

    // Empty address list + enable_addr_auto: the responder enumerates the
    // host's interface addresses itself (the old publisher delegated that
    // to the avahi daemon).
    let info = match ServiceInfo::new(
        &ty_domain,
        &instance,
        &host_name,
        "", // addresses: auto
        port,
        properties.as_slice(),
    ) {
        Ok(info) => info.enable_addr_auto(),
        Err(e) => {
            eprintln!("dcvr-mdns: invalid service info: {e}");
            let _ = daemon.shutdown();
            return -4;
        }
    };

    let fullname = info.get_fullname().to_string();
    if let Err(e) = daemon.register(info) {
        eprintln!("dcvr-mdns: cannot register service: {e}");
        let _ = daemon.shutdown();
        return -5;
    }

    *publisher = Some(Publisher { daemon, fullname });
    0
}

/// Unpublishes the service and stops the responder. Idempotent; safe to
/// call when nothing is published.
#[no_mangle]
pub extern "C" fn dcvr_mdns_shutdown() {
    let Some(publisher) = PUBLISHER.lock().unwrap().take() else {
        return;
    };

    // Unregister explicitly (best-effort goodbye packets), waiting briefly
    // so the packets make it out before the responder stops.
    if let Ok(receiver) = publisher.daemon.unregister(&publisher.fullname) {
        wait_for_unregister(&receiver);
    }
    let _ = publisher.daemon.shutdown();
}

fn wait_for_unregister(receiver: &Receiver<UnregisterStatus>) {
    // One second is plenty for goodbye packets; never block shutdown on it.
    let _ = receiver.recv_timeout(Duration::from_secs(1));
}

unsafe fn str_from_c(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    CStr::from_ptr(ptr).to_str().ok().map(str::to_string)
}
