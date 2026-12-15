#!/bin/bash
# Smoke test for the deb-fetched libnotify (see //third_party:deb_repository).
# Verifies fetch + extract layout (headers + versioned archive) and the
# SONAME contract the final link relies on (DT_NEEDED libnotify.so.4).
# No execution: the runtime closure (gdk-pixbuf etc.) arrives with the
# stage-two link wiring (conda/system), so nothing here runs the library.
set -euo pipefail

headers=0
lib=""
for f in "$@"; do
  case "$f" in
    */usr/include/libnotify/notify.h) headers=$((headers + 1)) ;;
    */usr/include/libnotify/notification.h) headers=$((headers + 1)) ;;
    */usr/include/libnotify/notify-enum-types.h) headers=$((headers + 1)) ;;
    */usr/include/libnotify/notify-features.h) headers=$((headers + 1)) ;;
    */usr/lib/x86_64-linux-gnu/libnotify.so.4.0.0) lib="$f" ;;
  esac
done
[ "$headers" -eq 4 ] || { echo "expected 4 headers, got $headers" >&2; exit 1; }
[ -n "$lib" ] || { echo "libnotify.so.4.0.0 missing" >&2; exit 1; }
# grep without -q drains the pipe: with `pipefail`, `grep -q` exits on the
# first match while strings is still writing, SIGPIPE kills strings (141),
# and the assertion fails despite the match (deterministic on some binutils
# builds, e.g. ARM). Draining is race-free: strings always exits 0 here.
sonames=$(strings "$lib" | grep -x "libnotify.so.4" || true)
[ -n "$sonames" ] || { echo "SONAME libnotify.so.4 not found" >&2; exit 1; }
echo "libnotify smoke OK"
