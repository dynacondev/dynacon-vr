#!/bin/bash
# Asserts the toolchain smoke output is an AArch64 shared object.
# Uses only od/tr/sed/grep: `file` is absent from minimal CI images,
# `readelf` is absent from macOS, and python3 is not on the test sandbox
# PATH. od exists on all of them.
set -euo pipefail

[ "$#" -eq 1 ] || { echo "usage: $0 <libtoolchain_smoke.so>" >&2; exit 1; }
SO="$1"

norm() { tr -s ' ' | sed 's/^ //;s/ $//'; }

MAGIC="$(od -A n -t u1 -N 4 "$SO" | norm)"
[ "$MAGIC" = "127 69 76 70" ] || { echo "not ELF (magic: $MAGIC)" >&2; exit 1; }

CLASSDATA="$(od -A n -t u1 -j 4 -N 2 "$SO" | norm)"
[ "$CLASSDATA" = "2 1" ] || { echo "not ELF64 LE (class/data: $CLASSDATA)" >&2; exit 1; }

TYPEMACH="$(od -A n -t u1 -j 16 -N 4 "$SO" | norm)"
[ "$TYPEMACH" = "3 0 183 0" ] || { echo "not ET_DYN/AArch64 (type/machine: $TYPEMACH)" >&2; exit 1; }

echo "OK: ELF64 LE, ET_DYN, AArch64: $SO"
