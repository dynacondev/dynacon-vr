#!/bin/bash
# The client bundles 2 WebXR controller profiles; fail if the set changes.
# Counts profile.json files (the filegroup also carries the models).
json_count=0
for f in "$@"; do
  case "$f" in
    */profile.json) json_count=$((json_count + 1)) ;;
  esac
done
if [ "$json_count" -ne 2 ]; then
  echo "expected 2 profile.json files, got $json_count" >&2
  exit 1
fi
