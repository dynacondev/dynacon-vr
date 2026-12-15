#!/bin/bash
# The client bundles 11 WebXR controller profiles; fail if the set changes.
if [ "$#" -ne 11 ]; then
    echo "expected 11 profile.json files, got $#" >&2
    exit 1
fi
