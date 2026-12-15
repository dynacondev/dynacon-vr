#!/bin/bash
# $1 is vk_layer_settings.txt; the rest are validation layer .so files.
settings="$1"
shift
grep -q "khronos_validation.debug_action" "$settings" || exit 1
found=0
for lib in "$@"; do
    case "$lib" in
        *arm64-v8a*VkLayer_khronos_validation.so) found=1 ;;
    esac
done
[ "$found" -eq 1 ] || exit 1
