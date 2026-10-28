#!/bin/bash
# Source from build/smoke scripts; Qt's macdeployqt also finds otool through PATH.
use_apple_tools() {
    local xcrun="${1:-/usr/bin/xcrun}" apple_otool
    [ -x "$xcrun" ] || { echo "packaging: Apple xcrun unavailable: $xcrun" >&2; return 1; }
    apple_otool="$("$xcrun" --find otool)" || return 1
    [ -x "$apple_otool" ] || { echo "packaging: Apple otool unavailable: $apple_otool" >&2; return 1; }
    # Keep Homebrew/SDK CMake and Ninja on PATH, after the selected Apple tools.
    export PATH="${apple_otool%/*}:$PATH"
    hash -r
    printf '[tools] Apple otool: %s\n' "$apple_otool" >&2
}
