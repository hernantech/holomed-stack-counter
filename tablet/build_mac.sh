#!/usr/bin/env bash
# Desktop build of the tablet app (development and offscreen tests; the same code as the iPad, VideoToolbox + Metal).
#   tablet/build_mac.sh                      configure + build -> build/tablet-mac/HoloTablet.app
#   tablet/build_mac.sh --snapshot HOST:PORT [--code N] [--out shot.png]
#                                            render the app offscreen against a server (no window), save a PNG
# CPU-heavy steps go through build/heavy.sh when it exists (the shared one-job-at-a-time lock on the dev Mac).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
QT="${QT_MACOS:-$HOME/Qt/6.11.0/macos}"
B="$ROOT/build/tablet-mac"
HEAVY="$(cd "$ROOT/../.." 2>/dev/null && pwd)/build/heavy.sh"
[ -x "$HEAVY" ] || HEAVY=""
run_heavy() { if [ -n "$HEAVY" ]; then "$HEAVY" "$1" -- "${@:2}"; else "${@:2}"; fi; }

"$QT/bin/qt-cmake" -S "$HERE" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON >/dev/null
run_heavy tablet-build-mac bash -c 'cmake --build "$0" -j "${OMP_NUM_THREADS:-4}"' "$B"   # heavy.sh's thread grant
APP="$B/HoloTablet.app/Contents/MacOS/HoloTablet"
echo "built $APP"

if [ "${1:-}" = "--snapshot" ]; then
    target="$2"; shift 2
    code=""; out="$ROOT/build/tablet-snapshot.png"
    while [ $# -gt 0 ]; do
        case "$1" in
            --code) code="$2"; shift 2 ;;
            --out) out="$2"; shift 2 ;;
            *) echo "unknown option $1" >&2; exit 2 ;;
        esac
    done
    QT_QPA_PLATFORM=offscreen "$APP" --snapshot "$out" --connect "$target" ${code:+--code "$code"} --after 8
fi
