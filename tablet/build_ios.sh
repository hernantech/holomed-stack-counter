#!/usr/bin/env bash
# Build the iPad app with Xcode and sideload it onto a connected iPad.
#   tablet/build_ios.sh                 configure + build (Release, signed with your Apple development team)
#   tablet/build_ios.sh --install       ... and install on the connected iPad (USB or the same network)
# Needs, once: an Apple ID in Xcode > Settings > Accounts (a free personal team works; its profiles last 7 days),
# Developer Mode on the iPad (Settings > Privacy & Security), and an Xcode that supports the iPad's iPadOS (26.x: Xcode 26).
# HOLO_TEAM_ID=XXXXXXXXXX picks the team; otherwise the team of the first "Apple Development" certificate is used.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
QT="${QT_IOS:-$HOME/Qt/6.11.0/ios}"
HOST_QT="${QT_MACOS:-$HOME/Qt/6.11.0/macos}"
B="$ROOT/build/tablet-ios"
HEAVY="$(cd "$ROOT/../.." 2>/dev/null && pwd)/build/heavy.sh"
[ -x "$HEAVY" ] || HEAVY=""
run_heavy() { if [ -n "$HEAVY" ]; then "$HEAVY" "$1" -- "${@:2}"; else "${@:2}"; fi; }

TEAM="${HOLO_TEAM_ID:-}"
if [ -z "$TEAM" ]; then
    # the OU of an Apple Development certificate is its team id
    TEAM="$(security find-certificate -a -c "Apple Development" -p 2>/dev/null | openssl x509 -noout -subject 2>/dev/null \
            | sed -n 's/.*OU *= *\([A-Z0-9]\{10\}\).*/\1/p' | head -1 || true)"
fi
if [ -z "$TEAM" ]; then
    echo "No Apple development team found. Add your Apple ID in Xcode > Settings > Accounts (then 'Manage Certificates' >" >&2
    echo "'+' > Apple Development), or set HOLO_TEAM_ID." >&2
    exit 1
fi
echo "team $TEAM, Xcode $(xcodebuild -version | head -1 | awk '{print $2}')"

"$QT/bin/qt-cmake" -S "$HERE" -B "$B" -G Xcode -DQT_HOST_PATH="$HOST_QT" -DHOLO_TEAM_ID="$TEAM" >/dev/null
run_heavy tablet-build-ios cmake --build "$B" --config Release -- -allowProvisioningUpdates -destination "generic/platform=iOS" -quiet
APP="$(find "$B" -path '*Release-iphoneos/HoloTablet.app' -maxdepth 3 -type d | head -1)"
[ -d "$APP" ] || { echo "build finished but HoloTablet.app not found under $B" >&2; exit 1; }
echo "built $APP"

if [ "${1:-}" = "--install" ]; then
    DEV="${HOLO_IPAD:-$(xcrun devicectl list devices 2>/dev/null | awk '/iPad/ && /(connected|available)/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-/) {print $i; exit}}')}"
    [ -n "$DEV" ] || { echo "no connected iPad (xcrun devicectl list devices)" >&2; exit 1; }
    xcrun devicectl device install app --device "$DEV" "$APP"
    echo "installed on $DEV. First launch: trust the developer in Settings > General > VPN & Device Management."
fi
