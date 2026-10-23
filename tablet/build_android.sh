#!/usr/bin/env bash
# Build the Android app (arm64) and sideload it onto a connected tablet.
#   tablet/build_android.sh               configure + build a debug-signed APK
#   tablet/build_android.sh --install     ... adb install it
#   tablet/build_android.sh --install --usb   ... and `adb reverse tcp:8770 tcp:8770` (the app then connects to 127.0.0.1)
# Needs, once: Developer options + USB debugging on the tablet. The first build downloads Gradle and its Android plugins.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
QT="${QT_ANDROID:-$HOME/Qt/6.11.0/android_arm64_v8a}"
HOST_QT="${QT_MACOS:-$HOME/Qt/6.11.0/macos}"
SDK="${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}"
NDK="${ANDROID_NDK_ROOT:-$SDK/ndk/27.2.12479018}"
export JAVA_HOME="${JAVA_HOME:-/Applications/Android Studio.app/Contents/jbr/Contents/Home}"
B="$ROOT/build/tablet-android"
SSL="$ROOT/build/third_party/android_openssl"
HEAVY="$(cd "$ROOT/../.." 2>/dev/null && pwd)/build/heavy.sh"
[ -x "$HEAVY" ] || HEAVY=""
run_heavy() { if [ -n "$HEAVY" ]; then "$HEAVY" "$1" -- "${@:2}"; else "${@:2}"; fi; }

if [ ! -f "$SSL/android_openssl.cmake" ]; then                  # TLS for QSslSocket on Android (KDAB's prebuilt OpenSSL)
    mkdir -p "$(dirname "$SSL")"
    git clone --depth 1 https://github.com/KDAB/android_openssl "$SSL"
fi

"$QT/bin/qt-cmake" -S "$HERE" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DQT_HOST_PATH="$HOST_QT" \
    -DANDROID_SDK_ROOT="$SDK" -DANDROID_NDK_ROOT="$NDK" -DANDROID_OPENSSL_DIR="$SSL" >/dev/null
run_heavy tablet-build-android bash -c 'cmake --build "$0" --target apk -j "${OMP_NUM_THREADS:-4}"' "$B"
APK="$(find "$B" -name '*.apk' -path '*outputs/apk*' | head -1)"
[ -f "$APK" ] || { echo "build finished but no APK under $B" >&2; exit 1; }
echo "built $APK"

if [ "${1:-}" = "--install" ]; then
    adb install -r "$APK"
    if [ "${2:-}" = "--usb" ]; then
        adb reverse tcp:8770 tcp:8770
        echo "USB link: in the app connect to 127.0.0.1 port 8770"
    fi
fi
