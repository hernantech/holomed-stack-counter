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
# ninja and Gradle at heavy.sh's thread grant; no Gradle / Kotlin daemon outlives the slot
run_heavy tablet-build-android bash -c '
    N="${OMP_NUM_THREADS:-4}"
    export GRADLE_OPTS="-Dorg.gradle.daemon=false -Dorg.gradle.workers.max=$N -Dkotlin.compiler.execution.strategy=in-process"
    cmake --build "$0" --target apk -j "$N"; rc=$?
    for g in $(find "$0" -maxdepth 3 -name gradlew -type f); do "$g" --stop >/dev/null 2>&1 || true; done
    exit $rc' "$B"
UNSIGNED="$(find "$B" -name '*.apk' -path '*outputs/apk*' -newer "$B/CMakeCache.txt" | head -1)"
[ -f "$UNSIGNED" ] || UNSIGNED="$(find "$B" -name '*.apk' -path '*outputs/apk*' | head -1)"
[ -f "$UNSIGNED" ] || { echo "build finished but no APK under $B" >&2; exit 1; }
# sideloading needs a signed APK: the release build is signed with the standard Android debug key (made if missing)
KS="$HOME/.android/debug.keystore"
if [ ! -f "$KS" ]; then
    mkdir -p "$HOME/.android"
    "$JAVA_HOME/bin/keytool" -genkeypair -keystore "$KS" -storepass android -keypass android -alias androiddebugkey \
        -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug,O=Android,C=US" >/dev/null
fi
BT="$(ls -d "$SDK"/build-tools/* | sort -V | tail -1)"
APK="$B/HoloTablet.apk"
"$BT/zipalign" -f -p 4 "$UNSIGNED" "$B/HoloTablet-aligned.apk"
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android --out "$APK" "$B/HoloTablet-aligned.apk"
rm -f "$B/HoloTablet-aligned.apk"
echo "built $APK ($(du -h "$APK" | cut -f1), signed with the debug key)"

if [ "${1:-}" = "--install" ]; then
    adb install -r "$APK"
    if [ "${2:-}" = "--usb" ]; then
        adb reverse tcp:8770 tcp:8770
        echo "USB link: in the app connect to 127.0.0.1 port 8770"
    fi
fi
