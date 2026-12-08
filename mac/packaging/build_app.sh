#!/bin/bash
# build_app.sh - package the Qt stack counter as dist/HolomedStackCounter.app (Apple silicon), plus a zip and its sha256.
#
#   mac/packaging/build_app.sh                   # version from `git describe --tags` (v1.2.3 -> 1.2.3)
#   VERSION=1.2.3 mac/packaging/build_app.sh     # what the release workflow does
#
# How: a relocatable CPython 3.9 (python-build-standalone, pinned by sha256) goes inside the bundle; the pinned requirements
# (requirements-mac.txt, constrained by constraints-mac.txt = the validated colsr-mac env) are pip-installed into it as
# binary wheels; the app's code (git-tracked files only, plus the CoLSR submodule's) is copied next to it; and a small
# compiled launcher (launcher.c) runs it in-process. A nested HoloTablet.app provides remote viewing with its own Qt runtime.
# The bundle holds NO weights: local mode offers model setup (Contents/MacOS/fetch-models), remote mode skips it.
# Model setup downloads with the team member's AWS key from the buckets named in Contents/Resources/app/site.env, which this
# script writes from the build machine's site config (HOLOMED_DATA_BUCKET, HOLOMED_MODELS_BUCKET; tools/site_config.py). That
# file exists only in the build output (build/ and dist/ are gitignored), never in git.
# Unused Python parts are pruned and universal2 Python binaries thinned to arm64.
#
# Needs: Xcode command line tools, CMake, Ninja, macOS Qt 6.11+ with ShaderTools, git, python3, network for the first run (cached in
# build/cache and pip's cache afterwards), and disk space for Python/wheels plus both Qt runtimes. Also, not in git:
#   - the pool files (assets, head configs): python3 tools/fetch_models.py --group pool
#   - HOLOMED_DATA_BUCKET and HOLOMED_MODELS_BUCKET in ~/.config/holomed/site.env (or $HOLOMED_SITE_ENV), or exported
# Env: VERSION, BUILD_DIR (default build/app), CACHE_DIR (default build/cache), DIST_DIR (default dist), QT_MACOS (default
# ~/Qt/6.11.0/macos).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$REPO/mac/packaging"
NAME=HolomedStackCounter
WORK="${BUILD_DIR:-$REPO/build/app}"
CACHE="${CACHE_DIR:-$REPO/build/cache}"
DIST="${DIST_DIR:-$REPO/dist}"
QT="${QT_MACOS:-$HOME/Qt/6.11.0/macos}"
PBS_TAG=20251031
PBS_PY=3.9.25
PBS_FILE="cpython-$PBS_PY+$PBS_TAG-aarch64-apple-darwin-install_only_stripped.tar.gz"
PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/$PBS_TAG/$PBS_FILE"
PBS_SHA256=1dca0e37d56b7da3ec6a7d2f75cc72a2df3bd05751606300934b2dc6fd7026ea
MTX_VER=1.21.2                                                     # mediamtx: the "Forward to clients" relay (MIT), mac/gui/relay.py
MTX_FILE="mediamtx_v${MTX_VER}_darwin_arm64.tar.gz"
MTX_URL="https://github.com/bluenviron/mediamtx/releases/download/v$MTX_VER/$MTX_FILE"
MTX_SHA256=7d0d0c5c11527cbd10bde1c3d728864eb0334a9b653566cd73c0259750cbf093

export PYTHONDONTWRITEBYTECODE=1        # build-time Python must not leave __pycache__ in the bundle
T0=$(date +%s)
say() { printf '[build %4ss] %s\n' "$(( $(date +%s) - T0 ))" "$*"; }
die() { echo "build_app.sh: $*" >&2; exit 1; }
[ "$(uname -s)/$(uname -m)" = Darwin/arm64 ] || die "build on an Apple-silicon Mac (got $(uname -s)/$(uname -m))"
source "$HERE/apple_tools.sh"
use_apple_tools "${XCRUN:-/usr/bin/xcrun}"
# Explicit SDK paths below serve the native build; these variables would leak
# that SDK's plugins into the separately pinned PySide icon generator.
unset QT_PLUGIN_PATH QT_QPA_PLATFORM_PLUGIN_PATH QML_IMPORT_PATH QML2_IMPORT_PATH
for t in clang lipo codesign ditto git shasum install_name_tool otool cmake ninja; do command -v "$t" >/dev/null || die "$t not found"; done
for t in qt-cmake macdeployqt qmake; do
    [ -x "$QT/bin/$t" ] || die "missing $QT/bin/$t; install the macOS Qt 6.11+ SDK with ShaderTools, or set QT_MACOS"
done
QT_VERSION="$("$QT/bin/qmake" -query QT_VERSION)"
case "$QT_VERSION" in
    6.*) [ "$(printf '%s' "$QT_VERSION" | cut -d. -f2)" -ge 11 ] || die "Qt 6.11+ required (got $QT_VERSION)" ;;
    *) die "Qt 6.11+ required (got $QT_VERSION)" ;;
esac
[ -f "$QT/lib/cmake/Qt6ShaderTools/Qt6ShaderToolsConfig.cmake" ] || die "Qt ShaderTools missing in $QT; install module qtshadertools"
for plugin in platforms/libqcocoa.dylib platforms/libqoffscreen.dylib tls/libqsecuretransportbackend.dylib; do
    [ -f "$QT/plugins/$plugin" ] || die "Qt SDK is missing $plugin"
done

cd "$REPO"
GIT_SHA="$(git rev-parse --short HEAD)"
GIT_DIRTY=false; [ -z "$(git status --porcelain --untracked-files=no)" ] || GIT_DIRTY=true
VERSION="${VERSION:-$(git describe --tags --always --dirty 2>/dev/null || echo "$GIT_SHA")}"
VERSION="${VERSION#v}"
if [[ "$VERSION" =~ ^[0-9]+(\.[0-9]+){0,2}$ ]]; then SHORT="$VERSION"; else SHORT=0.0.0; fi
[ -f colsr/CoLSR/main.py ] || die "colsr/CoLSR is empty: git submodule update --init"

# ---------------------------------------------------------------- 0. inputs that are not in git (checked before any download)
# The pool's assets and head configs come from S3 like the weights. All 17 (5 assets, args.json + final.json for each of
# the 6 heads) must be here; the app packs the assets (step 4).
POOL_ASSETS=""
for f in meta.json pca.npz released_pca.npz released_tokens_meta.json released_tokens_rq96_meta.json; do
    POOL_ASSETS="$POOL_ASSETS quinn_quentin_pool_v1/assets/$f"
done
POOL_FILES="$POOL_ASSETS"
for h in quinn_s0 quinn_s1 quinn_s2 quentin_last_s0 quentin_last_s1 quentin_last_s2; do
    POOL_FILES="$POOL_FILES quinn_quentin_pool_v1/heads/$h/args.json quinn_quentin_pool_v1/heads/$h/final.json"
done
missing=""
for f in $POOL_FILES; do [ -f "$f" ] || missing="$missing $f"; done
if [ -n "$missing" ]; then
    printf '  not found: %s\n' $missing >&2
    die "missing pool files: run python3 tools/fetch_models.py --group pool"
fi
# The two bucket names the app's model setup needs, from this machine's site config (environment, then
# ~/.config/holomed/site.env or $HOLOMED_SITE_ENV, then the checkout's untracked site.env). Written into the bundle in step 4.
command -v python3 >/dev/null || die "python3 not found (it reads the site config with tools/site_config.py)"
SITE_BUCKETS="$(python3 tools/site_config.py HOLOMED_DATA_BUCKET HOLOMED_MODELS_BUCKET)" \
    || die "HOLOMED_DATA_BUCKET and HOLOMED_MODELS_BUCKET must be set: add HOLOMED_DATA_BUCKET=<bucket> and HOLOMED_MODELS_BUCKET=<bucket> to ~/.config/holomed/site.env (or export them); the app's model setup downloads from these S3 buckets"
if [ "$(printf '%s\n' "$SITE_BUCKETS" | grep -cE '^HOLOMED_(DATA|MODELS)_BUCKET=[a-z0-9][a-z0-9.-]*$' || true)" != 2 ]; then
    die "HOLOMED_DATA_BUCKET and HOLOMED_MODELS_BUCKET must be bare S3 bucket names (no s3://, no path) in ~/.config/holomed/site.env or the environment"
fi
say "version $VERSION (git $GIT_SHA, dirty $GIT_DIRTY) -> $DIST"

APP="$WORK/$NAME.app"
C="$APP/Contents"
RES="$C/Resources"
PY="$RES/python/bin/python3.9"
SP="$RES/python/lib/python3.9/site-packages"
rm -rf "$APP"
mkdir -p "$C/MacOS" "$RES/app" "$CACHE"

# ---------------------------------------------------------------- 1. Python
if [ ! -f "$CACHE/$PBS_FILE" ] || [ "$(shasum -a 256 "$CACHE/$PBS_FILE" | cut -d' ' -f1)" != "$PBS_SHA256" ]; then
    say "downloading $PBS_FILE"
    curl -fL --retry 3 -o "$CACHE/$PBS_FILE.part" "$PBS_URL"
    mv "$CACHE/$PBS_FILE.part" "$CACHE/$PBS_FILE"
fi
[ "$(shasum -a 256 "$CACHE/$PBS_FILE" | cut -d' ' -f1)" = "$PBS_SHA256" ] || die "$PBS_FILE: sha256 mismatch"
tar -xzf "$CACHE/$PBS_FILE" -C "$RES"                              # -> $RES/python
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 9), sys.version'

# ---------------------------------------------------------------- 1b. mediamtx (the camera relay), pinned like Python
if [ ! -f "$CACHE/$MTX_FILE" ] || [ "$(shasum -a 256 "$CACHE/$MTX_FILE" | cut -d' ' -f1)" != "$MTX_SHA256" ]; then
    say "downloading $MTX_FILE"
    curl -fL --retry 3 -o "$CACHE/$MTX_FILE.part" "$MTX_URL"
    mv "$CACHE/$MTX_FILE.part" "$CACHE/$MTX_FILE"
fi
[ "$(shasum -a 256 "$CACHE/$MTX_FILE" | cut -d' ' -f1)" = "$MTX_SHA256" ] || die "$MTX_FILE: sha256 mismatch"
mkdir -p "$RES/bin" "$RES/licenses" "$WORK/mtx"
tar -xzf "$CACHE/$MTX_FILE" -C "$WORK/mtx"
install -m 755 "$WORK/mtx/mediamtx" "$RES/bin/mediamtx"             # relay.py looks in Contents/Resources/bin
install -m 644 "$WORK/mtx/LICENSE" "$RES/licenses/mediamtx-LICENSE"
[ "$("$RES/bin/mediamtx" --version 2>/dev/null)" = "v$MTX_VER" ] || die "bundled mediamtx does not run or is not v$MTX_VER"
rm -rf "$WORK/mtx"

# ---------------------------------------------------------------- 2. packages (binary wheels, pinned like colsr-mac)
say "pip install -r requirements-mac.txt -c constraints-mac.txt"
PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 "$PY" -I -B -m pip install --quiet --no-compile --only-binary :all: \
    --no-warn-script-location -r "$REPO/requirements-mac.txt" -c "$HERE/constraints-mac.txt"
PYTHONNOUSERSITE=1 "$PY" -I -B -m pip check
PYTHONNOUSERSITE=1 "$PY" -I -B -m pip list --format=freeze --exclude pip --exclude setuptools --exclude wheel > "$WORK/freeze.txt"
"$PY" -I -B - "$HERE/constraints-mac.txt" "$WORK/freeze.txt" <<'PYEOF'      # the env must equal colsr-mac, package for package
import re, sys
norm = lambda path: {re.sub(r'[-_.]+', '-', l.split('==')[0].lower()): l.split('==')[1].strip()
                     for l in open(path) if '==' in l and not l.startswith('#')}
want, got = norm(sys.argv[1]), norm(sys.argv[2])
diff = sorted(f'{k}: want {want.get(k)}, got {got.get(k)}' for k in set(want) | set(got) if want.get(k) != got.get(k))
sys.exit('installed packages differ from constraints-mac.txt:\n  ' + '\n  '.join(diff) if diff else 0)
PYEOF
QT_MIN="$(find "$SP" -maxdepth 2 -ipath '*pyside6_essentials-*.dist-info/WHEEL' -exec sed -n 's/^Tag: .*macosx_\([0-9]*\)_\([0-9]*\)_.*/\1.\2/p' {} + | sort -V | tail -1 || true)"
MIN_OS="${QT_MIN:-13.0}"

# ---------------------------------------------------------------- 2b. native remote viewer (mandatory in every release)
# Its Qt runtime stays inside this nested app, separate from Python/PySide's Qt.
say "building remote viewer with Qt $QT_VERSION"
VIEWER_BUILD="$WORK/tablet-mac"
# Keep incremental object files, but recreate the app so old deployed plugins,
# frameworks and QML imports cannot survive a rebuild.
rm -rf "$VIEWER_BUILD/HoloTablet.app"
"$QT/bin/qt-cmake" -S "$REPO/tablet" -B "$VIEWER_BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0
cmake --build "$VIEWER_BUILD" --parallel "${OMP_NUM_THREADS:-3}"
VIEWER="$C/Helpers/HoloTablet.app"
bash "$HERE/deploy_viewer.sh" "$QT" "$VIEWER_BUILD/HoloTablet.app" "$VIEWER" "$REPO/tablet/app/qml"
VIEWER_MIN="$("$PY" -I -B "$HERE/viewer_bundle.py" "$VIEWER" --prepare)"
MIN_OS="$("$PY" -I -B - "$MIN_OS" "$VIEWER_MIN" <<'PYEOF'
import sys
print(max(sys.argv[1:], key=lambda v: tuple(int(p) for p in v.split('.'))))
PYEOF
)"
say "remote viewer deployed; combined minimum macOS $MIN_OS"

# ---------------------------------------------------------------- 3. launchers (before include/ is pruned)
say "compiling the launchers"
PYLIB="$RES/python/lib/libpython3.9.dylib"
PYLIB_ID="$(otool -D "$PYLIB" | tail -1)"
for exe in "$NAME:mac/gui/launch.py" "fetch-models:tools/fetch_models.py"; do
    out="$C/MacOS/${exe%%:*}"
    clang -arch arm64 -mmacosx-version-min=11.0 -O2 -Wall -Werror -I"$RES/python/include/python3.9" \
        -DSCRIPT="\"${exe#*:}\"" "$HERE/launcher.c" -L"$RES/python/lib" -lpython3.9 -o "$out"
    install_name_tool -change "$PYLIB_ID" "@executable_path/../Resources/python/lib/libpython3.9.dylib" "$out" 2>/dev/null
    otool -L "$out" | grep -q '@executable_path/../Resources/python/lib/libpython3.9.dylib' || die "$out: libpython not relinked"
done

# ---------------------------------------------------------------- 4. app code: tracked files (no weights, caches, logs), the
#                                                                     fetched pool assets and the bucket site.env
say "copying the app code"
git ls-files -z -- mac ':(exclude)mac/packaging' quinn_quentin_pool_v1/code \
    quinn_quentin_pool_v1/README.md quinn_quentin_pool_v1/SHA256SUMS colsr/colsr_infer.py tools/fetch_models.py tools/s3lite.py tools/model_bundle.py tools/site_config.py models.json models-bundle.json \
    top_model_serving/registry.json requirements-mac.txt README.md | tar --null -T - -cf - | tar -xf - -C "$RES/app"
[ -f "$RES/app/tools/site_config.py" ] || die "tools/site_config.py is not tracked in git; the app's model setup imports it"
# The pool assets: fetched, not tracked (checked in step 0). The heads' configs stay out of the app, as before.
tar -cf - $POOL_ASSETS | tar -xf - -C "$RES/app"
# The bucket names, where the app's tools/site_config.py looks last: site.env next to its tools/ directory.
printf '%s\n' "$SITE_BUCKETS" > "$RES/app/site.env"
mkdir -p "$RES/app/colsr/CoLSR"
(cd colsr/CoLSR && git ls-files -z | tar --null -T - -cf -) | tar -xf - -C "$RES/app/colsr/CoLSR"
cp "$HERE/constraints-mac.txt" "$RES/app/"
cat > "$RES/app/BUNDLE.json" <<EOF
{
 "name": "$NAME",
 "version": "$VERSION",
 "git": "$GIT_SHA",
 "dirty": $GIT_DIRTY,
 "built": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
 "python": "$PBS_PY (python-build-standalone $PBS_TAG)",
 "colsr": "$(git -C colsr/CoLSR rev-parse --short HEAD)",
 "data_root": "~/Library/Application Support/$NAME (or \$HOLOMED_ROOT)"
}
EOF

# ---------------------------------------------------------------- 5. prune what the app never loads
say "pruning"
P="$RES/python"
rm -rf "$P/include" "$P/share" "$P/lib/pkgconfig" "$P/lib/tcl8" "$P/lib/tcl8.6" "$P/lib/tk8.6" "$P/lib/itcl"* "$P/lib/thread"* \
       "$P/lib/libtcl"* "$P/lib/libtk"* "$P/lib/python3.9/"{idlelib,tkinter,turtledemo,ensurepip,turtle.py} \
       "$P/lib/python3.9/lib-dynload/_tkinter"*
find "$P/bin" -mindepth 1 ! -name python3.9 ! -name python3 ! -name python -exec rm -rf {} +
rm -rf "$SP"/pip "$SP"/pip-*.dist-info
rm -rf "$SP/torch/include" "$SP/torch/share" "$SP"/torch/bin/protoc* "$SP/onnxruntime/datasets"
Q="$SP/PySide6"
rm -rf "$Q"/*.app "$Q/include" "$Q/typesystems" "$Q/glue" "$Q/doc" "$Q/scripts" "$Q"/*.pyi \
       "$Q/Qt/translations" "$Q/Qt/metatypes" "$Q/Qt/libexec" "$Q/Qt/plugins/designer" \
       "$Q"/QtDesigner.abi3.so "$Q"/QtHelp.abi3.so "$Q"/QtUiTools.abi3.so \
       "$Q"/Qt/lib/QtDesigner.framework "$Q"/Qt/lib/QtDesignerComponents.framework "$Q"/Qt/lib/QtHelp.framework \
       "$Q"/Qt/lib/QtUiTools.framework
find "$Q" -maxdepth 1 -type f -perm +111 ! -name '*.so' ! -name '*.dylib' -delete       # lupdate, qmlls, ... (dev tools)
for s in FluentWinUI3 iOS Material Universal Imagine; do                                  # the app uses the Basic style
    rm -rf "$Q/Qt/qml/QtQuick/Controls/$s" "$Q"/Qt/lib/QtQuickControls2"$s"*.framework
done
rm -rf "$Q/Qt/qml/QtQuick/Controls/designer" "$Q"/Qt/lib/QtQuickControls2IOSStyleImpl.framework
find "$SP" -type d -name tests -prune -exec rm -rf {} +

# ---------------------------------------------------------------- 6. thin universal2 binaries to arm64
say "thinning universal2 binaries"
n_thin=0
while IFS= read -r -d '' f; do
    if lipo -info "$f" 2>/dev/null | grep -q '^Architectures in the fat file'; then
        lipo -thin arm64 "$f" -output "$f.thin" && mv "$f.thin" "$f"
        codesign -v "$f" 2>/dev/null || codesign -f -s - "$f" 2>/dev/null
        n_thin=$((n_thin + 1))
    fi
done < <("$PY" -I -B -c '
import os, sys
for d, _, fs in os.walk(sys.argv[1]):                 # fat Mach-O magic, whatever the file is called
    for f in fs:
        p = os.path.join(d, f)
        if not os.path.islink(p) and os.path.getsize(p) > 4096:
            with open(p, "rb") as fh:
                if fh.read(4) == b"\xca\xfe\xba\xbe":
                    sys.stdout.write(p + "\0")' "$RES")
say "thinned $n_thin binaries"

# ---------------------------------------------------------------- 7. Info.plist, sign
cat > "$C/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Stack Counter</string>
    <key>CFBundleDisplayName</key><string>Holomed Stack Counter</string>
    <key>CFBundleIdentifier</key><string>com.holomed.stackcounter</string>
    <key>CFBundleExecutable</key><string>$NAME</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$SHORT</string>
    <key>CFBundleVersion</key><string>$SHORT</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>HolomedBuild</key><string>$VERSION ($GIT_SHA)</string>
    <key>LSMinimumSystemVersion</key><string>$MIN_OS</string>
    <key>LSArchitecturePriority</key><array><string>arm64</string></array>
    <key>LSApplicationCategoryType</key><string>public.app-category.medical</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSPrincipalClass</key><string>NSApplication</string>
    <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
    <key>NSLocalNetworkUsageDescription</key><string>The stack counter reads the tray cameras' video over the site network.</string>
</dict>
</plist>
EOF
plutil -lint "$C/Info.plist" >/dev/null
"$PY" -I -B "$HERE/make_icon.py" "$RES/AppIcon.icns"               # drawn with the bundled Qt (offscreen)
plutil -insert CFBundleIconFile -string AppIcon "$C/Info.plist"
find "$APP" \( -name __pycache__ -type d -prune -exec rm -rf {} + \) -o \( -name '*.pyc' -type f -delete \)
say "signing (ad hoc)"
codesign --force --deep -s - "$VIEWER"
codesign --verify --deep --strict "$VIEWER"
codesign --force --deep -s - "$APP"
codesign --verify --deep --strict "$APP"
"$PY" -I -B "$HERE/viewer_bundle.py" "$VIEWER" --outer-minimum "$MIN_OS"

# ---------------------------------------------------------------- 8. dist: .app, zip, sha256
mkdir -p "$DIST"
rm -rf "${DIST:?}/$NAME.app"
mv "$APP" "$DIST/"
ZIP="$NAME-$VERSION-macos-arm64.zip"
rm -f "$DIST/$ZIP" "$DIST/$ZIP.sha256"
say "zipping"
(cd "$DIST" && ditto -c -k --keepParent "$NAME.app" "$ZIP" && shasum -a 256 "$ZIP" > "$ZIP.sha256")
APP_MB=$(du -sm "$DIST/$NAME.app" | cut -f1)
ZIP_MB=$(( $(stat -f %z "$DIST/$ZIP") / 1048576 ))
say "done: $DIST/$NAME.app ($APP_MB MB), $DIST/$ZIP ($ZIP_MB MB), sha256 $(cut -d' ' -f1 "$DIST/$ZIP.sha256")"
if [ -n "${GITHUB_OUTPUT:-}" ]; then
    { echo "zip=$DIST/$ZIP"; echo "sha256_file=$DIST/$ZIP.sha256"; echo "version=$VERSION"; } >> "$GITHUB_OUTPUT"
fi
