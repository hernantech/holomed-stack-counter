#!/bin/bash
# smoke_test.sh [APP] - headless checks of a built HolomedStackCounter.app, in CI and locally. Needs no weights, camera or
# network: an empty temporary data root is used.
#   - the ad-hoc signature verifies, Info.plist parses, and no weights or byte-code caches were packed into the bundle;
#   - `HolomedStackCounter --selftest` (QT_QPA_PLATFORM=offscreen) exits 0: every module imports, the CoLSR config parses, both
#     QML screens load and render;
#   - the self-test wrote nothing inside the bundle;
#   - the native viewer has bundled Qt/QML/TLS dependencies and launches through --remote with no models;
#   - model setup's inputs are packed: tools/site_config.py, the pool assets, and a site.env with exactly the two bucket
#     names, which the bundled site_config finds on its own (no environment or user config);
#   - `fetch-models --list` runs and reports the 9 runtime files (groups phase1 / phase2) as missing.
set -euo pipefail
APP="$(cd "${1:-dist/HolomedStackCounter.app}" && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/apple_tools.sh"
use_apple_tools "${XCRUN:-/usr/bin/xcrun}"
PY="$APP/Contents/Resources/python/bin/python3.9"
ROOT="$(mktemp -d)"
trap 'rm -rf "$ROOT"' EXIT
fail() { echo "smoke: FAIL: $*" >&2; exit 1; }

echo "== bundle: $APP ($(du -sm "$APP" | cut -f1) MB)"
codesign --verify --deep --strict "$APP" || fail "codesign --verify"
plutil -lint "$APP/Contents/Info.plist" >/dev/null || fail "Info.plist"
w="$(find "$APP" -size +1M \( -name '*.pth' -o -name '*.onnx' -o -name '*.safetensors' -o -name '*.ckpt' -o -name '*.pt' \
     -o -name '*.engine' -o -name '*.bin' \) | head -5)"                    # (small .pth files in site-packages are path files)
w="$w$(find "$APP/Contents/Resources/app" \( -path '*/colsr/weights' -o -path '*/checkpoints/bert-base-uncased' \
     -o -path '*/top_model_serving/onnx' -o -path '*/heads/*/best.pth' \) | head -5)"
[ -z "$w" ] || fail "weights inside the bundle: $w"
c="$(find "$APP" \( -name __pycache__ -o -name '*.pyc' \) | head -3)"
[ -z "$c" ] || fail "byte-code caches inside the bundle: $c"

echo "== native remote viewer (bundled Qt, no weights or network)"
VIEWER="$APP/Contents/Helpers/HoloTablet.app"
codesign --verify --deep --strict "$VIEWER" || fail "native viewer signature"
MIN_OS="$(plutil -extract LSMinimumSystemVersion raw "$APP/Contents/Info.plist")"
"$PY" -I -B "$HERE/viewer_bundle.py" "$VIEWER" --outer-minimum "$MIN_OS" || fail "native viewer dependencies"
mkdir -p "$ROOT/remote-models" "$ROOT/remote-home"
# Exercise the compiled main entry and remote dispatch, not just the helper.
# --help loads the deployed platform runtime without requiring Metal or a server.
"$PY" -I -B - "$APP/Contents/MacOS/HolomedStackCounter" "$ROOT" <<'PYEOF'
import os, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[2])
env = dict(os.environ, HOME=str(root / 'remote-home'), HOLOMED_ROOT=str(root / 'remote-models'), QT_QPA_PLATFORM='offscreen')
for key in tuple(env):
    if key.startswith('DYLD_') or key in ('QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'QML_IMPORT_PATH', 'QML2_IMPORT_PATH', 'LD_LIBRARY_PATH', 'LD_PRELOAD'):
        env.pop(key)
run = subprocess.run([sys.argv[1], '--remote', '--settings', str(root / 'pairings'), '--help'],
                     env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
print(run.stdout)
if run.returncode or '--connect' not in run.stdout or '--settings' not in run.stdout:
    sys.exit('smoke: native remote entry did not launch successfully')
if list((root / 'remote-models').iterdir()):
    sys.exit('smoke: remote launch wrote model files')
PYEOF

echo "== bundled relay (mediamtx)"
[ -x "$APP/Contents/Resources/bin/mediamtx" ] || fail "Contents/Resources/bin/mediamtx missing"
[ -f "$APP/Contents/Resources/licenses/mediamtx-LICENSE" ] || fail "mediamtx LICENSE missing"
v="$("$APP/Contents/Resources/bin/mediamtx" --version 2>&1)" || fail "mediamtx does not run: $v"
echo "mediamtx $v"

echo "== model setup inputs (site config, pool assets)"
A="$APP/Contents/Resources/app"
[ -f "$A/tools/site_config.py" ] || fail "tools/site_config.py missing"
for f in meta.json pca.npz released_pca.npz released_tokens_meta.json released_tokens_rq96_meta.json; do
    [ -f "$A/quinn_quentin_pool_v1/assets/$f" ] || fail "pool asset missing: quinn_quentin_pool_v1/assets/$f"
done
[ -f "$A/site.env" ] || fail "site.env (the bucket names) missing"
[ "$(grep -cE '^HOLOMED_(DATA|MODELS)_BUCKET=[a-z0-9][a-z0-9.-]*$' "$A/site.env" || true)" = 2 ] \
    && [ "$(grep -c . "$A/site.env" || true)" = 2 ] || fail "site.env must hold exactly HOLOMED_DATA_BUCKET= and HOLOMED_MODELS_BUCKET="
env -u HOLOMED_DATA_BUCKET -u HOLOMED_MODELS_BUCKET HOLOMED_SITE_ENV="$ROOT/no-site.env" \
    "$PY" -I -B "$A/tools/site_config.py" HOLOMED_DATA_BUCKET HOLOMED_MODELS_BUCKET >/dev/null \
    || fail "the bundled tools/site_config.py does not find the bundled site.env"

echo "== selftest (offscreen, empty data root)"
touch "$ROOT/.before"
sleep 1
QT_QPA_PLATFORM=offscreen HOLOMED_ROOT="$ROOT" "$APP/Contents/MacOS/HolomedStackCounter" --selftest || fail "selftest exited $?"
changed="$(find "$APP" -newer "$ROOT/.before" | head -5)"
[ -z "$changed" ] || fail "the selftest wrote into the bundle: $changed"

echo "== fetch-models --list (empty data root)"
HOLOMED_ROOT="$ROOT" "$APP/Contents/MacOS/fetch-models" --list | tee "$ROOT/list.txt"
# Only the runtime weights count: the app's default group may also list the pool files, which ship in the code root instead.
[ "$(grep -cE '^missing +phase[12] ' "$ROOT/list.txt")" -eq 9 ] || fail "expected the app's 9 runtime files listed as missing"
echo "smoke: ok"
