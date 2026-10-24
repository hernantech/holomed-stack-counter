#!/bin/bash
# smoke_test.sh [APP] - headless checks of a built HolomedStackCounter.app, in CI and locally. Needs no weights, camera or
# network: an empty temporary data root is used.
#   - the ad-hoc signature verifies, Info.plist parses, and no weights or byte-code caches were packed into the bundle;
#   - `HolomedStackCounter --selftest` (QT_QPA_PLATFORM=offscreen) exits 0: every module imports, the CoLSR config parses, both
#     QML screens load and render;
#   - the self-test wrote nothing inside the bundle;
#   - `fetch-models --list` runs and reports the 9 files the app needs as missing.
set -euo pipefail
APP="$(cd "${1:-dist/HolomedStackCounter.app}" && pwd)"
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

echo "== bundled relay (mediamtx)"
[ -x "$APP/Contents/Resources/bin/mediamtx" ] || fail "Contents/Resources/bin/mediamtx missing"
[ -f "$APP/Contents/Resources/licenses/mediamtx-LICENSE" ] || fail "mediamtx LICENSE missing"
v="$("$APP/Contents/Resources/bin/mediamtx" --version 2>&1)" || fail "mediamtx does not run: $v"
echo "mediamtx $v"

echo "== selftest (offscreen, empty data root)"
touch "$ROOT/.before"
sleep 1
QT_QPA_PLATFORM=offscreen HOLOMED_ROOT="$ROOT" "$APP/Contents/MacOS/HolomedStackCounter" --selftest || fail "selftest exited $?"
changed="$(find "$APP" -newer "$ROOT/.before" | head -5)"
[ -z "$changed" ] || fail "the selftest wrote into the bundle: $changed"

echo "== fetch-models --list (empty data root)"
HOLOMED_ROOT="$ROOT" "$APP/Contents/MacOS/fetch-models" --list | tee "$ROOT/list.txt"
[ "$(grep -c '^missing' "$ROOT/list.txt")" -eq 9 ] || fail "expected the app's 9 files listed as missing"
echo "smoke: ok"
