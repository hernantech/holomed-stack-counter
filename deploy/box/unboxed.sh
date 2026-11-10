#!/usr/bin/env bash
# The box, unboxed (spec 2.9): a portal and the box's engine-only worker, natively on the engine host, against an
# engine that already runs (the Thor's tv-engine service on 127.0.0.1:8781). Nothing here starts or stops the engine.
#   deploy/box/unboxed.sh <clip.mp4 | file://... | rtsp://...> [seconds=120]
# Env: HOLOMED_BOX_PYTHON (default ~/holomed/venv_app/bin/python: numpy, PyAV, OpenCV), STATE (default
# ~/holomed/state/box-unboxed), VIEWER_HOST (default 127.0.0.1; the Thor's tailnet IP to pair a Mac/tablet client),
# PRIMARY_PROFILE (default native), HOLOMED_ENGINES (default trayvision=http://127.0.0.1:8781).
set -euo pipefail
PY=${HOLOMED_BOX_PYTHON:-$HOME/holomed/venv_app/bin/python}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
STATE=${STATE:-$HOME/holomed/state/box-unboxed}
SOURCE=${1:?usage: unboxed.sh <clip|file://...|rtsp://...> [seconds]}
SECS=${2:-120}
case $SOURCE in rtsp://*|file://*) URL=$SOURCE ;; *) URL=file://$(realpath "$SOURCE") ;; esac
if [ "${URL#file://}" != "$URL" ]; then  # the portal's GStreamer source assumes the cameras' HEVC unless told the clip's codec
    CODEC=${SOURCE_CODEC:-$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name -of csv=p=0 "${URL#file://}" 2>/dev/null)}
    case $CODEC in h264) export HOLOMED_CAM_CODEC_CAM102=h264 ;; hevc|h265) export HOLOMED_CAM_CODEC_CAM102=h265 ;; esac
fi
mkdir -p "$STATE" && chmod 700 "$STATE"
[ -f "$STATE/worker_token" ] || (umask 077 && "$PY" -c 'import secrets; print(secrets.token_hex(32))' > "$STATE/worker_token")
cd "$ROOT"

nice -n 5 "$PY" -m offload.portal --worker-token-file "$STATE/worker_token" --folder "$STATE/edge" \
    --camera-url "ptz5x=$URL" --primary-profile "${PRIMARY_PROFILE:-native}" --viewer-host "${VIEWER_HOST:-127.0.0.1}" \
    --duration "$SECS" > "$STATE/portal.log" 2>&1 &
PORTAL=$!
trap 'kill $PORTAL $BOX 2>/dev/null || true' EXIT
for _ in $(seq 60); do [ -s "$STATE/edge/viewers/link_cert.pem" ] && break; sleep .5; done
FP=$(openssl x509 -in "$STATE/edge/viewers/link_cert.pem" -noout -fingerprint -sha256 | cut -d= -f2)
echo "portal pid $PORTAL, worker listener 127.0.0.1:8771, cert $FP"

HOLOMED_EDGE=127.0.0.1:8771 HOLOMED_FINGERPRINT=$FP HOLOMED_TOKEN_FILE=$STATE/worker_token \
HOLOMED_STATUS_FILE=$STATE/status.json HOLOMED_BOX_ENGINE_CMD= HOLOMED_BOX_PYTHON=$PY \
HOLOMED_ENGINES=${HOLOMED_ENGINES:-trayvision=http://127.0.0.1:8781} HOLOMED_WORKER_ID=tv-box-unboxed \
    nice -n 5 "$PY" deploy/box/entrypoint.py --duration "$SECS" > "$STATE/box.log" 2>&1 &
BOX=$!
echo "box pid $BOX; logs in $STATE/{portal,box}.log; status $STATE/status.json"
# Health while both still run (after exit the heartbeat says disconnected): $STATE/health.json
( sleep $(( SECS > 30 ? SECS - 15 : SECS / 2 )); "$PY" deploy/box/entrypoint.py preflight --health \
    --status-file "$STATE/status.json" > "$STATE/health.json" 2>&1 ) &
wait $BOX || true
cat "$STATE/health.json" 2>/dev/null || true
wait $PORTAL || true
