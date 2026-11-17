#!/usr/bin/env bash
# Worker-link soak: a portal and a worker on loopback test ports for N seconds, then the link errors of
# both ends counted by category. No camera, no GPU compute, no real engine.
#   tools/link_soak.sh [seconds=600] [state dir]
# Default: synthetic portal (offload.portal --synthetic, 960x540) + synthetic worker: light traffic.
# Box-like traffic: SOURCE=<1080p clip> (file-source portal; the Thor's GStreamer source) and
# ENGINE=reference (worker in engines mode against the stdlib reference engine: a result plus a state
# message for every frame, while 1080p video flows the other way).
# Env: PY (python with PyAV + OpenCV + numpy, default python3), VIEWER_PORT (8774), WORKER_PORT (8775),
#      ENGINE_PORT (8796).
# VIEWERS=<port>: the worker also serves cloud viewers on 127.0.0.1:<port> (pairing folder $STATE/cv; the pairing code is
# in $STATE/worker.log) and keeps its operator-notes log in $STATE/notes (HOLOMED_NOTES_DIR). Use PYTHONUNBUFFERED=1 to read
# the logs while it runs.
set -euo pipefail
PY=${PY:-python3}
SECS=${1:-600}
STATE=${2:-${TMPDIR:-/tmp}/holomed-link-soak}
VPORT=${VIEWER_PORT:-8774}
WPORT=${WORKER_PORT:-8775}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
rm -rf "$STATE" && mkdir -p "$STATE" && chmod 700 "$STATE"
(umask 077 && "$PY" -c 'import secrets; print(secrets.token_hex(32))' > "$STATE/token")
SOURCE_ARGS=(--synthetic)
if [ -n "${SOURCE:-}" ]; then
    CLIP=$(realpath "$SOURCE")
    SOURCE_ARGS=(--camera-url "ptz5x=file://$CLIP" --primary-profile native)
    case $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name -of csv=p=0 "$CLIP") in
        h264) export HOLOMED_CAM_CODEC_CAM102=h264 ;; hevc) export HOLOMED_CAM_CODEC_CAM102=h265 ;;
    esac
fi
WORKER_ARGS=(--synthetic)
ENGINE_PID=
if [ "${ENGINE:-}" = reference ]; then
    EPORT=${ENGINE_PORT:-8796}
    nice -n 10 "$PY" -m engines.reference.server --port "$EPORT" > "$STATE/engine.log" 2>&1 &
    ENGINE_PID=$!
    export HOLOMED_WORKER_MODE=engines HOLOMED_ENGINES=reference=http://127.0.0.1:$EPORT \
           HOLOMED_ENGINE_DEFAULT_MODEL=engine_reference_ref_islands
    WORKER_ARGS=()
fi
if [ -n "${VIEWERS:-}" ]; then
    WORKER_ARGS+=(--viewers "$VIEWERS" --viewer-host 127.0.0.1 --viewer-folder "$STATE/cv")
    export HOLOMED_NOTES_DIR="$STATE/notes"
fi

nice -n 10 "$PY" -m offload.portal "${SOURCE_ARGS[@]}" --duration $((SECS + 30)) --worker-token-file "$STATE/token" \
    --folder "$STATE/edge" --viewer-host 127.0.0.1 --viewer-port "$VPORT" --worker-port "$WPORT" \
    --uplink-encoder software > "$STATE/portal.log" 2>&1 &
PORTAL=$!
WORKER=
trap 'kill $PORTAL $WORKER $ENGINE_PID 2>/dev/null || true' EXIT
for _ in $(seq 60); do [ -s "$STATE/edge/viewers/link_cert.pem" ] && break; sleep .5; done
FP=$(openssl x509 -in "$STATE/edge/viewers/link_cert.pem" -noout -fingerprint -sha256 | cut -d= -f2)
STARTED=$(date +%s)
HOLOMED_STATUS_FILE=$STATE/status.json nice -n 10 "$PY" -m offload.worker --edge "127.0.0.1:$WPORT" \
    --fingerprint "$FP" --token-file "$STATE/token" --worker-id link-soak ${WORKER_ARGS[@]+"${WORKER_ARGS[@]}"} --duration "$SECS" \
    > "$STATE/worker.log" 2>&1 &
WORKER=$!
wait "$WORKER" || true
READS=
if [ -n "$ENGINE_PID" ]; then
    READS=$(curl -s --noproxy '*' -m 3 "127.0.0.1:$EPORT/health" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["frames"])' || true)
fi
kill "$PORTAL" $ENGINE_PID 2>/dev/null || true
wait "$PORTAL" 2>/dev/null || true
trap - EXIT
echo "link soak: $(( $(date +%s) - STARTED )) s (source ${SOURCE:-synthetic}, worker ${ENGINE:-synthetic}), logs in $STATE"
if [ -n "$READS" ]; then echo "reference engine reads (each one a result + a state message to the edge): $READS"; fi
for side in worker portal; do
    echo "$side link errors (the edge's last 'read failed' is the worker stopping at --duration):"
    grep -E "link (read|write) failed|edge worker (read|write) failed|edge worker disconnected|decoder reset|Traceback" \
        "$STATE/$side.log" | sort | uniq -c || echo "      none"
done
