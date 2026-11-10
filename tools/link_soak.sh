#!/usr/bin/env bash
# Worker-link soak, CPU only: a synthetic portal (offload.portal --synthetic) and a synthetic worker
# (offload.worker --synthetic) on loopback test ports for N seconds, then the link errors of both ends
# counted by category. No camera, no GPU, no engine.
#   tools/link_soak.sh [seconds=600] [state dir]
# Env: PY (python with PyAV + OpenCV + numpy, default python3), VIEWER_PORT (8774), WORKER_PORT (8775).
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

nice -n 10 "$PY" -m offload.portal --synthetic --duration $((SECS + 30)) --worker-token-file "$STATE/token" \
    --folder "$STATE/edge" --viewer-host 127.0.0.1 --viewer-port "$VPORT" --worker-port "$WPORT" \
    --uplink-encoder software > "$STATE/portal.log" 2>&1 &
PORTAL=$!
WORKER=
trap 'kill $PORTAL $WORKER 2>/dev/null || true' EXIT
for _ in $(seq 60); do [ -s "$STATE/edge/viewers/link_cert.pem" ] && break; sleep .5; done
FP=$(openssl x509 -in "$STATE/edge/viewers/link_cert.pem" -noout -fingerprint -sha256 | cut -d= -f2)
STARTED=$(date +%s)
HOLOMED_STATUS_FILE=$STATE/status.json nice -n 10 "$PY" -m offload.worker --edge "127.0.0.1:$WPORT" \
    --fingerprint "$FP" --token-file "$STATE/token" --worker-id link-soak --synthetic --duration "$SECS" \
    > "$STATE/worker.log" 2>&1 &
WORKER=$!
wait "$WORKER" || true
kill "$PORTAL" 2>/dev/null || true
wait "$PORTAL" 2>/dev/null || true
trap - EXIT
echo "link soak: $(( $(date +%s) - STARTED )) s, logs in $STATE"
for side in worker portal; do
    echo "$side link errors (the edge's last 'read failed' is the worker stopping at --duration):"
    grep -E "link (read|write) failed|edge worker (read|write) failed|edge worker disconnected|decoder reset|Traceback" \
        "$STATE/$side.log" | sort | uniq -c || echo "      none"
done
