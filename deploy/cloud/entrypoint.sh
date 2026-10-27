#!/bin/sh
set -eu

# Help and diagnostics never bootstrap models or import the GPU stack.
if [ "${1:-}" = preflight ]; then
    shift
    exec python /opt/holomed/deploy/cloud/preflight.py "$@"
fi
for arg in "$@"; do
    case "$arg" in -h|--help) exec python -m offload.worker --help ;; esac
done

: "${HOLOMED_EDGE:?Set edge Tailscale HOST:PORT}"
: "${HOLOMED_FINGERPRINT:?Set trusted edge certificate SHA256}"
: "${HOLOMED_TOKEN_FILE:=/run/secrets/worker_token}"
: "${HOLOMED_ROOT:=/data}"
export HOLOMED_ROOT
python /opt/holomed/deploy/cloud/preflight.py --config

synthetic=false
for arg in "$@"; do
    case "$arg" in --synthetic) synthetic=true ;; esac
done
if [ "$synthetic" = false ]; then
    python /opt/holomed/deploy/cloud/preflight.py --runtime
    python /opt/holomed/tools/fetch_models.py --bundle --dest "$HOLOMED_ROOT"
    python /opt/holomed/deploy/cloud/preflight.py --models
fi

# Optional viewer service binds only to the explicitly configured loopback/tailnet IP.
# Pairing certificates and tokens live on the persistent data volume.
if [ "${HOLOMED_VIEWERS:-0}" != 0 ]; then
    set -- --viewers "$HOLOMED_VIEWERS" --viewer-host "${HOLOMED_VIEWER_HOST:-127.0.0.1}" \
        --viewer-folder "${HOLOMED_VIEWER_FOLDER:-/data/viewers}" \
        --max-viewers "${HOLOMED_MAX_VIEWERS:-8}" "$@"
fi

exec python -m offload.worker \
    --edge "$HOLOMED_EDGE" --fingerprint "$HOLOMED_FINGERPRINT" \
    --token-file "$HOLOMED_TOKEN_FILE" --worker-id "${HOLOMED_WORKER_ID:-cloud-worker}" \
    --decode software --threads "${HOLOMED_THREADS:-4}" "$@"
