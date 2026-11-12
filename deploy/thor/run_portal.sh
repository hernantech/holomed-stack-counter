#!/usr/bin/env bash
# Started by holomed-portal.service on the Thor (installed by deploy/thor/deploy.sh as ~/holomed/service/run_portal.sh).
# Runs offload.portal from the current release with this site's settings.
#
# Site settings live in ~/holomed/state/live/site.env and are never overwritten by a deploy:
#   CAMERA_URLS    space-separated FEED=URL entries (feeds: realsense, ptz5x, ptz20x)
#   PORTAL_ARGS    forwarding policy flags, e.g. "--mode single --priority-feed ptz20x --infer-feed ptz20x"
#   HOLOMED_DEFAULT_MASK_MODEL   the model every feed starts on
#   VIEWER_HOST    optional; default is the tailnet IPv4 at start
set -euo pipefail
LIVE=${HOLOMED_LIVE:-$HOME/holomed/state/live}
set -a; . "$LIVE/site.env"; set +a

# The viewer listens on the tailnet address. Look it up at start instead of baking it into the unit: at boot
# tailscale0 gets its address after this service starts (three crash-restarts on 2026-11-11), and the address
# changes if the Thor moves to another tailnet.
if [ -z "${VIEWER_HOST:-}" ]; then
    for _ in $(seq 60); do
        VIEWER_HOST=$(tailscale ip -4 2>/dev/null | head -1 || true)
        [ -n "$VIEWER_HOST" ] && break
        sleep 2
    done
fi
[ -n "${VIEWER_HOST:-}" ] || { echo "run_portal: no tailnet IPv4 after 120 s" >&2; exit 1; }

cams=()
for c in ${CAMERA_URLS:-}; do cams+=(--camera-url "$c"); done
[ ${#cams[@]} -gt 0 ] || { echo "run_portal: CAMERA_URLS is empty in $LIVE/site.env" >&2; exit 1; }

echo "run_portal: release $(basename "$(readlink -f "$HOME/holomed/releases/current")"), viewer $VIEWER_HOST:${VIEWER_PORT:-8770}"
# shellcheck disable=SC2086  # PORTAL_ARGS is a flag list, split on purpose
exec "$HOME/holomed/venv_app/bin/python" -m offload.portal \
    --worker-host 127.0.0.1 --worker-port "${WORKER_PORT:-8771}" --worker-token-file "$LIVE/worker_token" \
    --folder "$LIVE/portal" --viewer-host "$VIEWER_HOST" --viewer-port "${VIEWER_PORT:-8770}" \
    --max-viewers "${MAX_VIEWERS:-4}" "${cams[@]}" ${PORTAL_ARGS:-}
