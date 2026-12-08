#!/usr/bin/env bash
# Deploy a commit to the Thor: the camera-side app (offload.portal, a systemd user service) and the box
# (engine-only worker + TrayVision engine, one container). Run from a checkout on a machine that can SSH to the Thor.
#
#   deploy/thor/deploy.sh [REV]       ship REV (default HEAD), build its box image, switch, restart, verify
#   deploy/thor/deploy.sh --status    what is deployed and whether it is healthy
#   deploy/thor/deploy.sh --rollback  back to the previous release and its box image
#
# Options (with a deploy or --rollback; defaults are unchanged without them):
#   --no-box     do not build or start the local box container (the portal's one worker slot stays free for
#                a remote worker such as the H100); the engine image is not needed or checked
#   --keep-boot  leave holomed-portal.service's enable/disable state as it is (a deploy otherwise enables it at boot)
#
# Env: THOR, the Thor's ssh target (default: HOLOMED_THOR from the site config, tools/site_env.sh).
#
# Layout on the Thor (~/holomed):
#   releases/<sha>/      `git archive` of the commit, plus the fetched pool files that are not in git (tools/moved_files.sh
#                        pool; fetch them with python3 tools/fetch_models.py --group pool); releases/current -> the live one
#   service/             run_portal.sh (from this checkout's deploy/thor/)
#   state/live/          site.env (site settings, never overwritten; the portal's, not the site config of THOR above),
#                        worker_token, portal/ (TLS cert, paired devices), box.env (written here), box/ (engine run dir),
#                        portal.log, DEPLOYED
#
# What is built: holomed-box:<sha>, a thin worker layer (offload/, deploy/box/) on the engine image, on the Thor.
# What is NOT built: the engine image holomed-tvbox:v1. If engines/trayvision or colsr changed since that image's
# commit, this script stops and tells you to run engines/trayvision/build_on_thor.sh first (about 8 minutes).
# Models, the two Python environments and Sean's own app (~/tv) are never touched.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
SSH=(ssh -o ControlMaster=no -o ControlPath=none -o BatchMode=yes -o ConnectTimeout=15)
ACTION=deploy
REV=HEAD
NO_BOX=0
KEEP_BOOT=0
for arg in "$@"; do
    case "$arg" in
        --status) ACTION=status ;;
        --rollback) ACTION=rollback ;;
        --no-box) NO_BOX=1 ;;
        --keep-boot) KEEP_BOOT=1 ;;
        -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
        -*) echo "unknown option $arg (see --help)" >&2; exit 2 ;;
        *) REV=$arg ;;
    esac
done
. "$REPO/tools/site_env.sh"
THOR=${THOR:-${HOLOMED_THOR:-}}
[ -n "$THOR" ] || site_require HOLOMED_THOR 'the ssh target (user@host) of the Jetson AGX Thor, the camera-side box; or set THOR'

# Runs on the Thor for every action; prints what is live.
read -r -d '' REMOTE_STATUS <<'EOF' || true
L=~/holomed/state/live
PY=~/holomed/venv_app/bin/python
echo "release   $(basename "$(readlink -f ~/holomed/releases/current)")  ($(cat $L/DEPLOYED 2>/dev/null | tr '\n' ' '))"
echo "portal    $(systemctl --user is-active holomed-portal.service)  viewer $(ss -ltnH 2>/dev/null | awk '$4 ~ /:8770$/ {print $4; exit}')"
echo "pairing   $(grep -o 'pairing code [0-9 ]*' $L/portal.log | tail -1)"
echo "box       $(docker inspect tvbox-box --format '{{.Config.Image}}  {{.State.Status}}  restarts {{.RestartCount}}' 2>/dev/null || echo 'no container')"
docker exec tvbox-box "$PY" /opt/holomed/deploy/box/entrypoint.py preflight --health 2>/dev/null | "$PY" -c '
import json, sys
try: h = json.load(sys.stdin)["health"]
except Exception: print("health    no answer from the box"); sys.exit(0)
print("health    link connected:", h["link"]["connected"], "| models ready:", h["models"]["ready"], "| ok:", h["ok"])
if h.get("error"): print("          " + "; ".join(sorted(set(h["error"].split("; ")))))' || true
EOF

if [ "$ACTION" = status ]; then
    "${SSH[@]}" "$THOR" bash -s <<<"$REMOTE_STATUS"
    exit 0
fi

if [ "$ACTION" = rollback ]; then
    "${SSH[@]}" "$THOR" bash -s <<EOF
set -euo pipefail
L=~/holomed/state/live
NO_BOX=$NO_BOX
PREV=\$(cat \$L/previous_release 2>/dev/null || true)
[ -n "\$PREV" ] && [ -d ~/holomed/releases/\$PREV ] && { [ "\$NO_BOX" = 1 ] || [ -f \$L/box.env.prev ]; } || { echo "nothing to roll back to"; exit 1; }
echo "rolling back to \$PREV"
ln -sfn ~/holomed/releases/\$PREV ~/holomed/releases/current
[ "\$NO_BOX" = 1 ] || cp \$L/box.env.prev \$L/box.env
systemctl --user restart holomed-portal.service
for _ in \$(seq 90); do ss -ltnH | grep -q ':8771 ' && break; sleep 1; done
[ "\$NO_BOX" = 1 ] || docker compose -p holomed-live --env-file \$L/box.env -f ~/holomed/releases/current/deploy/box/compose.yaml up -d 2>&1 | tail -2
printf 'rev %s\nrolled-back %s\n' "\$PREV" "\$(date -Iseconds)" > \$L/DEPLOYED
sleep 20
$REMOTE_STATUS
EOF
    exit 0
fi

SHA=$(git -C "$REPO" rev-parse --short "$REV")
if [ "$REV" = HEAD ] && [ -n "$(git -C "$REPO" status --porcelain -- offload mac deploy/box deploy/cloud engines tools)" ]; then
    echo "warning: uncommitted changes are NOT shipped (the release is git archive of $SHA, plus the fetched pool files)" >&2
fi
# Not in git, so shipped beside the archive. Checked before anything changes on the Thor.
MOVED=$(bash "$REPO/tools/moved_files.sh" --check pool)

# The engine image is reused. Stop if its code changed since the commit it was built from. (Not needed with --no-box.)
ENGINE_REV=
if [ "$NO_BOX" = 0 ]; then
    ENGINE_REV=$("${SSH[@]}" "$THOR" "docker inspect holomed-tvbox:v1 --format '{{index .Config.Labels \"org.opencontainers.image.revision\"}}'")
    [ -n "$ENGINE_REV" ] || { echo "no holomed-tvbox:v1 image on the Thor: run engines/trayvision/build_on_thor.sh first" >&2; exit 1; }
    if ! git -C "$REPO" cat-file -e "$ENGINE_REV^{commit}" 2>/dev/null; then
        echo "warning: engine image commit $ENGINE_REV is not in this checkout; cannot tell whether the engine is current" >&2
    elif ! git -C "$REPO" diff --quiet "$ENGINE_REV" "$REV" -- engines/trayvision colsr ':(exclude)*.md'; then
        echo "engines/trayvision or colsr changed since the engine image (holomed-tvbox:v1 = $ENGINE_REV):" >&2
        git -C "$REPO" diff --stat "$ENGINE_REV" "$REV" -- engines/trayvision colsr ':(exclude)*.md' | tail -5 >&2
        echo "run engines/trayvision/build_on_thor.sh, then deploy again" >&2
        exit 1
    fi
    echo "deploying $SHA to $THOR (engine image holomed-tvbox:$ENGINE_REV, reused)"
else
    echo "deploying $SHA to $THOR (--no-box: no box container is built or started)"
fi

# 1. the release (+ the fetched pool files, from this checkout's working tree), and the service files from this checkout
git -C "$REPO" archive --format=tar "$REV" | "${SSH[@]}" "$THOR" "mkdir -p ~/holomed/releases/$SHA ~/holomed/service ~/.config/systemd/user && tar -xf - -C ~/holomed/releases/$SHA"
# shellcheck disable=SC2086  # MOVED: repo-relative paths without blanks, one per word
(cd "$REPO" && COPYFILE_DISABLE=1 tar -cf - $MOVED) | "${SSH[@]}" "$THOR" "tar -xf - -C ~/holomed/releases/$SHA"
echo "shipped git archive of $SHA and $(echo "$MOVED" | wc -l | tr -d ' ') fetched pool files to ~/holomed/releases/$SHA"
"${SSH[@]}" "$THOR" "cat > ~/holomed/service/run_portal.sh && chmod 755 ~/holomed/service/run_portal.sh" < "$HERE/run_portal.sh"
"${SSH[@]}" "$THOR" "cat > ~/.config/systemd/user/holomed-portal.service" < "$HERE/holomed-portal.service"

# 2. on the Thor: box image, switch, restart, verify
"${SSH[@]}" "$THOR" bash -s "$SHA" "$NO_BOX" "$KEEP_BOOT" "${ENGINE_REV:-none}" <<'EOF'   # ssh re-splits the joined args: no empty ones
set -euo pipefail
SHA=$1; NO_BOX=$2; KEEP_BOOT=$3; ENGINE_REV=$4; [ "$ENGINE_REV" != none ] || ENGINE_REV=
H=~/holomed; L=$H/state/live; REL=$H/releases/$SHA
mkdir -p "$L/box" && chmod 700 "$L"
[ -f "$L/worker_token" ] || (umask 077 && $H/venv_app/bin/python -c 'import secrets; print(secrets.token_hex(32))' > "$L/worker_token")
if [ ! -f "$L/site.env" ]; then
    # First scripted deploy: the settings the hand-written unit had (zoom camera only; the wide feed kept off Sean's camera).
    cat > "$L/site.env" <<SITE
# Site settings for holomed-portal.service (read by ~/holomed/service/run_portal.sh). Deploys never overwrite this file.
CAMERA_URLS="ptz20x=rtsp://192.168.1.129:554/media/live/1/1 ptz5x=file://$L/ptz5x-disabled-sean-camera.mp4"
PORTAL_ARGS="--mode single --priority-feed ptz20x --primary-profile native --infer-feed ptz20x"
HOLOMED_DEFAULT_MASK_MODEL=engine_trayvision_tv_h229a
SITE
    echo "wrote $L/site.env (settings carried over from the old unit)"
fi

if [ "$NO_BOX" = 0 ]; then
    echo "building holomed-box:$SHA"
    (cd "$REL" && nice -n 10 docker build -q -f deploy/box/Dockerfile --build-arg ENGINE_IMAGE=holomed-tvbox:$ENGINE_REV \
        --label org.opencontainers.image.revision=$SHA -t holomed-box:$SHA . >/dev/null)
fi

# remember what was live, for --rollback
PREV=$(basename "$(readlink -f $H/releases/current 2>/dev/null)" 2>/dev/null || true)
if [ -n "$PREV" ] && [ "$PREV" != "$SHA" ]; then
    echo "$PREV" > "$L/previous_release"
    [ -f "$L/box.env" ] && cp "$L/box.env" "$L/box.env.prev"
fi

ln -sfn "$REL" $H/releases/current
systemctl --user daemon-reload
[ "$KEEP_BOOT" = 1 ] || systemctl --user enable -q holomed-portal.service
systemctl --user restart holomed-portal.service
for _ in $(seq 150); do ss -ltnH | grep -q ':8771 ' && break; sleep 1; done
ss -ltnH | grep -q ':8771 ' || { echo "portal did not open its worker port; last log lines:"; tail -n 15 "$L/portal.log"; exit 1; }

FP=$(openssl x509 -in "$L/portal/viewers/link_cert.pem" -noout -fingerprint -sha256 | cut -d= -f2)
if [ "$NO_BOX" = 1 ]; then
    printf 'rev %s\ndeployed %s\n' "$SHA" "$(date -Iseconds)" > "$L/DEPLOYED"
    echo "certificate $FP"
    echo "no box container (--no-box): the portal's worker slot is free"
    exit 0
fi
(umask 077 && cat > "$L/box.env" <<BOX
HOLOMED_BOX_IMAGE=holomed-box:$SHA
HOLOMED_EDGE=127.0.0.1:8771
HOLOMED_FINGERPRINT=$FP
HOLOMED_TOKEN_PATH=$L/worker_token
HOLOMED_BOX_STATE=$L/box
HOLOMED_WORKER_ID=tv-box-live
BOX
)
docker compose -p holomed-live --env-file "$L/box.env" -f $H/releases/current/deploy/box/compose.yaml up -d 2>&1 | tail -2
printf 'rev %s\ndeployed %s\n' "$SHA" "$(date -Iseconds)" > "$L/DEPLOYED"

# The box's worker should be linked to the portal within about a minute (engine warm-up is ~30 s on top).
PY=$H/venv_app/bin/python
# preflight exits non-zero whenever a feed has an error (e.g. a camera is unplugged), so read its output, not its status.
for _ in $(seq 40); do
    HEALTH=$(docker exec tvbox-box "$PY" /opt/holomed/deploy/box/entrypoint.py preflight --health 2>/dev/null || true)
    case $HEALTH in *'"link": {"connected": true}'*) LINKED=1; break ;; esac
    sleep 3
done
[ "${LINKED:-}" = 1 ] || { echo "the box did not link to the portal in 120 s:"; docker logs --tail 20 tvbox-box 2>&1; exit 1; }
echo "certificate $FP"
EOF
"${SSH[@]}" "$THOR" bash -s <<<"$REMOTE_STATUS"
