#!/usr/bin/env bash
# Put the needlebox v1.35 engine on the cloud worker host (the H100) in place of the engine on 127.0.0.1:8785, and
# give the worker the code that knows its display. Run from a clean checkout on a machine that can SSH to the host.
#
#   HOST=user@addr engines/needlebox/rollout_cloud.sh status     what runs now; changes nothing
#   HOST=user@addr engines/needlebox/rollout_cloud.sh build      ship HEAD, install the weights, build both images
#   HOST=user@addr engines/needlebox/rollout_cloud.sh smoke      new engine on a test port, checked from the new worker
#                                                                image on the GPU; nothing live changes
#   HOST=user@addr engines/needlebox/rollout_cloud.sh switch     old engine on :8785 stopped (kept), v1.35 started
#                                                                there, worker image line changed, worker restarted
#   HOST=user@addr engines/needlebox/rollout_cloud.sh worker     (re)start the worker from the env file and check its
#                                                                menu; for a host whose worker could not start at switch
#   HOST=user@addr engines/needlebox/rollout_cloud.sh rollback   v1.35 stopped, old engine and old worker image back
#
# Only the engine on port 8785 and the worker container are touched. Other engines, their HOLOMED_ENGINES entries and
# every other setting in the worker's env file stay as they are. A worker that cannot start because its data folder
# (HOLOMED_DATA_DIR) is missing is left stopped and reported: this script never creates or fills that folder.
#
# Env: HOST ssh target (default: HOLOMED_H100 from the site config, tools/site_env.sh)   KEY ssh key (default: agent)
#      SSH_OPTS extra ssh options   ARCHIVE needlebox-v1.35.tar.gz (build)
#      BASE host folder for the release, weights and receipts (default /opt/needlebox-v135)
#      ENV_FILE worker env file (default /etc/holomed/cloud.env)      WORKER worker container (default: found by image)
#      OLD_ENGINE container that holds :8785 today (default: found by port)      FRAME a 1080p or 4K picture for smoke
set -euo pipefail
ACTION=${1:-}
case $ACTION in status|build|smoke|switch|worker|rollback) ;; *) sed -n '2,23p' "$0"; exit 2 ;; esac
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
. "$ROOT/tools/site_env.sh"
HOST=${HOST:-${HOLOMED_H100:-}}
[ -n "$HOST" ] || site_require HOLOMED_H100 'the ssh target (user@host) of the H100 cloud worker host; or set HOST'
SHA=$(git -C "$ROOT" rev-parse --short=12 HEAD)
BASE=${BASE:-/opt/needlebox-v135}
ENV_FILE=${ENV_FILE:-/etc/holomed/cloud.env}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
[ -z "${KEY:-}" ] || SSH+=(-o IdentitiesOnly=yes -i "$KEY")
# shellcheck disable=SC2206  # SSH_OPTS is a list of extra ssh options, split on purpose
SSH+=(${SSH_OPTS:-})
SSH+=("$HOST")

# Shell functions every remote step starts with.
read -r -d '' PRELUDE <<EOF || true
set -euo pipefail
BASE='$BASE'; ENV_FILE='$ENV_FILE'; SHA='$SHA'; WORKER='${WORKER:-}'; OLD_ENGINE='${OLD_ENGINE:-}'
EOF
read -r -d '' PRELUDE_FN <<'EOF' || true
if docker ps >/dev/null 2>&1; then D=docker; E=; else D='sudo docker'; E=sudo; fi
REL=$BASE/releases/$SHA; PRODUCT=$BASE/product; STATE=$BASE/rollout; FRAMES=$BASE/incoming/frames
ENGINE_IMAGE=holomed-needlebox:v1.35-$SHA
envget() { sudo sed -n "s/^$1=//p" "$ENV_FILE" | tail -1; }
engine_compose() {   # compose for the engine; its variables go through env because sudo drops the caller's
    $E env NB_IMAGE="$ENGINE_IMAGE" NB_PRODUCT_DIR="$PRODUCT" NB_ENGINE_PORT="${NB_ENGINE_PORT:-8785}" \
        NB_CONTAINER="${NB_CONTAINER:-needlebox-v135}" docker compose "$@"
}
find_worker() {   # the worker container, running or not: by the image in the env file, else by its compose name
    [ -n "$WORKER" ] || WORKER=$($D ps -a --format '{{.Names}} {{.Image}}' | awk -v i="$(envget HOLOMED_IMAGE)" '$2 == i {print $1; exit}')
    [ -n "$WORKER" ] || WORKER=$($D ps -a --format '{{.Names}}' | grep -m1 -E 'holomed-cloud.*worker' || true)
}
worker_running() { [ -n "$WORKER" ] && [ "$($D inspect "$WORKER" --format '{{.State.Running}}' 2>/dev/null)" = true ]; }
port_owner() {    # the container that publishes host port $1, or whose process listens on it; nothing when it is free
    local pid name; name=$($D ps --filter "publish=$1" --format '{{.Names}}' | head -1)
    [ -z "$name" ] || { echo "$name"; return 0; }
    pid=$(sudo ss -ltnpH "sport = :$1" 2>/dev/null | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)
    [ -n "$pid" ] || return 0
    for c in $($D ps -q); do $D top "$c" -eo pid 2>/dev/null | grep -qx " *$pid" && { $D inspect "$c" --format '{{.Name}}' | cut -c2-; return 0; }; done
    echo "pid:$pid"
}
health() { curl -s -m 3 "http://127.0.0.1:$1/health" || true; }
new_worker_image() {   # <repo>:<sha>-<suffix of the image it is layered on>
    local cur; cur=$(cat "$STATE/worker_image.base" 2>/dev/null || envget HOLOMED_IMAGE)
    local tag=${cur##*:}; local suffix=${tag#*-}; [ "$suffix" != "$tag" ] || suffix=app
    echo "${cur%%:*}:$SHA-$suffix"
}
worker_compose() {   # sets PROJECT and COMPOSE: the worker's own compose project; its file, or this release's copy if that is gone
    PROJECT=$([ -z "$WORKER" ] || $D inspect "$WORKER" --format '{{index .Config.Labels "com.docker.compose.project"}}')
    COMPOSE=$([ -z "$WORKER" ] || $D inspect "$WORKER" --format '{{index .Config.Labels "com.docker.compose.project.config_files"}}')
    PROJECT=${PROJECT:-holomed-cloud}
    if [ -z "$COMPOSE" ] || ! sudo test -f "$COMPOSE"; then
        COMPOSE=$REL/deploy/cloud/compose.yaml
        [ -f "$COMPOSE" ] || COMPOSE=$(ls -dt "$BASE"/releases/*/deploy/cloud/compose.yaml | head -1)
    fi
}
start_worker() {     # 0 started, 3 left stopped because its data folder is missing
    local data; data=$(envget HOLOMED_DATA_DIR)
    if ! sudo test -d "$data"; then
        echo "worker    NOT started: its data folder $data (HOLOMED_DATA_DIR) does not exist on this host."
        echo "          Restore it, then run:  rollout_cloud.sh worker"
        return 3
    fi
    sudo docker compose -p "$PROJECT" --env-file "$ENV_FILE" -f "$COMPOSE" up -d --no-build 2>&1 | tail -2
    WORKER=; find_worker
}
check_worker_menu() {   # the running worker must list the v1.35 row, enabled
    local rows=
    for _ in $(seq 60); do
        rows=$($D exec "$WORKER" python -c '
from offload.engines import EngineRegistry
for r in EngineRegistry.from_env().catalog(): print(r["id"], r["enabled"], r.get("engine_version"), r["label"], sep=" | ")' 2>/dev/null || true)
        case $rows in *engine_needlebox_needle_count_v135*) break ;; esac; sleep 3
    done
    echo "worker    $WORKER  $($D inspect "$WORKER" --format '{{.Config.Image}} {{.State.Status}} restarts={{.RestartCount}}')"
    echo "engine rows seen by the worker:"; echo "$rows" | sed 's/^/  /'
    case $rows in *"engine_needlebox_needle_count_v135 | True | v1.35"*) echo "OK: the worker serves the v1.35 needle model" ;;
        *) echo "the worker does not list the v1.35 row; see above" >&2; return 1 ;; esac
}
check_from_image() {    # $1 worker image, $2 engine port, $3... extra smoke_check.py arguments; needs $FRAMES from smoke
    local image=$1 port=$2; shift 2
    $D run --rm --network host --entrypoint python \
        -e HOLOMED_ENGINES="$(envget HOLOMED_ENGINES | sed "s|needlebox=http://127.0.0.1:8785|needlebox=http://127.0.0.1:$port|")" \
        -v "$FRAMES:/frames:ro" -v "$REL/engines/needlebox/smoke_check.py:/smoke_check.py:ro" -w /opt/holomed \
        "$image" /smoke_check.py "$@" /frames
}
EOF
remote() { "${SSH[@]}" bash -s <<<"$PRELUDE"$'\n'"$PRELUDE_FN"$'\n'"$1"; }

read -r -d '' STATUS <<'EOF' || true
find_worker
echo "host      $(hostname)  $(date -Is)"
echo "env file  $ENV_FILE: image $(envget HOLOMED_IMAGE)"
echo "          engines $(envget HOLOMED_ENGINES)"
echo "          data folder $(envget HOLOMED_DATA_DIR) $(sudo test -d "$(envget HOLOMED_DATA_DIR)" && echo exists || echo MISSING)"
echo "worker    ${WORKER:-no container}  $([ -z "$WORKER" ] || $D inspect "$WORKER" --format '{{.Config.Image}} {{.State.Status}} health={{if .State.Health}}{{.State.Health.Status}}{{end}} restarts={{.RestartCount}} {{.State.Error}}' | cut -c1-260)"
echo "port 8785 $(port_owner 8785)  $(health 8785 | head -c 200)"
echo "rollout   $(cat "$STATE/SWITCHED" 2>/dev/null | tr '\n' ' ' || true)"
$D ps -a --format '{{.Names}}\t{{.Image}}\t{{.Status}}' | grep -i -E 'needle|worker' || true
EOF

case $ACTION in
status)
    remote "$STATUS" ;;

build)
    [ -z "$(git -C "$ROOT" status --porcelain -- engines offload deploy/cloud mac tools models.json models-bundle.json top_model_serving)" ] \
        || { echo 'Uncommitted changes would not be shipped; commit them first.' >&2; exit 1; }
    ARCHIVE=${ARCHIVE:?Set ARCHIVE=/path/to/needlebox-v1.35.tar.gz}
    want=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['archive_sha256'])" "$ROOT/engines/needlebox/model.json")
    [ "$(sha256sum "$ARCHIVE" | cut -d' ' -f1)" = "$want" ] || { echo "ARCHIVE is not the pinned release ($want)" >&2; exit 1; }
    remote 'sudo mkdir -p "$REL" "$STATE" "$BASE/incoming" && sudo chown -R "$(id -u):$(id -g)" "$BASE"'
    git -C "$ROOT" archive --format=tar HEAD | "${SSH[@]}" "tar -x -C '$BASE/releases/$SHA'"
    "${SSH[@]}" "cat > '$BASE/incoming/needlebox-v1.35.tar.gz'" < "$ARCHIVE"
    remote '
cd "$REL"
echo "building $ENGINE_IMAGE"
nice -n 10 $D build -q -f engines/needlebox/Dockerfile --label org.opencontainers.image.revision=$SHA -t "$ENGINE_IMAGE" . >/dev/null
# The weights are installed and verified by the engine image itself (no Python is needed on the host).
if [ ! -d "$PRODUCT" ]; then
    $D run --rm --user "$(id -u):$(id -g)" --entrypoint python -w /app -v "$BASE:/work" "$ENGINE_IMAGE" \
        -m engines.needlebox.fetch_model --archive /work/incoming/needlebox-v1.35.tar.gz --dest /work/product
fi
$D run --rm --entrypoint python -w /app -v "$PRODUCT:/models/needlebox-v1.35:ro" "$ENGINE_IMAGE" \
    -m engines.needlebox.fetch_model --verify-only --dest /models/needlebox-v1.35
[ -f "$STATE/worker_image.base" ] || envget HOLOMED_IMAGE > "$STATE/worker_image.base"
BASE_IMAGE=$(cat "$STATE/worker_image.base"); WORKER_IMAGE=$(new_worker_image)
echo "building $WORKER_IMAGE on $BASE_IMAGE"
nice -n 10 $D build -q -f deploy/cloud/Dockerfile.app --build-arg CLOUD_BASE="$BASE_IMAGE" \
    --label org.opencontainers.image.revision=$SHA -t "$WORKER_IMAGE" . >/dev/null
$D run --rm --entrypoint python "$WORKER_IMAGE" -c "
from offload import display
assert display.VISIBLE_COUNT_NOTICE[\"id\"] == \"needlebox-v135-visible-count\"
print(\"worker image has the v1.35 display\")"
$D images --format "{{.Repository}}:{{.Tag}}  {{.ID}}  {{.Size}}" | grep -F -e "$ENGINE_IMAGE" -e "$WORKER_IMAGE"
' ;;

smoke)
    FRAME=${FRAME:?Set FRAME=/path/to/a 1920x1080 or 3840x2160 picture of the needle box}
    "${SSH[@]}" "mkdir -p '$BASE/incoming/frames' && cat > '$BASE/incoming/frames/$(basename "$FRAME")'" < "$FRAME"
    remote '
WORKER_IMAGE=$(new_worker_image); PORT=18785
up() { NB_ENGINE_PORT=$PORT NB_CONTAINER=needlebox-v135-smoke engine_compose -p needlebox-v135-smoke \
       -f "$REL/engines/needlebox/compose.yaml" "$@"; }
trap "up down >/dev/null 2>&1 || true" EXIT
up up -d --no-build 2>&1 | tail -1
for _ in $(seq 90); do health $PORT | grep -q "\"ready\":true" && break; sleep 2; done
health $PORT | grep -q "\"ready\":true" || { echo "engine not ready:"; $D logs --tail 30 needlebox-v135-smoke; exit 1; }
echo "health    $(health $PORT)"
sudo ss -ltnH "sport = :$PORT" | awk "{print \"listener  \" \$4}"
$D inspect needlebox-v135-smoke --format "container user={{.Config.User}} readonly={{.HostConfig.ReadonlyRootfs}} image={{.Config.Image}}"
check_from_image "$WORKER_IMAGE" $PORT --worker | tee "$STATE/smoke-$SHA.json"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr "\n" ";"; echo
' ;;

switch)
    remote '
find_worker; worker_compose
WORKER_IMAGE=$(new_worker_image)
$D image inspect "$ENGINE_IMAGE" "$WORKER_IMAGE" >/dev/null || { echo "run build first" >&2; exit 1; }
case ",$(envget HOLOMED_ENGINES)," in *,needlebox=http://127.0.0.1:8785,*) ;; *)
    echo "HOLOMED_ENGINES in $ENV_FILE has no needlebox=http://127.0.0.1:8785 entry; add it first" >&2; exit 1 ;; esac
[ -n "$OLD_ENGINE" ] || OLD_ENGINE=$(port_owner 8785)
case $OLD_ENGINE in pid:*) echo "port 8785 is held by a process outside docker ($OLD_ENGINE)" >&2; exit 1 ;; needlebox-v135) OLD_ENGINE= ;; esac

# What was live, for rollback. Written once: a second switch keeps the first record.
if [ ! -f "$STATE/previous.env" ]; then
    STAMP=$(date +%Y%m%d-%H%M%S)
    sudo cp -p "$ENV_FILE" "$ENV_FILE.pre-needlebox-v135-$STAMP"
    { echo "OLD_ENGINE=$OLD_ENGINE"
      echo "OLD_ENGINE_RESTART=$([ -z "$OLD_ENGINE" ] || $D inspect "$OLD_ENGINE" --format "{{.HostConfig.RestartPolicy.Name}}")"
      echo "ENV_BACKUP=$ENV_FILE.pre-needlebox-v135-$STAMP"
      echo "OLD_WORKER_IMAGE=$(envget HOLOMED_IMAGE)"
      echo "WORKER_WAS_RUNNING=$(worker_running && echo yes || echo no)"; } > "$STATE/previous.env"
fi
cat "$STATE/previous.env"

if [ -n "$OLD_ENGINE" ]; then
    echo "stopping the old engine $OLD_ENGINE (kept for rollback)"
    $D update --restart=no "$OLD_ENGINE" >/dev/null
    $D stop -t 20 "$OLD_ENGINE" >/dev/null
fi
engine_compose -f "$REL/engines/needlebox/compose.yaml" up -d --no-build 2>&1 | tail -1
for _ in $(seq 90); do health 8785 | grep -q "\"version\":\"v1.35\"" && break; sleep 2; done
health 8785 | grep -q "\"version\":\"v1.35\"" || { echo "v1.35 engine not ready on 8785:"; $D logs --tail 30 needlebox-v135; exit 1; }
echo "engine    $(health 8785)"

sudo sed -i "s|^HOLOMED_IMAGE=.*|HOLOMED_IMAGE=$WORKER_IMAGE|" "$ENV_FILE"
echo "env file  image $(envget HOLOMED_IMAGE)"
printf "rev %s\nengine %s\nworker %s\nswitched %s\n" "$SHA" "$ENGINE_IMAGE" "$WORKER_IMAGE" "$(date -Is)" > "$STATE/SWITCHED"
if start_worker; then
    check_worker_menu
else
    # The worker cannot run here yet. Check the image it will run, with its own settings, against the live engine.
    if [ -d "$FRAMES" ]; then
        check_from_image "$WORKER_IMAGE" 8785 --worker > "$STATE/switch-check-$SHA.json"
        echo "checked   worker image $WORKER_IMAGE with the env file engines against the live engine: $(grep -m1 "\"ok\"" "$STATE/switch-check-$SHA.json")"
        echo "          report $STATE/switch-check-$SHA.json"
    fi
    echo "engine switched; the worker did not start (see above) and will serve v1.35 once it does"
fi
' ;;

worker)
    remote '
find_worker; worker_compose
start_worker || exit 3
check_worker_menu
' ;;

rollback)
    remote '
[ -f "$STATE/previous.env" ] || { echo "nothing to roll back: $STATE/previous.env is missing" >&2; exit 1; }
. "$STATE/previous.env"
echo "rolling back to engine ${OLD_ENGINE:-none} and worker image $OLD_WORKER_IMAGE"
$D rm -f needlebox-v135 >/dev/null 2>&1 || true
if [ -n "$OLD_ENGINE" ]; then
    $D update --restart="${OLD_ENGINE_RESTART:-unless-stopped}" "$OLD_ENGINE" >/dev/null
    $D start "$OLD_ENGINE" >/dev/null
fi
sudo cp -p "$ENV_BACKUP" "$ENV_FILE"
find_worker; worker_compose
# Only a worker that runs now, or ran before the switch, is (re)started.
if worker_running || [ "${WORKER_WAS_RUNNING:-yes}" = yes ]; then start_worker || true; fi
mv "$STATE/previous.env" "$STATE/previous.env.rolled-back-$(date +%Y%m%d-%H%M%S)"
printf "rolled-back %s\n" "$(date -Is)" >> "$STATE/SWITCHED"
sleep 10
'"$STATUS" ;;
esac
