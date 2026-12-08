#!/usr/bin/env bash
# Ship the COMMITTED tree (+ the pinned CoLSR submodule, + the fetched pool and namer files that are not in git, see
# tools/moved_files.sh) to the Thor and build holomed-tvbox:<sha> there. Run on the Mac, inside the repo.
# Only a few MB cross the tailnet; the venvs and models never leave the Thor.
# Env: THOR, the Thor's ssh target (default: HOLOMED_THOR from the site config, tools/site_env.sh).
set -euo pipefail
. "$(cd "$(dirname "$0")/../.." && pwd)/tools/site_env.sh"
THOR=${THOR:-${HOLOMED_THOR:-}}
[ -n "$THOR" ] || site_require HOLOMED_THOR 'the ssh target (user@host) of the Jetson AGX Thor, the camera-side box; or set THOR'
SSH="ssh -o BatchMode=yes $THOR"
ROOT=$(git rev-parse --show-toplevel); SHA=$(git -C "$ROOT" rev-parse --short HEAD)
[ -z "$(git -C "$ROOT" status --porcelain -- engines deploy offload mac colsr tools)" ] || echo "warning: uncommitted changes are NOT shipped" >&2
MOVED=$(bash "$ROOT/tools/moved_files.sh" --check pool tv)     # the image COPYs quinn_quentin_pool_v1 and engines/trayvision
COLSR_SHA=$(git -C "$ROOT" rev-parse HEAD:colsr/CoLSR)
MAIN=$(git -C "$ROOT" worktree list --porcelain | sed -n '1s/^worktree //p')      # a new worktree has no submodule checkout
for R in "$ROOT/colsr/CoLSR" "$MAIN/colsr/CoLSR"; do git -C "$R" cat-file -e "$COLSR_SHA^{commit}" 2>/dev/null && COLSR_REPO=$R && break; done
CTX="holomed/build/tvbox/$SHA"
$SSH "rm -rf ~/$CTX && mkdir -p ~/$CTX/colsr/CoLSR"
git -C "$ROOT" archive --format=tar HEAD | $SSH "tar -x -C ~/$CTX"
# shellcheck disable=SC2086  # MOVED: repo-relative paths without blanks, one per word
(cd "$ROOT" && COPYFILE_DISABLE=1 tar -cf - $MOVED) | $SSH "tar -x -C ~/$CTX"
git -C "${COLSR_REPO:?CoLSR $COLSR_SHA not found}" archive --format=tar "$COLSR_SHA" | $SSH "tar -x -C ~/$CTX/colsr/CoLSR"
$SSH "set -e; python3 ~/$CTX/engines/trayvision/stage_venvs.py
  cd ~/$CTX && nice -n 10 docker build --build-context venvs=\$HOME/holomed/build/tvbox-venvs -f engines/trayvision/Dockerfile \
    --label org.opencontainers.image.revision=$SHA --label holomed.colsr=$COLSR_SHA -t holomed-tvbox:$SHA -t holomed-tvbox:v1 .
  docker image ls holomed-tvbox"
