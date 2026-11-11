#!/usr/bin/env bash
# Ship the COMMITTED tree (+ the pinned CoLSR submodule) to the Thor and build holomed-tvbox:<sha> there. Run on the Mac, inside the repo.
# Only a few MB cross the tailnet; the venvs and models never leave the Thor.
set -euo pipefail
THOR=${THOR:-user@thor.example}; SSH="ssh -o BatchMode=yes $THOR"
ROOT=$(git rev-parse --show-toplevel); SHA=$(git -C "$ROOT" rev-parse --short HEAD)
[ -z "$(git -C "$ROOT" status --porcelain -- engines deploy offload mac colsr tools)" ] || echo "warning: uncommitted changes are NOT shipped" >&2
COLSR_SHA=$(git -C "$ROOT" rev-parse HEAD:colsr/CoLSR)
MAIN=$(git -C "$ROOT" worktree list --porcelain | sed -n '1s/^worktree //p')      # a new worktree has no submodule checkout
for R in "$ROOT/colsr/CoLSR" "$MAIN/colsr/CoLSR"; do git -C "$R" cat-file -e "$COLSR_SHA^{commit}" 2>/dev/null && COLSR_REPO=$R && break; done
CTX="holomed/build/tvbox/$SHA"
$SSH "rm -rf ~/$CTX && mkdir -p ~/$CTX/colsr/CoLSR"
git -C "$ROOT" archive --format=tar HEAD | $SSH "tar -x -C ~/$CTX"
git -C "${COLSR_REPO:?CoLSR $COLSR_SHA not found}" archive --format=tar "$COLSR_SHA" | $SSH "tar -x -C ~/$CTX/colsr/CoLSR"
$SSH "set -e; python3 ~/$CTX/engines/trayvision/stage_venvs.py
  cd ~/$CTX && nice -n 10 docker build --build-context venvs=\$HOME/holomed/build/tvbox-venvs -f engines/trayvision/Dockerfile \
    --label org.opencontainers.image.revision=$SHA --label holomed.colsr=$COLSR_SHA -t holomed-tvbox:$SHA -t holomed-tvbox:v1 .
  docker image ls holomed-tvbox"
