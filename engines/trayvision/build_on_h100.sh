#!/usr/bin/env bash
# Ship only committed files, the pinned submodule and the fetched pool and namer files that are not in git (see
# tools/moved_files.sh); build on the existing H100.
# Env: H100, the host's ssh target (default: HOLOMED_H100 from the site config, tools/site_env.sh); H100_KEY; COLSR_REPO.
set -euo pipefail
. "$(cd "$(dirname "$0")/../.." && pwd)/tools/site_env.sh"
H100=${H100:-${HOLOMED_H100:-}}
[ -n "$H100" ] || site_require HOLOMED_H100 'the ssh target (user@host) of the H100 cloud worker host; or set H100'
H100_KEY=${H100_KEY:-$HOME/.ssh/id_ed25519}
ROOT=$(git rev-parse --show-toplevel)
SHA=$(git -C "$ROOT" rev-parse --short=12 HEAD)
COLSR_SHA=$(git -C "$ROOT" rev-parse HEAD:colsr/CoLSR)
CTX=/data/holomed/tvbox-amd64/builds/$SHA
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o IdentitiesOnly=yes -i "$H100_KEY" "$H100")
if [ -n "$(git -C "$ROOT" status --porcelain -- engines deploy offload mac colsr tools)" ]; then
    echo 'Uncommitted changes would not be shipped; commit them first.' >&2; exit 1
fi
COLSR_REPO=${COLSR_REPO:-$ROOT/colsr/CoLSR}
[ "$(git -C "$COLSR_REPO" rev-parse --show-toplevel)" = "$(realpath "$COLSR_REPO")" ] || {
    echo 'Set COLSR_REPO to an initialized CoLSR checkout containing the pinned commit.' >&2; exit 1;
}
git -C "$COLSR_REPO" cat-file -e "$COLSR_SHA^{commit}"
MOVED=$(bash "$ROOT/tools/moved_files.sh" --check pool tv)     # the image COPYs quinn_quentin_pool_v1 and engines/trayvision
timeout 60 "${SSH[@]}" "sudo mkdir -p '$CTX/colsr/CoLSR' && sudo chown -R \$(id -u):\$(id -g) '$CTX'"
git -C "$ROOT" archive --format=tar HEAD | timeout 180 "${SSH[@]}" "tar -x -C '$CTX'"
# shellcheck disable=SC2086  # MOVED: repo-relative paths without blanks, one per word
(cd "$ROOT" && COPYFILE_DISABLE=1 tar -cf - $MOVED) | timeout 180 "${SSH[@]}" "tar -x -C '$CTX'"
git -C "$COLSR_REPO" archive --format=tar "$COLSR_SHA" | timeout 180 "${SSH[@]}" "tar -x -C '$CTX/colsr/CoLSR'"
timeout 7200 "${SSH[@]}" "cd '$CTX' && nice -n 10 sudo docker build --progress=plain \
    -f engines/trayvision/Dockerfile.amd64 \
    --label org.opencontainers.image.revision='$SHA' --label holomed.colsr='$COLSR_SHA' \
    -t 'holomed-tvbox-amd64:$SHA' ."
printf 'Image: holomed-tvbox-amd64:%s\nContext: %s\n' "$SHA" "$CTX"
