#!/bin/bash
# Deploy the Mac app's pipeline (mac/, tools/, the registry) to the Jetson AGX Orin as ~/holomed/deployment, from a commit.
#   tablet/jetson/deploy.sh [REV] [--overlay FILE ...]      default REV = HEAD; --overlay copies working-tree files on top (tests)
#
# The code is `git archive REV`. The weights are NOT copied: the Orin already has every counter weight with the sha256 of
# models.json (checked on 2026-10-23), so the layout macshim.py expects is made of symlinks to them:
#   quinn_quentin_pool_v1 -> ~/colsr_count            the frozen pool v1 deployed and validated on this Orin (code, assets, heads)
#   colsr/CoLSR, colsr/colsr_infer.py -> ~/colsr/      the Orin's CoLSR (CUDA build) and its colsr_infer.py
#   colsr/weights/colsr_released_model_only.pth -> ~/colsr/CoLSR/results/checkpoint_model_only.pth   (sha256 eb242856...)
#   top_model_serving/onnx/0_seg7_432/seg-medium_1k_30ep_op16.onnx -> ~/models/rfdetr/...            (sha256 e02c30f4...)
#   out/tablet_link -> ~/colsr_count/tablet/link     the tablet pairing folder (the iPad stays paired)
# The other mask models (top_model_serving/onnx/*, ~1 GB) are copied once from the Mac's checkout with rsync (never S3); then
# tools/fetch_models.py --list checks every sha256 on the Orin. Python deps the venv lacks (flask, psutil) are in ~/holomed/pydeps.
# Env: AGX, the Orin's ssh target (default: HOLOMED_AGX from the site config, tools/site_env.sh); MAIN_CHECKOUT.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
MAIN_CHECKOUT=${MAIN_CHECKOUT:-$HOME/work/holomed/deployment}       # where the fetched ONNX files are on the Mac
. "$REPO/tools/site_env.sh"
AGX=${AGX:-${HOLOMED_AGX:-}}
[ -n "$AGX" ] || site_require HOLOMED_AGX 'the ssh target (user@host) of the Jetson AGX Orin; or set AGX'
SSH=(ssh -o ControlMaster=no -o ControlPath=none -o BatchMode=yes)   # never the Mac's camera-tunnel master (~/.ssh/agx-102.sock)
DEST=holomed/deployment
REV=HEAD
OVERLAY=()
while [ $# -gt 0 ]; do
  case "$1" in
    --overlay) shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do OVERLAY+=("$1"); shift; done ;;
    *) REV=$1; shift ;;
  esac
done
SHA=$(git -C "$REPO" rev-parse --short "$REV")
OV=$(IFS=,; echo "${OVERLAY[*]+${OVERLAY[*]}}")
echo "deploying $SHA${OV:+ + overlay $OV} to $AGX:~/$DEST"

# 1. the code at REV (+ overlay files from the working tree)
git -C "$REPO" archive --format=tar "$REV" mac tools models.json top_model_serving/registry.json top_model_serving/README.md tablet/jetson \
  | "${SSH[@]}" "$AGX" "mkdir -p ~/$DEST && tar -xf - -C ~/$DEST"
for f in ${OVERLAY[@]+"${OVERLAY[@]}"}; do               # (bash 3.2: an empty array is unbound under set -u)
  "${SSH[@]}" "$AGX" "mkdir -p ~/$DEST/$(dirname "$f")"
  scp -q -o ControlMaster=no -o ControlPath=none -o BatchMode=yes "$REPO/$f" "$AGX:$DEST/$f"
done

# 2. the layout macshim expects, as symlinks to the Orin's validated copies; the deploy stamp
"${SSH[@]}" "$AGX" bash -s "$DEST" "$SHA" "${OV:-none}" <<'EOF'
set -euo pipefail
D=~/$1
cd "$D"
ln -sfn ~/colsr_count quinn_quentin_pool_v1
mkdir -p colsr/weights top_model_serving/onnx/0_seg7_432 out data
ln -sfn ~/colsr/CoLSR colsr/CoLSR
ln -sfn ~/colsr/colsr_infer.py colsr/colsr_infer.py
ln -sfn ~/colsr/CoLSR/results/checkpoint_model_only.pth colsr/weights/colsr_released_model_only.pth
ln -sfn ~/models/rfdetr/seg-medium_1k_30ep_op16.onnx top_model_serving/onnx/0_seg7_432/seg-medium_1k_30ep_op16.onnx
[ -e out/tablet_link ] || ln -s ~/colsr_count/tablet/link out/tablet_link
chmod +x tablet/jetson/*.sh 2>/dev/null || true
printf 'rev %s\noverlay %s\ndeployed %s\n' "$2" "${3:-none}" "$(date -Iseconds)" > DEPLOYED
cat DEPLOYED
EOF

# 3. the registry's ONNX files (once; rsync skips what is there), then every sha256 on the Orin
if [ -d "$MAIN_CHECKOUT/top_model_serving/onnx" ]; then
  rsync -a --partial --bwlimit=6000 --exclude 0_seg7_432 -e "${SSH[*]}" "$MAIN_CHECKOUT/top_model_serving/onnx/" "$AGX:$DEST/top_model_serving/onnx/"
fi
"${SSH[@]}" "$AGX" "cd ~/$DEST && ~/colsr/venv/bin/python tools/fetch_models.py --list --group phase1 --group phase2 --group extra --group pool --dest ~/$DEST"
