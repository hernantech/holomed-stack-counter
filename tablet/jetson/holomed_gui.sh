#!/bin/bash
# Start the Jetson's counting server in tmux `holomed_gui`: the Mac app's pipeline (mac/gui/app.py) on CUDA, with every Mac
# feature (cameras cam102 / cam129, Run / Pause / Off, layers, mask-model and counter selectors, recording, the tablet link with
# the camera's own 4K passthrough). tablet/jetson/README.md has the details and the restore note.
#
#   ~/holomed/deployment/tablet/jetson/holomed_gui.sh [app.py flags, e.g. --source cam129]     (default --source cam102)
#   stop:   tmux send-keys -t holomed_gui C-c        (clean: the RTSP session is torn down, a recording is finalized)
#   log:    ~/holomed/logs/holomed_gui.log
#   web UI: 127.0.0.1:8765 on the Jetson only; from the Mac: ssh -N -L 8765:127.0.0.1:8765 $HOLOMED_AGX, then http://127.0.0.1:8765/
#
# Environment: SESSION (holomed_gui), TABLET_PORT (8770), TABLET_HOST (the tailnet address), WEB_PORT (8765),
# TABLET_FOLDER (~/colsr_count/tablet/link: the iPad's pairing), HOLOMED_SERVER_NAME ("Jetson AGX Orin"). For tests without a
# camera session: HOLOMED_CAM_URL_CAM102=file:///path/clip.mp4 (and _CAM129), another SESSION / ports / TABLET_FOLDER.
set -euo pipefail
D=$(cd "$(dirname "$0")/../.." && pwd)
SESSION=${SESSION:-holomed_gui}
TABLET_PORT=${TABLET_PORT:-8770}
TABLET_HOST=${TABLET_HOST:-$(tailscale ip -4 2>/dev/null | head -1)}
TABLET_HOST=${TABLET_HOST:-127.0.0.1}
WEB_PORT=${WEB_PORT:-8765}
TABLET_FOLDER=${TABLET_FOLDER:-$HOME/colsr_count/tablet/link}
export HOLOMED_SERVER_NAME=${HOLOMED_SERVER_NAME:-Jetson AGX Orin}
LOG=$HOME/holomed/logs/$SESSION.log
tmux has-session -t "$SESSION" 2>/dev/null && { echo "$SESSION already running (stop: tmux send-keys -t $SESSION C-c)"; exit 1; }
if [ "$TABLET_PORT" = 8770 ]; then          # the real service: one server on the link port, one session per camera
  for s in colsr_tablet colsr_live; do
    tmux has-session -t $s 2>/dev/null && { echo "$s is running: stop it first (tmux send-keys -t $s C-c)"; exit 1; }
  done
fi
if [ "$TABLET_PORT" != 8770 ] && [ "${CAMERA_OK:-0}" != 1 ]; then   # a test instance must not open a camera by accident
  for v in HOLOMED_CAM_URL_CAM102 HOLOMED_CAM_URL_CAM129; do
    case "${!v:-}" in file://*|rtsp://127.0.0.1:1/*) ;; *) echo "test instance: set $v=file:///clip.mp4 (or CAMERA_OK=1 after asking the lead)"; exit 1 ;; esac
  done
fi
mkdir -p "$HOME/holomed/logs"
# the tmux server keeps its own environment: everything the app needs goes into the command line
ENVS=(PYTHONPATH="$HOME/colsr_count/pydeps:$HOME/holomed/pydeps" TOKENIZERS_PARALLELISM=false HOLOMED_DEVICE=cuda
      HOLOMED_SERVER_NAME="$HOLOMED_SERVER_NAME")
for v in HOLOMED_CAM_URL_CAM102 HOLOMED_CAM_URL_CAM129 HOLOMED_CAM_CODEC_CAM102 HOLOMED_CAM_CODEC_CAM129; do
  if [ -n "${!v:-}" ]; then ENVS+=("$v=${!v}"); fi
done
printf -v E '%q ' "${ENVS[@]}"
ARGS=("$@")
case " ${ARGS[*]:-} " in *" --source "*|*" --source="*) ;; *) ARGS=(--source cam102 "${ARGS[@]}") ;; esac
printf -v Q '%q ' "${ARGS[@]}"
# tee -i: Ctrl-C reaches python only, which shuts down cleanly and closes the pipe (a plain tee dies first and leaves it writing
# into a broken pipe)
tmux new-session -d -s "$SESSION" "cd $D && env $E ~/colsr/venv/bin/python -u mac/gui/app.py --no-open --port $WEB_PORT --device cuda \
  --tablet $TABLET_PORT --tablet-host $TABLET_HOST --tablet-folder $TABLET_FOLDER $Q 2>&1 | tee -i -a $LOG"
echo "started tmux $SESSION: tablet link $TABLET_HOST:$TABLET_PORT, web UI 127.0.0.1:$WEB_PORT, log $LOG"
