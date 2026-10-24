#!/bin/bash
# Start the Jetson's live counter with the tablet link (tablet_feed.py wraps the frozen live_feed.py) in tmux `colsr_tablet`.
# The same live_feed arguments as ~/colsr_count/code/colsr_live.sh (which it replaces; that script restores the plain service):
# the camera, fp32, N = 9, overlays every 25th update, outputs in ~/colsr_count/out/live. The tablet link listens on the
# tailnet address, port 8770; its certificate and paired tablets are in ~/colsr_count/tablet/link.
#   ~/colsr_count/tablet/tablet_live.sh [rtsp url]      stop: tmux send-keys -t colsr_tablet C-c
SRC=${1:-rtsp://192.168.1.102:554/media/live/1/1}
HOST=${TABLET_HOST:-$(tailscale ip -4 2>/dev/null | head -1)}
HOST=${HOST:-0.0.0.0}
tmux has-session -t colsr_tablet 2>/dev/null && { echo "colsr_tablet already running"; exit 1; }
tmux has-session -t colsr_live 2>/dev/null && { echo "colsr_live is running: stop it first (tmux send-keys -t colsr_live C-c)"; exit 1; }
mkdir -p ~/colsr_count/logs
tmux new-session -d -s colsr_tablet "cd ~/colsr_count/code && PYTHONPATH=~/colsr_count/pydeps TOKENIZERS_PARALLELISM=false \
  ~/colsr/venv/bin/python ~/colsr_count/tablet/tablet_feed.py --tablet 8770 --tablet-host $HOST \
  --source $SRC --codec h265 --precision fp32 --n 9 --min-rings ${MIN_RINGS:-4} --save-every 25 --save-max 100 --out ~/colsr_count/out/live \
  2>&1 | tee -a ~/colsr_count/logs/colsr_tablet.log"
tmux ls
