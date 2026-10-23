#!/bin/bash
# Live stack counter on the Jetson (pool v1, fp32): site PTZ camera .102 (N803-HS5X wide tray view) over RTSP (H.265, NVDEC)
# -> RF-DETR masks -> pool counter -> causal filter. READ-ONLY on the camera: one RTSP session, no PTZ / settings writes.
#   start:  ~/colsr_count/code/colsr_live.sh                                  (tmux session colsr_live, .102 main stream)
#           ~/colsr_count/code/colsr_live.sh dir:$HOME/colsr_count/data/replay_jpg   (recorded AccurateCount clip)
#   stop:   tmux send-keys -t colsr_live C-c   (clean)  or  tmux kill-session -t colsr_live
#   watch:  ~/colsr_count/out/live/latest.jpg, live.jsonl, frames/ (every 25th overlay, max 100); ~/colsr_count/logs/colsr_live.log
# If the RTSP stream ever needs auth: put user:password in ~/colsr_count/.cam_auth (chmod 600); never on a command line.
SRC=${1:-rtsp://192.168.1.102:554/media/live/1/1}
tmux has-session -t colsr_live 2>/dev/null && { echo "colsr_live already running"; exit 1; }
sudo -n jetson_clocks 2>/dev/null || true   # does not persist across reboot (MAXN does)
tmux new-session -d -s colsr_live "cd ~/colsr_count/code && PYTHONPATH=~/colsr_count/pydeps TOKENIZERS_PARALLELISM=false \
  ~/colsr/venv/bin/python live_feed.py --source $SRC --codec h265 --precision fp32 --n 9 --save-every 25 --save-max 100 \
  --out ~/colsr_count/out/live 2>&1 | tee -a ~/colsr_count/logs/colsr_live.log"
tmux ls
