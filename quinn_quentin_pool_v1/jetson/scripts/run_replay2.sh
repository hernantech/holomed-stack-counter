#!/bin/bash
# v2 live pipeline replay (anchor matching + rolling gate reference) on the 204 frames, fp32, under tegrastats
until [ -s ~/colsr_count/logs/explore_done.txt ] && [ -f ~/colsr_count/code/.v2_synced ]; do sleep 5; done
cd ~/colsr_count/code
export PYTHONPATH=~/colsr_count/pydeps
G=~/colsr_count/logs/tegra; O=~/colsr_count/out
rm -rf $O/replay2_fp32
sudo -n tegrastats --interval 500 --logfile $G/replay2_fp32.log --start
~/colsr/venv/bin/python live_feed.py --source dir:$HOME/colsr_count/data/frames1080 --precision fp32 --mp4 --out $O/replay2_fp32 > ~/colsr_count/logs/replay2_fp32.log 2>&1
sudo -n tegrastats --stop
echo "exit replay2 $?" >> ~/colsr_count/logs/replay2_done.txt
