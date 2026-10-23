#!/bin/bash
# after the mask-count runs: scored live replay (fp32, full pipeline) + profiles, each under sudo tegrastats (0.5 s)
until [ "$(wc -l < ~/colsr_count/logs/maskcount_done.txt 2>/dev/null)" = "4" ]; do sleep 5; done
cd ~/colsr_count/code
export PYTHONPATH=~/colsr_count/pydeps
PY=~/colsr/venv/bin/python
O=~/colsr_count/out; G=~/colsr_count/logs/tegra; mkdir -p $G
sudo -n jetson_clocks
ts() { sudo -n tegrastats --interval 500 --logfile $G/$1.log --start; }
te() { sudo -n tegrastats --stop; sleep 1; echo "$1 done $(date +%T)" >> ~/colsr_count/logs/profile_done.txt; }
ts idle; sleep 15; te idle
rm -rf $O/replay_fp32; ts replay_fp32
$PY live_feed.py --source dir:$HOME/colsr_count/data/frames1080 --precision fp32 --mp4 --out $O/replay_fp32 > ~/colsr_count/logs/replay_fp32.log 2>&1
te replay_fp32
ts cnt_fp32; $PY live_count.py eval --precision fp32 --limit 40 --out $O/prof_cnt_fp32 > ~/colsr_count/logs/prof_cnt_fp32.log 2>&1; te cnt_fp32
ts cnt_fp16; $PY live_count.py eval --precision fp16 --limit 40 --out $O/prof_cnt_fp16 > ~/colsr_count/logs/prof_cnt_fp16.log 2>&1; te cnt_fp16
ts rf_only; $PY live_feed.py --source dir:$HOME/colsr_count/data/frames1080 --no-counter --max-updates 300 --loop --out $O/prof_rf_only > ~/colsr_count/logs/prof_rf_only.log 2>&1; te rf_only
# counter + a concurrent full-rate RF-DETR process on the same GPU (as if the detect service ran alongside)
$PY live_feed.py --source dir:$HOME/colsr_count/data/frames1080 --no-counter --max-updates 100000 --loop --out $O/prof_rf_bg > ~/colsr_count/logs/prof_rf_bg.log 2>&1 &
BG=$!
sleep 20
ts cnt_fp32_rfbg; $PY live_count.py eval --precision fp32 --limit 40 --out $O/prof_cnt_fp32_rfbg > ~/colsr_count/logs/prof_cnt_fp32_rfbg.log 2>&1; te cnt_fp32_rfbg
kill -INT $BG; wait $BG
echo "all done $(date +%T)" >> ~/colsr_count/logs/profile_done.txt
