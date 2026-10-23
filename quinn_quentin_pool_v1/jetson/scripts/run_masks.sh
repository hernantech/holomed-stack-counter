#!/bin/bash
# wait for the parity runs (serialize GPU jobs), then RF-DETR stack masks on the 204 frames
until [ "$(wc -l < ~/colsr_count/logs/parity_done.txt 2>/dev/null)" = "2" ]; do sleep 5; done
cd ~/colsr_count/code
PYTHONPATH=~/colsr_count/pydeps ~/colsr/venv/bin/python live_masks.py --out ~/colsr_count/out/masks_rfdetr > ~/colsr_count/logs/masks_rfdetr.log 2>&1
echo "exit masks $?" >> ~/colsr_count/logs/masks_done.txt
