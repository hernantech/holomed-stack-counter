#!/bin/bash
# counter (fp32) on the RF-DETR stack masks: primary any, clip; then a second RF-DETR pass for autoall (live grouping) + count
cd ~/colsr_count/code
PY=~/colsr/venv/bin/python
for r in any clip; do
  $PY live_count.py eval --precision fp32 --masks ~/colsr_count/out/masks_rfdetr/$r --out ~/colsr_count/out/count_$r > ~/colsr_count/logs/count_$r.log 2>&1
  echo "exit count_$r $?" >> ~/colsr_count/logs/maskcount_done.txt
done
PYTHONPATH=~/colsr_count/pydeps $PY live_masks.py --out ~/colsr_count/out/masks_rfdetr2 > ~/colsr_count/logs/masks_rfdetr2.log 2>&1
echo "exit masks2 $?" >> ~/colsr_count/logs/maskcount_done.txt
$PY live_count.py eval --precision fp32 --masks ~/colsr_count/out/masks_rfdetr2/autoall --out ~/colsr_count/out/count_autoall > ~/colsr_count/logs/count_autoall.log 2>&1
echo "exit count_autoall $?" >> ~/colsr_count/logs/maskcount_done.txt
