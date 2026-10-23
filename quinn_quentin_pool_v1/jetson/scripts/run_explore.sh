#!/bin/bash
# exploratory (post-hoc): counter on RF-DETR any AND chroma-foreground masks, after the profile chain (GPU serialized)
until grep -q "all done" ~/colsr_count/logs/profile_done.txt 2>/dev/null; do sleep 5; done
cd ~/colsr_count/code
~/colsr/venv/bin/python live_count.py eval --precision fp32 --masks ~/colsr_count/out/masks_rfdetr/anyfg --out ~/colsr_count/out/count_anyfg > ~/colsr_count/logs/count_anyfg.log 2>&1
echo "exit count_anyfg $?" >> ~/colsr_count/logs/explore_done.txt
