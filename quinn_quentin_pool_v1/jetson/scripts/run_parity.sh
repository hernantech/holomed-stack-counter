#!/bin/bash
# parity runs: fp32 then fp16, 204 real_v2 frames, exact masks
cd ~/colsr_count/code
for p in fp32 fp16; do
  ~/colsr/venv/bin/python live_count.py eval --precision $p --out ~/colsr_count/out/parity_$p > ~/colsr_count/logs/parity_$p.log 2>&1
  echo "exit $p $?" >> ~/colsr_count/logs/parity_done.txt
done
