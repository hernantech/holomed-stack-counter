#!/bin/bash
# Torch smoke + ONNX export/parity + ORT 1.16.3 check for every top_model checkpoint, sequentially (threads capped at 4).
#   bash run_all.sh [ids...]      (default: all 10)   -> smoke/*.json, onnx/<folder>/<name>.onnx, logs/run_all.log
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
PY=/Users/user/anaconda3/envs/segcls-serve/bin/python
PY9=/Users/user/anaconda3/envs/ort1163/bin/python
IDS=("$@")
[ ${#IDS[@]} -gt 0 ] || IDS=(t1s_all t1s_all_nop1_3k ctrl3k_L1 ctrl3k_L2 z1_global_L1 z1_global_L2 z1_spec_L1 z1_spec_L2 k1_r1296_L1 k1_r1296_L2)
for id in "${IDS[@]}"; do
  echo "=== $id $(date +%T) load $(sysctl -n vm.loadavg)"
  $PY scripts/torch_smoke.py --id $id --overlay 2>&1 | grep -E '^(0496|0579|0868|SUMMARY)|Error|error|Traceback' || echo "torch_smoke $id FAILED"
  if [ "$id" = t1s_all ] && [ -f onnx/4_t1s_all_deployed_6k/ALL_final_ema.onnx ]; then echo "(t1s_all already exported)"; else
    $PY scripts/export_check.py --id $id 2>&1 | grep -E '^SUMMARY|Error|error|Traceback' || echo "export_check $id FAILED"; fi
  $PY9 -I scripts/ort1163_check.py --id $id 2>&1 | tail -3 | cut -c1-400 || echo "ort1163 $id FAILED"
done
echo "=== done $(date +%T)"
