#!/bin/bash
# Core ML CoLSR spike, all steps in one heavy.sh slot:
#   build/heavy.sh tablet-coreml -- tablet/export/run_colsr.sh [export] [check] [parity3] [parity204]
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="env PYTHONNOUSERSITE=1 $HOME/anaconda3/envs/colsr-coreml/bin/python -W ignore tablet/export/coreml_colsr.py"
steps=("$@"); [ ${#steps[@]} -gt 0 ] || steps=(export check parity3)
for s in "${steps[@]}"; do
  echo "== $s $(date +%T)"
  case $s in
    export)    $PY export ;;
    check)     $PY check --units gpu; $PY check --units cpu ;;
    parity3)   $PY parity --units gpu --limit 3; $PY parity --units cpu --limit 3 ;;
    parity204) $PY parity --units gpu --limit 0 --no-torch ;;
    *) echo "unknown step $s"; exit 2 ;;
  esac
done
echo "== done $(date +%T)"
