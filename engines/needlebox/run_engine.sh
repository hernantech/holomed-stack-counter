#!/bin/sh
# Run from any working directory. Product location can be overridden with NB_PRODUCT.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" YOLO_AUTOINSTALL=False YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-/tmp/needlebox-yolo}"
exec "${NB_PYTHON:-python}" -m engines.needlebox.server "$@"
