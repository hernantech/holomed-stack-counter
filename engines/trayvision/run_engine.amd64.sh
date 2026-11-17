#!/bin/sh
set -eu
exec "${TV_PY_COLSR:-/home/holomedx/holomed/venv_app/bin/python}" "${TV_ENGINE_DIR:-/opt/holomed/app/engines/trayvision}/startup_amd64.py" "$@"
