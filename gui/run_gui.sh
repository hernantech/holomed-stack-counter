#!/bin/bash
# One-command launcher: activates the colsr-mac env and starts the GUI (opens the browser).
#   mac/gui/run_gui.sh [--source cam102|cam129|file:<path>|none] [--port 8765] [--no-open] [--no-counter]
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate colsr-mac
export PYTHONNOUSERSITE=1       # ~/.local/lib/python3.9 leaks broken packages into the env
exec python "$HERE/app.py" "$@"
