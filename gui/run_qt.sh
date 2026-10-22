#!/bin/bash
# One-command launcher for the Qt/QML GUI: activates the colsr-mac env and starts it.
#   mac/gui/run_qt.sh [--source cam102|cam129|file:<path>|none] [--no-counter] [--grab out.png --grab-after 40]
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate colsr-mac
export PYTHONNOUSERSITE=1       # ~/.local/lib/python3.9 leaks broken packages into the env
exec python "$HERE/qt_app.py" "$@"
