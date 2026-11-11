#!/bin/sh
# Start the TrayVision engine (holomed-engine/1) on ${TV_ENGINE_BIND:-127.0.0.1}:${TV_ENGINE_PORT:-8781}.
# Installed in the image as /opt/engine/run_engine.sh (the box worker layer's HOLOMED_BOX_ENGINE_CMD) and used as the default CMD.
# Every path comes from TV_* env (image defaults in the Dockerfile: models under /models, run dir + live_loop.log under /state).
export TV_ENGINE_BIND="${TV_ENGINE_BIND:-127.0.0.1}" TV_ENGINE_PORT="${TV_ENGINE_PORT:-8781}"
exec "${TV_PY_SERVER:-/home/holomedx/holomed/venv_app/bin/python}" "${TV_ENGINE_DIR:-/opt/holomed/app/engines/trayvision}/server.py" "$@"
