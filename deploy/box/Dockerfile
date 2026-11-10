# The box (spec 0.1, 2.9): our engine-only offload.worker layered on the TrayVision engine image.
# Video in over the existing worker link, result records out; the engine stays on container loopback.
# Build from the repo root on the engine host:  docker build -f deploy/box/Dockerfile -t holomed-box:v1 .
#   --build-arg ENGINE_IMAGE=holomed-tvbox:<sha>   (default holomed-tvbox:v1)
# Engine image interface: /opt/engine/run_engine.sh starts the engine on 127.0.0.1:$TV_ENGINE_PORT (default 8781).
ARG ENGINE_IMAGE=holomed-tvbox:v1
FROM ${ENGINE_IMAGE}
# Worker code only; the engine's own tree (/opt/holomed/app) is untouched.
COPY offload /opt/holomed/offload
COPY deploy/box /opt/holomed/deploy/box
COPY deploy/cloud/preflight.py /opt/holomed/deploy/cloud/preflight.py
WORKDIR /opt/holomed
# The worker runs in the engine's app venv, which already has numpy 1.26.4, PyAV 15.1.0 and OpenCV 4.9
# (checked on the Thor 2026-11-09). Nothing is installed, so the engine's numerics cannot change.
# HOLOMED_ENGINES is derived by the entrypoint from TV_ENGINE_PORT unless set.
ENV HOLOMED_WORKER_MODE=engines HOLOMED_ENGINE_DEFAULT_MODEL=engine_trayvision_tv_h229a \
    HOLOMED_STATUS_FILE=/run/holomed/status.json HOLOMED_TOKEN_FILE=/run/secrets/worker_token \
    HOLOMED_BOX_PYTHON=/home/holomedx/holomed/venv_app/bin/python HOLOMED_BOX_ENGINE_CMD=/opt/engine/run_engine.sh
RUN ["/home/holomedx/holomed/venv_app/bin/python", "-c", "import av, cv2, numpy, offload.worker, offload.engines, offload.inference"]
HEALTHCHECK --interval=15s --timeout=5s --start-period=600s --retries=3 \
  CMD ["/home/holomedx/holomed/venv_app/bin/python", "/opt/holomed/deploy/box/entrypoint.py", "preflight", "--health"]
ENTRYPOINT ["/home/holomedx/holomed/venv_app/bin/python", "/opt/holomed/deploy/box/entrypoint.py"]
CMD []
