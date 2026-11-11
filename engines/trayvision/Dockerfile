# TrayVision engine box for the Jetson AGX Thor (JetPack 7.2.1, Ubuntu 24.04, sm_110): Sean's stack sealed behind
# holomed-engine/1 on loopback, plus our worker code (offload/, mac/, colsr/) so the worker can be started in the same image next.
# Build from the repo root on the Thor (see README): CoLSR submodule checked out, and the named context "venvs" =
# stage_venvs.py output. v1 reuses the two venvs already built and verified natively on this Thor (torch 2.14.1+cu130,
# the sm_110 CoLSR kernel) at the SAME absolute paths, so their shebangs and pyvenv.cfg stay valid. Weights are NOT in the image.
FROM nvidia/cuda:13.0.2-base-ubuntu24.04
ARG DEBIAN_FRONTEND=noninteractive
# System Python 3.12 + GStreamer 1.24 (the Thor's NVIDIA plugins are injected at start and built against it).
# The python3-* packages are the ones the native engine loads from the host's dist-packages (venvs have
# include-system-site-packages = true): traced across server + live_loop + hinge_server on 2026-11-09, plus the venvs'
# declared deps. numpy 1.26.4 (reference BLAS) and pandas 2.1.4 among them. Same packages here = same numerics as native.
RUN apt-get -o Acquire::Retries=8 update \
 && apt-get -o Acquire::Retries=8 install -y --no-install-recommends \
      python3 python3.12 python3-venv ca-certificates openssl libgl1 libglib2.0-0 \
      python3-gi gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 gstreamer1.0-tools \
      gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
      python3-numpy python3-pandas python3-tz python3-six python3-yaml python3-requests python3-urllib3 python3-chardet \
      python3-certifi python3-idna python3-colorama python3-jinja2 python3-markupsafe python3-click python3-packaging \
      python3-contourpy python3-cycler python3-fonttools python3-pyparsing python3-dateutil python3-wcwidth python3-brotli \
 && rm -rf /var/lib/apt/lists/* \
 && (userdel -r ubuntu 2>/dev/null || true) \
 && groupadd -g 1000 holomedx && useradd -u 1000 -g 1000 -m -s /bin/bash holomedx
# Both venvs in one COPY: stage_venvs.py hard-links identical files, so the shared torch/CUDA wheels are stored once.
COPY --from=venvs / /home/holomedx/holomed/
WORKDIR /opt/holomed/app
# Explicit source roots (same list as deploy/cloud/Dockerfile); .dockerignore keeps weights, tokens and BERT out.
COPY offload offload
COPY mac mac
COPY colsr colsr
COPY quinn_quentin_pool_v1 quinn_quentin_pool_v1
COPY top_model_serving/registry.json top_model_serving/registry.json
COPY tools tools
COPY deploy deploy
COPY models.json models-bundle.json ./
COPY engines/trayvision engines/trayvision
# Engine entry point for the box worker layer (FROM this image; spec 2.9). /state and /run/holomed are writable by holomedx
# even without a mount (the worker's HOLOMED_STATUS_FILE lives in /run/holomed). `python -m offload.worker` runs from
# /opt/holomed/app with venv_app (PyAV, cv2, numpy).
COPY engines/trayvision/run_engine.sh /opt/engine/run_engine.sh
RUN mkdir -p /state /run/holomed && chown holomedx:holomedx /state /run/holomed
# Mounts: /models/sean (Sean's models, ro), /models/colsr/{weights,CoLSR/checkpoints} (CoLSR + BERT, ro),
# /models/testdata (warm-up frame, ro), /state (writable: frame run dir + live_loop.log).
ENV TV_HOME=/opt/holomed TV_ENGINE_DIR=/opt/holomed/app/engines/trayvision TV_MODELS=/models/sean \
    TV_PY_MAIN=/home/holomedx/holomed/venv_hf/bin/python TV_PY_COLSR=/home/holomedx/holomed/venv_app/bin/python \
    TV_COLSR_APP=/opt/holomed/app TV_COLSR_SUPPORT=/models/colsr TV_WARMUP_FRAME=/models/testdata/frame_live.png \
    TV_RUN=/state/run TV_LOG=/state/live_loop.log TV_ENGINE_BIND=127.0.0.1 TV_ENGINE_PORT=8781 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 NVIDIA_TF32_OVERRIDE=0 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=1 YOLO_AUTOINSTALL=False TOKENIZERS_PARALLELISM=false \
    NVIDIA_DRIVER_CAPABILITIES=all
USER holomedx:holomedx
HEALTHCHECK --interval=15s --timeout=5s --start-period=600s --retries=3 CMD ["python3", "-c", \
  "import json,os,sys,urllib.request as u; sys.exit(0 if json.load(u.urlopen('http://127.0.0.1:%s/health' % os.environ['TV_ENGINE_PORT'], timeout=4)).get('ready') else 1)"]
CMD ["/opt/engine/run_engine.sh"]
