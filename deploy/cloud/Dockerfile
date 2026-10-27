# syntax=docker/dockerfile:1
# Build from repository root, after git submodule update --init colsr/CoLSR.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04 AS build
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-dev python3-venv build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    TORCH_CUDA_ARCH_LIST="9.0;12.0+PTX" \
    MAX_JOBS=2
RUN python -m pip install --no-cache-dir pip==25.2 setuptools==80.9.0 wheel==0.45.1 ninja==1.11.1.4
RUN python -m pip install --no-cache-dir torch==2.8.0+cu128 torchvision==0.23.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128
COPY deploy/cloud/requirements.txt /tmp/cloud-requirements.txt
RUN python -m pip install --no-cache-dir --only-binary=av -r /tmp/cloud-requirements.txt
WORKDIR /opt/holomed
COPY colsr/CoLSR/models/GroundingDINO/ops/src colsr/CoLSR/models/GroundingDINO/ops/src
COPY deploy/cloud/build_colsr.py deploy/cloud/build_colsr.py
RUN python deploy/cloud/build_colsr.py && python -m pip check

FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04 AS runtime
ARG DEBIAN_FRONTEND=noninteractive
ARG HOLOMED_UID=10001
ARG HOLOMED_GID=10001
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv openssl ca-certificates libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid ${HOLOMED_GID} holomed \
    && useradd --uid ${HOLOMED_UID} --gid ${HOLOMED_GID} --create-home holomed \
    && mkdir -p /data /run/holomed \
    && chown holomed:holomed /data /run/holomed
COPY --from=build /opt/venv /opt/venv
WORKDIR /opt/holomed
# Explicit source roots avoid shipping credentials or unrelated local files.
COPY offload offload
COPY mac mac
COPY colsr colsr
COPY quinn_quentin_pool_v1 quinn_quentin_pool_v1
COPY top_model_serving/registry.json top_model_serving/registry.json
COPY tools tools
COPY models.json models-bundle.json ./
COPY deploy/cloud deploy/cloud
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
    HOLOMED_ROOT=/data HOLOMED_DEVICE=cuda HOLOMED_NO_VPI=1 \
    HOLOMED_STATUS_FILE=/run/holomed/status.json \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
USER holomed:holomed
ENTRYPOINT ["/bin/sh", "/opt/holomed/deploy/cloud/entrypoint.sh"]
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "/opt/holomed/deploy/cloud/preflight.py", "--health"]
