# Build from the deployment repo root. Weights are a read-only volume, not an image layer.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu129
RUN pip install --no-cache-dir torch==2.9.1 torchvision==0.24.1 --index-url ${TORCH_INDEX}
COPY engines/needlebox/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
WORKDIR /app
COPY engines/needlebox /app/engines/needlebox
ENV NB_PRODUCT=/models/needlebox-v1.35 NB_DEVICE=cuda:0 NB_ENGINE_PORT=8785 \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=False
RUN useradd --uid 10001 --create-home needlebox
USER needlebox
ENTRYPOINT ["sh", "/app/engines/needlebox/run_engine.sh"]
