# Refresh application code while retaining the already installed CUDA runtime.
ARG CLOUD_BASE
FROM ${CLOUD_BASE}
WORKDIR /opt/holomed
COPY offload offload
COPY mac mac
COPY top_model_serving/registry.json top_model_serving/registry.json
COPY deploy/cloud deploy/cloud
COPY models.json models-bundle.json ./
