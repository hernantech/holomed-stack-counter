# Cloud inference worker

Run the cloud worker on **Linux amd64, GCP H100 or RTX PRO 6000 Blackwell**. The Jetson owns cameras, recordings,
viewer pairing and video. This container connects outward to the Jetson over the host's Tailscale interface and returns
metadata. It has no inbound listener, encoder, MJPEG server or published ports. Jetson ARM/JetPack deployment is separate.

The worker decodes complete H.264/HEVC access units in software with PyAV and resizes decoded BGR frames to
1920×1080 with `INTER_AREA`. Inference remains fp32, TF32 disabled, with the existing counting/tracking math.
It continuously decodes, keeping one inference in flight and only the newest pending frame.

## Pinned stack and compatibility

| Component | Pin / reason |
|---|---|
| Base | `nvidia/cuda:12.8.1-{devel,runtime}-ubuntu22.04`; Python 3.10 |
| PyTorch / torchvision | `2.8.0+cu128` / `0.23.0+cu128`, exact official cu128 wheels |
| ONNX Runtime | `onnxruntime-gpu==1.22.0`, CUDA 12 and cuDNN 9; CPU ORT is excluded |
| Decoder | `av==15.1.0`, bundled FFmpeg libraries, software H.264/HEVC |
| Model dependencies | Existing numpy 1.26.4, scipy 1.12.0, transformers 4.39.1, timm 0.9.16 and other compatible pins |
| Custom CUDA ops | CoLSR gitlink `59143f9254f3799d4d4f5e5e918399eb0e82f7ea`, `sm_90`, `sm_120` and compute_120 PTX |

The [official PyTorch versions page](https://pytorch.org/get-started/previous-versions/) lists this torch/vision pair and
cu128 index. [PyTorch's Blackwell release notes](https://pytorch.org/blog/pytorch-2-7/) establish Blackwell support with
CUDA 12.8. NVIDIA lists [H100 as capability 9.0 and RTX PRO 6000 Blackwell as 12.0](https://developer.nvidia.com/cuda/gpus);
[nvcc 12.8 supports sm_120](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-compiler-driver-nvcc/index.html).

[ORT's CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) describe CUDA 12 /
cuDNN 9 compatibility and loading PyTorch's CUDA/cuDNN libraries before creating ORT sessions. The worker imports torch
first. [PyAV 15.1 wheels bundle FFmpeg libraries](https://pyav.basswood.io/docs/15.1/overview/installation.html), so the cloud
worker does not depend on the host's FFmpeg executable or its `fps_mode` support.

The pinned upstream [CoLSR setup.py](https://github.com/rishi1134/CoLSR/blob/59143f9254f3799d4d4f5e5e918399eb0e82f7ea/models/GroundingDINO/ops/setup.py)
requires an accessible GPU during build. `build_colsr.py` instead uses explicit `CUDAExtension` and the architecture list,
so building needs nvcc but no physical GPU. It copies `ops/src` into a temporary directory and changes only the older
`.type()` dispatch / `.data<T>()` APIs to `.scalar_type()` / `.data_ptr<T>()` and CUDA predicates to `.is_cuda()`.
The pinned checkout and inference algorithms are untouched. The runtime contains the compiled extension, not a compiler.

Top-level model dependencies and build tools have exact version pins; apt packages and transitive Python dependencies
still follow their repositories. For release reproducibility, retain the built image digest and resolved `pip freeze`
alongside the source commit. This repository does not assert that an image has been published or GPU-validated.

## Host prerequisites

Provision Docker Engine with Compose v2, an NVIDIA driver qualified for the selected GPU and CUDA 12.8 (R580 is the
observed H100 branch), NVIDIA Container Toolkit, and Tailscale **on the host**. Follow the
[Docker Ubuntu installation guide](https://docs.docker.com/engine/install/ubuntu/),
[NVIDIA toolkit installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
and [Tailscale Linux installation guide](https://tailscale.com/docs/install/linux). Do not modify an existing Python,
ComfyUI or model environment to prepare this container. Configuring Docker or restarting its daemon can affect other
containers, so schedule those host operations with the host owner.

After installing the toolkit, the operator configures Docker with `sudo nvidia-ctk runtime configure --runtime=docker`
and restarts Docker during the agreed maintenance window. Join the host with `sudo tailscale up`; keep Tailscale state
and credentials on the host. Tailnet policy should allow the cloud identity to reach only the chosen Jetson worker
port. The container uses host networking and needs no `/dev/net/tun`, Tailscale token or public cloud firewall ingress.
GPU access uses the [Compose device reservation](https://docs.docker.com/compose/how-tos/gpu-support/) and
[`compute,utility,video` driver capabilities](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html).

Operator checks, before deployment:

```bash
nvidia-smi
docker version
docker compose version
tailscale status
tailscale ping JETSON_TAILNET_NAME
docker run --rm --gpus all nvidia/cuda:12.8.1-runtime-ubuntu22.04 nvidia-smi
```

Read-only H100 inspection on 2026-10-27 found Ubuntu 22.04 x86_64, driver 580.178.04, toolkit 12.9, and no Docker or
Tailscale. It lacked `libnvcuvid`/`libnvidia-encode`; host FFmpeg 4.4 lacked `fps_mode`. These facts are prerequisites to
resolve during a later rollout, not completed setup. The software decoder needs neither NVDEC nor NVENC. Future
hardware decode requires matching host video-driver libraries and measured decoder validation; `video` capability
alone cannot create absent libraries or hardware. `preflight --runtime` reports NVDEC library availability separately.

## Edge pairing and credentials

Use a separate pairing folder and test ports first. The production edge is model-free and needs its existing
GStreamer camera stack, numpy/OpenCV and `openssl`, not torch or downloaded weights. Keep the existing local service
available for rollback; do not start a second process on its camera/ports without an agreed switchover.

On the Jetson, generate a dedicated worker credential once. Do not reuse a viewer token:

```bash
install -d -m 700 "$HOME/.config/holomed/cloud-link"
python3 - <<'PY'
import os, pathlib, secrets
path = pathlib.Path.home() / '.config/holomed/cloud-link/worker_token'
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, 'w') as f:
    f.write(secrets.token_hex(32) + '\n')
PY
python3 -m offload.edge --source none \
  --viewer-host orin.example --viewer-port 8870 \
  --worker-host orin.example --worker-port 8871 \
  --worker-token-file "$HOME/.config/holomed/cloud-link/worker_token" \
  --folder "$HOME/.config/holomed/cloud-link" --max-viewers 8
```

The `--source none` launch creates the TLS certificate and allows pairing without taking a camera. In another terminal,
obtain the **complete** certificate fingerprint over trusted SSH/local access:

```bash
openssl x509 -in "$HOME/.config/holomed/cloud-link/link_cert.pem" -noout -fingerprint -sha256
```

Transfer the token over trusted SSH/SCP into a protected temporary location on the cloud host, then install it as
`/etc/holomed/worker_token`, owned by UID/GID 10001 and mode 0600. Remove the temporary copy. The edge retains its own
mode-0600 copy. Transfer the fingerprint out of band into the cloud config; do not discover/trust it from an unauthenticated
cloud connection. The worker checks the full pin **before sending any token**. Colons and case are accepted in the pin.
Never copy the Jetson's TLS private key or viewer credentials to the cloud. Certificate regeneration requires a trusted
pin update. Rotate the worker token on both hosts, then restart the worker when revoking worker access.

## Build or pull, then run

Build context is the repository root. Initialize the exact pinned submodule, never `--remote`:

```bash
git submodule update --init --recursive colsr/CoLSR
git submodule status colsr/CoLSR
docker build --platform linux/amd64 -f deploy/cloud/Dockerfile -t holomed-cloud:local .
```

No models or credentials are included in the image. `.dockerignore` excludes weights, data, outputs, private keys,
local environment files and caches; the immutable manifests, head configs and small PCA assets remain in the image.
The process runs as UID/GID 10001 with a read-only image, writable `/data`, bounded temporary space and dropped
capabilities. Host-owned bind mounts must already exist:

```bash
sudo install -d -o 10001 -g 10001 -m 750 /srv/holomed-cloud/data
sudo install -d -o root -g 10001 -m 750 /etc/holomed
# Install the transferred worker_token here with owner 10001:10001 and mode 0600.
```

Create `/etc/holomed/cloud.env` (0600). It contains configuration and a path to the secret, not its contents:

```dotenv
HOLOMED_IMAGE=holomed-cloud:local
HOLOMED_EDGE=orin.example:8871
HOLOMED_FINGERPRINT=REPLACE_WITH_FULL_64_HEX_SHA256_FROM_TRUSTED_EDGE
HOLOMED_TOKEN_PATH=/etc/holomed/worker_token
HOLOMED_DATA_DIR=/srv/holomed-cloud/data
HOLOMED_WORKER_ID=gcp-h100
HOLOMED_THREADS=4
```

Change worker ID for the Blackwell host. To use another numeric UID/GID, set `HOLOMED_UID` and `HOLOMED_GID`, rebuild
with matching build arguments, and give the data/token files matching ownership. For a prebuilt image, retain its default
10001 identity unless you have validated the alternative identity's filesystem access.

From the repository root, after build:

```bash
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml config --quiet
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml run --rm worker --help
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml run --rm worker preflight --config --runtime
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml up -d --no-build
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml logs --tail 100 -f worker
```

First production launch calls `tools/fetch_models.py --bundle --dest /data`. The existing installer verifies the versioned
HTTPS archive's immutable size/hash and every member's SHA256 before writing a receipt. Later starts verify the receipt
and file stats and reuse installed models; changed files trigger re-verification/repair. Interrupted installs can be
retried. Keep this persistent mount when replacing the container. Internet access to the public model archive is needed
for initial setup/repair, not AWS credentials. A prefilled, verified volume can run offline. Provision capacity for the
archive, expanded models and temporary extraction (at least 10 GiB free). Startup will take longer than the health grace
period on a slow first download; health stays unknown/unhealthy until a worker heartbeat arrives.

For registry distribution, an operator may later tag/push `holomed-cloud:local` to their actual registry. No such image
is published by this change. On another host set `HOLOMED_IMAGE=REGISTRY/IMAGE@sha256:ACTUAL_DIGEST`, then:

```bash
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml pull
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml up -d --no-build
```

## Observe readiness and test the link

`preflight` flags are independent. `--config` checks pin syntax, token permissions and endpoint without connecting;
`--runtime` imports torch, ORT, PyAV and CUDA ops, checks software codecs and performs one tiny CUDA allocation;
`--models` checks the existing verified bundle receipt, without downloads; `--health` reads the worker's atomic status
file. A runtime probe alone does not establish that a real ORT model session can run on the GPU.

```bash
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml exec worker \
  python deploy/cloud/preflight.py --models --health
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml ps
```

The heartbeat at `/run/holomed/status.json` distinguishes fresh process activity, authenticated link connectivity and
requested model readiness. A receipt older than 15 seconds cannot be healthy. Running mode needs all three; deliberately
paused/off mode may be healthy with `models.ready=false`. No heartbeat, an unavailable model, or a disconnected worker
never becomes healthy solely because Python is running. The edge's state distinguishes selected models from loaded
models and continues video while inference is unavailable. Health failure does not itself restart the container;
the worker retries transport with capped backoff, and process exit is covered by `restart: unless-stopped`.

For a short model-free transport check, start a **separate** edge `--synthetic --duration 20` on test ports, then:

```bash
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml run --rm worker --synthetic --duration 10
```

`--synthetic` explicitly bypasses model bootstrap and CUDA preflight and emits identified empty synthetic results.
It cannot validate real model accuracy or CUDA readiness. The image can decode synthetic video using PyAV; the edge
generates it using its local FFmpeg/libx264. A second worker on the same gateway is rejected; stop the regular worker
before this probe or use a separate edge/token/ports/config. Never run synthetic inference on production viewer ports.

## Camera and viewers

After the test link passes, restart the edge with `--source cam102` or `--source cam129` (or switch source from a paired
viewer). Pair the existing Qt tablet client or its Mac desktop build with the **viewer** host/port and on-edge pairing
code. Each viewer has its own viewer credential; all see the same selected camera and global controls. Default capacity
is eight (`--max-viewers`). No per-viewer model or camera connection is created. Viewer credentials cannot submit cloud
results through the dedicated worker endpoint. The existing MediaMTX RTSP relay remains available separately.

Reconnect, source restart and config changes invalidate old identities, clear queued inference/history, and recover at
a keyframe. Results must match edge-published sequence/timestamp provenance. A slow worker/viewer is disconnected or
resumes at a keyframe; it cannot build an unlimited backlog. Stale/disconnected inference clears counts/overlays while
local video continues. Default result freshness is 10 seconds (`--stale-after`). The edge records raw compressed video
and accepted JSONL labels and handles snapshots. Burned-in offload recording may explicitly report unsupported; existing
local inference recording remains available. Multiple independent cameras use separate edge processes, ports, tokens
and pairing folders. Lower resolution inputs are resized to the unchanged 1080p inference input; assess their accuracy
separately before adopting them.

## Rollback and remaining acceptance checks

Stop only this Compose project with `docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml down`.
Keep `/srv/holomed-cloud/data`, token and pairing folder. To revert a cloud image, restore the previous recorded digest
in `HOLOMED_IMAGE`, pull it, and run `up -d --no-build`. Stop the offload edge before restoring the previous Jetson
service on shared camera/ports; use the existing [Jetson rollback instructions](../../tablet/jetson/README.md).
This development iteration does not replace any live Jetson service or change ComfyUI.

Completed development checks are lightweight static/config/shell/unit and model-bundle tests only. The following remain
operator acceptance work, **not run by this implementation**:

- Build the actual image, run `pip check`, inspect image history/context for secrets and retain digest/dependency inventory.
- Run GPU preflight on H100 and RTX PRO 6000 Blackwell; verify the extension imports and executes on each architecture.
- Load actual requested models through CUDA ORT/torch, verify fp32/TF32 settings, model errors, and compare counts/masks
  with the existing reference; do not infer accuracy from CUDA import success.
- Validate real H.264/HEVC camera decode/provenance, camera/config switching during inference, transport interruption,
  second-worker rejection, slow viewer recovery and stale overlay clearing with multiple real viewers.
- Confirm wrong certificate pin fails before credentials are sent, rotated token rejection, host tailnet access controls,
  persistent model reuse after container replacement, and the documented rollback.
