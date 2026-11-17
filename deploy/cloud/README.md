# Cloud inference worker

Run the cloud worker on **Linux amd64, GCP H100 or RTX PRO 6000 Blackwell**. The Jetson owns cameras and recordings.
This container connects outward to the Jetson over the host's Tailscale interface and returns metadata. An optional
paired viewer listener relays the uploaded compressed video, with separate cloud pairing credentials and persistent
storage. It defaults off; when enabled, bind explicitly to loopback or the cloud host's Tailscale IPv4 address.
The cloud does no video encoding and Compose publishes no ports. Jetson ARM/JetPack deployment is separate.

The worker decodes complete H.264/HEVC access units in software with PyAV. The legacy inference path resizes BGR frames to
1920×1080 with `INTER_AREA`; SAM and campaign recipes receive the original decoded pixels. Legacy inference remains
fp32, TF32 disabled, with the existing counting/tracking math.
It isolates decoder and inference history per feed, serializes inference fairly, and keeps only the newest pending
frame per inference-enabled feed. Video-only feeds relay compressed bytes without loading inference models.

**Current H100 deployment (2026-11-02):** application `5c17809` (image `holomed-cloud:5c178095a2af-campaign`) is healthy and connected, with 19 enabled model choices: the 17 below plus `campaign_k1_mp1` (MP1 seven-family classifier) and `campaign_segcls_count_pbmap` (H_PB + PB-MAP image count, the only campaign recipe with `counter_supported`). See the [adapters rollout record](campaign-adapters-rollout-2026-11-02.md). Rolled out on the Flex-start clone `holomed-h100-use4a`; repeat it on `h100x1-flex-euw3a` with the same identities.

**Previous (2026-10-29):** application `ac25d48` was healthy and connected, with 17 enabled model choices.
Ten campaign recipes run through the isolated loopback CUDA service using existing checkpoints. Their source qualification
remains failed/pending; availability is explicitly experimental. They require native 3840×2160 input and bypass legacy
counting. See the [rollout and rollback record](campaign-rollout-2026-10-29.md) and
[client selection/rebuild guide](../../docs/cloud-client-guide.md#experimental-campaign-recipes).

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
alongside the source commit. Images are not published to a registry by this change; the dated rollout records identify
the exact locally built images and bounded GPU checks that have actually passed.

For the separately installed SAM3.1 backend, see [the optional SAM3.1 image and checkpoint recipe](SAM31.md).
It derives from the existing image, verifies all added wheel hashes, and preserves the validated base dependencies.

The needle counter model runs as its own engine container beside this worker (`HOLOMED_ENGINES` entry
`needlebox=http://127.0.0.1:8785`). Its image, weights and checks are in
[engines/needlebox/README.md](../../engines/needlebox/README.md); `engines/needlebox/rollout_cloud.sh` builds it on this
host, swaps it in for the engine on port 8785, moves the worker to matching code and can roll both back.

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
port. If cloud viewers are enabled, also allow authorized viewer identities to reach the cloud viewer port.
The container uses host networking and needs no `/dev/net/tun`, Tailscale token or public cloud firewall ingress.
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

The initial H100 inspection on 2026-10-27 found Ubuntu 22.04 x86_64, driver 580.178.04 and toolkit 12.9 before Docker
and Tailscale were installed for the subsequent live deployment. It lacked `libnvcuvid`/`libnvidia-encode`; host FFmpeg 4.4
lacked `fps_mode`. The software decoder needs neither NVDEC nor NVENC. Future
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
# Optional remote viewers (0 disables; default). Use the CLOUD host's actual Tailscale IP:
HOLOMED_VIEWERS=0
HOLOMED_VIEWER_HOST=127.0.0.1
HOLOMED_MAX_VIEWERS=8
# Operator notes log (optional override; a path INSIDE the container, so under /data to stay persistent):
# default /data/notes, i.e. $HOLOMED_DATA_DIR/notes/notes.jsonl on the host.
# HOLOMED_NOTES_DIR=/data/notes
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
file. Configuration also rejects wildcard/LAN viewer listeners and invalid viewer limits. A runtime probe alone does
not establish that a real ORT model session can run on the GPU.

```bash
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml exec worker \
  python deploy/cloud/preflight.py --models --health
docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml ps
```

The heartbeat at `/run/holomed/status.json` distinguishes fresh process activity, authenticated link connectivity and
requested model readiness, including a `feeds` map. A receipt older than 15 seconds cannot be healthy. Every requested
inference feed must be ready or intentionally paused/off without errors; a later healthy feed cannot conceal another
feed's failure. Video-only policy is healthy with a live link and valid nonempty feed descriptors, without claiming
models ready. Source/runtime errors also fail health on preview feeds. No heartbeat, an unavailable model, or a disconnected worker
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

## Three-feed portal, forwarding and inference

The original `python -m offload.edge --source cam102` / `cam129` single-stream entrypoint remains available.
For simultaneous RealSense, PTZ 5x and PTZ 20x use the advanced portal on the Jetson:

```bash
python3 -m offload.portal \
  --worker-host orin.example --worker-port 8871 \
  --worker-token-file "$HOME/.config/holomed/cloud-link/worker_token" \
  --folder "$HOME/.config/holomed/cloud-link" \
  --viewer-host orin.example --viewer-port 8870 --max-viewers 8 \
  --camera-url realsense=realsense://SERIAL --realsense-size 1280x720 --realsense-fps 15 \
  --mode priority --priority-feed ptz5x --primary-profile native --preview-profile 480p
```

Use `--camera-url realsense=rtsp://HOST/PATH` for an existing RealSense RTSP publisher instead of USB;
`--camera-url ptz5x=rtsp://HOST/PATH` and `ptz20x=...` override the existing PTZ sources. Keep camera credentials in
protected local configuration, outside copied command logs. Canonical IDs are `realsense`, `ptz5x`, `ptz20x`;
`cam102` / `cam129` are accepted camera aliases. RealSense is unavailable until configured. Native resolution is the
actual camera profile: a USB 1280×720 source stays 720p.

Circle mode (the 20x camera centres on a region the operator circles and zooms in; Back or an automatic return goes
home) needs no new worker flag or environment variable here: the Thor side is `--ptz` in `deploy/thor/README.md`, the
tablet contract is in `docs/display.md`. The worker decodes the 20x feed small for the servo only when it is not an
inference feed (PyAV, in the image).

| Mode | Forwarded video | Default inference |
|---|---|---|
| `single` | Priority feed only, primary quality | Priority feed |
| `priority` | Priority at primary quality; others at preview quality | Priority feed |
| `all` | All three at primary quality | All three |

An explicit inference selection can include any forwarded subset, including none. The CLI accepts repeatable
`--infer-feed FEED`; paired clients can choose an empty subset with all inference switches off. Changing mode or priority
without an explicit inference subset restores that preset's default inference selection. Per-feed power, model, display,
recording and snapshot controls target the viewer's selected feed; unsupported operations return errors.

| Uplink profile | Maximum dimensions | Sample rate | Target bitrate |
|---|---|---|---|
| `native` | Actual source, unchanged compressed AUs | Source | Source; no cap promised |
| `1080p` | 1920×1080 | 12 fps | 3 Mbps |
| `720p` | 1280×720 | 10 fps | 1.5 Mbps |
| `480p` | 854×480 | 8 fps | 800 kbps |

Primary choices are native/1080p/720p; preview choices are 720p/480p. Reduced profiles preserve aspect ratio and even
dimensions, never upscale. These are encoder targets rather than guaranteed network bandwidth ceilings. Native local
viewers retain source video while cloud viewers receive the configured uplink rendition. A local viewer that states decode
limits below a feed's native video (`decode` in its hello; the Android tablet app) gets a 1080p H.264 copy of that feed
instead: 20 fps, 4 Mbit/s, encoded on the AGX from its decoded frames only while such a viewer watches, shown as
`local_reduced` in the feed's portal state. The cloud relay does the same for its remote viewers
(`offload/viewer_rendition.py`): it decodes the relayed native AUs and re-encodes them with libx264 (about 1.5 cores on the
H100 host for a 4K HEVC feed), shown as `reduced` in the feed's state. The native stream and the uplink do not change. Source and forwarded dimensions,
fps, profile and errors are reported separately. Legacy inference resizes reduced inputs to existing 1080p coordinates;
assess their accuracy separately. Native-4K campaign recipes reject reduced inputs. Encoder failure appears as a
pending/error or failed feed, never an applied quality claim.

## Local and cloud viewers

Pair the existing Qt tablet client or its Mac desktop build with either the Jetson viewer host/port or the optional cloud
viewer host/port. Each host has its own pairing code, certificate and viewer tokens. Viewer tokens cannot submit results
on the worker endpoint. The portal controls appear only for portal-capable server state; legacy servers retain their UI.

Each viewer chooses **View feed** independently. Changing this choice never changes another viewer, forwarding policy
or inference policy. Forwarding, priority, quality and inference controls apply globally; the UI shows applied selections,
pending changes and errors. `single` mode does not upload unselected feeds merely because someone focuses them.
**One uploaded copy per forwarded feed** reaches the cloud and fans out there; extra remote viewers do not add Jetson
uploads. There is one selected video stream per viewer connection, with a fresh decoder/keyframe and cleared overlays on
switch. No simultaneous three-tile decoder is required. The existing MediaMTX RTSP relay remains available separately.

To enable cloud viewers, set `HOLOMED_VIEWERS=8770` and `HOLOMED_VIEWER_HOST=CLOUD_TAILSCALE_IPV4` in `cloud.env`,
then recreate the worker. Use `127.0.0.1` for loopback-only access. Wildcard addresses are rejected. The entrypoint passes
`--viewers PORT --viewer-host IP --viewer-folder /data/viewers --max-viewers N`; `/data/viewers` persists on the existing
writable `/data` bind mount. The image includes `openssl` for first-use viewer TLS creation. Keep this folder private
(mode 0700) and retain it across container replacement so paired clients keep trusting the same certificate.
Read the pairing code from worker startup logs; verify the complete cloud certificate fingerprint over trusted host access:

```bash
openssl x509 -in /srv/holomed-cloud/data/viewers/link_cert.pem -noout -fingerprint -sha256
```

**Operator notes and ink** (tablets paired to the cloud viewer only; contract in `docs/display.md` (e), (f)). The worker
keeps an append-only log of every note and drawing, and a JPEG still for every drawing, under the data volume it already
mounts, so no setting is needed: inside the container `/data/notes/notes.jsonl` (rotated to `notes.jsonl.1`..`.19`,
10 MB each) and `/data/notes/ink/*.jpg` (trimmed to 2 GB), on the host

```
$HOLOMED_DATA_DIR/notes/notes.jsonl      e.g. /srv/holomed-cloud/data/notes/notes.jsonl
$HOLOMED_DATA_DIR/notes/ink/
```

It is the permanent record: copy `$HOLOMED_DATA_DIR/notes/` off the host before replacing the VM (the data volume does not
survive a clone that does not copy it). `HOLOMED_NOTES_DIR` in `cloud.env` moves it (a path inside the container, so under
`/data` to stay on the volume; `compose.yaml` passes it through, empty means the default). The directory is created by the
worker (owner 10001); if it cannot be created, notes and ink are off and the worker log names the error.

Cloud viewer pairing is independent of the dedicated cloud-to-edge token/pin. Do not copy edge TLS private keys into the
cloud pairing folder. The service is still outbound-only when viewers are disabled (default).

Reconnect, source restart and config changes invalidate affected feed identities and histories and recover at a keyframe.
Results match original edge-published sequence/timestamp provenance even when a reduced profile samples source frames.
A slow worker/viewer is disconnected or resumes at a keyframe; it cannot build an unlimited backlog or stall another
viewer. Stale/disconnected inference clears counts/overlays. Default result freshness is 10 seconds (`--stale-after`),
measured from the captured frame rather than inference completion, including a configured nondefault window. Cloud
viewers display only results acknowledged as accepted by the edge, conservatively charging the result round trip against
the edge's remaining freshness budget. Long inference or network delay can therefore suppress a remote overlay earlier
than a local one. Update both edge and worker for remote counts: an older edge without result acknowledgments still
relays video but cannot authorize cloud count overlays. Legacy workers continue to work with the updated edge.
The edge records raw compressed video and accepted JSONL labels and handles snapshots. Burned-in offload recording
may explicitly report unsupported; existing local inference recording remains available.

## Rollback and remaining acceptance checks

Stop only this Compose project with `docker compose --env-file /etc/holomed/cloud.env -f deploy/cloud/compose.yaml down`.
Keep `/srv/holomed-cloud/data`, token and pairing folder. To revert a cloud image, restore the previous recorded digest
in `HOLOMED_IMAGE`, pull it, and run `up -d --no-build`. Stop the offload edge before restoring the previous Jetson
service on shared camera/ports; use the existing [Jetson rollback instructions](../../tablet/jetson/README.md).
The 2026-10-29 campaign rollout changes only the H100 worker and isolated runtime; AGX and ComfyUI remain unchanged.

Initial development checks covered static/config/shell/unit and model-bundle behavior, including tiny model-free
TLS transport/viewer fixtures. Subsequent image builds, actual CUDA checks and live rollouts are recorded in
[SAM rollout](sam31-rollout-2026-10-27.md) and [campaign rollout](campaign-rollout-2026-10-29.md).
Those bounded checks do not constitute full hardware/network/accuracy qualification. For a new host or a broader
acceptance campaign, validate the following separately:

- Build the actual image, run `pip check`, inspect image history/context for secrets and retain digest/dependency inventory.
- Run GPU preflight on H100 and RTX PRO 6000 Blackwell; verify the extension imports and executes on each architecture.
- Load actual requested models through CUDA ORT/torch, verify fp32/TF32 settings, model errors, and compare counts/masks
  with the existing reference; do not infer accuracy from CUDA import success.
- Validate real H.264/HEVC camera decode/provenance, camera/config switching during inference, transport interruption,
  second-worker rejection, slow viewer recovery and stale overlay clearing with multiple real viewers.
- Confirm wrong certificate pin fails before credentials are sent, rotated token rejection, host tailnet access controls,
  persistent model reuse after container replacement, and the documented rollback.
