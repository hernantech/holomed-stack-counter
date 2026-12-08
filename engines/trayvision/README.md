# TrayVision engine box (Thor)

Sean's tray counter (SAM 3 → islands → DINOv3 namer → YOLO flip → CoLSR h229a hinge count), unmodified in `vendor/`,
behind `server.py` (`holomed-engine/1` on loopback: `GET /models`, `GET /health`, `POST /infer` raw BGR; the `/models`
row also declares Sean's read policy `counting.vote` + `scene.polygon` for the harness vote). No weights in the image.

**Build** (on the Mac, from a commit): `engines/trayvision/build_on_thor.sh` → `holomed-tvbox:<sha>` + `:v1` on the Thor.
It ships `git archive HEAD` + the pinned CoLSR submodule to `~/holomed/build/tvbox/<sha>/`, hard-link-stages the Thor's
verified `~/holomed/venv_app` + `venv_hf` (`stage_venvs.py`; identical files stored once) and builds with
`--build-context venvs=...`. The apt `python3-*` list matches what the native engine loads from the host's dist-packages.

**Before building**, fetch the vendored namer model `vendor/eval/app/namer_model_h219.npz`, which is not in git:
`python3 tools/fetch_models.py --only tv_namer_h219` (a team AWS key, see the top-level README). `build_on_thor.sh` and
`build_on_h100.sh` ship it with the `git archive`; before shipping they run `bash tools/moved_files.sh --check pool tv`,
which stops with the fetch commands if a file is missing. The engine's own weights
are never in the image: they are mounted at run time (below).

**Image layout**
- `/opt/engine/run_engine.sh`: default CMD; starts the engine on `${TV_ENGINE_BIND:-127.0.0.1}:${TV_ENGINE_PORT:-8781}`.
- `/opt/holomed/app` (WORKDIR) = repo root: `offload/ mac/ colsr/ tools/ deploy/ models.json engines/trayvision/`;
  `python -m offload.worker` runs from here with `/home/holomedx/holomed/venv_app/bin/python` (PyAV, cv2, numpy).
- `/home/holomedx/holomed/venv_app` (server, hinge, CoLSR kernel) and `venv_hf` (live_loop, DINOv3), at the native paths.
- User `holomedx` 1000:1000. Writable: `/state` (`TV_RUN=/state/run`, `TV_LOG=/state/live_loop.log`), `/run/holomed`.
- Mounts (ro): `/models/sean` (Sean's models), `/models/colsr/weights` + `/models/colsr/CoLSR/checkpoints` (CoLSR
  weights, BERT), `/models/testdata/frame_live.png` (warm-up). Every path is a `TV_*` env var (Dockerfile, `server.py`).

**Run** (on the Thor; 8782 because the native `tv-engine` service keeps 8781 on the host network):

    mkdir -p ~/holomed/state/tvbox && cd ~/holomed/build/tvbox/<sha>/engines/trayvision
    docker compose up -d && docker compose ps          # healthy after the ~30 s warm-up

**Verify**:

    curl -s 127.0.0.1:8782/health; curl -s 127.0.0.1:8782/models
    TV_ENGINE_URL=http://127.0.0.1:8782 ~/holomed/venv_app/bin/python replay.py 12   # vs Sean's logged counts
    docker exec tvbox-engine sh -c 'grep -l MultiScaleDeformableAttention /proc/[0-9]*/maps'   # hinge kernel loaded
    docker exec -i tvbox-engine /home/holomedx/holomed/venv_app/bin/python - < verify_box.py      # GPU, NV GStreamer, ORT, kernel

2026-11-09, `holomed-tvbox:4b528a0` (4.08 GB compressed): crash test (kill -9 live_loop) → watchdog exit 3, Docker restart,
ready again in 29 s; `replay.py 12` 12/12 frames + 48/48 islands and `replay.py gated`
14/14 reads + 194/194 islands identical to Sean's logs;
3.8–4.1 s/frame, same as native (SAM 3 0.9 s, namer 0.33 s, landmarks + hinge + crops 2.3 s); kernel mapped in
hinge_server, max |kernel − reference| 1.8e-6; NV GStreamer elements visible as uid 1000; ORT on CUDA EP;
`/models`, `/health`, `/infer` pass `offload/engines.py` validators (branch engine-contract-v1).

## H100 / amd64

The amd64 image builds both Python 3.12 environments from the captured Thor pins
in `requirements/`, compiles CoLSR for sm_90 with `deploy/cloud/build_colsr.py`,
and runs the same `server.py` and unmodified vendor code. `startup_amd64.py`
requires a working CUDA extension before starting the adapter; `/health` adds
`colsr_kernel` including whether the hinge subprocess has mapped that extension.
No model weights are included in the image.

Build from a clean commit (set `COLSR_REPO` if this worktree has no submodule):

```sh
COLSR_REPO=/path/to/initialized/CoLSR engines/trayvision/build_on_h100.sh
```

On H100, stage hash-verified weights under `/data/holomed/models/sean`, including
`colsr/weights/colsr_released_model_only.pth` and `colsr/CoLSR/checkpoints/bert-base-uncased/`.
Put a recorded 1080p frame at `/data/holomed/tvbox-amd64/testdata/frame_live.png`,
and the selected recorded `counts/` and `count_frames/` under `tvbox-amd64/replay/`.
Create `tvbox-amd64/state` owned by uid/gid 1000. Run the committed compose file:

```sh
TVBOX_IMAGE=holomed-tvbox-amd64:<commit> sudo -E docker compose -f engines/trayvision/compose.amd64.yaml up -d
```

This uses host networking with the API bound only to `127.0.0.1:8781`, read-only
root and model mounts, dropped capabilities, and no-new-privileges. It does not
start or modify the cloud worker.

### A second instance beside the first (2026-11-17)

The H100 runs two instances of the same model, so that both stay on the worker's menu:

| | First | Second |
|---|---|---|
| Menu id | `engine_trayvision_tv_h229a` | `engine_trayvision1117_tv_h229a` |
| Engine name, version | `trayvision`, `tv_20261109` | `trayvision1117`, `tv_20261117` |
| Port, container | 8781, `tvbox-engine-amd64` | 8782, `tvbox-engine-amd64-1117` |
| Tray window | `tray_polygon.json` (5x camera, 2026-11-09) | `tray_polygon_full_frame.json` (Sean's `full_frame_polygon.json`: no tray filter) |
| State folder | `/data/holomed/tvbox-amd64/state` | `/data/holomed/tvbox-amd64/state-1117` |

`compose.amd64.yaml` takes all of this from the environment (the comment at its top has the full line); the defaults
are the first instance. The worker needs `trayvision1117=http://127.0.0.1:8782` in `HOLOMED_ENGINES`, and code that
gives every `trayvision*` engine the "Tray total" wording (`offload/display.py`).

`Dockerfile.amd64.refresh` puts the adapter and the vendored tree of a commit on top of an existing engine image
(`--build-arg TVBOX_BASE=holomed-tvbox-amd64:<commit>`), reusing its environments and compiled kernel. At build time
it checks the vendored checksums and that a thin mask fragment still gives a valid outline.

**Outlines.** `server.py` `polygons()` only sends outlines the engine contract accepts: 3 to 4096 points each, at most
256 per instance. A thin fragment that `cv2.approxPolyDP` would reduce to a line keeps its own contour. Before
2026-11-17 such a fragment was sent as a 2-point polygon and the worker rejected the whole answer
(`tests/test_trayvision_polygons.py`).

**Parity, 2026-11-17.** With Sean's own tray window, eight frames his app had just counted on the Jetson (app 0.5.1)
gave the same totals, the same count for each of 84 instrument groups and the same names through `replay.py` on the
H100. On 2026-11-12 an older set gave 7 of 12 frames; the difference between the two dates was not investigated.

### Acceptance on the H100 (measured 2026-11-12, image `holomed-tvbox-amd64:8e312f43e0a7`)

Container hardened as above (read-only root, `cap_drop: [ALL]`, no-new-privileges, user 1000).
Startup logs `CoLSR CUDA kernel required and verified` (sm_90, CUDA test passed); `/health`
ready (warm-up frame 21.7 s) with `colsr_kernel.loaded: true`.

Replay: Sean's recorded frames and count JSONs, copied byte-identical from the Thor, sent to the
H100 engine with `replay.py` (run inside the container, `TV_REPLAY_RUNS=/replay`). The Thor engine
reproduces both sets fully (per the task handover); the H100 engine does **not**, but it is deterministic: a second
`replay.py 12` gave exactly the same numbers. Alex accepted the difference as close enough on
2026-11-12; nothing was tuned and no cause was isolated.

| Set | Frames identical | Islands identical (count) | Namer classes identical |
|---|---|---|---|
| `replay.py 12` | 7 / 12 | 67 / 72 | 12 / 12 |
| `replay.py gated` | 11 / 14 | 191 / 194 | 13 / 14 |

Every differing island (island = 0-based position in the frame's orientation list; counts are
hinge boxes per island; each frame's `final` is the sum):

| Frame | Island | Sean | H100 | Frame final (Sean / H100) |
|---|---|---|---|---|
| `chk_1794242345030_cam102` | 2 | 23 | 24 | 45 / 46 |
| `chk_1794242352810_cam102` | 0 | 14 | 13 | 46 / 45 |
| `chk_1794242376215_cam102` | 2 | 23 | 22 | 44 / 43 |
| `chk_1794242384232_cam102` | 2 | 21 | 20 | 42 / 41 |
| `chk_1794242602600_cam102` | 1 | 4 | 5 | 45 / 46 |
| `live_1794251695481_cam102` (gated) | 4 | 25 | 26 | 36 / 37 |
| `chk_1794251729843_cam102` (gated) | 4 | 26 | 27 | 37 / 38 |
| `chk_1794251741857_cam102` (gated) | 4 | 26 | 25 | 37 / 36 |

One namer difference, also in `chk_1794251729843_cam102` island 8 (count 1 on both sides): Sean's
log has `suction` (p 0.3244, `scalpel_handle` 0.323, a near tie), the H100 engine returns
`scalpel_handle`. All other frames and islands match exactly, including every namer class.

`tools/engine_probe.py --frame` on a replay frame (45 on both sides) exits 0: catalog row enabled,
`/health` ready, record passes `P.validate_result`, per-island shown counts equal the engine's
count values.

Time and memory (H100 80 GB, shared with the cloud worker and comfyui): per frame HTTP round trip
from `replay.py` (engine wall time included) is median 1.9 s (1.9 to 2.1 s, 24 frames in two runs)
for the `replay 12` set and median 2.3 s (2.2 to 2.6 s) for the gated set, which has more islands.
Engine-side breakdown for one frame (ms): sam3 436, counter 208, namer 231, landmarks+hinge+crops
829, engine wall 1782. GPU memory used by the engine: live_loop 18716 MiB + hinge server
3448 MiB + startup/CUDA 612 MiB = 22776 MiB (card total 28172 MiB used, of which 5379 MiB was
other tenants before the engine started). The engine uses under 1% CPU when idle and 7.4 GiB RAM.

Environment differences from the Thor (aarch64) are listed in `requirements/README.md`
(ONNX Runtime 1.24.1 instead of 1.24.0, Ubuntu patch releases of three apt packages, CoLSR
compiled for sm_90); none of them was tested as the cause of the replay differences.
