# TrayVision engine box (Thor)

Sean's tray counter (SAM 3 → islands → DINOv3 namer → YOLO flip → CoLSR h229a hinge count), unmodified in `vendor/`,
behind `server.py` (`holomed-engine/1` on loopback: `GET /models`, `GET /health`, `POST /infer` raw BGR; the `/models`
row also declares Sean's read policy `counting.vote` + `scene.polygon` for the harness vote). No weights in the image.

**Build** (on the Mac, from a commit): `engines/trayvision/build_on_thor.sh` → `holomed-tvbox:<sha>` + `:v1` on the Thor.
It ships `git archive HEAD` + the pinned CoLSR submodule to `~/holomed/build/tvbox/<sha>/`, hard-link-stages the Thor's
verified `~/holomed/venv_app` + `venv_hf` (`stage_venvs.py`; identical files stored once) and builds with
`--build-context venvs=...`. The apt `python3-*` list matches what the native engine loads from the host's dist-packages.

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
start or modify the cloud worker. Acceptance results will be recorded after the
H100 build, both replay suites, and the protocol probe finish.
