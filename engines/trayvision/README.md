# TrayVision engine box (Thor)

Sean's tray counter (SAM 3 → islands → DINOv3 namer → YOLO flip → CoLSR h229a hinge count), unmodified in `vendor/`,
behind `server.py` (`holomed-engine/1` on loopback: `GET /models`, `GET /health`, `POST /infer` raw BGR). The image also
carries our worker code (`offload/`, `mac/`, `colsr/`, `tools/`) so the worker process can be added next. No weights inside.

**Build** (on the Mac, from a commit; builds on the Thor as `holomed-tvbox:<sha>` + `:v1`):

    engines/trayvision/build_on_thor.sh

It ships `git archive HEAD` + the pinned CoLSR submodule to `~/holomed/build/tvbox/<sha>/`, runs `stage_venvs.py`
(hard-linked copy of the Thor's verified `~/holomed/venv_app` + `venv_hf`; identical files stored once) and
`docker build --build-context venvs=~/holomed/build/tvbox-venvs`. The venvs sit at their original absolute paths
in the image; the apt `python3-*` list in the Dockerfile matches what they import from the host (`--system-site-packages`).

**Run** (on the Thor):

    mkdir -p ~/holomed/state/tvbox && cd ~/holomed/build/tvbox/<sha>/engines/trayvision
    docker compose up -d && docker compose ps          # healthy once warm-up is done (~1 min)

Mounts (read-only): `~/holomed/models/sean` → `/models/sean`, `~/holomed/deployment/colsr/{weights,CoLSR/checkpoints}`
→ `/models/colsr/...`, `~/holomed/testdata` → `/models/testdata`. Writable: `~/holomed/state/tvbox` → `/state`
(frame run dir + `live_loop.log`). `vendor/eval/heads/weights` is a symlink to `/models/sean` (the DINOv3 namer finds it there).

**Verify**:

    curl -s 127.0.0.1:8782/health; curl -s 127.0.0.1:8782/models
    TV_ENGINE_URL=http://127.0.0.1:8782 ~/holomed/venv_app/bin/python replay.py 12   # vs Sean's logged counts
    docker exec tvbox-engine sh -c 'grep -l MultiScaleDeformableAttention /proc/[0-9]*/maps'   # hinge kernel loaded

    docker exec -i tvbox-engine /home/holomedx/holomed/venv_app/bin/python - < verify_box.py      # GPU, NV GStreamer, ORT, kernel

2026-11-09, `holomed-tvbox:2046724` (4.08 GB compressed): replay 12/12 frames + 48/48 islands identical to Sean's logs;
3.9–4.1 s/frame client wall, same as native (SAM 3 0.9 s, namer 0.33 s, landmarks + hinge + crops 2.3 s); kernel mapped in
hinge_server, max |kernel − reference| 1.8e-6; `nvv4l2decoder`/`nvvidconv`/`nvv4l2h265enc` visible as uid 1000; ORT on CUDA EP.

Port 8782 is the side-by-side test port; the native `tv-engine` service keeps 8781. Every path is an env var (`TV_*`, see
`server.py`), so the same image can run with other mounts or ports.
