# The box: engine-only worker + engine

The black box takes a video feed in and puts out the records the deployment app already accepts. It is an inference worker: our `offload.worker` in engine-only mode plus Sean's TrayVision engine, in one container. It dials the edge's worker port (pinned TLS + token, the same link the H100 worker uses), decodes the video, sends the newest frame to the engine on loopback, and returns `state`/`result` messages the edge validates and ACKs. Edge and clients are unchanged. Contract: `docs/engines.md`.

| File | What |
|---|---|
| `entrypoint.py` | stdlib supervisor: `preflight.py --config`, then engine (`$HOLOMED_BOX_ENGINE_CMD`, default `/opt/engine/run_engine.sh`) + `offload.worker`; forwards SIGTERM. An engine exit with status 3 (its live_loop child died) restarts the engine in place, worker link kept (at most 5 times in 10 minutes); any other exit of either child ends the box non-zero for the restart policy. `entrypoint.py preflight --health` = worker heartbeat (connected + feeds ready). |
| `Dockerfile` | worker layer on the engine image (`--build-arg ENGINE_IMAGE=holomed-tvbox:<sha>`). Reuses the engine's app venv (numpy, PyAV, OpenCV already there); installs nothing. |
| `compose.yaml` | Thor: `network_mode: host`, read-only root, `init`, `restart: unless-stopped`, token bind mount, the engine's model mounts. |
| `unboxed.sh` | the same two processes natively on the Thor next to the running engine (acceptance before the image). |
| `KNOWN_ISSUES.md` | what was verified on the Thor, and the two open follow-ups (video-vs-still parity, worker-link TLS drops). |

## Environment

Run time (same four as the cloud worker): `HOLOMED_EDGE` (portal worker listener, e.g. `127.0.0.1:8771` on the Thor), `HOLOMED_FINGERPRINT` (SHA256 of the portal's `link_cert.pem`), the token mounted at `/run/secrets/worker_token` (mode 0600), optional `HOLOMED_WORKER_ID`.

Baked: `HOLOMED_WORKER_MODE=engines` (menu = engine rows; no modelzoo/campaign/torch in the worker), `HOLOMED_ENGINE_DEFAULT_MODEL=engine_trayvision_tv_h229a` (an unmodified edge asks for `seg7_432`; the box serves the engine model and says so in `runtime.note`), `HOLOMED_STATUS_FILE=/run/holomed/status.json`. `HOLOMED_ENGINES` defaults to `trayvision=http://127.0.0.1:$TV_ENGINE_PORT` (8781).

Start order does not matter: while the engine starts or warms up, feeds stay ready with "engine unreachable"/"engine warming up" and counts start once it answers.

## The box, unboxed (Thor, before the image)

The native `tv-engine` service already serves `127.0.0.1:8781`; the script never starts or stops it. Use a recorded clip or a still clip, not a camera Sean's app is holding:

```sh
# on the Mac: ship this tree (a few MB) to the Thor; HOLOMED_THOR is the Thor's ssh target from the site config
git archive HEAD | ssh "$HOLOMED_THOR" 'mkdir -p ~/holomed/build/engine-contract && tar -x -C ~/holomed/build/engine-contract'
# on the Thor
cd ~/holomed/build/engine-contract && deploy/box/unboxed.sh ~/holomed/testdata/tray_still_1080p.mp4 120
grep -c '"accepted": true' ~/holomed/state/box-unboxed/box.log   # or watch the client
```

This bare `git archive` is enough for the engine-only worker. A real deploy goes through `deploy/thor/deploy.sh`, which also ships the files that are fetched rather than tracked (the pool assets and head configs, the TrayVision namer model) and stops with the fetch commands if they are missing.

To watch it in an unmodified Mac/tablet client, start it with `VIEWER_HOST=<the Thor's tailnet IP>` and pair the client to that portal (pairing code in `portal.log`). Each island shows its outline and count pill, refreshed about every 4 s.

## Container

```sh
docker build -f deploy/box/Dockerfile -t holomed-box:v1 --build-arg ENGINE_IMAGE=holomed-tvbox:v1 .
HOLOMED_EDGE=127.0.0.1:8771 HOLOMED_FINGERPRINT=<sha256> HOLOMED_TOKEN_PATH=/abs/worker_token \
  docker compose -f deploy/box/compose.yaml up -d
docker exec tvbox-box /home/holomedx/holomed/venv_app/bin/python /opt/holomed/deploy/box/entrypoint.py preflight --health
```

The engine image (`holomed-tvbox:v1`) provides `/opt/engine/run_engine.sh`, which starts `server.py` on `${TV_ENGINE_BIND:-127.0.0.1}:${TV_ENGINE_PORT:-8781}`; the worker layer adds this branch's `offload/` at `/opt/holomed/offload` (the image's own tree at `/opt/holomed/app` is left as it is).
On the Thor's host network 8781 is the native `tv-engine` service and 8782 box-builder's `tvbox-engine` test container, so `compose.yaml` gives the box's engine `TV_ENGINE_PORT=8783` (the entrypoint points `HOLOMED_ENGINES` there).
