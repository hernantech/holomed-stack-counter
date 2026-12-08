# The Jetson AGX Orin as the counting server

The Orin (ssh target `$HOLOMED_AGX` from the site config, reached over Tailscale) runs the **Mac app's pipeline** (`mac/gui/app.py` + `pipeline.py`) on CUDA.
That gives the tablet the same features as the Mac server:

- both cameras: cam102 (wide view) and cam129 (zoom);
- Run / Pause / Off;
- the layer switches;
- the mask-model registry and the counter selector;
- recording;
- the tablet link, with the camera's own 4K passthrough.

The older thin wrapper (`tablet_feed.py` around the frozen `live_feed.py`) is kept as the fallback.

## What runs where

| | |
|---|---|
| tmux | `holomed_gui` |
| tablet link | `<orin tailscale ip>:8770` (TLS). Pairing folder `~/colsr_count/tablet/link`, the same one as before, so the iPad stays paired. Server name "Jetson AGX Orin". |
| web UI | `127.0.0.1:8765` on the Orin only. From the Mac: `ssh -N -L 8765:127.0.0.1:8765 "$HOLOMED_AGX"`, then open http://127.0.0.1:8765/ |
| code | `~/holomed/deployment`: `git archive` of a commit, with the commit in `DEPLOYED` |
| outputs | `~/holomed/deployment/out/` (`recordings/`, `gui/` snapshots and resource CSVs) |
| log | `~/holomed/logs/holomed_gui.log` |
| Python | `~/colsr/venv` (3.8, torch 2.1 nv23.06). `PYTHONPATH=~/colsr_count/pydeps` (onnxruntime-gpu 1.16.1) `:~/holomed/pydeps` (flask 3.0.3, psutil 7.2.2) |
| camera login | `~/.config/holomed/cam_auth` (0600, copied from the Mac, never printed) |

## Start, stop, restore

```bash
~/holomed/deployment/tablet/jetson/holomed_gui.sh                  # cam102; or: holomed_gui.sh --source cam129
tmux send-keys -t holomed_gui C-c                                  # stop (clean in about 1 s: RTSP teardown, recording finalized)
# restore the old wrapper: stop holomed_gui, then
~/colsr_count/tablet/tablet_live.sh                                # tmux colsr_tablet (frozen live_feed + tablet link)
# the plain frozen service from 2026-10-14 (no tablet link): ~/colsr_count/code/colsr_live.sh
```

The script refuses to start while `colsr_tablet` or `colsr_live` runs, because they hold the same port and camera. It does
not start at boot, and neither did the old services. The pairing code is in the log (`tablet link: pairing code ...`).

## Deploy

From the Mac checkout: `tablet/jetson/deploy.sh [REV]` (default HEAD; `--overlay FILE ...` adds working-tree files, for tests).
The target is `AGX` if set, else `HOLOMED_AGX` from the site config (see the top-level README).

- The code is `git archive REV`.
- The layout `macshim.py` expects is made of symlinks to the Orin's validated copies, so no weights are copied:

| path in `~/holomed/deployment` | points to | sha256 (models.json) |
|---|---|---|
| `quinn_quentin_pool_v1` | `~/colsr_count`: the frozen pool v1 deployed 2026-10-14 (code, assets, heads) | heads ok, 6/6 |
| `colsr/CoLSR`, `colsr/colsr_infer.py` | `~/colsr/`: the Orin's CoLSR (CUDA build) | |
| `colsr/weights/colsr_released_model_only.pth` | `~/colsr/CoLSR/results/checkpoint_model_only.pth` | eb242856... ok |
| `top_model_serving/onnx/0_seg7_432/...op16.onnx` | `~/models/rfdetr/seg-medium_1k_30ep_op16.onnx` | e02c30f4... ok |
| bert-base-uncased | `~/colsr/CoLSR/checkpoints/bert-base-uncased` | 6/6 files ok |

- The other mask models in `top_model_serving/onnx/` were copied once (~1 GB) from the Mac's checkout with rsync over the
  tailnet, never from S3. They are k1_r1296_L2, t1s_all, t1s_all_nop1_3k, ctrl3k_L1, ctrl3k_L2 and the Z1 global.
- Each deploy ends with `tools/fetch_models.py --list` on the Orin. On 2026-10-23 it showed 15/15 items ok by sha256.
- The 204 real_v2 eval frames (`data/real_v2`, 795 MB) and `data/cf_root` are there for the parity check.

## What changed for Linux

All in new files or behind `sys.platform == 'linux'`. The Mac paths are unchanged.

- **`mac/gui/sources_linux.py`** is GStreamer with NVDEC and NVENC, in place of ffmpeg:
  - `rtspsrc` (TCP, latency 200) feeds depay, then `h265parse`, then a `tee`.
  - The decode branch is NVDEC, then nvvidconv to BGRx, then cv2 `INTER_AREA` to 1080p, as `rtsp_cam.py` does. It is
    bit-identical to the frozen path (0 differing pixels on 113 frames) and costs 4-10 ms a frame instead of 58 ms.
  - The other branch carries the camera's own H.265 access units. They go to the tablets (`tablet_link.Relay.au`) and, while
    recording, to `raw.mp4` (appsrc, then mp4mux with 1 s fragments). There is no restart and no hitch. The file starts at the
    last keyframe, and a frame's label `ref.index` is its sample in the file.
  - NVENC also serves the link's encode mode (file sources) and the labelled video.
- **`sources.py`**: on Linux the cameras are read directly at 192.168.1.102 and .129 (no SSH tunnel), and `camera_source()`
  returns the GStreamer source.
- **`macshim.py`**: a `cuda` device (the default on Linux) that runs the Orin's validated path: `LiveCounter` on `cuda:0`,
  fp32, TF32 off.
- **`pipeline.py`**: `torch.cuda.empty_cache()` on Off, Pause and a device switch. The overlap treats cuda like metal.
- **`recorder.py`**: a `gst` backend.
- **`tablet_link.py`**: `Relay.au`, NVENC when there is no ffmpeg, `--tablet-folder` and `$HOLOMED_SERVER_NAME`.
- **`resmon.py`**: the GPU load comes from sysfs.

## Checked (2026-10-23)

- **Parity** (`mac/qq.py --device cuda eval`, through macshim on CUDA, i.e. the app's counter):
  - `--limit 3`: pool2 4.505 / 4.563 / 4.625 (Mac CPU 4.505 / 4.563 / 4.624).
  - All 204 frames vs the Mayo tables: max |Δ| 0.0414, rounded counts 204/204 identical, unoccluded macro MAE 0.091. That is
    DEPLOY.md's Orin validation again (0.041, 204/204, 0.091).
  - Against the Mac CPU run of 2026-10-14: max |Δ| 0.042, 202/204 identical; 0509 (4.4998 vs 4.5003) and 0517 sit at a
    rounding edge.
- **Selftests on the Orin:**
  - `python mac/gui/tablet_link.py selftest` (NVENC h264), `--codec hevc` and `--passthrough CLIP`: all PASSED.
  - `tablet/jetson/selftest_linux.py CLIP`: PASSED. It checks the source at 20 fps, that every frame seq is an access unit
    seq, that raw.mp4 frames are bit-identical to the live frames (26/26), NVENC, and the recorder's labelled video.
- **`tablet/jetson/link_check.py`** against the server, with the 4K clip standing in for both cameras (no camera session):
  - pause / resume, off / run (reload, first update 22 s);
  - every toggle and minp, the counter selector, mask model t1s_all and back (sha256 checked at load);
  - record (raw.mp4: 171 frames written = decoded, every label ref inside it), snapshot;
  - cam102 → cam129 → cam102 (live in about 1 s each, 4K HEVC passthrough to the probe).
- **Timing** on replay frames, contended (the old service and the parity run used the GPU at the same time): 2.4-3.6 s per
  update. The overlap ran 38 counts in parallel (forward 2.05 s, masks 1.02 s); the tree averaged 194 % CPU.

**Live on cam102, from 19:11.** `holomed_gui` replaced `colsr_tablet`: the old one stopped in 3 s, then one cam102 session
opened. The GPU is not shared any more.

- **Updates:** 1.41-1.43 s each (0.67 Hz). The frozen wrapper did 1.33 s. Masks 0.06 s, the CoLSR forward 0.98 s on the
  overlap thread, 0.67 s of waiting for it.
- **Latency:** frame to result, median 1.44 s.
- **Decoder:** 19.9-20.5 fps.
- **Counts:** the scene had 6 single instruments, all skipped by the pile gate (no count), as the old service did.
- **`link_check.py` against the Orin's tailnet address, port 8770: PASSED.** A test pairing ("link_check") was used. Afterwards it was
  removed from `devices.json` with the server stopped, because the server keeps the list in memory. Its token file was
  deleted too. Test pairings never stay: pair again with a fresh code.
  - 4K HEVC passthrough, 142 access units in 6 s.
  - Pause: no update; first update 2.2 s after Run.
  - Off: first update 12.2 s after Run (reload).
  - Every toggle, the counter selector, mask t1s_all (14.9 s to load and warm up) and back.
  - Record: raw.mp4 177 frames written = decoded, the 5 labels' refs inside it with `errors: 0`.
  - Snapshot.

| state (cam102 live, measured with the app's monitor) | app CPU | GPU | system RAM used |
|---|---|---|---|
| Running | 214 % | 99.7 % | 24.4 GB |
| Paused | 106 % | 0 % | 24.4 GB (GPU cache 2.23 -> 1.34 GB emptied) |
| Off | 106 % | 0 % | 17.9 GB: 6.5 GB freed, t1s_all and seg7 and the counter |

The Orin's GPU memory is the system RAM, outside the process RSS: the RSS moves only 0.2 GB on Off, so "system RAM used" is
the figure to watch. The Pause / Off floor of about 1 core is the 4K decode and convert at 20 fps (about 10 ms a frame) plus
the web UI's MJPEG publisher, which encodes 15 fps even with nobody watching.

- **Camera switching through the link** (`tablet/jetson/cam_switch_check.py`, view only).
  The test switched cam102 → cam129 (45 s) → cam102, with every established TCP connection to port 554 counted each 0.1 s.
  Result: at most 1 session per camera, never 2.
  - cam129 was live 1.2 s after the command, with its first update at 2.2 s, at 19.8 fps and 0 decode errors.
  - The zoom view had nothing to count.
  - Back on cam102: live after 1.5 s, first update at 3.5 s.
- **Pile gate on the live tray** (cam102): 7 instruments (5 scalpels, 1 forceps, 1 tweezer) in 5 components.
  - Every component is skipped: no count is shown.
  - Track 1 has 2 rings and is marked `single: true` by the pile gate (fewer than 4 rings).
  - The others have 0-1 rings, below `--min-rings`.
  - On the replay frames the real stacks counted: 13, 8 and 6 for the 5-stack, whose +1 bias is known from DEPLOY.md.
- **Load after the restart:** 1.41 s per update, period 1.46 s, latency 1.44 s. The app process uses 205 % of one core (of
  12), and the machine is at 16 % CPU. GPU load averages 70 % over 10 s (0-100 % instantaneous).

## Not done / open
- **The iPad itself on the new server:** not seen yet. It was not connected at the switch. The probe gets the same welcome,
  certificate and pairing store.
- **No auto-restart:** a long-running process once lost NVDEC ("Error getting capabilities for device /dev/nvhost-nvdec",
  Oct 19, the old service). The source then keeps reconnecting and logs the error; restart the tmux session.
- **The MJPEG publisher runs without a viewer** (about half a core). It could idle until `/stream.mjpg` is opened (pipeline.py).
- **Overlap on / off** is not compared on CUDA (`--no-overlap` exists).
