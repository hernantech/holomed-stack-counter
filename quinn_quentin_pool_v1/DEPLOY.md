# Deploy summary: pool v1 on the Jetson AGX Orin

Deployed 2026-10-14.

- **Where:** `~/colsr_count/` on the Orin (ssh target `$HOLOMED_AGX` from the site config; code, heads, assets; onnxruntime-gpu 1.16.1 in `pydeps/`). It runs in the existing `~/colsr/venv` (torch 2.1 nv23.06) against the released CoLSR at
  `~/colsr/CoLSR/results/checkpoint_model_only.pth` (sha256 verified).
- **Code:**
  - `code/live_count.py`: `LiveCounter.count(bgr, masks)` does one CoLSR forward per frame, fp32, TF32 off. Every input
    comes from the snapshot functions above.
  - `code/live_masks.py`: RF-DETR seg-medium stack masks.
  - `code/live_feed.py`: RTSP camera or recorded source -> masks -> stack grouping -> counter -> causal filter ->
    overlay + JSONL.
  - `code/rtsp_cam.py`: site PTZ camera over RTSP (NVDEC via GStreamer/PyGObject); `code/onvif_uri.py`: read-only
    ONVIF stream-URI query.
  - `code/colsr_live.sh`: start script (tmux `colsr_live`).
  - `code/parity_compare.py`: CSV scoring.
  - Deploy-time additions the snapshot lacked: `code/build_index.py`, `code/build_field_cache.py`,
    `assets/released_pca.npz` (the s4/s8/s16 PCA), `assets/released_tokens_rq96_meta.json`.
- **Parity:** on the 204 real_v2 frames with exact masks the on-device pool matches the Mayo tables: max |Δ| 0.041,
  rounded counts 204/204 identical, unoccluded macro cls MAE 0.091.
- **Precision:** fp32. fp16 autocast failed the pre-registered rule: 97.5 % identical counts, and MAE rose 0.091 -> 0.100.
- **Speed:**
  - Counter: 1.26 s per update (0.80 Hz), GPU rail ~28 W.
  - Full live pipeline with RF-DETR masks: 1.54 s (0.63 Hz), ~39 W for 4 rails.
- **Deployable accuracy** (RF-DETR seg-medium masks instead of the exact SAM masks):
  - Unoccluded macro MAE 0.35, with bias +1 / 0 / 0 on the 5 / 8 / 13 stacks. The coarse seg mask is 1.3-1.6x the exact
    area, and the 5-stack reads 6.
  - The causal filter (median of the last 9 unoccluded updates, chroma / skin / area occlusion gate) removes everything
    else once settled: 8-stack 0/14, 13-stack 2/135.
  - Mask quality on small stacks is the open problem.

## Live: site PTZ camera 192.168.1.102 (counts UNVERIFIED, no ground truth on this camera)

- **Source:** the N803-HS5X wide tray view, `rtsp://192.168.1.102:554/media/live/1/1`. It sends H.265 at 3840x2160,
  20 fps (ONVIF reports H264). No RTSP auth is needed.
- **Access is read-only:** one RTSP session, no PTZ / settings / CGI writes, and the .129 camera is left alone.
- **First run, 135 updates:**
  - It found one forceps stack, gold-handled, on 128/135 updates.
  - Shown count 7 throughout (raw median 6.89). The count held while someone rearranged the stack by hand.
  - Ring size about 72 px at 1080p, about 1.09x the AccurateCount clip (about 0.86x the training scale).
  - 1.9 s per update (0.52 Hz) at about 38 W.
  - Overlays for checking by eye are in `jetson/ptz102/`.
- **Running:** tmux session `colsr_live` on the Jetson. Outputs:
  - `~/colsr_count/out/live/latest.jpg`
  - `~/colsr_count/out/live/live.jsonl`
  - `~/colsr_count/out/live/frames/` (every 25th overlay, max 100)
  - log: `~/colsr_count/logs/colsr_live.log`
- **Stop:** `tmux send-keys -t colsr_live C-c` (clean), or `tmux kill-session -t colsr_live`.
- **Restart:**
  - camera .102: `~/colsr_count/code/colsr_live.sh`
  - recorded AccurateCount clip: `~/colsr_count/code/colsr_live.sh dir:$HOME/colsr_count/data/replay_jpg`
  - it does not start at boot.
- **Auth:** if the stream ever needs credentials, put `user:password` in `~/colsr_count/.cam_auth` with chmod 600.
  Never put them on a command line.
