> Created by Sean Geisterfer. For evaluation purposes only. Working copy, 2026-11-09.

# TrayVision 0.4.1 — live app (first build 2026-10-30)

Sean's own live counter. It is a separate app. It never modifies the delivered counter in `/Applications`; it uses that app's
counter components read-only through `../heads/counter_server.py`, the same way `../heads/live_loop.py` always has.
For tomorrow's session start with `MORNING.md`.

## Run it

On the rig (both cameras on the bench LAN):

```
cd "<HoloMedx>/_eval/app"
python3 app.py --source rtsp://192.168.1.102:554/media/live/1/1 --cam2 rtsp://192.168.1.129:554/media/live/1/1
```

On a recording (no rig needed; `--sam3-device cpu --counter-device cpu` while another GPU job runs; `--replay-rate 0.2` when the
CPU cannot keep up in real time):

```
python3 app.py --source runs/live_1029_1951_noflip/recordings/20261029_195522/raw_cam102.mp4 --sam3-device cpu --counter-device cpu --replay-rate 0.2
```

Open `http://127.0.0.1:8780/` on the Mac. The page listens on this Mac only; `--lan` opens it to the iPad and prints a warning.
Stop with Ctrl-C or `kill <pid>`: the recording is closed and the count lane shut down cleanly (allow ~20 s if a frame is
mid-count). The app refuses to start if the port is in use.

Checks and scoring:

```
python3 score_session.py runs/<replay>   # replay of Sean's 10-29 evening recording vs his reconciled truth (49 counts)
python3 score_replay.py runs/<replay>    # replay of the 10-29 daytime r2 recording vs the truth-app states
python3 ui_test_overnight.py <out> <port> # browser test: hand gate, operator truth, snapshot
./net_check.sh [port]                     # sockets, nettop and offline env of a running app
./run_replay.sh <out> <port> -- <app args> # one replay to the end under the heavy-job lock
```

## Default stack (what runs with no flags)

| step | default | flag | why |
|---|---|---|---|
| tray polygon | auto from the first 5 frames | `--tray-polygon PATH` | H49 |
| SAM 3 islands + keep rule | on | `--sam3-device` | |
| classifier (other tool) | off | `--cascade zero-hinge` / `h74` / `none` | not used live on 10-29; Sean decides |
| tips-down flip | off | `--normalise detected` | H70: the flip cost a tool on a 9-stack live |
| count | median3 (gate, hinge, landmark median) | `--no-median3` | as run live 10-29 |
| gate-outlier rule | on | `--gate-rule off` | H71: gate <= both others by 2+ -> hinge total |
| ratchet lean rule | on (tray scenes) | `--lean-rule off` | H95b R1: never worse held out on any tray session |
| tip head + tip CHECK | on, est >= 5 | `--no-tip-head` | H155 / H158: `tips.py`, s42 @0.27, tips-down crop for this head only. Page CHECK = tips > shown count, or new hinge and tips 2+ apart. Any head failure leaves today's count |
| size rule | x: island est 5-12 -> median(new hinge, tips, today) | `--size-rule tips`, `--size-rule off` | H157 / H158: new hinge h152a s42 @0.40, `heads/app_deltas/`; below 5 and 13+ keep today's rule. `tips` = H155, est 9-12 -> tips |
| multi-frame count | up to 3 frames per still period, per-island vote | `--vote last` / `totals`, `--auto-frames`, `--auto-gap` | with the rule the vote scores best |
| hand gate | 3 % skin pixels | `--hand-gate 0` to disable | H71: hands >= 3.5 %, stacks <= 2.1 % |
| H74 doubt | on, CHECK only: "other tool?" when P(forceps) < 0.15 | `--no-h74-check` | never changes the count |
| operator truth | off | `--operator-truth` | for the listen sidecar |
| cross-view doubt (H87) | off | `--cross-view` (needs `--cam2`), `--hinge-max-views` | best doubt flag on 10-29; second lane |
| page | 127.0.0.1 only | `--lan` | private by default |

Other options: `--sam3-device`/`--counter-device` (`mps`/`metal`; `cpu` while another GPU job runs), `--hinge-device` (`cpu`),
`--still-s` 1.0, `--motion-thr` 2.0, `--snap-frames`/`--snap-gap` 3 / 0.3 s, `--replay-rate`, `--port` 8780, `--fps` 5.

## What each addition does

- **Gate-outlier rule** (`vote.gate_rule`): on the count's tray totals from its last read (gate, rounded landmark median, hinge),
  if the gate is <= both others and min(landmarks, hinge) - gate >= 2, the shown count is the hinge total; else the vote as before.
  This is exactly the form validated in H71. Islands where the same condition holds island by island are marked "rule: hinge" in
  the islands table (display only). The total line says when the rule fired and with which numbers.
- **Ratchet lean rule** (`vote.lean_ratchet`, H95b R1/R2): per island of the count's last read, est = the island's current count
  (the shown count when one island is counted, else the island's median3 + gate-outlier value), r = ratchet boxes (landmark class
  4, machine name boxlock) / max(est, 1); if 0.15 < r < 0.40 and est >= 4, the island becomes max(est, hinge) (with
  `--cross-view`, also the zoom view's hinge, R2) and the lift is added to the shown count. "lean (ratchet)" in the islands table.
  This app is tray-only; the rule is meant OFF for bundled scenes. Replay of Sean's recording: A 0.935 -> 0.891 (2 counts lifted,
  both to truth, none made worse), B 0.783 -> 0.761 (1, to truth); the 34 shared counts 0.559 -> 0.500 (A) and 0.529 -> 0.500 (B).
- **Hand tag, option** (H144, `--hand-detector blob`): `hand.hand_blob`, arm geometry, ignores gold stacks. `--hand-action tag` (default) keeps counting and writes `hand_tags.jsonl`; `suspend` acts like the gate below. Default stays the skin gate.
- **Hand gate** (`hand.py`): fraction of skin-coloured pixels, HSV (0,40,80)-(20,180,255), in the frame's central area (rows
  5-95 %, columns 15-85 %), the exact measure behind `hand_check.jpg`. At or above `--hand-gate` the status reads "hand in tray",
  no count or vote starts, and a vote still collecting frames is void (its queued frames are dropped). Recording continues. A
  still hand passes the motion gate, which is why this exists.
- **Vote** (`vote.py`): `island` (default) = per-island mode of the reads, `last` = the last read, `totals` = mode of the totals.
- **H74 doubt** (`--h74-check`): the H74 CLIP-L + DINOv2 probe runs on every kept island; P(forceps) < 0.15 shows "other tool?"
  on that island and in the CHECK line. The count is untouched. `--cascade h74` instead removes such islands (P < 0.15 or no
  hinge), off by default.
- **Operator truth** (`--operator-truth`): `POST /api/operator_truth {"n", "t", "text"}`. The count is held until the motion gate
  next goes still -> moving, shown beside the machine count with "machine not tracking" when they differ, written to the
  recording's `counts.jsonl` (with the machine total and its three sources) and to `runs/<run>/operator_truth.jsonl`; later count
  records carry `operator_n` while it is held. `listen.py` does not post it yet: its `ENDPOINT` table needs
  `"truth": "/api/operator_truth"` with the body `{"n": N, "t": time, "text": utterance}` (listen is not this app's file).
- **Cross-view doubt** (`--cross-view`, H87): a second count lane counts the zoom camera's frame of the same still period (one
  frame per count, taken with the count's first wide frame; its own tray outline from the zoom view's first frames). Its islands
  are mapped into the wide view through H87's tray-plane homography (`--cross-view-h`, default the 10-29 evening rig fit,
  `heads/results/h87_two_view_2026-10-29/H_live_cam129_to_cam102.json`) and matched by Hungarian assignment within 150 px. An
  island whose per-island reads (median of gate, hinge, landmark median) differ between views shows "views disagree (zoom N)".
  The count is never changed, unless `--hinge-max-views` (off): hinge total = sum of max(wide, zoom) per matched island, then
  median3 + the gate rule are recomputed. If the zoom read lands after the wide count is final, the shown result is annotated then.
  Test on Sean's two 10-29 evening recordings (860–1010 s, CPU, 0.25x, `runs/crossview_test/`): 5 counts, all islands matched;
  the 3 counts the wide view got wrong (8 vs 9, 8 vs 9, 9 vs 10) were all flagged, the 2 right ones were not (n = 5, anecdote).
  Cost: the zoom read took ~25 s on CPU, in parallel with the wide view's 3 frames (~65 s), so it added no time to the final
  count; with `--auto-frames 1` it would add a few seconds. It loads a second SAM 3 + counter + hinge head (memory). The
  homography is only valid while both cameras keep tonight's framing (zoom preset 1); re-fit with H87's `homog_live.py` if moved.
- **H80 residual tree: not wired.** It needs per-island H78 line segments, H79 fan terms, size_reg and tensor peak terms that the
  live path does not compute; its readings-only variant was worse on one session (+0.011). Porting the feature code is the next step
  if Sean wants it.

## Validation on Sean's 10-29 evening recording (2026-10-30 overnight, CPU, replay at 0.2x)

`run_replay.sh` + `score_session.py`. Each replay count is placed on the live capture clock (session start + 3.5 s + video time;
the 3.5 s offset was measured by matching 6 recorded count frames to the video, spread 0.2 s) and scored against the reconciled
live count nearest in capture time. The replay counts different moments than the live app did, so each table compares readings
of the SAME replay counts.

Replay A, morning stack (rule + hand gate 3 %), 46 counts:

| reading | MAE |
|---|---|
| shown (vote + rule) | **0.93** |
| vote without the rule | 1.13 |
| last frame / first frame / mode of totals, no rule | 1.04 / 1.09 / 1.13 |
| last frame + rule (offline from the same reads) | 0.98 |
| the live app on the same matched counts | 0.87 |

| | A (hand gate 3 %) | B (hand gate off) | live app |
|---|---|---|---|
| all scored counts | 0.93 (rule) / 1.13 (no rule) | 0.78 / 0.91 | 0.87 (A's matches) / 0.63 (B's) |
| the 34 live counts both replays matched | **0.56** / 0.76 | **0.53** / 0.71 | 0.74 |
| same, without hand counts (33) | 0.52 / 0.73 | 0.48 / 0.67 | 0.67 |

- **The rule wins on every cut:** -0.20 (A), -0.13 (B), and on Sean's live counts 0.73 -> 0.61 (0.67 -> 0.53 without hands).
- **The hand gate changes WHEN counts happen, not how good they are:** on the same 34 live counts A and B are within 0.03 (noise).
  Without it, B counted during 3 of the hand moments (live counts 5, 7, 27) that A waited out.
- **Replay = live behaviour:** without the rule, the replays on the common counts read 0.76 / 0.71 against the live app's 0.74.
- **Vote vs last frame:** without the rule the last frame is best (live 0.71 vs vote 0.73; replay A 1.04 vs 1.13). With the rule
  the vote is best (live 0.61 vs 0.63; replay A 0.93 vs 0.98), so the default is the vote.
- **Hand gate threshold, all 50 live counts** (max skin over each count's frames, against the 7 hand counts 3, 5, 7, 18, 27, 30,
  32): 2.0 % catches 7/7 with 1 false alarm; **2.5-3.0 % catches 7/7 with 0 false alarms**; 3.5 % misses one (count 3 at 3.49 %).
  Highest non-hand count 2.06 %. The threshold was chosen on these same counts: not held out.

## Snapshot and multi-frame vote (2026-10-30, first build)

- **Snapshot** (button, or the space key anywhere on the page): counts the tray now, ignoring stillness. It grabs 3 frames 0.3 s
  apart, runs each through the full cascade, and shows the per-island mode with the three individual reads. Its frames go ahead
  of queued automatic frames and wait only for the frame already in the lane. The result stays until the next snapshot or the next
  automatic count, and is recorded like any count.
- **Automatic vote**: while a still period lasts, a frame is taken at once and then one every `--auto-gap` s (default 1.0), up to
  `--auto-frames` (default 3). The page shows each read as "provisional (k of n)" and then the final vote.
- **Vote rule** (`vote.py`): islands are matched across reads by centre. One read of an island is the median of its sources (gate,
  hinge, landmark median). The island's final count is the mode of its reads, or the median if they all differ. An island seen in
  fewer than half the reads is dropped. The mode of the frame totals is logged alongside for comparison.

Measured, replay of r2 360–870 s at quarter speed (`--replay-rate 0.25`, so the CPU lane behaves like one ~4x faster), 31 states:

| reading | exact | within 1 | mean abs error |
|---|---|---|---|
| first frame only | 18 | 27 | 0.58 |
| per-island vote (shown) | 18 | 28 | 0.52 |
| mode of frame totals | 18 | 28 | 0.55 |
| offline median3 + polygon + drop, same states | | | 0.45 |

At real speed on CPU, a 3-frame vote takes ~35–45 s per still period, so many short states go uncounted.
Snapshot on CPU: 90 s from press to final with 3 islands on the tray. That was ~19 s waiting for the in-flight frame, then
~22–26 s per frame. GPU timings are not measured yet; the Mac GPU was busy all session.

## Network

The app is private by default:

- The page listens on 127.0.0.1 only; `--lan` is the only way to open it to the network.
- `app.py` sets `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `YOLO_OFFLINE`, `DO_NOT_TRACK` and `HF_HUB_DISABLE_TELEMETRY` to 1 before any
  import. Every subprocess inherits them: ffmpeg, the count lane, the counter server and the hinge server. `qq.py` is reached only as a
  fallback through the count lane, so it inherits them too.
- Nothing is uploaded. There is no S3, Roboflow, email, Drive or tower call anywhere in the app's code path. The delivered app's
  `fetch_models.py`, `s3lite.py` and `model_bundle.py` are never called; `macshim` only names `fetch_models` in comments.
- In the app's count lane, SAM 3 no longer saves annotated copies to `heads/runs/segment`, so all output stays under `_eval/app/runs`.

Check (2026-10-29 19:34, app on a recording with recording on and all models loaded; `./net_check.sh`, full output in
`runs/net_snap/network_check.txt`):

```
process tree: 48421 app.py · 48424 ffmpeg · 48428 live_loop --watch · 48440 counter_server · 48460 hinge_server
lsof -nP -iTCP -a -p <pid>:
  48421  TCP 127.0.0.1:8780 (LISTEN)
  48424  48428  48440  48460  (no TCP sockets)
lsof -nP -iUDP:  no UDP sockets in any process
nettop -P -L 1:  Python.48421  bytes_in 0  bytes_out 0  (no other rows for these pids)
offline env:     all five variables = 1 in 48424, 48428, 48440, 48460 (48421 sets them in-process, which ps does not show)
```

**Live mode has not been checked yet; do it at the start of Sean's next session** (`./net_check.sh` while the app runs on the cameras). Expected extra sockets: ffmpeg TCP to
.102:554, plus .129:554 for the second camera and for each recording ffmpeg while recording.



## Earlier measurements (2026-10-30 day, replay of 10-29 r2 cam102, CPU)

| | states counted | exact | within 1 | mean abs error | offline median3 + polygon + drop, same states |
|---|---|---|---|---|---|
| cascade (zero-hinge + flip), 360–600 s | 12 | 8 | 11 | 0.42 | 0.25 |
| cascade, 670–870 s (forks and tweezers) | 7 | 5 | 6 | 0.43 | 0.57 |
| older path (gate + ring blend), 360–600 s | 9 | 4 | 9 | 0.56 | 0.22 |

The zero-hinge classifier read the fork-only state r2_55 as 0. Two counts near r2_61–r2_62 read 3 because a real stack with no
detected hinge was classed "other".

## Timings

- CPU (everything on CPU, other jobs running): 12–25 s per frame, ~30 s for the first frame; a 3-frame vote ~35–75 s.
  Snapshot 53–90 s press to final. H74 probe +0.27 s per island (+3.8 s model load). Hinge head 1–3.5 s per island.
- Live 10-29 evening on the GPU (SAM 3 on MPS, counter on Metal, hinge on CPU): median 4.6 s per frame, 13.9 s per 3-frame job.
- GPU, this build (SAM 3 MPS, counter Metal, hinge/landmarks/H74 CPU): 6.9 s per frame; 3-frame count ~24 s from still to final;
  `--auto-frames 1` 8.2 s per frame, ~9.5 s still to final; snapshot 23–27 s; first count 27–38 s (warm-up). `runs/gpu_timing_*frame/`.

## Files

- `app.py`: capture, stillness, hand gate, count lane, vote, recorder, web server
- `index.html`: the page; `vote.py`: votes and the gate-outlier rule; `hand.py`: the skin measure
- `score_session.py`, `score_replay.py`, `drive_ui.py`, `ui_test_overnight.py`, `net_check.sh`, `run_replay.sh`, `preset_keeper.sh`
- `runs/<name>/`: `count_frames/`, `counts/` (live_loop JSON per count), `history.json`, `events.log`, `tray_polygon.json`,
  `count_lane.log`, `recordings/`; backups of every file changed overnight in `runs/backup_overnight_2026-10-30/`
- `../heads/live_loop.py`: gained `--watch`, `--counter-server`, `--counter-device`, `--cascade` (zero-hinge / h74 / none),
  `--normalise` (default off) and `--h74-check`. With none set its output is byte-identical to before, checked on 124 frames
  after each change. In watch mode SAM 3 no longer saves annotated copies.
- `../heads/landmark_median.py`: gained `island_cascade`, `CLASSIFIERS` and `H74Probe` at the end of the file.

## Known limits

- Counting is serial, one frame at a time. On CPU some short still periods are never counted.
- The ~5 s target needs the GPU.
- `states.csv` in a recording writes `area_px` 0, because the gate does not carry island area.
- The hand gate measures skin colour: gloves, or skin-coloured objects in the centre of the drape, are untested.
- The H74 probe's weak spot is ring-handled non-forceps (scissors, self-retainers, needle holders).
- Overlay outlines come from the last counted frame. When the tray has moved since, they turn grey and are labelled as such.
