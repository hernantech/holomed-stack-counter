# PTZ viewer + stack counter (Mac GUI)

Two front ends on one backend (`pipeline.py`, `sources.py`): a **Qt/QML desktop app** (`run_qt.sh`, PySide6) and a small
**web app** (`run_gui.sh`, Flask, opens in the browser). Same features in both.

## Qt / QML app

```bash
~/work/holomed/deployment/mac/gui/run_qt.sh                          # cam .102
~/work/holomed/deployment/mac/gui/run_qt.sh --source cam129          # or file:<video or frames dir>, or none
~/work/holomed/deployment/mac/gui/run_qt.sh --mask-model t1s_all --counter quinn_x3     # start on another mask model / counter
~/work/holomed/deployment/mac/gui/run_qt.sh --grab out.png --grab-after 40   # save a screenshot of the window, then quit
```

- **Layout.** A slim header (Wide view / Zoom / File segments, live status, Counter switch, Snapshot), the video, and a side
  panel with four tabs separated by hairlines instead of boxed cards: **Count** (the number, a ring per counted instrument, one
  plain-language state such as "Obstructed, holding the last count", last update, what the counter used), **Layers** (each overlay
  with its colour key and a switch, plus the point-confidence chips), **Models** (the two drop-downs, see below, and what is
  running now) and **System** (resources, four 2-minute plots).
  A footer shows the source, the running mask model and counter heads (amber while a model loads, red if a load failed) and how
  old the count is. File opens a menu: Open video, Open folder of frames, Open path.
  Shortcuts: Ctrl+1, Ctrl+2 (cameras), Ctrl+S (snapshot).
- **Look.** Graphite neutrals, warm white text, one accent (scrub teal) used only for live / selected / on. One family
  (Avenir Next, set once in Python), sentence case, no all-caps labels and no monospace. Colours are in `qml/Theme.qml`
  (and repeated in `qt_view.py`, which hands them to the QML as data).
- **Clean video.** In the Qt app the video carries only outlines (teal accepted, coral obstructed, grey not a stack) plus
  labels drawn by Qt in the UI font: a count tag per stack and small instrument names. The OpenCV header text, stack text and
  age badge of the web overlay are off (`clean_overlay`); the same facts are in the panel and footer.
- **No JavaScript.** The QML (`qml/`) is purely declarative: literal property values, bindings to model roles or to a
  `backend` property, and `State`s; no functions, no signal handlers, no `Canvas`. All logic is Python:
  - `qt_view.py`: pure-Python view model. Turns `Pipeline.state()` into the rows, wording, colours, ring counts and series.
  - `qt_app.py`: `Backend` puts them into `RowsModel` list models (updated in place) that the QML `Repeater`s bind to;
    `FrameItem` paints the video and its labels and `SparklineItem` the four plots (both `QQuickPaintedItem`s in Python);
    `Backend.bind()` finds every control by `objectName`, connects its signal to a Python method (`clicked`, `toggled`,
    `triggered`, `accepted`, shortcuts) and keeps `checked` / `active` in sync with the pipeline.
  The pipeline hands frames and labels to `Backend._on_frame` (no JPEG round trip); at most one delivery is in flight, so a
  slow UI never builds a backlog.
- `qml/`: `main.qml`, `Seg`, `Select` (the drop-down: a `ComboBox` whose rows, colours and notes are model roles from Python), `Chip`,
  `Btn`, `Toggle`, `TabBtn`, `KV`, `Divider`, `Heading`, `LayerRow`, `Theme`. `Backend.bind()` connects each drop-down's
  `activated(int)` to `Backend.pick`, and `_poll` sets its `currentIndex` from the pipeline (so a failed load reverts it).
- **No weights yet.** If the default mask model or the counter's weights are missing from the data root (the checkout, or
  `$HOLOMED_ROOT`, or `~/Library/Application Support/HolomedStackCounter` in the packaged app), the app opens a "Models needed"
  screen (`qml/Setup.qml`, class `Setup`), asks for a team AWS key if none is set up (the same store as
  `fetch-models --setup-s3`), then runs `tools/fetch_models.py --bundle` with it. The archive, in the team's private models
  bucket, contains all six mask models and the full counter. Setup shows download / unpack / verification progress,
  checks SHA-256, cleans temporary files, then opens the counter. Failed setup has a retry button. The packaged app also
  checks an install receipt, so upgrading from an older default-only installation adds the other masks. Existing matching
  models are reused. Closing cancels the worker and cleans its temporary files; a later run recovers from interruptions.
  `--selftest` imports everything and loads both screens without weights (`QT_QPA_PLATFORM=offscreen` works), exit 0 = ok.
- Env: `pip install PySide6-Essentials "numpy==1.26.4"` in `colsr-mac` (PySide6 6.10.3, Qt 6.10.3; the Basic Quick Controls
  style is used because the native macOS style ignores custom colours). Closing the window or Ctrl-C quits cleanly in about
  a second: ffmpeg killed, the forwards it added cancelled, resource summary printed.

### Recording

**Record** in the header (or Ctrl+R, or the button on the **Record** tab) records the current source into one folder,
`<data root>/out/recordings/<stamp>_<source>/`; a red dot with the running time and the file sizes shows while it runs, and
**Show in Finder** on the Record tab opens the folder. Three outputs, chosen on the Record tab (changes apply to the next
recording):

- **Camera stream** `raw.mp4` (on by default; `--no-record-raw`): the 4K HEVC stream exactly as the camera sends it, copied
  (`-c copy`, no decode, no encode) by the *same* ffmpeg that decodes it for the app: one RTSP session with two outputs, so
  decoded frame *i* of that ffmpeg is frame *i* of the raw file and every label refers to a frame that exists in it. ffmpeg
  cannot add an output while running, so starting or stopping the copy restarts it: the video pauses for the reconnect (the
  hitch is logged and shown on the tab; measured 2026-10-23 on cam102, quiet machine: 1.85 s to start, 1.88 s to stop; the
  copy costs nothing: ffmpeg 9.0 % with the two outputs against 9.3 % with one; the raw came in at 6.72 Mbit/s, 63 s =
  1263 frames = exactly the frames that ffmpeg decoded, every label's ref inside the file with `errors: 0`; the labels
  written before the restart refer to the previous session with `part: null`). An unplanned reconnect while recording continues into
  `raw_2.mp4` and so on (a `raw` line in the labels for each part). Fragmented MP4 with the `hvc1` tag, so it plays in
  QuickTime and survives a kill. For a video file or a frames folder the input itself is the raw: nothing is copied.
- **Labels** `labels.jsonl` (always): a `start` line (source, rate, models, toggles, what the files are); one `update` line
  per counter / mask update with `ref` = the source frame it was computed on (`index` in the raw file / the input, `part`,
  `epoch` for a looping file, `seq`, `wall`), `applied` = the frame on screen when it took effect, `wall`, `counter`,
  `mask_model`, `counter_heads`, `n_inst`, `classes`, `t_ms`; per stack `track`, `shown`, `pool`, `count_raw`, `rings`,
  `occluded` / `warmup` / `rebaseline` / `skipped`, `roi`, `area`, `heads`, the outline as `polys` (`cv2.findContours` +
  `approxPolyDP` 1.5 px, 1080p coordinates) and `viz` (CoLSR `boxes` with scores, the heads' `points` with p and slot, the
  `density` map downsampled to 32x32 with its sum preserved); every instance's `name`, `score`, `class_id`, `xyxy`,
  `polys`; `raw` lines (part, file, wall, restart hitch), `gap` lines and an `end` line with the counts (for a camera also
  `raw.frames`: the frames its ffmpeg decoded per part, which equals each raw part's frame count; a camera ref's `errors` is
  the decoder's error count at that frame, see *Decode* below). When the labelled
  video is on, each update also carries `video.t` / `video.frame`, the second and frame it appears from in `labelled.mp4`.
- **Labelled video** `labelled.mp4` (off by default; `--record-video`, `--record-res 1080p|720p|540p`, `--record-fps
  source|24|30`): every frame the source decodes with the latest overlay composited on it (outlines, count and instrument
  tags burnt in), H.264 at 8 / 4 / 2.5 Mbit/s. The source's decoder thread hands each frame to the recorder's thread
  (`recorder.py`), which composites, labels, resizes and encodes it; nothing depends on the window's display rate or on the
  counter, whose result only changes when an update finishes (about 7 s with seg7 + pool v1 on CPU, longer with the 864 /
  1296 px models; every frame in between reuses the latest layer). Constant frame rate: the source's own (the cameras send
  20 fps; a file's fps) or 24 / 30, which repeat frames; a frame's arrival time picks its slot (sequential while the source
  keeps its rate, so no judder); a stall holds the last frame (up to 5 s, longer stalls are cut and noted); if the encoder
  ever fell behind, the queue (3 frames) drops the oldest. The tab shows frames / repeated / dropped and the recorder
  thread's cost per frame.

**Rendering offline.** `mac/gui/render_labels.py` makes the labelled video from the raw and the labels at any time, size,
rate or layer set, with the same drawing code as the live window (`overlay_draw.py`):

```bash
python mac/gui/render_labels.py out/recordings/<rec>/raw.mp4 out/recordings/<rec>/labels.jsonl -o review.mp4 \
    --res 720p --fps 30 --layers outlines,counts,boxes,points,instances,heatmap --align shown
python mac/gui/render_labels.py clip.mp4 out/recordings/<rec>/labels.jsonl -o review.mp4      # a file recording: its input is the raw
```

`--align shown` applies each update from the frame that was on screen when it took effect (what the window showed);
`computed` from the frame it was computed on, about an update's duration earlier. The raw is decoded with the live app's
ffmpeg filter (VideoToolbox, the same GPU `scale_vt` / CPU area scaler to 1080p), so a render matches a live `labelled.mp4` of the same recording up to
H.264 noise and a frame of alignment (measured: see the lead report). Also `--part N` for a reconnected camera recording,
`--epoch N` for a looping file, `--start` / `--duration`, `--minp`.

Robustness: a source switch ends the folder and starts a new one for the new source (same settings); quitting finalizes
the files (the camera's ffmpeg is stopped gracefully, so raw.mp4 gets its trailer; a labelled video's ffmpeg sees the end of
its pipe). If the app is killed mid-recording (`kill -9`, crash), the camera ffmpeg ends on its broken pipe and the
fragmented raw.mp4 keeps everything up to its last fragment, the labelled video's ffmpeg finalizes on EOF, and labels.jsonl
holds every line written (no `end` line). Errors (no ffmpeg, disk under 500 MB free, encoder exit, disk nearly full) show
in the footer toast and on the Record tab; nothing is ever written inside the app bundle. `--record` starts recording at
launch (with `--quit-after S` for unattended captures). `--selftest` records 2 s of synthetic frames with labels per
encoder (and one 15 -> 30 fps run) and checks the files.

**Encoder.** The labelled video uses the system `ffmpeg` with Apple's hardware H.264 (`h264_videotoolbox`; the one on the
PATH, `/opt/homebrew/bin` included in the packaged app), fed `yuv420p` down a pipe (one `cv2.cvtColor` here, half the bytes,
no swscale in ffmpeg). Without ffmpeg, cv2's AVFoundation writer (`--record-backend cv2`, also hardware, but no bitrate
control and the file is only finalized by a clean stop); a camera cannot be copied without ffmpeg (it is the decoder too).
Measured 2026-10-23 at 1080p30 on real tray frames (300 frames, anaconda ffmpeg 6.1.1; Homebrew 8.1.1 within 1-2 points),
cost per frame on the feeding thread and CPU of one core:

| encoder | feed ms/frame | encoder CPU | notes |
|---|---|---|---|
| ffmpeg `h264_videotoolbox` <- bgr24 | 4.3 | 17 % (swscale in ffmpeg) | |
| ffmpeg `h264_videotoolbox` <- yuv420p (used) | 1.6 convert + 2.2 write | 7 % | python side 14 % incl. the convert |
| ffmpeg `h264_videotoolbox` <- nv12 | 2.6 + 1.8 | 5 % | the extra interleave costs what it saves |
| ffmpeg `hevc_videotoolbox` <- bgr24 / yuv420p | 4.6 / 5.5 | 13 / 9 % | same size at the same bitrate; H.264 plays everywhere |
| PyAV 15.1 `h264_videotoolbox` (wheel has VideoToolbox) | 6.5 | 25 % in-process | +35 MB dependency; not adopted |
| cv2 `VideoWriter` AVFoundation `avc1` (fallback) | 3.5 | 20 % in-process | hardware (libx264 software: 87 %); 18.6 MB vs 10.3 MB per 10 s, no bitrate control |
| camera stream `-c copy` (one ffmpeg, second output) | 0 | about 1 % | no decode, no encode |

App-level, counter on, 1080p file source at 20 fps, 100 s each (the app's own resource monitor, process tree with ffmpeg;
the machine was loaded, load 8-10): recording off 630 % CPU, 13.7 fps shown, 6.8 s per update; labelled video 1080p at the
source rate 651 % (+0.2 core), 1080p at 30 fps 652 %, 720p 673 %, 540p 661 %, with the display rate (13.6-13.7 fps) and the
update time (6.6-7.0 s, run-to-run noise) unchanged and 0 dropped frames; recorder thread 15-30 ms per frame.


### Power switch (Run / Pause / Off)

The header's **Run / Pause / Off** control (Ctrl+P toggles Run / Pause, Ctrl+Shift+P Run / Off; `--start-paused`,
`--start-off`; web: the same buttons and `POST /api/power {"state": "running"|"paused"|"off"}`; `power` in `/api/state`)
is for saving power when nobody needs counts:

- **Run**: inference as usual.
- **Pause**: the models stay in RAM and the counting worker blocks on an event (no polling, no inference); the video keeps
  playing, the last result stays on the screen marked "Paused", a recording keeps recording (raw, labels, labelled video).
  Resume is instant: the next frame starts an update.
- **Off**: the counter (CoLSR + the six heads, its orientation-field thread) and every loaded mask model are unloaded as
  well (`gc.collect()`; the RSS change is measured and shown). Run reloads them in the background ("Loading models… N s" in
  the header) and the first count follows. Edge cases: Off while a mask model is still loading discards that load when it
  finishes (nothing stays in RAM); Off then Run before the worker got to the unload drops nothing and counting just goes on.

The worker thread blocks on an event while paused or off (it wakes once a second to notice a quit; no inference, no
polling of the source). The sidecar of a running recording gets `paused` / `unloading` / `unloaded` (with the RSS before /
after and the unload seconds) / `resumed` (with the previous state) / `loaded` (the seconds from Run to the first count,
plus the model load times) or `first_update_after_resume` lines. Off keeps the *selection*: Run reloads whatever mask model
was selected (a registry model such as `t1s_all` included) and the counter, and the heads selection stays. Pause and Off
take hold after the update in flight (up to one update: about 7 s with `seg7_432`, 8-9 s with `t1s_all`); the header says
"Turning the models off after the update in flight…" until the unload has run, and Run within that time simply cancels it
(the sidecar then has `unloading` / `resumed` without an `unloaded` line).

Measured 2026-10-23 on **cam102 live**, counter on (`seg7_432` + `pool_v1`, `--threads 6`), web app, quiet machine (nothing
else running, the heavy-job lock held; `top -l 2 -s 10 -stats pid,cpu,mem,power` over the app tree = python + its ffmpeg;
RSS from the app's own monitor):

| state (cam102 live, counter on) | app tree CPU | energy impact (`top` POWER) | RSS | notes |
|---|---|---|---|---|
| Running | 546 % | 546 | 5.24 GB | 7.4 s per update (one small stack in view), 12.5 fps shown, decoder 20.0 fps |
| Paused | 48 % | 48 | 5.24 GB | the floor with the video playing: ffmpeg 13 % + reader + compose + the web poll; 13.6 fps shown |
| Off | 50 % | 50 | 3.74 GB | unload 0.66 s, 1.5 GB freed (5.24 -> 3.74 GB); the same floor |
| Run after Off | | | | first count 9.6 s after Run: mask model 0.22 s + counter 1.4 s to reload (warm file cache) + one update |
| Run after Pause | | | | first count 3.5 s after Run (the next frame starts an update) |

So Pause and Off both take the app from about 5.5 cores to half a core; Off also returns 1.5 GB and costs about 2 s more to
come back. The same run on the 1080p file source, **contended** (the metal agent's GPU tests and Alex's own live instance,
load average 74-95; the Running row is starved, the Paused / Off floors include the in-process file decode and a 540p
labelled-video recording):

| state (file source 1080p @ 20 fps, counter on, labels + 540p labelled video recording; contended) | app CPU (`top`) | energy impact (`top` POWER) | RSS | notes |
|---|---|---|---|---|
| Running | 242 % | 242 | 5.10 GB | starved by the background load (load average 74-95 during this run; a quiet machine shows about 625 %) |
| Paused (12 s / 32 s in) | 103 % / 88 % | 103 / 88 | 5.07 GB | the floor: in-process file decode + compose + the labelled-video recorder + the web poll |
| Off (12 s / 32 s in) | 103 % / 104 % | 103 / 104 | 3.59 GB | unload took 0.74 s and freed 1.5 GB (5.08 -> 3.58 GB) |
| Run after Off | first count 28.3 s later | | 5.27 GB | mask model 0.33 s + counter 2.8 s to reload (warm file cache), the rest is the first update at that load (19 s mean in this run) |
| Run after Pause | first count 2.35 s later | | | resume is instant: the next frame starts an update |

`top`'s energy impact tracked %CPU one for one here (a CPU-only process). The recording kept going through every state
(215 s, 3565 frames, 6 labels, 4 dropped under that load) with `paused` / `unloading` / `unloaded` / `resumed` / `loaded`
lines in its sidecar. The camera decoder's own floor (ffmpeg decode + GPU scale) is in the decoder notes above; pausing
cannot save it while the video plays.

### Thread budget (`--threads`)

What runs at once while the counter is on (Apple M1 Max: 8 performance + 2 efficiency cores):

- the worker's **mask model**: ONNX Runtime, its own pool, `intra_op_num_threads` = min(4, threads) (inter-op is 1, sequential
  execution); ORT's workers spin for a while after each run;
- then the worker's **counter**: torch on the CPU through OpenMP (torch 2.2.1 bundles LLVM's `libomp`, default = all 10 cores,
  `KMP_BLOCKTIME` 200 ms of spinning after every parallel region; CoLSR's deformable attention is the pure-PyTorch path, i.e.
  thousands of small kernels per forward) at `threads`, plus the **orientation-field thread** (one cv2 / numpy thread that
  overlaps the CoLSR forward); numpy's OpenBLAS is built with `MAX_THREADS=3` and reads `OPENBLAS_NUM_THREADS`;
- the **source reader** (one thread copying 6 MB frames out of ffmpeg's pipe), **ffmpeg** itself (VideoToolbox decode, the
  GPU scaler, one nv12 -> bgr24 swscale at 1080p), the **publisher** (compose + resize at up to 15 fps, cv2 at min(3, threads)),
  the **recorder** thread when a labelled video is on, the resource monitor (1 Hz, an `ioreg` child) and the GUI thread.

**The rule: the app never takes more than 80 % of the machine** (the whole tree, python + its ffmpeg children, as a peak
over 1 s samples), so the rest of the Mac keeps 20 %. The budget is derived, not hard-coded: `budget = floor(0.8 x
os.cpu_count())` cores (8 of 10 here), and the counter's torch threads default to `budget - 2`: the 2 reserved cores are
for what runs *beside* the torch threads during an update (the orientation-field thread, the decoder, the publisher, a
recording's encoder, the UI; about 1.5 cores measured, see the peak table). That gives 6 on this M1 Max, 4 on an 8-core
Mac, 10 on a 16-core one.

`--threads N` (default: `$OMP_NUM_THREADS` if set, else `budget - 2`) is the one knob: it sets `OMP_NUM_THREADS` /
`OPENBLAS_NUM_THREADS` / `VECLIB_MAXIMUM_THREADS` before torch is imported and `torch.set_num_threads(N)` after, the mask
model's ORT pool to min(4, N) and cv2 to min(3, N) (`--cv-threads` overrides that one). A value above the budget is clamped
to it (logged); one above the default is allowed with a logged warning (the tree can then peak over 80 % while recording).
The app also sets `KMP_BLOCKTIME=0` unless the environment has it: libomp's default lets every idle OpenMP thread spin for
200 ms after each parallel region, and with CoLSR's thousands of small kernels that spinning **doubled the counter's CPU
seconds for no speed** (table below). The Models tab / web Runtime card show the setting ("Threads: counter 6, masks 4,
cv2 3 (cap 8 of 10 cores)"). `qq eval` is **not** affected: it keeps torch's default (all 10 cores, default blocktime),
because CoLSR on the CPU is thread-count-sensitive at rounding edges (frame 0492: pool 4.506 at the default, 4.500 at
OMP=4), and the parity numbers (4.505 / 4.563 / 4.624 for `--limit 3`; re-checked 2026-10-23: 4.506 / 4.565 / 4.624) are
defined at the default.

Measured 2026-10-23, quiet machine (lock held), one update = RF-DETR masks + the counter on frames 0492 / 0493 / 0494 (RF-DETR
masks, so the pools differ from the exact-mask parity table), mean of the second pass; CPU seconds = user + system of the
whole process over the update (the energy proxy a process can measure without sudo):

| torch threads | `KMP_BLOCKTIME` | masks: wall / CPU-s | counter: wall / CPU-s (system) | update: wall / CPU-s | pools 0492 / 0493 / 0494 |
|---|---|---|---|---|---|
| 4 | 200 ms (libomp default) | 0.64 s / 2.3 | 7.84 s / 24.3 (5.6) | 8.5 s / 26.6 | 5.921 / 5.962 / 6.004 |
| 6 | 200 ms | 0.43 s / 2.4 | 5.77 s / 31.1 (5.9) | 6.2 s / 33.5 | 5.923 / 5.962 / 6.004 |
| 8 | 200 ms | 0.42 s / 2.5 | 5.15 s / 37.3 (9.8) | 5.6 s / 39.8 | 5.921 / 5.962 / 6.004 |
| 10 (torch's default) | 200 ms | 0.41 s / 2.4 | 5.23 s / 42.6 (15.8) | 5.6 s / 45.0 | 5.923 / 5.962 / 6.004 |
| 4 | 0 | 0.39 s / 1.5 | 5.37 s / 14.8 (2.8) | 5.8 s / 16.2 | 5.921 / 5.962 / 6.004 |
| **6 (the app's default)** | **0** | 0.39 s / 1.5 | 5.16 s / 16.1 (3.1) | 5.6 s / 17.6 | 5.923 / 5.962 / 6.004 |
| 8 | 0 | 0.39 s / 1.5 | 4.89 s / 17.4 (3.7) | 5.3 s / 18.9 | 5.921 / 5.962 / 6.004 |
| 6, ORT `allow_spinning` 0 | 200 ms | 0.64 s / 2.3 | 5.15 s / 30.5 (4.8) | 5.8 s / 32.8 | (ORT's own spinning is not the problem) |

The spinning showed up as system time (`sched_yield`), 5.6 -> 15.8 CPU-s from 4 to 10 threads; with blocktime 0 the counter
uses 16 CPU-s instead of 31 at 6 threads and is not slower, and the mask model (which runs while the previous update's
OpenMP threads would still be spinning) gets faster too. The pools depend on the thread count (rounding order), not on the
blocktime. Live on cam102 (one small stack, 3 updates each, `top` over 15 s, default blocktime at the time of the run):
`--threads 4` 402 % / 7.4 s per update, 6: 523 % / 7.4 s, 8: 571 % / 7.5 s, so beyond 6 the live app only burns more.

**The 80 % rule, measured** 2026-10-23 (the whole app tree = python + its ffmpeg children, 1 s samples; budget 800 % = 80 % of
10 cores; 6 threads, `KMP_BLOCKTIME=0`, the compute lock in place):

| phase | peak | p99 | mean | samples over budget | notes |
|---|---|---|---|---|---|
| Alex's live app on cam102, 10 min (counter on, the metal agent's nice-20 eval in the background) | 414 % | 398 % | 313 % | 0 of 587 | read-only 1 Hz `psutil` sampling of python + ffmpeg; RSS 6.06 GB |
| 1080p file source, start-up (imports + model loads + 2 counts) | 385 % | 385 % | 282 % | 0 of 23 | the file-source rows ran *alongside* Alex's live app (both at 6 threads), which slows the updates (10.5 s) and, if anything, lowers the peaks |
| Running (4 updates) | 396 % | 396 % | 312 % | 0 of 41 | |
| Running + recording labelled 1080p30 (+ labels) | 436 % | 436 % | 320 % | 0 of 44 | 705 frames, recorder 28 ms per frame, 20 dropped under that contention; a camera adds the free raw copy |
| mask-model switch `seg7_432` -> `k1_r1296_L2` (1296 px) while counting | 466 % | 446 % | 354 % | 0 of 72 | K1's 26 s build + warm-up (serialized with the updates), then its first update, 21 s |
| Off -> Run (mask model + counter reload, first count) | 413 % | 413 % | 315 % | 0 of 26 | first count 23.7 s after Run under that contention |
| source switch video -> frames folder, and back | 354 % / 384 % | | 272 % / 300 % | 0 of 39 | |

Why so low: with `KMP_BLOCKTIME=0` the six torch threads sleep between kernels instead of spinning, so even the busiest
second averages about four cores (the default-blocktime build measured 546 % over 10 s on a quiet machine at the same
thread count), and the mask model's four ORT threads never run at the same time as the counter.

### Forward to clients (the camera relay)

The Mac <-> AGX tunnel carries about 12 Mbit/s and one 4K camera stream is about 6.7, so two processes each opening cam102
(this app and the tablet server, say) saturate it. **Forward to clients** (System tab; web: the "Forward to clients" card
and `POST /api/relay {"on": true, "bind": "localhost"|"tailscale"|"all", "port": 8560}`; CLI `--relay`, `--relay-bind`,
`--relay-port`; off by default) starts a bundled **mediamtx** (MIT, one Go binary, `Contents/Resources/bin/mediamtx` in the
packaged app, `brew install mediamtx` or `$GUI_MEDIAMTX` in a checkout; `mac/gui/relay.py`) that pulls each camera **once**,
through the app's own SSH forward and **only while someone reads it** (closed 10 s after the last reader leaves), and serves:

| path | what | for |
|---|---|---|
| `rtsp://<user>:<password>@<host>:<port>/cam102`, `/cam129` | the 4K HEVC main stream (`/media/live/1/1`), as the camera sends it | counting (this app, the tablet server), recording |
| `.../cam102_sub`, `.../cam129_sub` | the 704x576 @ 20 sub-stream (`/media/live/1/2`, about 0.5 Mbit/s) | small previews only |

While it runs **this app reads its own camera through the relay** too, so the tunnel carries one session per camera whatever
the number of readers; turning it on or off re-opens the current camera (a reconnect hitch; a running recording continues in
a new folder). The raw copy and the frame refs work as before: the app's ffmpeg still copies what it receives, now from the
relay, which forwards the camera's packets unchanged. Clients log in with a generated user / password in
`~/.config/holomed/relay_auth` (one line `user:password`, chmod 600; never in the repo or the logs). The camera's own login
goes into the relay's config file only (`~/.config/holomed/relay/mediamtx.yml`, chmod 600) and is never given to clients.
**Bind:** this Mac only (127.0.0.1, default), the Tailscale address (other machines on the tailnet), or every interface
(0.0.0.0, shown with a warning: anyone on the LAN with the password can read). The tab / card shows each path's client URL
with a Copy button and the number of connected readers (mediamtx's API on localhost, polled every 2 s). TCP only (through
tunnels and Tailscale, no UDP port range).

**If the relay fails** (binary missing, port taken, mediamtx exits) while the option is on, the app **reads the camera
directly** (its own single session, exactly as with the option off) and says so loudly: `RELAY FAILED: ...` in the log, a
red line on the System tab / web card and in the header status; clients get nothing until the option is turned on again. A
silent second session is therefore impossible: either the relay owns the camera session and everyone reads from it, or the
app alone does.

**Robustness.** A pid file: a relay left behind by a `kill -9` of the app is stopped at the next start. Ports: an explicit
`--relay-port` that is busy is an error; the default (8560) scans ten ports and reports the one used. A dropped camera or
tunnel: readers are disconnected, the app's own reader restarts after its stall (10 s, 5 s after decode errors), asks the
path again and the relay re-pulls; the forward is re-checked by the app's source when it reads the camera directly, and by
the relay start when it does not.

**Measured 2026-10-23 without a camera** (the 4K HEVC test clip, 20 fps, ~7 Mbit/s, published in real time into a plain
mediamtx standing in for the camera; the app's relay pulled it on demand exactly as it pulls cam102 through the forward;
`top` over 8 s; the machine busy with other jobs):

| | value |
|---|---|
| relay (mediamtx) CPU with 3 readers of the 4K stream (the app + two `ffmpeg -c copy`) | 1.5 % of one core |
| the relay hop's latency (the same frame at a direct reader and a relayed one, median of 184) | 2 ms (p90 5 ms) |
| the app's reader through the relay | 20 fps, 0 decode errors, first frame 3.1 s after the click (the on-demand pull + the keyframe) |
| camera stream dropped and back | the app's reader was live again 6.5 s after the stream returned (its 10 s stall watchdog, then the relay re-pulled) |
| start | 0.2-0.7 s to a running relay with its API up; a `kill -9`'d app's relay is stopped at the next start |
| rejected | a wrong password (401), an explicit port already in use (error shown, relay stays off) |

**Measured 2026-10-23 live on cam102** (the web app with `--relay`, counter on, two extra local `ffmpeg -c copy` readers; the
Mac -> cam102 sessions are the established TCP connections through the app's 127.0.0.1:18554 forward, by process):

| | value |
|---|---|
| Mac -> cam102 sessions with the app alone, and with 3 readers | 1 (mediamtx), 1 (mediamtx; relay readers 3) |
| relay on / video through it, after launch | 1.1 s / 3.5 s |
| CPU over 10 s: relay (mediamtx), the app's reader ffmpeg, each extra reader | 2.3 %, 13.2 %, 0.7 % |
| source fps through the relay over 20 s, decode errors, restarts | 16-23 (decoder 19.9), 0, 0 |
| the app's reader killed: live again through the relay | 2.9 s |
| the relay killed: `RELAY FAILED` logged, live directly (one session, now the app's ffmpeg) | 4.5 s |
| the relay re-enabled: live through it again | 3.3 s |
| the camera password in the relay log / the app log | no / no |

Why mediamtx: an RTSP server that pulls on demand, authenticates readers, counts them through an API and runs as one
55 MB static binary (MIT); an `ffmpeg -c copy` fan-out has no on-demand pull, no auth and no reader count, and a Python RTSP
server would have to be written. The hop costs 2 ms and 1-2 % CPU, well inside the 80 % budget.

**Reading through the relay from another process** (the tablet server's `sources.py`, a script): point the camera at the
relay with `--camera-url cam102=rtsp://<user>:<password>@127.0.0.1:8560/cam102` or the environment,
`HOLOMED_CAM_URL_CAM102=rtsp://...` (`HOLOMED_CAM_URL_CAM129` likewise), the login being the line in
`~/.config/holomed/relay_auth`. `sources.rtsp_url(cam)` returns that URL and the process then does not touch the SSH forward
for that camera (`sources.reads_camera_directly`). VLC / ffplay: open the client URL from the tab.

## Web app (still has JavaScript: index.html)

A local web page: live feed from one of the two PTZ cameras on the AGX's site LAN (or a local video / frames folder),
with the pool v1 counter overlaid. View only: it sends no PTZ, zoom, focus or settings commands.

### Launch

```bash
~/work/holomed/deployment/mac/gui/run_gui.sh                       # cam .102, opens http://127.0.0.1:8765/
~/work/holomed/deployment/mac/gui/run_gui.sh --source cam129
~/work/holomed/deployment/mac/gui/run_gui.sh --source file:/path/clip.mp4   # or a frames folder; --source none
~/work/holomed/deployment/mac/gui/run_gui.sh --no-open --port 8766 --no-counter
~/work/holomed/deployment/mac/gui/run_gui.sh --mask-model k1_r1296_L2 --counter quentin_last_x3
```

Ctrl-C quits: it kills ffmpeg and cancels the ssh forwards it added. The shared ssh master `~/.ssh/agx-102.sock` is never closed.
Flags: `--threads N` (compute threads, see *Thread budget* below; `--torch-threads` is the old name), `--stream-w 1280`, `--stream-fps 15`, `--min-area 4000`, `--min-rings 2`, `--n 9`,
`--mask-model ID` (default `seg7_432`), `--counter ID` (default `pool_v1`), `--registry PATH`, `--mask-cache 3`. An unknown or disabled
`--mask-model` exits with the reason (and the list of options).
Pacing: `--mask-period 2` (min seconds between RF-DETR-only updates when the counter is off; RF-DETR back to back would hold
about 4 cores) and `--count-period 0` (min seconds between counter updates; 0 = back to back, freshest overlay; set e.g. 3
to leave idle gaps and cut CPU). Turning "RF-DETR masks" off stops all model work (feed only, about 0.7 core).

### Overlap: each frame's masks beside its own CoLSR forward (`--overlap`, on by default)

Sequentially, an update computes its masks (RF-DETR, ORT on the CPU) and then the count: the CoLSR forward, the
post-processing and the heads. The CoLSR forward runs on the whole frame and does not need the masks; only the ROI crops and
the heads after it do. So with the overlap, the update starts the frame's CoLSR forward on a `colsr-forward` thread first,
and computes the same frame's masks on the worker while it runs. `lc.count()` then takes the finished forward: its call
waits for it and checks that the input tensor is identical (`torch.equal`, else it runs the forward again). The masks leave
the critical path, and the count and the masks always come from the same frame, with the same seq, ref and `pts_time` as
before. `--no-overlap` restores the sequential order.

- **The 80 % rule.**
  - **metal:** the forward is on the GPU (about 0.45 cores for the sync and copies), so the masks keep the mask model as
    loaded, with ORT at min(4, threads).
  - **cpu:** the forward takes the torch threads, so the masks use a 1-thread copy of the mask model (`ort_ov_cpu` =
    budget - torch - 1, at least 1). Then torch 6 + ORT 1, and later + the field thread 1, stays within the 8-core budget.
    ORT gives identical masks at 1, 2 and 4 threads (0 differing pixels on 5 real_v2 frames).
  - The heads never run beside the masks.
- **Nothing outlives an update.** The early forward always ends inside the update that started it: either the count takes
  it, or it is waited for and discarded when no stack is found. It runs under the update's compute lock, like everything
  in an update. So a mask-model, device or source switch, Pause / Off (and the unload) or a recording start / stop never
  finds one in flight, and there is no prefetched state to go stale. The forward is started early only while stacks are
  being counted: after an update with no stack the next one runs sequentially, so an empty tray does not burn GPU forwards.
- **Visible in:**
  - the System tab: Overlap, Counts, Forward / masks, Update period, Result latency;
  - the web Runtime card: overlap, period / latency;
  - `/api/state` (`overlap`);
  - each update line: `overlap` (parallel / sequential / off), `latency_ms` (frame capture to result) and `ov_fwd` (the
    early forward's time; `cnt_colsr_fwd` is then the wait for it);
  - the exit log line.

**Why not the next frame's masks.** The first version computed the next frame's masks during this frame's forward. The
masks left the critical path just the same, but the next frame had to be chosen during this update. That made the latency
about one count longer (metal 6.0–6.4 s against 2.9–3.8 s sequential), and it needed stale-prefetch handling. The same-frame
version hides the masks equally and makes the latency shorter, not longer.

**Parity** (6-frame folder, 8 counts per config, with the tablet server running): every file's pool is identical with and
without the overlap on both devices, and the same each time within a run. There were no mismatches and no unused early
forwards.

| device | 0492 | 0569 | 0704 | 1024 |
|---|---|---|---|---|
| metal | 5.923 | 8.464 | 12.968 | 13.108 |
| cpu | 5.923 | 8.464 | – | 13.108 |

`qq eval` is unaffected.

**Timing on a quiet machine** (2026-10-23 18:07–18:17: no GUI, no camera ffmpeg, 1-minute load 6–10). Settings:

- `heavy.sh` at `HEAVY_THREADS=6 HEAVY_NICE=0`, with `--threads 6`;
- 10 counts per config (after one warm-up count), configs alternated;
- the 60-frame folder;
- CPU % is this process tree, from resmon's 1 s samples.

Run 4 is from a rerun: the first job was stopped by its guard when an app instance appeared.

| run | config | load (1 min) | update period, mean (median) | latency median (max) | CPU % mean / peak |
|---|---|---|---|---|---|
| 1 | metal, overlap | 6.2 | 2.12 (2.17) s | 2.22 (2.62) s | 272 / 345 |
| 2 | metal, `--no-overlap` | 7.1 | 2.68 (2.72) s | 2.80 (3.20) s | 217 / 320 |
| 3 | cpu, overlap | 7.8 | 5.40 (5.40) s | 5.58 (5.76) s | 338 / 403 |
| 4 | cpu, `--no-overlap` | 6.9 | 5.87 (5.78) s | 6.05 (6.59) s | 312 / 363 |
| 5 | metal, overlap | 8.6 | 2.15 (2.17) s | 2.38 (2.59) s | 272 / 340 |
| 6 | metal, `--no-overlap` | 9.9 | 2.72 (2.82) s | 3.01 (3.28) s | 219 / 329 |

- **metal:** −0.56 s per update (about −21 %, from 2.7 s to 2.1 s), and the latency is about 0.6 s shorter.
- **cpu:** −0.47 s (about −8 %).
- **Counts:** every count ran in parallel, with no mismatch and no unused early forward.
- **CPU:** peaks stay at 403 % or less (the cap is 800 %).

**Timing with the tablet server running** (`build/wt-tablet-live`, live cam102, about 1–2.5 cores), 2026-10-23
17:57–18:02. Settings:

- 10 counts per config (after one warm-up count), configs alternated within one job;
- the 60-frame folder;
- `--threads 6` passed explicitly (heavy.sh would give 2 threads while a GUI runs), at nice 20;
- CPU % is this process tree, from resmon's 1 s samples.

| config, in run order | update period, mean (median) | latency median (max) | masks | early forward / wait | heads | CPU % mean / peak |
|---|---|---|---|---|---|---|
| metal, overlap | 2.60 (2.65) s | 2.79 (3.23) s | 0.64 | 1.11 / 0.21 | 1.07 | 286 / 383 |
| metal, `--no-overlap` | 2.92 (2.98) s | 3.22 (3.43) s | 0.45 | – / (fwd 1.00) | 1.04 | 212 / 313 |
| cpu, overlap | 5.50 (5.44) s | 5.65 (6.13) s | 1.48 (1 thread) | 4.36 / 2.69 | 0.93 | 337 / 401 |
| cpu, `--no-overlap` | 5.93 (6.05) s | 6.20 (6.50) s | 0.39 | – / (fwd 4.22) | 0.90 | 311 / 364 |
| metal, overlap | 2.11 (2.17) s | 2.42 (2.80) s | 0.42 | 0.94 / 0.32 | 0.94 | 267 / 330 |
| metal, `--no-overlap` | 2.83 (2.79) s | 3.11 (3.38) s | 0.43 | – / (fwd 0.99) | 0.97 | 216 / 313 |

- **metal:** the update period drops from about 2.9 s to 2.1–2.6 s (−0.52 s, about −18 %), and the latency drops by the same,
  from about 3.2 s to 2.4–2.8 s.
- **cpu:** −0.43 s (about −7 %). Its masks are on 1 ORT thread beside the 6 torch threads, so they gain less.
- **CPU:** peaks stay at 401 % or less (the cap is 800 %). The overlap raises the mean by 70–90 % on metal, because the masks
  now run while the GPU works instead of after it.
- **Counts:** every count ran in parallel, with no mismatch and no unused early forward. The per-file parity, the selftest
  (on and `--no-overlap`) and an interaction run (mask-model, device and source switches, Pause / Run, Off / Run, recording
  start / stop) all pass.

## Mask-model, counter and device selectors

Three selectors, in the web header (**Mask model**, **Counter heads**, **Device**, an amber "loading ..." note next to them, plus a
Models card in the side panel) and in the Qt Models tab (plus the footer). They switch at runtime, with the video running.

**Mask model** (`modelzoo.py`): the segmenter that makes the stack masks. Options come from `deployment/top_model_serving/registry.json`
(a list, or `{"models": [...]}`; per entry `id, label, path` (relative to the registry), `res, classes, tau, deployable, sha256`, optional
`cls_cols`, `kind`) next to the built-in `seg7_432`:

| id | what | res | classes | threshold |
|---|---|---|---|---|
| `seg7_432` (default) | RF-DETR seg-medium, the frozen `RfdetrMasker` (`macshim.ONNX`) | 432 | 7 | 0.5 |
| registry entries | class-agnostic RF-DETR seg-medium exports, `OnnxMasker` (one class `instrument` = logit column 0, column 1 = no-object is dropped) | 864, K1 1296 | 1 | tau 0.385 |
| `z1*` | a two-model zoom + crop pipeline: listed, disabled, "not yet supported" | | | |

A file that is not there is listed disabled with the reason ("file missing: ..."); a model not marked `deployable` is selectable and
tagged "research". Grouping uses each model's own classes (`instrument` for the 1-class models; `--classes` only applies to
`seg7_432`). If the registry carries a `sha256` it is checked at load and a mismatch is shown, not fatal.
Loading: `select` returns at once; a loader thread builds the ONNX session and runs one warm-up frame (state `loading`, with the
seconds so far); the video keeps playing, the new model takes over when ready and the tracks and median history reset (the
in-flight update is dropped, so counts from two models are never mixed). The build + warm-up and the worker's updates take turns
on one compute lock: the load waits for the update in flight and the next update waits for the load, so counting pauses for
the load (t1s_all about 1 s + 5-10 s, K1 about 40 s) instead of ORT's 4 threads stacking on the counter's 6 and the field
thread, which would break the 80 % rule below. The last 3 models stay loaded, so switching back is instant. A failed load
(bad file) reverts the drop-down to the running model and shows the error. A running recording gets a `mask_model` line
(id, res, classes, tau, load / warm-up seconds) when a model takes over and a `counter_heads` line when the heads selection
changes; the `update` lines after them carry the new `mask_model` / `counter_heads`.

**Counter heads** (`macshim.COUNTERS`, `MacCounter.reselect`): `pool_v1` (all six, the default and bit-identical to the frozen
readout), `quinn_x3`, `quentin_last_x3`, or one head (`quinn_s0` ... `quentin_last_s2`). All six heads always run (one CoLSR
forward, about 1.8 s for the heads); the selection is which expectations are averaged: pool = mean of the chosen `e`, count =
round(pool). The CoLSR boxes stay, the points drawn are the chosen heads', the density map is the mean of the chosen heads' maps.
Switching **re-derives the last counter result at once** (fresh tracks and median history, so the new reading is the first of a new
history); the next updates use the new selection.

Measured on 2026-10-22 with the Mac heavily loaded (load average 20 to 50, torch 4 threads, ORT 4 threads), frame 0868 (13 stack):

| | result |
|---|---|
| default parity (`seg7_432` + `pool_v1`) | 13, raw 13.268, heads 13.040 / 14.004 / 12.832 / 13.226 / 13.829 / 12.676: identical to the unmodified `mac/gui` |
| generic `OnnxMasker` on the 7-class file vs the frozen `RfdetrMasker` | same 9 instances, same raw 13.268 |
| counter switch | 0.18 to 0.38 s (web API, new reading already in `/api/state`); Qt click 0.19 to 0.25 s. Single heads read their own `e`; `quinn_x3` 13.292, `quentin_last_x3` 13.243 |
| mask switch, model cached | 0.1 to 2 ms (the next update is the first with the new masks) |
| mask switch, first load | `t1s_all` (864 px): session 0.3 to 0.6 s + warm-up run 5 to 10 s; K1 (1296 px): session 0.4 s + warm-up 41 s while loaded. The video ran at 11 to 13 fps through the load (13 before). (Measured when the old model still counted during the load; since 2026-10-23 the load and the updates take turns, see above) |
| `t1s_all` + `quinn_x3` end to end (2026-10-23, 1080p file source, torch 2.8, `--threads 6`, quiet) | switch while recording: load 0.29 s + warm-up 2.3 s, active 9.3 s after the click (the update in flight finishes first), `mask_model` line in the sidecar, every later `update` from `t1s_all` with 13 `instrument` instances and their polys; 7.6-8.4 s per update (masks 2.4 s); `quinn_x3`: `counter_heads` line, `heads_used` = the three Quinn heads; Off -> Run reloads `t1s_all` (0.29 s) + the counter (1.7 s), first count 8.6 s; `render_labels.py` draws the outlines (523 of 800 rendered frames carry drawn pixels); app tree peaks 425-476 %, under the 80 % budget |
| first update with the new masks | one dropped in-flight update + one full update (about 11 s each on this machine) |
| mask inference (masks only part of an update) | `seg7_432` 0.6 to 0.9 s, `t1s_all` 3.6 to 5.2 s, K1 13 s (loaded machine) |

**Device** (`--device cpu|metal`, `macshim.DEVICES`): where the counter runs.

- `cpu` is everything on the CPU: the validated default and the parity reference.
- `metal` runs CoLSR's forward on the Apple GPU (PyTorch MPS, fp32). The post-processing, the six heads, the orientation
  field and the mask model stay on the CPU, inside the same `--threads` budget, so the 80 % rule is unchanged.
- The default is `$HOLOMED_DEVICE`, else `macshim.APP_DEVICE` = `metal` (decided 2026-10-23); `qq` keeps cpu as the
  parity reference.
- `metal` without a usable GPU falls back to the CPU and says why under the drop-down. The option is greyed out when torch
  reports no Metal GPU.

Switching drops the counter under the compute lock (its GPU memory is freed) and reloads it on the new device, while the
video keeps playing; tracks and the median history start fresh. Metal loads in about 2 s, plus a 3 s warm-up that compiles the
GPU kernels on a synthetic frame. The CPU loads in about 1.5 s.

Measured with a 3-frame folder (torch 2.8, 4 threads, other jobs on the machine):

- **On metal:** about 2.6 s per update, masks included.
- **After switching to the CPU:** about 6 s.
- **The switch:** active 3.6 s after the click.
- **Readings:** the same pool, 5.923, on both.

The quiet-machine table is in `mac/README.md` ("Device"): 3.3 s against 6.4 s per update. A recording gets a `device` line.

All three are in `/api/state` (`models`: options with enabled / reason / state / load times, selected, running, `last_switch`;
`models.device`: selected, running, fallback note, warm-up seconds, options with availability; the result says which models made
it) and in the snapshot json (`models`, and `update.mask_model` / `update.counter_heads`).

```bash
curl -s -X POST localhost:8765/api/select -H 'Content-Type: application/json' -d '{"mask":"t1s_all"}'
curl -s -X POST localhost:8765/api/select -H 'Content-Type: application/json' -d '{"counter":"quinn_x3"}'   # any of them
curl -s -X POST localhost:8765/api/select -H 'Content-Type: application/json' -d '{"device":"metal"}'      # reloads the counter
curl -s localhost:8765/api/models
```

Recording works the same in the web app (header: Record / Stop, resolution, overlay view / camera stream; status next to them)
and through its API; the recorder's status is `recording` in `/api/state`:

```bash
curl -s -X POST localhost:8765/api/record -H 'Content-Type: application/json' -d '{"res":"720p","overlay":true,"raw":false}'   # settings
curl -s -X POST localhost:8765/api/record -H 'Content-Type: application/json' -d '{"on":true}'    # start (or both in one call)
curl -s -X POST localhost:8765/api/record -H 'Content-Type: application/json' -d '{"on":false}'   # stop: returns the files
```

## What it does

- **Source buttons**: Cam .102 (wide), Cam .129 (25x zoom), File / folder (type a path, Load). Switching is live, resets
  the tracks and drops the old overlay. A folder of png/jpg plays at 2 fps, a video at its native fps, both looping (tracks
  reset on each loop).
- **Tunnel**: on connect it checks the ssh master (`ssh -S ~/.ssh/agx-102.sock -O check "$HOLOMED_AGX"`, the AGX's ssh
  target from the site config), restarts it with
  the standard recipe if it is gone (the Mac sleeping kills it), and adds its own forwards
  `127.0.0.1:18554 -> 192.168.1.102:554` and `127.0.0.1:18555 -> 192.168.1.129:554`. If the stream stalls for 10 s (5 s
  once decode errors have appeared) it restarts ffmpeg and re-checks the tunnel. Forwards that were already present are
  left alone at exit.
- **Decode**: `ffmpeg -rtsp_transport tcp -hwaccel videotoolbox -hwaccel_output_format videotoolbox_vld ... -vf
  scale_vt=w=1920:h=1080,hwdownload,format=nv12 -pix_fmt bgr24` -> bgr24 pipe, one reader thread keeping only the newest
  frame: the 4K frames are decoded *and scaled* on the GPU and only 1080p is downloaded. An ffmpeg without `scale_vt`
  (Homebrew 8.1.1 and anaconda's 6.1.1 both have it), or one whose GPU filter graph fails on the stream (no frame out and
  a filter error on stderr), falls back to `scale=1920:1080:flags=area` on the CPU; `GUI_HW_SCALE=0` forces that. The
  first frame logs which path is in use. About 20 fps from both cameras. Verified 2026-10-23 on a synthetic 4K HEVC clip
  looped in real time (changing content, so an off-by-one shows): with either scaler, raw.mp4 holds exactly the frames
  the reader handed out (124 = 124), frame *k* of the file is bit-identical to live frame *k* and differs from *k+1*.
  **Why it matters (2026-10-23):** with the CPU scaler, under heavy contention (the counter's 6 cores + other jobs) the
  decoder fell to ~12 fps; the camera then drops data on its side and the stream arrives as broken GOPs (HEVC "Could not
  find ref with POC", "Error constructing the frame RPS") that the decoder cannot use until the next keyframe (the cameras
  send one every 4 s), and the live view starved.
  **Decoder health:** the source logs the decoder's fps and decode-error count every 10 s when either is off (`decoder 12.0
  fps (20 nominal), 37 decode errors in 10 s`), shows them in the state (`source.decode_fps`, `decode_errors`,
  `decode_errors_total`, `restarts`, `hw_scale`; the Qt System tab's "Decoder" and "Stream health" rows, the web Runtime
  card), and restarts ffmpeg after 5 s without a frame when there were decode errors (10 s otherwise), so a broken session
  resyncs at the next keyframe instead of erroring on. A join is not an error: an RTSP session starts mid-GOP and every
  frame before the first keyframe is undecodable (the same two messages, up to 4 s of them); those are ignored until the
  process has output its first frame, and never shorten the stall limit. A frame that fails to decode *after* that is not
  output, while its packet is still copied into raw.mp4: each frame's ref, and so each label's `ref`, carries `errors` = the
  decode errors so far in that ffmpeg, and `pts_time`, the frame's timestamp in the stream's clock (from ffmpeg's `showinfo`
  filter at the end of the decode chain; raw.mp4 keeps the same clock). `index` counts *decoded* frames, so it is also the
  frame's position when the raw is decoded again with the same ffmpeg, which drops the same undecodable frames: measured
  2026-10-23 on a 4K HEVC clip with damaged slice data looped as the camera (396 decode errors, 161 frames decoded out of
  293 packets), the re-decode of raw.mp4 gave the same 161 frames, bit-identical by index and by `pts_time` (on the clean
  clip 293 of 293). `render_labels.py` therefore matches by index; `pts_time` is the cross-reference for anything that
  indexes packets (`ffprobe -show_packets`) or decodes with another decoder, which would see the dropped frames.
  **`-fflags nobuffer` is gone (2026-10-23):** it makes ffmpeg *discard* the packets it reads during stream analysis
  instead of replaying them, so a keyframe in that window is lost and the whole first GOP (up to 4 s) is undecodable. On a
  4K HEVC file loop (the camera's GOP and rate) the first frame came after 4.6 s and the record start / stop hitch was
  3.6-3.9 s with the flag, 0.7 s and 0.3-0.4 s without; the raw copy stayed frame-exact either way. On cam102 (quiet
  machine): first frame 5.0 s with the flag (and 11 fps over its first 10 s) against 1.6-1.8 s without. Without it the
  probe's packets come out as a short burst at the start, which the newest-frame reader simply skips through. `-flags
  low_delay` stays. Decoder alone on cam102 (ffmpeg + the reader thread, `top` over 10 s): GPU scale 13 % + 6 %, CPU scale
  30 % + 4 %, 20 fps either way, 0 decode errors. The tunnel to the AGX carries about 12 Mbit/s Mac<-AGX and one camera stream is 6.2 Mbit/s: a second RTSP session
  (a separate raw copy, a probe, another viewer) uses the whole headroom, which is why the raw recording is a second output
  of the same session.
- **Counting** runs on a worker thread on the newest frame and never blocks the video: RF-DETR masks ->
  `stack_components` -> `lc.count(min_rings=2)` -> tracks + occlusion gate + causal median (N=9), copied from
  `live_feed.main`; `Track`, `match`, `overlay` are `live_feed`'s own. The overlay (green = accepted, red = occluded, grey =
  not a stack) is drawn once per update by `live_feed.overlay` and composited on every live frame.
- **Toggles**: Counter (needs masks; turning it on turns masks on), RF-DETR masks (off = no RF-DETR, no counter, no overlay),
  Instance outlines (every RF-DETR instance, coloured by class), Overlay (hide everything drawn, keep computing).
  Counter off = masks only, about 0.8 s per update; counter on = about 7 s per update on this Mac's CPU (quiet machine).
- **What the counter sees** (from the counter's per-stack `viz`; three more toggles, boxes and points on by default):
  - *CoLSR boxes*: cyan = score > 0.40 (the "rings" the stack test counts), dim grey = 0.26 to 0.40; score printed on each.
  - *Instance points*: the 6 heads' points with p >= the selector (default 0.2); orange = Quinn heads, magenta = Quentin
    heads; filled = a CoLSR query, hollow = a recovery slot (Quentin's sit on the stack axis); radius = p. Caption under the
    stack label: `sum p: quinn / quentin` (mean over each family's 3 heads; sum p is the calibrated readout) and `dens`.
  - *Density heatmap* (off by default): the mean of the 6 heads' 96x96 density maps resized to the ROI square, inferno,
    alpha 0.45 fading in above a small floor, drawn under the outlines. Sums to about the count.
  - The side panel repeats the numbers per stack (boxes, rings, sum p, density sum) and has a colour legend.
- **Resources card** (`mac/resmon.py`, sampled every 1 s from app start): CPU and RAM of the app *and its children* (ffmpeg
  included), machine CPU (P / E cores), machine RAM and swap, Apple GPU util and memory (ioreg, no sudo), load; sparklines of
  the last 2 minutes for app CPU, app RAM, machine CPU and GPU, with a tick where each count update started (green =
  counter, blue = masks only). Samples go to `out/gui/resources_<stamp>.csv`; on exit the mean / peak summary is printed and
  the snapshot JSON carries it (`resources.summary` + `latest`). While the counter runs back-to-back the app sits at
  about 5 to 6 cores; with the counter off (RF-DETR only) about 3.5 to 4.
- **Result age**: the live video is never held back; the overlay is the latest update, and a green / amber / red
  "counter update N s old" badge at the top right says how stale it is (green under 12 s).
- **Snapshot** writes `deployment/out/gui/<stamp>_<source>_raw.png`, `_overlay.jpg` (what the screen shows, at 1080p) and
  `.json` (the update: per-stack raw pool, shown count, gate flags, per-head expectations, timings, and the full `viz`: boxes,
  per-head points, density as 96x96 lists, ROI).
- Side panel: source fps / stream fps, per-stack table (shown, raw, rings, OCC / warmup flags), ms per update, Hz, load status.

## Files

`app.py` (Flask server + CLI), `pipeline.py` (worker, overlay layers, MJPEG publisher, snapshot, the selectors' state), `sources.py`
(tunnel, ffmpeg and file sources), `index.html` (the page), `run_gui.sh` (env + launch); one level up `../modelzoo.py` (mask-model
registry, masker, loader) and `../macshim.py` (counter table + `reselect`).

## Notes

- Device is whatever `macshim.install('auto')` picks (currently CPU: MPS reads the heads low). The counter dominates CPU
  during an update (6 torch threads by default, see *Thread budget*); RF-DETR runs on onnxruntime CPU (4 threads) before
  it, not at the same time. In the GUI an update is about 6 to 7 s (RF-DETR 0.4 s). Another heavy job on the Mac (e.g. `qq
  eval`) pushes it to 9 to 10 s.
- The overlay is the latest update drawn on the live frame, so it lags a moving scene by one update (the counter takes
  seconds); on the static tray views that is invisible, on a file / folder that jumps between scenes it is not.
- Camera .129's autofocus after a fast zoom-in is a camera issue; the GUI does not touch it.
