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
  screen (`qml/Setup.qml`, class `Setup`) instead: what is missing and where it goes, the fetch command, and a Fetch models
  button that runs `tools/fetch_models.py --group app` and opens the counter when everything is there.
  `--selftest` imports everything and loads both screens without weights (`QT_QPA_PLATFORM=offscreen` works), exit 0 = ok.
- Env: `pip install PySide6-Essentials "numpy==1.26.4"` in `colsr-mac` (PySide6 6.10.3, Qt 6.10.3; the Basic Quick Controls
  style is used because the native macOS style ignores custom colours). Closing the window or Ctrl-C quits cleanly in about
  a second: ffmpeg killed, the forwards it added cancelled, resource summary printed.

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
Flags: `--torch-threads 6` (counter CPU threads), `--stream-w 1280`, `--stream-fps 15`, `--min-area 4000`, `--min-rings 2`, `--n 9`,
`--mask-model ID` (default `seg7_432`), `--counter ID` (default `pool_v1`), `--registry PATH`, `--mask-cache 3`. An unknown or disabled
`--mask-model` exits with the reason (and the list of options).
Pacing: `--mask-period 2` (min seconds between RF-DETR-only updates when the counter is off; RF-DETR back to back would hold
about 4 cores) and `--count-period 0` (min seconds between counter updates; 0 = back to back, freshest overlay; set e.g. 3
to leave idle gaps and cut CPU). Turning "RF-DETR masks" off stops all model work (feed only, about 0.7 core).

## Mask-model and counter selectors

Two selectors, in the web header (**Mask model**, **Counter heads**, an amber "loading ..." note next to them, plus a Models card in
the side panel) and in the Qt Models tab (plus the footer). They switch at runtime, with the video running.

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
seconds so far); the old model and the counts keep running until the new one is ready, then it takes over and the tracks and median
history reset (the in-flight update is dropped, so counts from two models are never mixed). The last 3 models stay loaded, so
switching back is instant. A failed load (bad file) reverts the drop-down to the running model and shows the error.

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
| mask switch, first load | `t1s_all` (864 px): session 0.3 to 0.6 s + warm-up run 5 to 10 s; K1 (1296 px): session 0.4 s + warm-up 41 s while loaded. The video ran at 11 to 13 fps through the load (13 before), and the old model kept counting |
| first update with the new masks | one dropped in-flight update + one full update (about 11 s each on this machine) |
| mask inference (masks only part of an update) | `seg7_432` 0.6 to 0.9 s, `t1s_all` 3.6 to 5.2 s, K1 13 s (loaded machine) |

Both are in `/api/state` (`models`: options with enabled / reason / state / load times, selected, running, `last_switch`; the
result says which models made it) and in the snapshot json (`models`, and `update.mask_model` / `update.counter_heads`).

```bash
curl -s -X POST localhost:8765/api/select -H 'Content-Type: application/json' -d '{"mask":"t1s_all"}'
curl -s -X POST localhost:8765/api/select -H 'Content-Type: application/json' -d '{"counter":"quinn_x3"}'   # either or both
curl -s localhost:8765/api/models
```

## What it does

- **Source buttons**: Cam .102 (wide), Cam .129 (25x zoom), File / folder (type a path, Load). Switching is live, resets
  the tracks and drops the old overlay. A folder of png/jpg plays at 2 fps, a video at its native fps, both looping (tracks
  reset on each loop).
- **Tunnel**: on connect it checks the ssh master (`ssh -S ~/.ssh/agx-102.sock -O check user@agx`), restarts it with
  the standard recipe if it is gone (the Mac sleeping kills it), and adds its own forwards
  `127.0.0.1:18554 -> 192.168.1.102:554` and `127.0.0.1:18555 -> 192.168.1.129:554`. If the stream stalls for 10 s it
  restarts ffmpeg and re-checks the tunnel. Forwards that were already present are left alone at exit.
- **Decode**: `ffmpeg -rtsp_transport tcp -hwaccel videotoolbox ... scale=1920:1080:flags=area -> bgr24 pipe`, one reader
  thread keeping only the newest frame. About 20 fps from both cameras, about 22 % of one core.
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
  during an update (6 torch threads); RF-DETR runs on onnxruntime CPU (4 threads) before it, not at the same time.
  Measured on a quiet machine, one stack, `lc.count` alone: 4 / 6 / 8 / 10 threads = 6.1 / 5.9 / 5.8 / 5.8 s, so 6 costs
  about 0.1 s against all cores and leaves room for ffmpeg and the UI. In the GUI an update is about 7 s (RF-DETR 0.5 s).
  Another heavy job on the Mac (e.g. `qq eval`) pushes it to 9 to 10 s.
- The overlay is the latest update drawn on the live frame, so it lags a moving scene by one update (the counter takes
  seconds); on the static tray views that is invisible, on a file / folder that jumps between scenes it is not.
- Camera .129's autofocus after a fast zoom-in is a camera issue; the GUI does not touch it.
