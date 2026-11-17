# Tablet app (iPad + Android)

The stack counter's live view on a tablet, as a Qt 6.11 / QML app with a C++ core. Design, phases and open risks:
[DESIGN.md](DESIGN.md).

**Status (2026-10-23):**
- **Offload works on this Mac, end to end:** the Mac app's tablet link (`mac/gui/tablet_link.py`), plus the app's desktop build rendering offscreen.
- **The iPad and Android builds** need the one-time setup below.
- **Android (2026-10-28):** runs on the Lenovo Idea Tab Plus: built on home-mac, sideloaded, live 1080p video with
  overlays and controls over USB from the Mac app, profiled. See [Android tablet](#android-tablet-lenovo-idea-tab-plus).
- **On-device counting is dropped:** the tablet only shows and controls the compute (the Mac or the Jetson). The Core ML spike in `tablet/export/` is kept as research.

## Run it (offload over Wi-Fi)

1. **Server.** Start the Mac app with the tablet link on. It is off by default and listens only when asked:
   ```
   mac/gui/run_qt.sh --tablet            # or run_gui.sh (web UI) --tablet; port 8770
   ```
   The log prints the addresses, a 6-digit pairing code and the certificate's SHA-256 fingerprint:
   `tablet link: pairing code 123 456 (start); certificate SHA-256 06:51:32:D0:...`
2. **Install the app** on the tablet (see *Build and sideload*).
3. **Connect.** In the app's **Connect** tab, enter the Mac's address, port 8770 and the code, then press **Connect**.
   - Check that the fingerprint shown under the button matches the one in the Mac's log.
   - After that the tablet reconnects with its token, no code needed.
   - To revoke a tablet, delete its line in `out/tablet_link/devices.json` on the server.

**Server options:**
- `--tablet-host 127.0.0.1` listens only for USB (adb reverse).
- `--tablet-res 720p`
- `--tablet-codec hevc`
- `--tablet-bitrate 4M`

**What the tablet gets:**
- The server encodes the 1080p frames it is already processing, H.264 by VideoToolbox, about 4 Mbit/s, 1 s GOP.
- Each frame carries the pipeline's frame number, so the overlays line up.
- On every update it gets the same labels record a recording writes (`labels.jsonl`), plus the state about once a second.

**What the tablet controls:** Run / Pause / Off, the counter, segmentation and layer switches, the minimum point confidence, recording, a server snapshot, and the camera (wide view / zoom).

## The Jetson as the server

Since 2026-10-23 19:11 the Jetson runs **the Mac app's own pipeline on CUDA** (tmux `holomed_gui`, port 8770 on the tailnet address, the same pairing as before). The iPad gets the same controls as with the Mac: camera (cam102 / cam129), Run / Pause / Off, layers, mask model, recording, snapshot, plus the pile gate. Start, stop, deploy and what was checked are in [`jetson/README.md`](jetson/README.md).

| | |
|---|---|
| stop | `tmux send-keys -t holomed_gui C-c` |
| fall back to the old wrapper | stop `holomed_gui`, then `~/colsr_count/tablet/tablet_live.sh` (tmux `colsr_tablet`) |

**The old wrapper** (`tablet/jetson/tablet_feed.py`, kept as the fallback) wraps the frozen pool v1 `live_feed.py`: counts from its `overlay()` call, the camera's own 4K H.265 from a tee in its GStreamer pipeline. It has one camera fixed at start and no pause, layer or model switches; since 2026-10-23 it runs with `--min-rings 4` (a simpler pile gate).

The plain service that ran before it, in tmux `colsr_live` from 2026-10-14 (restore: stop the tablet server, then `~/colsr_count/code/colsr_live.sh`), had been failing since Oct 19 with "Error getting capabilities for device /dev/nvhost-nvdec": that long-running process had lost NVDEC. A fresh process decodes fine.

## Tailscale

Tailscale works as the link. The tablet connects to the server's tailnet address (`tailscale ip -4` on the Mac), port 8770.

First run on the iPad Pro 12.9" 4th gen (2026-10-23):
- The server was this Mac (counter on the GPU, looping clip). The iPad (iPadOS 26.7.1) reached it over the tailnet, routed directly over the LAN.
- It paired with the code, showed live video at 18 fps, received 8 count updates (2.8 s each) and drew the overlay.

## Background and reopen

**Keep running in the background** is a switch on the Connect tab, on by default.
- In the background the app stays connected: the video pauses and the counts and state keep coming. The video is back about 1 s after you return.
- On iOS a silent audio session holds the process. It mixes with your other audio and never interrupts it. This is for sideloading only; App Store review would need Picture in Picture instead.
- On Android a foreground service holds the process and shows the counts in its notification. Swiping the app away stops it.

**Reopened after a close:** the app reconnects to the last server, unless you pressed Disconnect, and comes back on the last tab. The recent-servers list keeps up to 6 servers, for example the Mac and the Jetson, each with its own pairing.

**Checked on the iPad (2026-10-23, live cam102 server on this Mac):**
- Sent to the background (Settings opened): still connected, and the server's encoder stopped. Back in the app: the encoder restarted.
- Process terminated, then relaunched without arguments: it reconnected by itself with the saved pairing.

## Android tablet (Lenovo Idea Tab Plus)

The test tablet is a Lenovo Idea Tab Plus (TB361FU): Android 16, MediaTek MT8755, 8 GB, 2560x1600 (1280x800 dp landscape).
Read over adb on 2026-10-28.

**It cannot decode the cameras' 4K.** Its HEVC and H.264 decoders stop at 2560x1440 (1080p at 60 fps). So the app tells the
server the largest picture it decodes, in its `pair` / `hello` (`"decode": {"hevc": [2560, 1440], "h264": [2560, 1440]}`),
and the server sends it a smaller stream:

| server | what this tablet gets | everyone else |
|---|---|---|
| Mac / Jetson app, camera passthrough | the link's encoded 1080p H.264 (`--tablet-res`, `--tablet-bitrate`) | the camera's own 4K HEVC |
| Mac / Jetson app, file source | the encoded 1080p H.264, as everyone | |
| AGX portal (`orin.example:8770`) | 1080p H.264, 20 fps, 4 Mbit/s, encoded on the AGX only while such a viewer watches | the native 4K HEVC |
| H100 relay (`h100.example:8770`, since `6d9df56`) | 1080p H.264, 20 fps, 4 Mbit/s: the H100 decodes the relayed 4K and re-encodes it (libx264, about 1.5 of its 26 cores) only while such a viewer watches | the native 4K HEVC |

The native stream, the uplink to the H100 (what it runs inference on) and the recordings never change. The iPad states no
limit and keeps the native stream everywhere.

**Build** on home-mac (`~/work/holomed/deployment`, `git pull --ff-only` first): `tablet/build_android.sh --install`. Its
defaults are that Mac's paths (Qt 6.11.0 `android_arm64_v8a` + `macos`, NDK 27.2.12479018, JDK 21 of Android Studio).
dev-workstation has no Qt 6.11 kits, only NDK r30 and no android-35 platform.

**On the tablet:**
- Install Tailscale and sign in: the AGX and the H100 listen on their tailnet addresses only.
- The app runs full screen (Android 15+ would otherwise draw it under the system bars).
- **Back** goes one step back: an open drop-down, then Glance mode, then a note's number pad, then the video mode (circle,
  note or draw), then the zoom. With nothing left it sends the app to the background like Home (still connected, counts in
  the notification). It never quits.

**Decoding on this tablet.** MediaTek's decoder hands an AImageReader surface a vendor buffer format (`0x7f000001`) that
Android cannot lock as YUV, so the app decodes into MediaCodec byte buffers instead (one copy, about 3 MB a frame at 1080p).

**Checked on the tablet (2026-10-28, USB from the Mac app, the cam102 clip encoded to 1080p H.264 at the pipeline's
16 fps, counter on):** pairing under its own name with its decode limits; video with overlays, full screen; the
whole UI fits at 1280x800 dp; the screen stays on while connected; 16 fps delivered with none dropped for the tablet;
the app keeps running in the background with the counts in its notification.

**What it costs** (adb, 2 min per phase; CPU in % of one core, the tablet has 8):

| | the app | MediaTek codec service | compositor | whole tablet | app memory (PSS) |
|---|---|---|---|---|---|
| live view | 67 % | 15 % | 17 % | 24 % of 8 cores | 420 MB (graphics 245 MB) |
| Glance | 68 % | 15 % | 17 % | 24 % | 426 MB |
| background (video off, counts on) | 8 % | 0 | 4 % | 7 % | 308 MB |
| baseline (app closed, screen on) | | | | 4 % | |

- In the app: the decoder thread (byte-buffer copy) 26 %, Qt's main thread (QML, texture upload, drawing) 16 %,
  MediaCodec's callbacks 14 %, the GPU driver 5 %, the TLS link 4 %.
- Clocks stayed low (little cores about 850 MHz of 2.0 GHz, big cores about 1.6 of 2.5 GHz). CPU / GPU 35 to 36 °C, skin
  28 °C after 2 min: no thermal pressure (longer runs not measured).
- Battery (Android's power model; the tablet was on USB, so no real drain): the app's CPU about 40 mAh an hour, the
  screen about 440 mAh an hour, of 10,200 mAh. The screen is almost all of it.
- Over USB the video rides `adb reverse`, so adbd adds some CPU that Wi-Fi would replace with its own.

**Still to check:** Wi-Fi + Tailscale to the AGX and the H100 (Tailscale is not on the tablet yet), Back on the device,
30 min in the background with the screen off, Glance readable across the room.

## Apple Pencil / stylus

On iPad and Android (S Pen) the stylus arrives in Qt as a tablet event, never as touch, and Qt Quick gives tablet events to
pointer handlers only: buttons and controls would not react to it, and a tap on a chip lying over the video would reach the
video's handlers instead. So the app handles it itself (`app/peninput.{h,cpp}`, installed from `Backend::bind`).

- **Acts as a finger** (iOS and Android only): each Pencil press, drag and release is turned into a mouse event carrying
  the same device and the tablet event is consumed. Hover (no button down) passes through untouched. macOS (the Mac
  viewer) and the desktop build do their own tablet-to-mouse synthesis, so nothing is converted there.
- **Glance and idle:** a Pencil press exits Glance and resets the 20 s idle clock, like a finger.
- **Palm rejection:** while the Pencil is down, or within `kPalmMs` (1500 ms) of its last event (hover counts), a finger touch
  that starts inside the video viewport is ignored until all its fingers lift: it does not exit Glance and pans and
  pinches nothing. Touches that start outside the viewport (buttons, the side panel) always work. The viewport is the
  `Rectangle` with `objectName: "viewport"` in `MainView.qml`; a finger on a zoom chip within the window is dropped too.
- **Zoom chips:** top right of the video, 56 px, hidden in Glance: **-** (when zoomed), the reset chip, **+**. **+** and
  **-** zoom 1.5x about the viewport centre through `Backend::zoomStep(factor, anchor)` (scale 1 to 8, the anchor point
  fixed, labels redrawn as after a pinch).
- **iPad double tap** (Apple Pencil 2 / Pro): `platform::attachPencilInteraction` adds a `UIPencilInteraction` to the window's
  view (`platform_ios.mm`; `pencilInteractionDidTap:` on iOS 17.0-17.4, `pencilInteraction:didReceiveTap:` from 17.5; the
  iOS deployment target is 17.0). The tap cycles the zoom 1x, 2x, 4x, 1x about where the Pencil last touched the video, else
  the viewport centre. It does nothing when Settings > Apple Pencil has the double-tap action off, and in Glance.

Not done: Pencil squeeze, hover effects, the clean-screen lock. Check on a device: a Pencil tap on a button, on the video
(pan, tap), on a zoom chip; a Pencil tap in Glance; a palm resting on the video while writing.

## Circle mode (20x PTZ)

Draw a loop around a region of the video with the Pencil or a finger and the 20x camera (feed `ptz20x`) slowly centres and
zooms until the region fills the frame. The server drives the camera; the tablet captures the region and sends it.

**Controls** (chips in the row at the top right of the video, 56 px, not in Glance; the row sits under the "counts are not
fresh" banner, which the camera moving puts up):
- **Circle:** only when the shown feed is `ptz20x` and the server's `state.ptz.ptz20x.enabled` is true. It toggles circle mode and
  shows in the accent colour while on. Never on the 5x feed or with an old server.
- **Back:** while `back_saved` is true or the state is `zoomed`. Returns the camera to where it was.
- **Stop:** while the state is `moving` or `returning`.
- A word next to them: Zooming…, Settling…, Returning…, the server's `msg` (for example "Lost the region"); while zoomed
  the `msg`, else "Back to full tray in N s" from `return_in_s`, else "Zoomed in"; in circle mode with nothing else to say,
  "Draw around a region". The Back chip's label stays "Back" (the server now returns to preset 1, the full-tray view).
- **Layers tab, Circle zoom time:** 4, 8 or 15 s, default 8, kept in the app's settings (`ptz/duration_s`). Limited to the
  server's `durations` when it sends them (the nearest offered time is used if the saved one is not).

**In circle mode** pinch, pan, wheel zoom and tap on the video are off, and one pointer draws:
- Once a Pencil has been used in the session (`PenInput`: any Pencil event) only the Pencil draws. A finger draws nothing, and
  the palm rejection above still applies. With no Pencil a finger draws. A second finger cancels the stroke. A desktop mouse
  draws too.
- The stroke shows live. On release its bounding box on screen is taken: under 24 px (the longer side) it is a tap and
  nothing happens. Otherwise the box is mapped to the source frame, fitted, shown dashed, and sent. The dashed box fades when
  the server state becomes `moving`, or after 2 s.
- Circle mode stays on after sending, to retarget. The Circle chip again, Android Back, Glance, another feed, PTZ turned off or
  a lost link leave it.

**Mapping** (all in C++, `Backend::viewToSource`, `ptz::fitToFrame`): a point of the viewport goes through `zoomRoot` (so the
tablet's own pinch zoom and pan count) to the unzoomed overlay frame, then `u = (x - ovX) / ovW`, `v = (y - ovY) / ovH`:
the frame the labels are drawn in. The box is grown about its centre to the frame's aspect and kept inside [0, 1]. A box has
the frame's aspect when its width over its height in pixels is W/H, which in 0..1 units is width = height: a square on the 16:9
frame, the 16:9 box on screen.

**Wire** (`cmd` op `ptz`, args always carry `"feed": "ptz20x"`; the reply is the usual one, an error is toasted):

| do | other args |
|---|---|
| `circle` | `box` `[x0, y0, x1, y1]` in 0..1 of the source frame, `duration_s`, `seq` (the server frame on screen when the stroke began; left out when unknown) |
| `back` | none |
| `stop` | none |

The optional `state.ptz.ptz20x` is `{enabled, state: idle|moving|settling|zoomed|returning|error, back_saved, durations, msg}`,
and on newer servers also `return_in_s` (whole seconds, while zoomed) and `home_preset`; both are parsed defensively (a value
that is not a whole number in range is ignored).
While the camera moves the server marks the feed paused, which the existing paused banner covers.

**Without a server:** `--replay` of a `{"t":"state","feed_id":"ptz20x","ptz":{"ptz20x":{"enabled":true,"state":"idle"}}}`
file shows the chips; a stroke prints `replay: would send {...}` instead of sending it. Checked 2026-11-17 on the Linux desktop
build (Qt 6.11 gcc_64 under Xvfb, real pointer events): chips and words for idle / moving / zoomed / error, the stroke, the
dashed box and its fade, a tap doing nothing, the box with the tablet zoomed 1.5x (the sent box matched a hand computation),
Back and Stop commands, the zoom time and its persistence, Glance leaving circle mode. Finger and Pencil event handling
(second finger, finger after the Pencil) was driven through Qt's real event pipeline with synthetic touch and tablet events.

**TOTAL line** (Count tab; unrelated to the camera, added on this branch): above the island rows (the display rows whose id is
`t<digits>`, as TrayVision builds them), in the headline's style: the label "TOTAL" and the value large. The value is the sum
of the rows that have a number; if some have none it reads "≥S" with a small note "N not read", and "–" when none has one.
The tint is the ok colour when every island is ok, else the unknown tint (an island with no number or unknown), else the check
tint. It is greyed and struck through with the other counts when they are not fresh. Shown only with at least two island
rows: with none or one, and for other models such as the needle displays, it is hidden (their headline already says it). The
logic is `islands::total` (`app/islandtotal.cpp`, kept out of the model-agnostic `display.cpp`); the QML only binds `ui.total*`. No server change.

**Check on a device:** the Circle chip appears only on the 20x feed with PTZ on, and not in Glance; a Pencil loop draws under the
tip with no lag and a palm resting on the glass draws nothing; a finger loop works before the Pencil is used and not after; a
second finger cancels; a tablet pinch-zoomed in before entering circle mode still sends the box that is on screen; the dashed
box lies on the circled region and fades when the camera starts; Stop, Back and the status word follow the camera; an error
reply shows in the footer.

## Stats tab

The fifth tab of the side panel (Count, Layers, Connect, System, **Stats**): what this tablet has observed and done, collected on the
tablet from messages it already receives (`labels` with `display`, `state`, command replies, the link, the video decoder). **No server
change.** The collector (`app/analytics.*`) needs no UI; the page (`app/statsview.*`, `qml/StatsPage.qml`, `qml/StatsChart.qml`) only
reads it. The panel is wider while the tab shows; the tab is hidden with the panel in Glance.

It is built around the clinical-metrics review (`docs/reports/clinical_metrics_gpt6astra_2026-11-17.md`): everything is an **estimate**,
a received observation, not a count record and not clinical truth. It never shows "safe to close", a retained-item probability,
dwell times, utilisation rankings, time saved or an accuracy percentage.

**What the page shows, in this order**
1. **Latest estimates:** every island row of the feed shown (`display.rows`), the state in words (settled, settling, check, held,
   unread), the TOTAL as "subtotal of readable estimates" ("≥S" when some island is unread, never 0), and the age of the
   *measurement* (a TrayVision heartbeat repeat, `engine.vote.heartbeat`, is not a new measurement), with when the record last repeated.
2. **Estimate history:** discrete timelines, the tray (island rows) and the needle series apart; range 15 min / 1 h / 24 h and a
   feed picker. The line is the TOTAL (else the headline); it is a step per distinct estimate, never interpolated, and it **stops** at
   every gap: stale, paused, camera away (the 20x camera not idle, or paused with a camera reason), link lost, a feed switch, and an
   island-id (`engine.islands_epoch`) change. Gaps are shaded and named. A bar under the tray line shows the islands to check or unread;
   markers: count points (named flags), notes, observed changes, camera moves, model changes. Dots: filled settled, hollow settling,
   square check.
3. **Observed estimate changes:** "t2 8 → 7", only between completed votes (state ok, a whole number) of the same island in the
   same epoch, never across a gap; each with the bounds in time ("between 11:03:03 and 11:03:18"), labelled "observed estimate change".
4. **To check or unread:** the number now (check, unread) and for how long.
5. **Count points** (see below), **operator notes beside the model's reading** (`state.notes.recent`: time, device, island, note, model
   value, difference; counts of pairs, no accuracy), **observation availability** (time-weighted: observing / stale / paused / camera
   away / link lost, with the denominator and what was excluded; "this tablet's observation session"), **needle observations** by
   version (record alerts only if the record has them), **Diagnostics** (decoded and received fps, kbit/s, frames dropped, round trip
   from the link's ping/pong, record age, overlay lag behind the picture in ms, decoder resets and errors, every 5 s), then the
   **event list** (newest first, filters All / Counts / Camera / Notes / Link, 30 rows and "Show more" up to 500, a `ListView` on a C++ model).

**Surgery sessions (client side, per tablet).** "Start session" (optional label: room or procedure, **no patient data**) opens one,
"End session" closes it. The open session survives a restart: the tab offers Resume or End; a session with no activity on the tablet
for 12 h is ended by itself with a visible note. A session records an id, start / end, the label, the server host and name and the
device. Everything collected while one is open carries its id; the rest is still collected and shows as "no session". The selector
chooses the last 24 h or a session (the current one, or an earlier one still in the last 24 h). One session can span several surgeries
or one: it is the operator's call.
**Count points** (Initial count, Cavity closure, Final count, Other count with a name) snapshot the current per-island estimates
(values, states, measurement age), the TOTAL / headline, the needle observation and the observation tier, with the time. **Count
confirmed** attaches an optional manual total and a discrepancy note (no patient data) to the newest point. The table shows each
point's estimate beside the manual total and the change since the previous point (estimates compared only when neither is a
subtotal). A tablet-side record, separate from the server's notes.

**Collected** (`Analytics`, fed from `Backend`):
- *Estimates:* per labels record: feed, model and version, island-id epoch, headline, TOTAL, every island row (id, title, value, state),
  vote state, alerts if the record has them, wall clock and monotonic receipt time, the time of the last real measurement. A record
  identical to the last is kept only every 10 s (and a heartbeat repeat or a note's republish, same `seq` and `uid`, is not a new
  measurement); one that differs at once.
- *Observation tier* (once a second, written on change): fresh, stale, paused (reason), ptz (camera away), lost (link detail), off (not
  connected by choice), wait (no estimate yet); `off` and `wait` are not counted in the availability denominator.
- *Events:* connect / reconnect / lost / disconnect / pairing (with the server host and name), model, counter and device changes, the
  counter switch, power paused / resumed with its reason, the feed shown, PTZ transitions (with the server's message), banners
  appearing, notes of other devices (de-duplicated by timestamp, island, device), and this tablet's own commands with their replies
  (ptz, annotate, ink, action, power, record...), including a command that could not be sent.
- *Link samples* every 5 s while connected; *session records* every minute; *observed changes* and *count points* as above.

**Where, caps.** JSON Lines in the app's data folder, `stats/YYYY-MM-DD.jsonl` (iOS: the app container; Android: the app's files
folder), one object per line, kind in `k` (`o` estimate, `t` tier, `e` event, `n` note, `c` change, `l` link, `p` count point, `s`
session). Written in batches (at most one every 2 s, and when the app leaves the foreground) from a thread of its own, so a slow disk
cannot stall the picture. **30 days or 50 MB**, whichever comes first: the oldest day file is deleted first, never today's. The last
24 h are read back when the app starts (also on that thread). `--stats-dir DIR` keeps the files elsewhere (tests).

**Export CSV** writes one long-format CSV (a `kind` column: session, estimate_headline / _total / _island, change, note, event, tier,
link, countpoint / _headline / _total / _island; the columns include time, monotonic ms, session, feed, series, model, version, epoch,
island, value, state, measured, before / after / before_time, model_value, manual_total) for the chosen session, or for the 15 min /
1 h / 24 h range when the selector is on the last 24 h, then opens the platform share sheet (`platform::shareFile`: iOS
`UIActivityViewController`, a popover on the iPad; Android an `ACTION_SEND` chooser through the manifest's FileProvider, `ShareHelper.java`).
On the desktop it saves to `~/Documents/HoloTablet-stats/` and the footer shows the path. Free text starting with `=`, `+`, `-` or `@` gets a
leading quote. **Clear** asks first, then deletes every stored file and the open session.

**Checked 2026-11-17** on the Linux desktop build (Qt 6.11 gcc_64 under Xvfb, real pointer events): `--replay` of the fixtures; a
saved 90 min data set (camera away, stale, paused, lost gaps, an island-id change, observed changes, notes, count points, a resumable
session); and live against a scripted fake tablet-link worker (TLS, the real protocol: pairing, ping / pong, state, heartbeat and
completed labels, a camera move with the camera-moving pause, a banner, a note from another device, a dropped link and the
reconnect). Session start, count points, Count confirmed, the CSV, filters and Show more worked; the panel with five tabs at 1366x1024 and
1280x800.

**Not done / follow-ups:** sessions older than 24 h cannot be opened in the selector (their files are kept, only the last 24 h are
loaded); the notes list holds the ten the server sends, so older notes are not in the pairs; no state at the count point is attached to
a note; the timeline is not zoomable or tappable; manual-count participants, scope, inventory and add-ons, and a server-side case
record, are the server's (review section 4).

**Check on a device:** the share sheet opens with the CSV (iPad: as a popover in the middle of the window; Android: the chooser)
and the file arrives intact; the charts are readable at arm's length (dots, gap words, the 12 px axis text, the check bar); scrolling
the tab stays smooth with 24 h of data (open the tab after the app has run a long case) and the video does not hitch while it is open;
the on-screen keyboard for the label, manual total and note fields does not hide the field in use; Resume after force-closing the
app mid-session; the iPad and the smaller Android tablet both show the five tabs without the tab bar scrolling.

## Island notes

An operator taps an island (a counted group of instruments), types a number, usually their own count, and it shows beside the
model's count for every viewer; the server logs every entry. A note never changes the model's number, the headline or the
TOTAL. **Only the H100's viewer link has it** (`docs/display.md` (e), notes-server branch); with no `state.notes` the Note chip
is not offered and the tablet only shows the row note. Code: `app/notes.{h,cpp}` (the state record, the list, the command's
args), `Backend` (mode, pad), `Overlay::rowAt` (the hit-test), `qml/NumPad.qml`.

**Video modes.** Circle, Note and Draw are modes of the video, one at a time: `ui.videoMode` is `""`, `circle`, `note` or
`draw`; entering one leaves the other. While one is on the picture's pinch, pan, wheel zoom and tap are off (the zoom chips
stay); leaving it brings them back. Glance, another feed, a lost link, the feature going away (the server drops `state.notes`
or `state.ink`, the PTZ is turned off) or Android Back leave the mode. A mode that cannot be on now is refused.

**What the display carries** (parsed model-agnostically in `display.cpp`, no model name): a shape's optional `row` (the row it
stands for) and `note` (1 to 12 characters). A shape's note is drawn as an accent pill with a pencil, "✎ 7", right of its label
pill (the label keeps room for it at the view edge). The row's own `note` ("Noted 7 (model 8) · …") is shown by the panel row as
before; `model_note` is ignored. A bad `row` or `note` is ignored, not fatal (the outline is still drawn). The tablet applies
every `labels` record, whatever its `seq`: after a note the server republishes the labels with the same `seq` and `uid`, and the
pill appears from that record.

**Note chip** (56 px, in the chip row, not in Glance): shown when `state.notes.on` is true, the link is up and the display has
row-linked shapes (it rides over a display that blinks out for under 1.5 s).

**In Note mode** a tap (a finger, or the Pencil; palm rejection above still applies, and unlike the other modes a finger may tap
after the Pencil has been used) finds the island under it:
- `Overlay::rowAt`: the smallest row-linked polygon or box that contains the point; else the nearest row-linked shape or pill
  within 24 px on the glass (so the margin is the same at any zoom); else none, and the footer says "Tap inside an island".
  A press that moves 24 px or more is not a tap.
- A hit opens the **number pad** on the side of the video away from the island: keys 0 to 9, Clear, Cancel and a wide Send (all
  88 px), a large readout, the title "<row title> · model <row value>" ("model –" for an unread island). An island that already
  has a note opens with it (the first digit replaces it) and a **Remove note** button. Digits stop at 999 (or the server's
  `max`); no leading zero. Tapping another island moves the pad there; Cancel, Android Back, or the island going away close it.
- **Send** sends `annotate`; **Remove note** sends it with `value: null`. There is no optimistic pill: the pill, the row note
  and the Notes list change when the server's record does. The reply ("Noted 7", "Cleared", or the error) is toasted.

**Notes list** (Count tab, under the rows and the action buttons): up to the 10 newest entries of `state.notes.recent`: time
(this tablet's clock), island title, the value large (or "cleared"), then "model 8 · who entered it". Hidden when there are none.

**Wire** (`cmd` op `annotate`):

| args | |
|---|---|
| `feed` | the `feed_id` of the labels the operator tapped on |
| `island` | the row id, e.g. `t2` |
| `value` | an integer 0 to 999, or `null` to clear (always present) |
| `seq` | the `seq` of the labels on screen (left out when unknown) |

`state.notes` is `{on, max, recent: [{ts, island, title, value|null, model|null, by}]}`.

**Without a server:** `--replay` of a `state` with `notes` (and `ink`) plus the `tv_noted.labels.json` fixture of the server branch
(`tests/fixtures/display/`) shows the chips, the pills and the list; a Send prints `replay: would send {...}`.

**Checked 2026-11-17** on the Linux desktop build (Qt 6.11 gcc_64 under Xvfb, real pointer events), both on replays and against a
local H100-style worker (`tools/link_soak.sh` with `ENGINE=reference VIEWERS=<port>` of the notes-server branch, the stub decoder
so no picture): Note chip and mode, a miss, the pad on either side, typing, Send (the pill, the row note and the list followed
the server's republished labels; the worker's `notes.jsonl` had the `set` with the model's value and `seen_seq`), a pre-filled
pad, Remove note (`clear`, `prev` 7), exclusive modes, Glance and a feed change leaving the mode, no chips without
`state.notes` / `state.ink`, a same-`seq` labels record showing its note.

**Check on a device:** the pencil glyph in the pill renders (the font has U+270E); a Pencil tap and a finger tap both find the
island; the pad's 88 px keys are comfortable with gloves and the pad sits on the far side; tapping between islands finds the
nearer within a thumb's width; Send, then the pill appears on the other tablets too; Back closes the pad, then the mode.

## Drawing

Draw on the video with the Pencil (or a finger) and the strokes show on every viewer of the feed, in the same place on the
picture whatever each tablet's zoom. **Only the H100's viewer link has it** (`docs/display.md` (f)); without `state.ink` the
Draw chip is not offered and nothing is drawn. Code: `app/ink.{h,cpp}`, `Backend` (queue), `app/overlay_ink.cpp` (the layer).

**Showing it, in every mode (Glance too):** all of `state.ink.strokes` (for the feed shown) as polylines in the accent
colour (or the stroke's own `color`), 3 px on the glass, in source coordinates inside the zoomed item, so they zoom and pan with
the picture like the labels. Under the pills, over the outlines. The server's list replaces the tablet's every time (an empty
list clears it); ink for another feed than the one shown is not drawn.

**Draw chip** (56 px, in the chip row, not in Glance): shown when `state.ink.on` is true, the link is up and the ink is for the
feed shown. In draw mode **Undo** and **Clear** chips appear and a small pill says "N marks · by <name>" ("by 3 tablets" for
several), or "Draw on the picture" with none.

**In draw mode** the video's gestures are off and one pointer draws, through the same stroke layer as circle mode
(`CircleCapture`): once a Pencil has been used in the session only the Pencil draws (a finger draws nothing; with no Pencil a
finger draws), a second finger cancels the stroke, a desktop mouse draws.
- The stroke shows live. On pen-up it is mapped to the source frame (through the tablet's own zoom and pan: the same mapping as
  circle mode), the part on the picture kept (what lies on the bars beside it is dropped, each piece a stroke of its own), thinned
  to at most 512 points at about a pixel, and **sent as `ink add` with that stroke**. A stroke of fewer than two distinct points
  is nothing.
- **One command in flight; the rest queued**, in the order made: adds, Undo and Clear keep their order. A stroke stays drawn from
  pen-up, and is replaced by the server's own copy when its state arrives (a push at once) or after 2 s. A refused add (an
  error reply, for example "too much ink on this feed (64 strokes): undo or clear first") is dropped and toasted; a command nobody
  answers for 8 s is dropped too; a lost link drops the queue. A successful add is not toasted: the stroke is the feedback.
- **Undo** removes this tablet's last add (the server's rule; "nothing to undo" is toasted). **Clear** removes all ink of the feed,
  whoever drew it, and asks first with the action sheet's confirm ("Remove all N marks on this view, including those drawn on
  other tablets?", Clear / Cancel, 88 px) shown over the video where the Pencil is, not down the Count tab.

**Wire** (`cmd` op `ink`; args always carry `feed`, the feed the strokes were drawn on):

| do | other args |
|---|---|
| `add` | `strokes` (1 to 8, each 2 to 512 `[x, y]` in 0..1 of the source frame, 4 decimals), `color` `"accent"`, `seq` (the server frame on screen when the stroke began; left out when unknown) |
| `undo` | none |
| `clear` | none |

`state.ink` is `{on, feed, rev, max, strokes: [{id, by, ts, color, points}]}`. The server clears a feed's ink on a camera move, a
reconfigure or a lost link (the tablet just receives the empty list).

**Checked 2026-11-17** (same setup as Island notes): strokes drawn live and sent as one `add` each on pen-up (the command printed
by `--replay`, and on the live worker a second viewer saw the strokes with `by` the tablet's name and the worker wrote `ink_add`
with its still), four strokes in a row queued and all arrived, zoomed in 1.5x the stroke landed where the pointer was (it
matched a hand computation), Undo and Clear (with the confirm; Cancel sends nothing), the ink staying in every mode and in
Glance, Draw replacing Circle, the chip row wrapping on two lines in the worst case (ptz20x, zoomed, draw mode).

**Check on a device:** the live line has no lag under the Pencil tip and a resting palm draws nothing; a finger draws before the
Pencil is used and not after; the committed stroke does not jump when it passes from "mine" to the server's copy; strokes
drawn on one tablet appear on the other at the same place on the picture; Clear's sheet is reachable with the Pencil.

## USB

| tablet | how |
|---|---|
| Android | `tablet/build_android.sh --install --usb` (or `adb reverse tcp:8770 tcp:8770`), then connect the app to `127.0.0.1`, port 8770 |
| iPad | not yet: usbmux only dials into the device, so the app has to listen and the Mac dial it (phase 2 in DESIGN.md) |
| Jetson | its USB device-mode network (192.168.55.1); to be tested on hardware |

## RealSense setup on the Jetson

The updated portal client can save USB serial/color-profile settings or a private
RTSP URL under **RealSense setup (on the Jetson)**. Setup works through local and
cloud viewers and preserves the current view/forwarding policy. See the
[client setup guide](../docs/client-source-setup.md) for activation, status, storage
and restart behavior. These controls require rebuilding/installing the app.

## Build and sideload

All builds use the Qt kits in `~/Qt/6.11.0/{macos,ios,android_arm64_v8a}`. CPU-heavy steps run through `build/heavy.sh` when it exists.

| target | command | needs (once) |
|---|---|---|
| Mac desktop (development, tests) | `tablet/build_mac.sh` | Xcode command line tools |
| iPad | `tablet/build_ios.sh --install` | an Xcode that supports the iPad's iPadOS (26.x needs Xcode 26), an Apple ID in Xcode › Settings › Accounts (a free personal team works, its profiles last 7 days), and Developer Mode on the iPad (Settings › Privacy & Security). On first launch, trust the developer in Settings › General › VPN & Device Management. |
| Android | `tablet/build_android.sh --install` | Developer options + USB debugging on the tablet. The first build downloads Gradle, and KDAB's prebuilt OpenSSL for TLS (into `build/third_party/`). |

**Desktop test without a window:**
```
tablet/build_mac.sh --snapshot 127.0.0.1:8770 --code 123456 --out shot.png
```
It renders the app offscreen through Qt's RHI on Metal, connects, waits, saves a PNG, and prints frames drawn and labels received.

## How it is built

- **Video:** decoded in hardware, never by the CPU.
  - Apple: `VTDecompressionSession` produces `CVPixelBuffer`s, which go through `CVMetalTextureCache` to Metal textures. No copies.
  - Android: `AMediaCodec` renders into an `AImageReader` (YUV_420_888), both sized from the stream. The two planes are uploaded as textures; a zero-copy path is planned. Its input queue holds the server's whole catch-up GOP.
  - `Nv12Node` (a `QSGRenderNode` on QRhi) converts YUV to RGB in a fragment shader.
  - The display keeps only the newest frame.
- **Overlay:** a C++ port of `mac/gui/overlay_draw.render_record`, drawn by Qt Quick on the GPU:
  - stack outlines (teal counted, coral obstructed, grey not a stack), instrument outlines, CoLSR boxes, head points;
  - the density heatmap (inferno);
  - count and instrument tags.
- **No JavaScript in the QML.** The rule is the same as `mac/gui`: bindings to `backend.ui.*` and model roles, plus `State`s. Controls are found by `objectName` and connected in C++ (`Backend::bind`).
- **Threads:**
  - the link (TLS socket) and the decoder input run on one thread;
  - decoded frames land in a one-slot hand-off to the render thread;
  - everything else is on the GUI thread.

| file | what |
|---|---|
| `app/linkclient.*` | the TLS link: framing, pairing / token, fingerprint pin, pings, reconnect |
| `app/vtdecoder.mm`, `app/metaltex.mm` | VideoToolbox decode, zero-copy Metal textures |
| `app/mcdecoder.cpp` | Android MediaCodec decode |
| `app/nv12node.*`, `app/videoitem.*`, `app/shaders/` | the video on the GPU |
| `app/overlay.*`, `app/qml/Overlay.qml` | labels to GPU-drawn overlay |
| `app/viewmodel.*` | `Pipeline.state()` to wording and colours (the same as `mac/gui/qt_view.py`) |
| `app/backend.*` | glue, settings, control binding |
| `app/snapshot.*` | the offscreen desktop test |
| `platform/` | iOS `Info.plist`; Android manifest (landscape, `allowBackup=false` so pairing tokens never leave the device) |

## Security notes

- **The link is off unless `--tablet` is given.** It uses TLS 1.2+ with a self-signed certificate made once (`out/tablet_link/`, key 0600). The tablet pins the certificate by its SHA-256 at pairing.
- **Pairing and tokens:**
  - The pairing code rotates after use and after 5 wrong tries.
  - Tokens are 32 random bytes. The server stores only their SHA-256, and never logs them.
- **What reaches the tablet:** camera credentials never do. The tablet also never sees the pairing code in the state it receives.
- **Development builds** keep the token in the app's private settings. A move to the Keychain / Keystore comes before any distribution.

## Display lists

The server decides the headline, shapes and labels, Count rows and Details, banners, layer names and defaults,
and action labels/confirmation/input. The tablet applies its own freshness styling and local layer overrides.
The frozen contract is [docs/display.md](../docs/display.md). With no display, the legacy view stays in use;
with no worker list, the Worker section stays hidden. Global banners precede feed banners, and global actions
send a null feed. Notifications are once per scope/id in the current 256-entry app-run history, including across reconnects.

These commands require a rebuilt Mac app; they have not been rendered on the Linux implementation machine.
Run from the repository root. `--replay` accepts a message object or an array of message objects, can be repeated,
and applies files/messages in order. It does not connect or send commands. `--state` and `--replay` snapshots wait
only for `--after`, not for video; bad input or failure to save exits nonzero. Files draw over an empty video area.

| Fixture | Expected view |
|---|---|
| `tv_final.labels.json` | Values 4, 8, 9, –; third row Check with reads in Details, fourth unreadable; unknown total; four pills; a TOTAL "≥21" with "1 not read" above the rows. |
| `tv_noted.labels.json` | The `tv_final` read with two operator notes: the second pill carries a note 7, the third 10; their rows read `Noted 7 (model 8)` and `Noted 10 (model 9) · Check: reads 9, 10, 9`; values, states and the unknown total unchanged. |
| `tv_provisional.labels.json` | Total 12, settling; Read 1 of 3; two settling rows; a TOTAL 12 above them. |
| `needle.labels.json` | Held 34, dashed box, cell dots and labels, two alert/warning banners, three layer switches, New box confirmation. |
| `needle_v135.labels.json` | Visible needles 2 with the note "6 of 40 cells not detected", solid box outline labelled 2, two cell dots, one teal notice banner (and one notification for it), two layer switches, no action button. |
| `legacy.labels.json` | Existing stack estimate 8, legacy layer controls, no display headline/banners/actions. |
| `global.state.json` | Global expected-count headline, alert, number/text/disabled-choice actions, above feed content. |
| `workers.state.json` | System Worker selector with active Thor box and idle H100; no global display. |

```bash
build/tablet-mac/HoloTablet.app/Contents/MacOS/HoloTablet --snapshot final.png --replay tests/fixtures/display/tv_final.labels.json --after 2 --tab 0
build/tablet-mac/HoloTablet.app/Contents/MacOS/HoloTablet --snapshot provisional.png --replay tests/fixtures/display/tv_provisional.labels.json --after 2 --tab 0
build/tablet-mac/HoloTablet.app/Contents/MacOS/HoloTablet --snapshot layers.png --replay tests/fixtures/display/needle.labels.json --after 2 --tab 1
build/tablet-mac/HoloTablet.app/Contents/MacOS/HoloTablet --snapshot needle_v135.png --replay tests/fixtures/display/needle_v135.labels.json --after 2 --tab 0
build/tablet-mac/HoloTablet.app/Contents/MacOS/HoloTablet --snapshot legacy.png --replay tests/fixtures/display/legacy.labels.json --after 2 --tab 0
build/tablet-mac/HoloTablet.app/Contents/MacOS/HoloTablet --snapshot global.png --replay tests/fixtures/display/global.state.json --replay tests/fixtures/display/needle.labels.json --after 2 --tab 0
build/tablet-mac/HoloTablet.app/Contents/MacOS/HoloTablet --snapshot workers.png --replay tests/fixtures/display/workers.state.json --after 2 --tab 3
build/tablet-mac/HoloTablet.app/Contents/MacOS/HoloTablet --snapshot glance.png --replay tests/fixtures/display/tv_provisional.labels.json --after 2 --glance
build/tablet-mac/HoloTablet.app/Contents/MacOS/HoloTablet --snapshot fallback.png --replay tests/fixtures/display/needle.labels.json --replay tests/fixtures/display/legacy.labels.json --after 2 --tab 0
```

For interactive inspection, omit `--snapshot`; `--tab` and `--glance` also work with interactive replay.
An action sheet can be opened in replay, but submission cannot reach a server. For choice input, use a local copy
of the global fixture with that action enabled; keep the contract fixtures unchanged.

### What to check on a device

- Build Mac, Android and iOS: Qt/QML compilation, native notification APIs and Android activity registration.
- Every fixture looks as its table row says, including Details, labels, text wrapping and all layer switches. In local fixture copies, test literal markup-like text and overlapping point/outline entries in both list orders.
- Switching to a legacy model or an old server leaves no previous display element behind, including the Android keep-alive count while the next result is pending; global absence clears global content. Legacy pulse timing and panel spacing stay unchanged.
- Stale, paused and lost tiers grey and strike display values; lost outlines dash; explicit disconnect clears displays.
- An action with confirm, a number input with the on-screen keyboard, text/choice input, validation errors and an error reply work; success replies toast their message. A changed action definition or removed action closes its open sheet; unchanged updates preserve typed input.
- One notification with sound per alert banner on Android and iOS, foreground and background; initial permission approval retains the first alert; reconnect repeats do not notify, new ids do.
- Glance shows the headline, including long labels/notes; zoom keeps pills and points at a constant on-screen size.
- The worker picker with `workers.state.json` shows the current worker; current-row picks do nothing; other picks wait for applied state on a live server.

Local verification (source checks do not compile Qt/QML or exercise platform APIs):

```bash
python -m pytest -q tests/test_tablet_display_core.py tests/test_tablet_display.py tests/test_tablet_overlay.py tests/test_tablet_campaign_selector.py tests/test_tablet_link_decode.py tests/test_offload_source_ui.py tests/test_offload_viewer_portal.py
```
