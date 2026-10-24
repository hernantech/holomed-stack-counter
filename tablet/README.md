# Tablet app (iPad + Android)

The stack counter's live view on a tablet, as a Qt 6.11 / QML app with a C++ core. Design, phases and open risks:
[DESIGN.md](DESIGN.md).

**Status (2026-10-23):**
- **Offload works on this Mac, end to end:** the Mac app's tablet link (`mac/gui/tablet_link.py`), plus the app's desktop build rendering offscreen.
- **The iPad and Android builds** need the one-time setup below.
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

`tablet/jetson/tablet_feed.py` wraps the Jetson's frozen pool v1 `live_feed.py`. That is the bundle deployed on 2026-10-14; its sha256 matches `quinn_quentin_pool_v1/code`, and it may be older than dev-workstation's `colsr_fusion/deploy`.
- **Counts and outlines:** from its per-update `overlay()` call.
- **Video:** the camera's own 4K H.265 comes from a tee in its GStreamer pipeline (one RTSP session, no decode or encode for the tablet).

| | |
|---|---|
| deploy | `scp mac/gui/tablet_link.py tablet/jetson/tablet_feed.py tablet/jetson/tablet_live.sh user@agx:colsr_count/tablet/` |
| start | `~/colsr_count/tablet/tablet_live.sh` (tmux `colsr_tablet`, port 8770 on the tailnet address, log `~/colsr_count/logs/colsr_tablet.log`, the same outputs as before in `~/colsr_count/out/live`) |
| stop | `tmux send-keys -t colsr_tablet C-c` |
| restore the plain service | stop `colsr_tablet`, then `~/colsr_count/code/colsr_live.sh` |
| pairing code | in the log (`tablet link: pairing code ...`) |

The plain service that ran before, in tmux `colsr_live` from 2026-10-14:
- Its command: `cd ~/colsr_count/code && PYTHONPATH=~/colsr_count/pydeps TOKENIZERS_PARALLELISM=false ~/colsr/venv/bin/python live_feed.py --source rtsp://192.168.1.102:554/media/live/1/1 --codec h265 --precision fp32 --n 9 --save-every 25 --save-max 100 --out ~/colsr_count/out/live`.
- It had been failing since Oct 19 with "Error getting capabilities for device /dev/nvhost-nvdec": that long-running process had lost NVDEC. A fresh process decodes fine.

**Not on the Jetson:** live_feed has no pause, layer or model switches, so those commands answer "not on the Jetson". Camera switching isn't there either.

**First run (2026-10-23):** the iPad showed the camera's 4K at 20 fps, with the Jetson's counts and outlines every 1.6-2 s.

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

## USB

| tablet | how |
|---|---|
| Android | `tablet/build_android.sh --install --usb` (or `adb reverse tcp:8770 tcp:8770`), then connect the app to `127.0.0.1`, port 8770 |
| iPad | not yet: usbmux only dials into the device, so the app has to listen and the Mac dial it (phase 2 in DESIGN.md) |
| Jetson | its USB device-mode network (192.168.55.1); to be tested on hardware |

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
  - Android: `AMediaCodec` renders into an `AImageReader` (YUV_420_888). The two planes are uploaded as textures; a zero-copy path is planned.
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
