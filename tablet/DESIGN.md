# Tablet app (iPad + Android): design

Status: draft, 2026-10-23, branch `feature/tablet`. The app is sideloaded during development. It is not distributed yet.

## What it is

The stack counter's live view runs as an app on an iPad and an Android tablet. **The tablet only shows and controls the
compute**: the counting runs on a server, the Mac app (`mac/gui`) or the Jetson AGX Orin, over Wi-Fi, Tailscale or USB. The
tablet shows the video and the labels (stack outlines, counts, points, density) and sends the controls (Run / Pause / Off,
layers, counter / mask / device selection, recording, camera).

On-device counting was **dropped** (Alex, 2026-10-23). The Core ML spike in `tablet/export/` stays as research: every model
converts to fp32 Core ML at parity on the Mac GPU, and the Mac app is testing the Core ML heads.

**Constraints:**
- **Light.** Video is decoded in hardware (VideoToolbox / MediaCodec) and drawn on the GPU (Metal / Vulkan / GLES through Qt's RHI). Overlays are drawn on the GPU by Qt Quick.
- **No per-frame CPU work on the display path.** No pixel copies on the CPU where avoidable, no web view, no JavaScript.
- **JavaScript-free QML.** The rule is the same as `mac/gui` (README, *No JavaScript*): literal values, bindings to model roles or backend properties, and `State`s. No functions, no signal handlers, no `Canvas`. All logic is C++. Controls are found by `objectName` and connected from C++.
- **Counter numerics stay fp32.** On the Orin, fp16 failed the pre-registered rule (97.5 % identical counts, MAE 0.091 -> 0.100; `quinn_quentin_pool_v1/DEPLOY.md`). The Neural Engine and default fp16 GPU paths are therefore out for the counter.

## Stack

- **Qt 6.11.0** with C++17. Kits are in `~/Qt/6.11.0/{macos,ios,android_arm64_v8a}`. Modules: Quick, QuickShapes, ShaderTools, Network. Qt Multimedia and QtWebSockets are not used; the decode path and the link are our own.
- **Build:** one CMake project, `tablet/`.
  - The macOS desktop build is used for development and offscreen tests.
  - iOS builds with Xcode, Android with NDK 27 and the SDK in `~/Library/Android/sdk`.
- **Licensing:** Qt is LGPLv3 here. That is fine for internal sideloading. On iOS the libraries are linked statically. Before the app goes to anyone outside the team, decide between a commercial Qt license and LGPL relinking compliance.

## Layout

```
tablet/
  DESIGN.md, README.md        this file; build + sideload how-to
  CMakeLists.txt              one app target: HoloTablet
  app/
    main.cpp                  app setup, --snapshot (desktop offscreen render to PNG for tests)
    backend.{h,cpp}           view model: state, list models, objectName binding of controls (no JS in QML)
    link/                     offload client: TLS socket, framing, pairing, commands
    video/                    decoder interface + VideoToolbox (Apple) / AMediaCodec (Android); VideoItem (GPU NV12 -> RGB)
    overlay/                  labels -> stacks/instances/points/density models, in view coordinates
    qml/                      Main.qml + components (Theme, Btn, Toggle, Seg, TabBtn, Chip ... from mac/gui/qml, touch-sized)
    shaders/                  nv12.vert/.frag (compiled to .qsb at build time)
    platform/                 ios/ (Info.plist, keep-awake), android/ (manifest, keep-awake)
  core/                       plain C++ (no Qt): H.264/H.265 bitstream helpers, RTSP/RTP client, on-device pipeline (later)
  export/                     model conversion + parity scripts for on-device (Core ML first), REPORT.md
mac/gui/tablet_link.py        the offload server, inside the existing Mac app (off by default)
```

## Offload link

The server listens only when asked: `--tablet [PORT]`, default port 8770. It never sends camera credentials.

**Transport.** TLS 1.2+ over TCP, using the Python stdlib `ssl` on the server and `QSslSocket` on the tablet. Each message is framed as `u32 length | u8 type | payload`, little-endian, where the length covers the type byte plus the payload. WebSocket would add a dependency and nothing we need, since no browser is involved.

| type | direction | payload |
|---|---|---|
| `0x01 JSON` | both | one JSON object with a `"t"` field (below) |
| `0x02 VIDEO` | server -> tablet | 16-byte header `seq u32, pts_us i64, flags u8 (bit0 key), 3 reserved`, then one H.264 / H.265 access unit in Annex-B. Keyframes carry SPS/PPS(/VPS). |

**JSON messages:**
- **tablet -> server:**
  - `pair {code, device, name, decode?}`, first time only
  - `hello {token, device, v:1, decode?}`
  - `decode` (optional, sent by the Android app): the largest picture the tablet decodes per codec,
    `{"hevc": [w, h], "h264": [w, h]}`. A tablet that states it and cannot take the camera's stream gets an encoded
    1080p stream (below); without it, the native stream as before.
  - `cmd {id, op, args}`. `op` is one of `power`, `toggle`, `counter`, `mask_model`, `device` (cpu / metal), `record`, `snapshot`, `source` (cameras only), `portal`, or `action` (server-defined buttons). It mirrors `mac/gui/app.py`'s `/api/*`.
- **server -> tablet:**
  - `paired {token, server}`
  - `welcome {server, video:{codec,w,h,fps}, frame:{w:1920,h:1080}}`
  - `state {...}`: a trimmed `Pipeline.state()`, about 1 Hz and on change
  - `labels {...}`: exactly `recorder.label_record(r)`, the recording's `labels.jsonl` record, on every update
  - `reply {id, ok, error?, ...}`
  - `event {...}`: paused / resumed / loaded / recording started ...

**Video.** The server encodes the frames it processes rather than relaying the camera:
- It takes the 1920x1080 frames the pipeline already has and encodes them to H.264 with `h264_videotoolbox` on the Mac (NVENC on the Jetson).
- Settings: about 4 Mbit/s, GOP 1 s, no B-frames, realtime.
- Why:
  - `seq` is the pipeline's own frame number, the same `seq` a `labels` record carries, so overlays match frames exactly.
  - The tablet decodes 1080p instead of 4K, which costs less power and works on any tablet.
  - The cost is known: the labelled-video recorder measured 1.6 ms to convert and 2.2 ms to write per frame, at 7 % encoder CPU.
- The encoder runs only while a tablet is connected.
- `--tablet-res 1280x720` and `--tablet-codec hevc` are options.
- **Since 2026-10-23 cameras default to passthrough:** the camera's own 4K HEVC (`-c copy`, no encode), so the iPad gets
  the full picture. Files are still encoded.
- **Since 2026-10-28, per tablet:** a tablet whose stated `decode` limits the camera's stream exceeds (the Android test
  tablet decodes up to 2560x1440) gets the encoded 1080p stream while the others keep the camera's. The AGX portal does
  the same for its local viewers (1080p H.264, 20 fps, NVENC). See `tablet/README.md`, *Android tablet*.

**Backpressure:**
- Each tablet has a bounded video queue of about one GOP. A slow tablet drops video until the next keyframe.
- JSON is never dropped (it's small).
- A new tablet starts at the next keyframe, at most 1 s away.

**Pairing and trust:**
- Pairing:
  1. The server makes a self-signed certificate on first use, in `<data root>/tablet/` with the key at 0600.
  2. At start the server shows a 6-digit pairing code and the certificate's SHA-256 fingerprint, in the log and the System tab.
  3. On the tablet, the user enters host, port and code, and checks that the fingerprint shown matches.
  4. The server issues a random 32-byte token and stores only its SHA-256, in `devices.json` (0600).
  5. The tablet pins the fingerprint and keeps the token in the Keychain / Keystore.
- Protections:
  - After 5 wrong codes the code rotates.
  - Tokens and codes are never logged.
  - A device can be revoked by deleting its line.

**Connecting over Wi-Fi and USB.** The protocol is plain TCP, so every path below is just a different way to reach the port.

| link | how |
|---|---|
| Wi-Fi | the tablet connects to `host:8770` |
| Android <-> Mac/Jetson, USB (dev) | `adb reverse tcp:8770 tcp:8770`; the tablet connects to `127.0.0.1:8770` |
| Android <-> Jetson, USB (field) | the Jetson's USB device mode network (L4T `l4tbr0`, 192.168.55.1); Android sees a USB Ethernet (ECM/NCM) link |
| iPad <-> Mac, USB | usbmux only connects host -> device. The app also listens on a local port, and the Mac dials it through usbmuxd (`pymobiledevice3` / `iproxy`). After the TCP connect, the same protocol runs. |
| iPad <-> Jetson, USB | the Jetson's NCM/ECM gadget as a USB Ethernet device on the iPad's USB-C port. **Unverified; test on hardware.** |

There's no mDNS discovery in v1: hosts are entered by hand and saved. Bonjour/NSD can come later. iOS will need `NSLocalNetworkUsageDescription` either way.

## Multi-camera (next: to settle with Alex)

**Direction (Alex, 2026-10-23):**
- The counter host, the Mac or the Jetson, counts **every camera at full 4K**.
- The tablet shows **tiles**. The camera in focus streams at full resolution; the others stream as small tiles from the
  cameras' sub-streams, or from versions the host scales down.
- Sub-streams are for preview only and are never counted.

**Facts (ONVIF, read-only, via the AGX):**
- Each camera has two profiles:
  - main: 3840x2160 @20 HEVC, capped at 8192 kbit/s (about 6.7 measured), `/media/live/1/1`;
  - sub: 704x576 @20 H.264, 500 kbit/s, `/media/live/1/2`.
- The Mac-to-AGX tunnel carries about 12 Mbit/s. The Mac can therefore pull one 4K main stream plus sub-streams. Counting
  several cameras at 4K needs the **Jetson** on the site LAN as the host.

**Design:**

| piece | change |
|---|---|
| link protocol v2 | The VIDEO header gets a `stream` byte (the camera), taken from the reserved bytes so v1 tablets read stream 0. `welcome` lists the cameras, each with its own resolution. A new command, `focus {cam}`, picks the full-res stream; the others drop to their preview stream. `labels` and `state` are tagged per camera. |
| focus stream | Default: the host re-encodes its own frames at 1080p (exact overlay sync, about 4 Mbit/s). Option: pass the 4K HEVC through unchanged (no encode cost; the A12Z decodes 4K HEVC in hardware; about 6.7 Mbit/s). |
| preview tiles | The host relays each camera's sub-stream as-is (`-c copy`, no decode or encode, 0.5 Mbit/s each). Count tags come from that camera's labels, scaled to the tile. |
| host pipeline | One counting pipeline per camera, all at 4K. On the Jetson: CUDA, about 1.5 s per update per camera. On the Mac: Metal, about 3 s per update; one 4K camera over the tunnel. |
| tablet UI | A large focus view, plus a strip of tiles with each camera's count. Tapping a tile sends `focus`. A video decoder runs per visible stream (hardware decoders handle several small streams). |
| host choice | A recent-servers list (Mac or Jetson) is already in the app; each host keeps its own pairing. |

**Open questions for Alex:**
1. Focus stream: host-encoded 1080p (exact overlay) or 4K passthrough?
2. Should sub-stream previews come only from the host (one connection) or straight from the cameras? Straight from the
   cameras needs a route to 192.168.1.x on the tailnet.
3. How many cameras now (102 + 129), and which ones count?
4. Jetson host: an adapter around its validated pool v1 `live_feed.py` (CUDA, parity checked), or this Mac pipeline ported
   to Linux/CUDA?

## Tablet rendering

**Video item.** `VideoItem` is a `QQuickItem` with a `QSGRenderNode` that draws one quad through Qt's RHI.
- The fragment shader samples Y (R8) and CbCr (RG8) and converts BT.709 to RGB.
- It's the same code on Metal, Vulkan and GLES. Letterboxing is computed in C++.

**Decoders** sit behind one interface: `feed(access unit, seq, pts)` and `latest() -> frame handle`.
- **Apple (macOS desktop + iOS):**
  - `VTDecompressionSession` decodes Annex-B to AVCC into `420v` `CVPixelBuffer`s that are IOSurface-backed and Metal-compatible.
  - `CVMetalTextureCache` maps each plane to an `MTLTexture`, and `QRhiTexture::createFrom` wraps it.
  - Zero-copy, start to finish.
- **Android:** `AMediaCodec` through the NDK (`libmediandk`, no Java on the decode path), in two steps:
  - v1: `AImageReader` with `YUV_420_888`. The Y and interleaved CbCr planes are uploaded as R8 / RG8 textures; that's one GPU upload per frame.
  - v2: `AIMAGE_FORMAT_PRIVATE` with `AHardwareBuffer`, then an EGLImage, then an external OES texture. This is zero-copy and needs a hand-written GLSL ES variant of the shader.
- The display keeps only the newest decoded frame. The decoder never queues behind the display.

**Overlays** are Qt Quick items fed by C++ list models in view coordinates, recomputed on each `labels` record and on resize.
- Stack outlines: `Shape` + `PathMultiline` from the `polys` role. Colours follow `mac/gui`: teal accepted, coral obstructed, grey not a stack.
- Count tags and instrument names: `Text`.
- Head points: small `Rectangle`s, under about 100 of them.
- Density: the 32x32 grid becomes a colour-mapped `QImage` in C++, shown by an `Image` (`image://density/<n>`) scaled on the GPU.

## On-device mode (dropped 2026-10-23; kept for the record)

**Source.** The site camera over RTSP, through a small C++ RTSP client in `core/`.
- RTP over TCP interleaved, with H.265 (RFC 7798) and H.264 (RFC 6184) depacketizing.
- The 4K HEVC is decoded in hardware.
- The display uses the same `VideoItem`.
- For the models, the decoded frame is box-filtered 2x2 from 4K to 1080p, matching `cv2.INTER_AREA` exactly at this ratio, and converted to RGB.
- The tablet's own camera is not a source for now: the counter was validated at this camera's scale and angle.

**Pipeline.** A C++ port of the Python reference, where every stage is checked against Python dumps of the smoke frames:
1. RF-DETR seg-medium masks
2. stack grouping and the occlusion gate
3. the orientation field (structure tensor)
4. CoLSR, one forward with the caption features precomputed so BERT doesn't ship
5. token selection and PCA
6. the 6 QSet heads
7. the expectation and the pool
8. the causal median filter

**Runtimes:**
- iPad: Core ML, fp32, CPU + GPU.
- Android: chosen once the tablet is known. Candidates are ExecuTorch Vulkan, MNN (Vulkan/OpenCL), ncnn Vulkan, the LiteRT GPU delegate in fp32 mode, and an XNNPACK CPU fallback.
- **Spike result (2026-10-23, `tablet/export/REPORT.md`):** CoLSR as an fp32 Core ML mlprogram (506 MB, BERT baked out,
  input 750x1333) passes all three bars on the M1 Max GPU:
  - (a) 0.0083;
  - (b) 202/204, with both differences near x.5;
  - (c) MAE 0.1003 vs 0.1003.

  Core ML on the CPU fails (a) (one head 0.24): the counter's top-K selections cut through near-ties. So **parity has to be
  measured on the iPad's own GPU**; the Mac is only a proxy. RF-DETR through ONNX Runtime's Core ML EP: IoU 1.0, 74 ms.

**Parity gate.** The pre-registered bar applies unchanged to every device and runtime:
- (a) per-head |delta| <= 0.01 on the 3 smoke frames;
- (b) on the 204 frames, rounded counts are identical except within 0.02 of an x.5 boundary;
- (c) unoccluded macro MAE within 0.005.

It runs first on the Mac (Core ML on the M1 Max GPU), then on the device from bundled smoke frames (a hidden self-test screen).

**Expectations.**
- Measured on the Mac (other jobs were running): Core ML GPU forward 0.89 s, full count about 2.2 s (CPU torch: about 5.9 s).
- Peak `phys_footprint` 3.1 GB on the GPU path, including Python.
- iPad Pro 12.9" 4th gen (A12Z, 6 GB), estimated: one update every 7-10 s. Memory is at the edge, so measure it on the
  device first, and expect to need the increased-memory-limit entitlement.
- Never use the Neural Engine: it is fp16-only, and fp16 failed on the Jetson.

## Phases

| phase | what | done when |
|---|---|---|
| 0 | toolchains, signing, an empty app on both tablets | it launches on the iPad and the Android tablet |
| 1 | offload over Wi-Fi with the Mac server (test clip, no camera) | live 1080p video + labels + controls on both tablets; tablet CPU / energy measured |
| 2 | USB links (adb reverse; usbmux; Jetson USB network) | same as 1 over a cable |
| 3 | ~~on-device spike~~ done as research (`tablet/export/REPORT.md`); on-device counting dropped | |
| 4 | multi-camera: per-camera 4K counting on the host, focus tile in 4K passthrough, sub-stream preview tiles | see *Multi-camera* |
| 5 | Jetson server: `tablet/jetson/tablet_feed.py` wraps the pool v1 `live_feed.py` | the same link from the Orin |

## Needed from people

- **Android tablet:** known since 2026-10-28: a Lenovo Idea Tab Plus (TB361FU, MediaTek MT8755, 8 GB, Android 16,
  decodes up to 2560x1440). Developer options and USB debugging are on; it is plugged into home-mac.
- **iPad:**
  - Turn on Developer Mode (Settings › Privacy & Security; it appears after the first Xcode connect).
  - Add an Apple ID in Xcode › Settings › Accounts. A free personal team works, with profiles that last 7 days.
  - The iPad runs iPadOS 26.7.1, which Xcode 16.2 can't deploy to. Xcode 26.3 is being installed (2026-10-23).
- Before any distribution beyond sideloading: the Qt licensing decision.

## Risks

- **On-device speed and memory on the A12Z.** fp32 rules out the Neural Engine.
- **Op coverage.** The deformable attention (`grid_sample`) and top-k / gather may hit gaps in Core ML or the Android runtimes.
- **Android fp32 GPU support** is uneven across runtimes and SoCs.
- **iPad USB networking** to the Jetson (NCM/ECM) is unverified.
- **Qt 6.11 versus the Xcode version** needed for iPadOS 26.

## Server-defined displays

The optional display lists, action arguments and worker picker follow [docs/display.md](../docs/display.md).
`displaycore` owns the Qt-free state palette, numeric input validation and notification history; `display` parses
bounded display entries and builds UI rows. `overlay_display` draws the display when present. Without a display,
the existing estimates and overlay path apply. A state display is independent of the selected feed.
QML stays declarative; C++ binds all action, layer and worker controls. `--replay` feeds saved messages through the
normal backend message handler for desktop/device inspection without a live server.
