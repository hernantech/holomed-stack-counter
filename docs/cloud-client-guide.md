# Connect a Mac, iPad or Android tablet to Jetson video and H100 inference

## What is running

The AGX camera portal and H100 worker are deployed. The H100 currently hosts both
the compressed-video relay and the inference engine in one service. There is no
additional standalone video-feed-worker service to start.

| Role | Address | Service |
| --- | --- | --- |
| AGX camera capture, forwarding and local viewing | `orin.example` (`agx`) | `holomed-portal.service` |
| AGX local client endpoint | `orin.example:8770` | Paired TLS viewer |
| AGX worker endpoint | `orin.example:8771` | Dedicated authenticated H100 connection |
| H100 video relay, inference and remote client endpoint | `h100.example:8770` (`holomed-h100`) | `holomed-cloud-worker-1` |

Use the viewer endpoint, port 8770, in a client. Port 8771 is for the cloud worker.
These addresses require access to the same Tailscale network. Video uses the
paired TLS protocol below, not an RTSP/HTTP URL at port 8770.

## Video and result paths

```mermaid
flowchart LR
    C[RealSense / PTZ 5x / PTZ 20x] --> J[AGX camera portal]
    J -->|One compressed uplink per forwarded feed| H[H100 video relay]
    H -->|Selected frames| I[H100 inference]
    H -->|Video + accepted labels| M[Remote Mac / iPad client]
    I -->|Results with frame identity| J
    J -->|Result acceptance ACK| H
    J -->|Native video + accepted labels| L[Optional local Mac / iPad client]
```

The H100 relays the camera's compressed stream; it does not encode a second video
with masks burned in. Clients decode video and draw the returned segmentation
polygons and counts. A remote Mac should connect to the H100: another remote
viewer then adds H100 egress, not another copy on the Jetson's uplink. A Mac on
the camera LAN can instead connect to the AGX and receive native local video
plus accepted H100 results through that one client connection.

If "dual streams" means the same camera reaching both the H100 and Mac, both
paths above support that. If it means two camera views simultaneously in one Mac
window, that UI is not implemented: the current client displays one selected
feed per connection. Multiple clients can view different forwarded feeds. A
future two-pane client needs two viewer connections and separate decoders and
overlay state. It does not require a second Jetson uplink copy for each viewer.

## Mac app: rebuild with remote mode

**The published `HolomedStackCounter.app` v0.3.0 is the local-inference Mac app.**
It does not automatically use the H100, and its model download does not add a
remote-compute connection. Rebuilding the current repository adds a startup
choice to `HolomedStackCounter.app`: **Connect to server** or **Run locally**.
Remote mode opens the existing viewer bundled inside the app, with the same
pairing, feed, inference and overlay controls as the iPad client. It skips local
model checks and downloads. Local mode retains the existing counting application.

On an Apple-silicon development Mac, install Xcode command-line tools, CMake,
Ninja, and the macOS Qt 6.11.0 kit including ShaderTools. The iOS kit alone is not
enough to build the Mac viewer. The default kit location is
`~/Qt/6.11.0/macos`; set `QT_MACOS` if yours is elsewhere.

```sh
git pull --ff-only
git submodule update --init colsr/CoLSR
mac/packaging/build_app.sh
open dist/HolomedStackCounter.app
```

Choose **Connect to server**, then use the connection steps below. Qt frameworks
and plugins are bundled during packaging; users of the resulting app do not
need the development SDK. A build missing the remote viewer's prerequisites
fails rather than silently producing a local-only app. The build produces a
local artifact; it does not publish or replace the existing v0.3.0 release.

For explicit launch modes:

```sh
dist/HolomedStackCounter.app/Contents/MacOS/HolomedStackCounter --remote
dist/HolomedStackCounter.app/Contents/MacOS/HolomedStackCounter --local
```

Existing local arguments such as `--source`, `--selftest` and `--grab` retain
their local behavior. A failed remote launch reports an error instead of
starting model setup. Closing the remote viewer ends that mode; reopen the
main app to choose local mode.

To use the working remote client on a development Mac with the Qt kit installed:

```sh
git pull --ff-only
tablet/build_mac.sh
open build/tablet-mac/HoloTablet.app
```

See [tablet build prerequisites](../tablet/README.md#build-and-sideload). This
standalone viewer remains useful for development and also needs no client-side
inference weights. No replacement Mac release has been published by this rollout.

## Connect and control

For an iPad rebuild, run `git pull --ff-only` followed by
`tablet/build_ios.sh --install` on the Mac. For the Android tablet, the same pull and
`tablet/build_android.sh --install` on the Mac (see the tablet README's *Android tablet*).
The Android tablet decodes up to 2560x1440, so both endpoints send it a 1080p H.264
copy of the viewed feed (20 fps, 4 Mbit/s); every other viewer keeps the native stream. The existing connection screen accepts
the H100 address; it does not need a separate cloud-only app. Each newly paired
device consumes the current code, which then rotates for the next device.

1. Connect the Mac/iPad to Tailscale. Open **Connect** in the updated client.
2. Enter **`h100.example`**, port **`8770`**, for remote viewing through H100.
   For local AGX viewing, use **`orin.example`**, port **`8770`**.
3. Pair using that server's current six-digit code and verify its certificate
   fingerprint. Each server has independent pairing; an AGX token is not an H100
   token. Codes rotate after use. Obtain H100 pairing information through trusted
   SSH access:

   ```sh
   ssh user@h100-public.example
   sudo docker logs holomed-cloud-worker-1
   sudo openssl x509 -in /data/holomed/data/viewers/link_cert.pem \
     -noout -fingerprint -sha256
   ```

   AGX pairing information is in `sudo journalctl -u holomed-portal` on
   `user@agx`. Its certificate is in
   `/home/user/holomed/portal-state/viewers/link_cert.pem`.
4. Start with **Single**, **PTZ 5x**, **native** quality, and inference on
   **PTZ 5x**. Select PTZ 5x as **View feed**, then choose **Run**. Selecting an
   inference feed does not override its separate Run / Pause / Off control.
5. Confirm video plus fresh masks/counts and a connected, ready CUDA runtime.
   Check the client's Run / Pause / Off state; a running container alone does
   not mean models are currently processing frames.

**View feed** affects only this client's view. Forwarding mode, quality, model
and inference controls change the shared site configuration. **Priority +
previews** forwards all three feeds, with inference initially on the priority
feed; **All feeds** initially enables inference on all three. The inference set
can then be adjusted independently within the forwarded feeds. Configure
RealSense first: currently only the two PTZ feeds are configured, and the three-
feed modes require all their sources. See [RealSense setup](client-source-setup.md).

## SAM 3.1 selection

With the optional SAM image deployed on the H100, choose **SAM3.1 (text prompt,
cloud CUDA)** under **Mask model**. Rebuilt Mac and iPad clients show a
**SAM 3.1 text prompt** field underneath. Enter a description such as
`surgical instrument` or `surgical forceps`, then choose **Apply prompt**. The
applied value is shown below the field. Model loading can take about a minute;
watch runtime readiness before expecting masks. Each selected inference feed
has its own model and prompt, shared by clients controlling that feed.

An older client can select the server-advertised SAM model and use the default
`surgical instrument` prompt. Rebuild to edit prompts:

```sh
git pull --ff-only
mac/packaging/build_app.sh       # Mac bundle
# or
tablet/build_ios.sh --install   # iPad, from the development Mac
```

This uses the SAM 3.1 multiplex model's detector on independent frames. It does
not expose temporal SAM tracking or point/box prompts. Masks are generic
`instrument` instances, so one class color is expected. It does not classify
them into the seven instrument families. Existing counting is a separate
downstream control, and its accuracy with these masks has not been qualified.
SAM reads the original decoded pixels, including 4K when forwarded, and performs
its own model resize. Returned masks and boxes use the existing 1080p overlay
grid. Lower-resolution uplink profiles reduce the input pixels available to SAM.
See [SAM image and checkpoint installation](../deploy/cloud/SAM31.md).

## Experimental campaign recipes

The H100 now advertises ten additional choices under **Mask model**: five
segmentation recipes and five segmentation-plus-family recipes. Their IDs start
with `campaign_`. Select a forwarded feed using **native** quality and an actual
3840×2160 camera source, choose the recipe, then choose **Run**. Reduced-resolution
input is rejected with an explicit error; it is never enlarged to satisfy the
recipe. Each recipe uses the pinned L2 / parent-seed-42 variant and, for family
classification, head-seed-42.

The worker sends original decoded frames to an isolated native CUDA service on
the same H100. Clients still receive compressed video and separate polygons in
the 1920×1080 overlay grid. Segmentation-only results are generic instruments;
classification recipes return seven instrument families with distinct colors.
These recipes do not support the legacy stack-counting pipeline. Per-family
instance totals describe returned masks, not estimates of hidden stacked items.

All ten are available for **experimental execution**. This is not successful
H100 source-parity qualification: the five segmentation recipes failed that
comparison and the five classifier comparisons remain pending. The rebuilt
client shows this status and disables unsupported counting controls. Existing
clients can receive the dynamic model catalog, but rebuild for the explanatory
status, capability controls and neutral generic/unknown colors. No new client
binary was built or installed during this rollout.

See [client behavior](tablet-campaign-selector.md) and the
[deployment and verification record](../deploy/cloud/campaign-rollout-2026-10-29.md).

## Integrating another client

Reuse [LinkClient](../tablet/app/linkclient.h) and its
[implementation](../tablet/app/linkclient.cpp), the platform video decoder, and
the existing overlay/control models where possible. The protocol is a pinned
TLS TCP connection, carrying little-endian `u32 length` (type plus payload),
`u8 type`, and payload. Type `1` is UTF-8 JSON. Type `2` is a 16-byte
`<IqB3x` header (`seq`, capture timestamp in microseconds, keyframe flags), then
an Annex-B H.264/HEVC access unit. `welcome.video` describes the video format;
`welcome.frame` describes overlay coordinates.

Initial authentication and example controls are JSON frames:

```json
{"t":"pair","v":1,"code":"CURRENT_CODE","device":"mac-client","name":"Mac"}
{"t":"hello","v":1,"token":"SAVED_VIEWER_TOKEN"}
{"t":"hello","v":1,"token":"SAVED_VIEWER_TOKEN","decode":{"hevc":[2560,1440],"h264":[2560,1440]}}
{"t":"cmd","id":"view-1","op":"source","args":{"kind":"ptz5x"}}
{"t":"cmd","id":"policy-1","op":"portal","args":{"mode":"single","priority_feed":"ptz5x","primary_profile":"native","inference_feeds":["ptz5x"]}}
{"t":"cmd","id":"run-1","op":"power","args":{"state":"running"}}
{"t":"cmd","id":"model-1","op":"mask_model","args":{"id":"sam31"}}
{"t":"cmd","id":"prompt-1","op":"sam3_prompt","args":{"text":"surgical forceps"}}
```

Send the prompt command after the model state advertises
`models.mask.prompt_supported: true`. Prompt text is trimmed, nonempty, and at
most 256 characters. Applying it advances the configuration epoch; results from
the previous prompt are rejected. `models.mask.prompt` reports the applied
prompt and `desired.sam3_prompt` reports the requested value.

The optional `decode` field states the largest picture the client decodes per codec. On the
AGX endpoint, a client whose limits a feed's native video exceeds receives that feed as
1080p H.264 (20 fps) instead; `welcome.video` says which. Omit it to receive native video.

Use `pair` only for enrollment; persist its returned token and trusted certificate
fingerprint, then use `hello` on subsequent connections. Receive `welcome`,
`state`, `labels` and command `reply` messages alongside video. A successful
pending reply is not proof that a configuration has finished applying: observe
portal `requested`, applied `policy`, `pending` and `error` state. Reset decoder
and overlays on feed/format changes; clear stale results on disconnect. Keep
per-connection/feed result identity, sequence and coordinate scaling separate.
The cloud sends only edge-accepted results, and invalidation can produce empty
or stale labels that must clear prior overlays.

## Status and current limits

If an older Mac build fails while packaging `sqldrivers` with missing ODBC,
Postgres or Mimer libraries, pull the current code and rerun
`mac/packaging/build_app.sh`. Native plugin deployment is now explicit and the
helper bundle is recreated, so those unused database plugins are not carried
forward. The build also selects Apple's `otool` through `xcrun` rather than a
Conda tool. No database client installation is required for the video viewer.

```sh
# AGX
sudo systemctl status holomed-portal

# H100
sudo docker inspect --format '{{.State.Health.Status}}' holomed-cloud-worker-1
sudo docker exec holomed-cloud-worker-1 cat /run/holomed/status.json
```

Check `connected`, `error`, per-feed power/readiness and portal source status,
not just Docker health. The live setup has passed a short 4K video and accepted
CUDA segmentation/count check. It has not passed a sustained all-three-feed
uplink benchmark. The ten campaign recipes are now selectable, with qualification
still failed/pending as described above. The rollout preserved PTZ 5x on SAM 3.1
with power **Off**; choose **Run** when ready to process frames. See
[active workstreams](active-workstreams.md).
