Holomed stack counter {{VERSION}} for Apple-silicon Macs (macOS {{MIN_OS}} or newer). Built from {{SHA}}.

The Qt app counts the instruments in each stack on a tray, live from the PTZ cameras or from a video or folder of frames.
**The download holds the app only.** On first launch the app downloads and installs the models (2.24 GB download) with
your team AWS key. The models are available to team members with an AWS key; if none is set up on this Mac, the app asks
for one.

## Model setup needs a team AWS key

- The model archive is in the team's private S3 bucket. First-run setup downloads it with your team AWS key instead of
  anonymously.
- No key set up, or S3 refuses it: the setup screen opens an **AWS key** window (access key ID and secret access key). The
  key is stored as the `holomed` AWS profile in `~/.aws/credentials`, readable only by you, then the download starts.

## What's new in 0.3.0

- Automatic first-run model setup from an S3 release archive.
- All six mask models, CoLSR, BERT and the six counting heads match the local app's runtime set.
- Download, verification and unpacking progress, with retry after a failure.
- Archive and per-model SHA-256 checks before loading; downloaded archive and temporary files removed after installation.
- Closing the app cancels setup and cleans up. Later launches reuse installed models, including offline.

## What's new in 0.2.1

- **Faster updates.** Each update runs CoLSR's GPU pass while the same frame's segmentation runs on the CPU.
  - About 2.1 s per update on an M1 Max instead of about 2.7 s; results reach the screen about 0.6 s sooner.
  - The counts are identical; `--no-overlap` turns it off.
  - The System tab shows the update period and how long results take to appear.
- **Forward to clients** (System tab, off by default): the app pulls each camera once and serves it to other readers on
  this Mac or your Tailscale network.
  - Paths: `rtsp://…:8560/cam102`, `/cam129` and the small `/cam102_sub`, `/cam129_sub` previews.
  - Readers use a generated password; the camera's own login is never shared.
  - It's a bundled mediamtx relay (MIT): about 2 % of one core, a 1–2 ms hop.
  - If the relay fails, the app says so and reads the camera directly.
- The download is about 50 MB larger (the relay binary).

## What's new in 0.2.0

- **Counting on the Apple GPU by default.** About 3 s per update on an M1 Max, vs about 6.5 s on the CPU, with the same
  accuracy.
  - CoLSR runs on the GPU; the rest stays on the CPU.
  - Torch moves from 2.2.1 to 2.8.
  - The CPU is one click away on the Models tab (**Counter device**), or `--device cpu`.
  - Macs without a usable GPU fall back to the CPU by themselves.
- **Recording** (Record button or Ctrl+R; options on the Record tab). A recording saves:
  - the camera's original stream, copied without re-encoding;
  - a labels file with every count update;
  - optionally, a video with the labels drawn on.

  `render_labels.py` draws labels onto the original video afterwards.
- **Run / Pause / Off** in the header (Ctrl+P / Ctrl+Shift+P):
  - Pause keeps the models loaded and resumes at once.
  - Off unloads them to free memory; switching back on reloads them in a few seconds.
- **Lighter on the machine.**
  - The thread budget is worked out from the core count, so the app stays below 80% of the CPU.
  - The camera's 4K picture is scaled on the GPU.

## Install

Download `{{ZIP}}` and `{{ZIP}}.sha256` into Downloads, then in Terminal:

```bash
cd ~/Downloads
shasum -a 256 -c {{ZIP}}.sha256                                        # must print: OK
xattr -d com.apple.quarantine {{ZIP}} 2>/dev/null                      # clear the browser-download flag
ditto -x -k --noqtn {{ZIP}} /Applications                              # unzip straight into /Applications, no flag
xattr -dr com.apple.quarantine /Applications/HolomedStackCounter.app   # clear the flag on the app too
open /Applications/HolomedStackCounter.app
```

**Safari may have unzipped it for you** (it does by default, and deletes the zip). If Downloads has
`HolomedStackCounter.app` and no zip, the download can't be checksum-verified. Better: re-download the zip with
"Download Linked File" or `gh release download`. Or use the app as it is:

```bash
xattr -dr com.apple.quarantine ~/Downloads/HolomedStackCounter.app
mv ~/Downloads/HolomedStackCounter.app /Applications/ && open /Applications/HolomedStackCounter.app
```

### If macOS blocks it ("Not Opened … Apple could not verify" or "is damaged")

The app is ad-hoc signed, not notarized (no paid Apple Developer account). macOS Gatekeeper therefore blocks any copy that
a browser downloaded:

- **"Not Opened" / "Apple could not verify":** the quarantine flag. Clear it:

  ```bash
  xattr -dr com.apple.quarantine /Applications/HolomedStackCounter.app
  ```

- **"is damaged and can't be opened":** the app's files don't match its signature. The download is incomplete or was
  changed. Delete it, download the zip again and run the `shasum` check above.
  - Only if `shasum` printed **OK** and it *still* says "damaged" (some copy tools strip signatures), re-sign it locally.
  - Re-signing a copy that failed the check would hide a corrupted or modified download.

  ```bash
  codesign --force --deep -s - /Applications/HolomedStackCounter.app      # only after shasum printed OK
  ```

Without Terminal:
- **First, move it:** move `HolomedStackCounter.app` into **Applications** on its own *before* the first launch. Otherwise
  macOS runs a quarantined app from a temporary read-only location.
- **macOS 15 and newer:** open the app once (it is blocked), then go to **System Settings → Privacy & Security**, scroll to
  Security, click **Open Anyway** and confirm.
  - The button shows for about an hour after the blocked attempt.
  - It asks for your Mac login password (or Touch ID), then click **Open Anyway** once more.
- **macOS 14 and older:** right-click the app → **Open** → **Open**.

Things to know:
- **Downloads without the flag:** `curl`, `scp` and `git` don't set it, and `gh release download` didn't in our test, so a
  copy fetched that way opens directly. Browsers, Mail and AirDrop do set it.
- **Updates:** each new version is a new app to macOS, so do this once again after every update.

## Fetch the models (once, about 1.9 GB)

The first launch opens a setup screen and downloads the model bundle with your team AWS key. If no key is set up on this
Mac, it asks for one first (a team admin can create one for you). Allow about 4.8 GB free while it downloads and unpacks.
If the connection fails, use **Retry setup**. To set up the models from Terminal:

```bash
A=/Applications/HolomedStackCounter.app/Contents/MacOS
$A/fetch-models --setup-s3          # store your team AWS key once (AWS profile holomed, ~/.aws/credentials)
$A/fetch-models --bundle            # download, check and install the models with that key
$A/fetch-models --list              # what is there, nothing transferred
```

The key is taken from `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` if set, else from the AWS profile `AWS_PROFILE`
(default `holomed`) in `~/.aws/credentials`. The archive's S3 location and checksums are bundled with the app. Models are
retained for later launches; the downloaded archive and temporary files are removed. Per-file downloads with the same key
remain available through `--source s3`.

Weights go to `~/Library/Application Support/HolomedStackCounter`; set `HOLOMED_ROOT=/some/folder` to use another place.
Snapshots and resource logs go to `<data root>/out/gui/`.

## Notes

- Counting is fp32 throughout.
  - **GPU (default):** CoLSR on the Apple GPU, about 3 s per update.
  - **CPU:** about 6.5 s per update, and matches the validated Mac runner.
  - The command-line `qq eval` stays on the CPU as the parity reference.
- The PTZ cameras need `ffmpeg` (`brew install ffmpeg`) and the SSH tunnel to the AGX described in `mac/gui/README.md`.
  Video files and frame folders work without them.
