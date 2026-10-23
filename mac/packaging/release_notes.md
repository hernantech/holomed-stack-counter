Holomed stack counter {{VERSION}} for Apple-silicon Macs (macOS {{MIN_OS}} or newer). Built from {{SHA}}.

The Qt app counts the instruments in each stack on a tray, live from the PTZ cameras or from a video or folder of frames.
**The download holds the app only, no model weights.** On first launch it shows which weights are missing and how to fetch
them (about 1.7 GB).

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

### If macOS blocks it ("Not Opened … Apple could not verify" or "is damaged")

The app is ad-hoc signed, not notarized (no paid Apple Developer account). macOS Gatekeeper therefore blocks any copy that
a browser downloaded. Clear the quarantine flag, and re-sign only if it still says "damaged":

```bash
xattr -dr com.apple.quarantine /Applications/HolomedStackCounter.app   # the usual fix
codesign --force --deep -s - /Applications/HolomedStackCounter.app      # only if it still says "damaged"
```

Without Terminal:
- **First, move it:** move `HolomedStackCounter.app` into **Applications** on its own *before* the first launch. Otherwise
  macOS runs a quarantined app from a temporary read-only location.
- **macOS 15 and newer:** open the app once (it is blocked), then go to **System Settings → Privacy & Security**, scroll to
  Security, click **Open Anyway** and confirm.
  - The button shows for about an hour after the blocked attempt.
  - It may ask for an administrator's password.
- **macOS 14 and older:** right-click the app → **Open** → **Open**.

Things to know:
- **Downloads without the flag:** `curl`, `scp` and `git` don't set it, and `gh release download` didn't in our test, so a
  copy fetched that way opens directly. Browsers, Mail and AirDrop do set it.
- **Updates:** each new version is a new app to macOS, so do this once again after every update.

## Fetch the models (once, about 1.9 GB)

The first launch opens a "Models needed" screen with a **Fetch models** button. Or, from Terminal, with your org AWS key
(an admin issues it with the read-only policy in `docs/iam/`):

```bash
A=/Applications/HolomedStackCounter.app/Contents/MacOS
$A/fetch-models --setup-s3          # paste your AWS access key + secret once (saved to ~/.aws/credentials, chmod 600)
$A/fetch-models --no-ssh            # download and sha256-check everything from S3
$A/fetch-models --list              # what is there, nothing transferred
$A/fetch-models --group phase1 --no-ssh   # optional: the other mask models (Models tab)
```

Sources are tried in this order:
1. dev-workstation over ssh (team machines only; `--no-ssh` skips it);
2. the org S3 bucket (the aws CLI if installed, otherwise the app's built-in client);
3. Hugging Face, only as a last resort for `bert-base-uncased`.

Weights go to `~/Library/Application Support/HolomedStackCounter`; set `HOLOMED_ROOT=/some/folder` to use another place.
Snapshots and resource logs go to `<data root>/out/gui/`.

## Notes

- Counting runs on the CPU (fp32), like the validated Mac runner; expect several seconds per update.
- The PTZ cameras need `ffmpeg` (`brew install ffmpeg`) and the SSH tunnel to the AGX described in `mac/gui/README.md`.
  Video files and frame folders work without them.
