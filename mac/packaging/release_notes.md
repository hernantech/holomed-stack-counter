Holomed stack counter {{VERSION}} for Apple-silicon Macs (macOS {{MIN_OS}} or newer). Built from {{SHA}}.

The Qt app counts the instruments in each stack on a tray, live from the PTZ cameras or from a video or folder of frames.
**The download holds the app only, no model weights.** On first launch it shows which weights are missing and how to fetch
them (about 1.7 GB).

## Install

1. Download `{{ZIP}}` and check it: `shasum -a 256 -c {{ZIP}}.sha256` (with both files in one folder).
2. Unzip it and move `HolomedStackCounter.app` to `/Applications` (or anywhere).
3. The app is not notarized (ad-hoc signed), so macOS blocks the first launch. Either:
   - run `xattr -dr com.apple.quarantine /Applications/HolomedStackCounter.app` once, then open it normally; or
   - on macOS 14 and older, right-click the app → **Open** → **Open**; on macOS 15 and newer, open it once, then go to
     **System Settings → Privacy & Security** and click **Open Anyway**.

## Fetch the models

The first launch opens a "Models needed" screen with a **Fetch models** button. Or, from a terminal:

```bash
/Applications/HolomedStackCounter.app/Contents/MacOS/fetch-models            # into ~/Library/Application Support/HolomedStackCounter
/Applications/HolomedStackCounter.app/Contents/MacOS/fetch-models --list     # what is there, nothing transferred
/Applications/HolomedStackCounter.app/Contents/MacOS/fetch-models --group phase1   # optional: the other mask models (Models tab)
```

Sources are tried in order: dev-workstation over ssh (`user@dev.example`), then S3 with the `aws` CLI (`AWS_PROFILE=holomed`), then
Hugging Face for `bert-base-uncased`. Each file is checked against its sha256. Set `HOLOMED_ROOT=/some/folder` to keep the
weights and outputs somewhere else (the app and `fetch-models` both read it). Snapshots and resource logs go to
`<data root>/out/gui/`.

## Notes

- Counting runs on the CPU (fp32), like the validated Mac runner; expect several seconds per update.
- The PTZ cameras need `ffmpeg` (`brew install ffmpeg`) and the SSH tunnel to the AGX described in `mac/gui/README.md`.
  Video files and frame folders work without them.
