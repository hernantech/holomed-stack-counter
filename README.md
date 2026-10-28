# Holomed stack counter: deployment

**[Download the Mac app — v0.3.0](https://github.com/hernantech/holomed-stack-counter/releases/download/v0.3.0/HolomedStackCounter-0.3.0-macos-arm64.zip)** · [Release notes and installation](https://github.com/hernantech/holomed-stack-counter/releases/tag/v0.3.0)

For Jetson video with H100 inference, see the [cloud client guide](docs/cloud-client-guide.md).
The published v0.3.0 Mac app runs inference locally. Rebuilding this repository
adds **Connect to server** / **Run locally** at startup and bundles the updated
remote viewer. The guide covers build requirements and the deployed endpoints.

Apple-silicon Mac, macOS 13 or newer. Unzip the download and move `HolomedStackCounter.app` to Applications; models install
automatically on first launch. For macOS opening instructions, see the release notes. This repository is private, so sign
in to GitHub with an account that has access to download the app. The ready-to-run app is under **Releases → Assets**.

Counts the forceps / hemostats in each instrument stack on a tray, live from a camera. The work splits into two phases:

- **Phase 1, stack masks:** an RF-DETR seg-medium segmenter finds the instruments and groups them into stacks. Choices:
  - the 7-class 432 px model (live default);
  - the newer class-agnostic segcls models at 864 / 1296 px (`top_model/`).
- **Phase 2, the count:** *pool v1* = frozen CoLSR (GroundingDINO-style, caption "circular scissor handle") + a
  structure-tensor orientation field + six QSet set-transformer heads (Quinn x3 + Quentin-last x3), averaged and rounded.
  - Real footage: exact-mask macro count error 0.09 on 3 physical stacks.
  - Architecture: `docs/pool_v1_architecture/pool_v1_architecture.pdf`.

This repo holds the code, small assets and a weights manifest. **Weights are not in git:** `tools/fetch_models.py`
downloads them from S3 or dev-workstation and checks each file's sha256.

For a model-free Jetson gateway with a GCP H100 or RTX PRO 6000 Blackwell worker, see the
[cloud container and offload deployment guide](deploy/cloud/README.md) (`python -m offload.edge` / `python -m offload.worker`).
The advanced `python -m offload.portal` serves RealSense, PTZ 5x and PTZ 20x with single/priority/all forwarding,
independent inference subsets, reduced uplink profiles and per-viewer feed selection. The optional cloud viewer listener
fans out one uploaded copy per forwarded feed; pairing storage persists on the cloud data volume. See the same guide
for explicit loopback/Tailscale binding and requested/applied/error status.

## Quick start (Apple silicon Mac)

```bash
git clone --recurse-submodules <repo> deployment && cd deployment     # colsr/CoLSR is a submodule (upstream, MIT)
conda create -n colsr-mac python=3.9 -y && conda activate colsr-mac
PYTHONNOUSERSITE=1 pip install -r requirements-mac.txt
python tools/fetch_models.py                  # phase1 + phase2 (~1.9 GB): S3 (AWS_PROFILE=holomed) or dev-workstation
python tools/fetch_models.py --group eval     # + the 214 real_v2 frames, for `qq eval`
mac/qq eval                                   # parity with the Mayo tables (torch 2.8: expect rounded counts 202/204, macro 0.091)
mac/gui/run_qt.sh --source cam102             # Qt app (or mac/gui/run_gui.sh for the web one)
```

`mac/qq` and the `run_*.sh` launchers set `PYTHONNOUSERSITE=1` themselves.

## Models (`models.json`)

| group | what | where it lands | fetched from |
|---|---|---|---|
| `phase1` | mask ONNX models: `seg7_432` (live default), `t1s_all` (deployable segcls), `k1_r1296_L2`, `ctrl3k_L1/L2`, `t1s_all_nop1_3k` | `top_model_serving/onnx/` | S3 (segcls exports under `rfdetr_runs/segcls/serving_onnx/`) / dev-workstation / re-export from the .pth (`--export-python <segcls-serve python>`) |
| `phase2` | CoLSR released weights, `bert-base-uncased`, the six QSet heads | `colsr/weights/`, `colsr/CoLSR/checkpoints/`, `quinn_quentin_pool_v1/heads/` | S3 / dev-workstation (Hugging Face as a fallback for BERT) |
| `train` | `.pth` checkpoints: 10 segcls (`top_model/`), seg7 432 best EMA | `top_model/`, `checkpoints/` | S3 (exact keys, matched by sha256) / dev-workstation |
| `eval` | real_v2 frames | `data/real_v2/frames1080/` | dev-workstation / S3 tar |

Useful flags: `--list` (status, no transfer), `--group all`, `--group app` (only what the Qt app needs: `seg7_432` + phase2),
`--only id,id`, `--source s3|dev-workstation|mirror|hf|export`, `--dest DIR`, `--no-ssh`.

### From S3 with your own org AWS key

No aws CLI, boto3 or dev-workstation access needed: `tools/s3lite.py` signs the S3 requests itself (stdlib, SigV4). It reads the
key from `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`, else from `~/.aws/credentials` (profile `--profile`, default
`$AWS_PROFILE`, else `holomed`, then `[default]`). If the aws CLI is installed it is tried first, so SSO profiles work too.

```bash
tools/fetch_from_s3.sh --group app      # check access, ask for your key if needed, then fetch (run in the colsr-mac env)
python tools/fetch_models.py --setup-s3 # store a key as [holomed] in ~/.aws/credentials (chmod 600) + region us-west-2
python tools/fetch_models.py --check-s3 # which objects your key can read (HEAD requests only, nothing downloaded)
```

In the packaged app: `HolomedStackCounter.app/Contents/MacOS/fetch-models --setup-s3`, then `fetch-models`.

**Admins:** give org users an IAM user or role with the read-only policy in `docs/iam/holomed-models-readonly.json`
(every manifest object, `s3:GetObject` only) or `docs/iam/holomed-models-readonly-app.json` (just the Qt app's set).
Regenerate both with `python tools/fetch_models.py --print-iam-policy [--group app]` after `models.json` changes.
Everything the apps need is on S3, `bert-base-uncased` included (Hugging Face is only the last-resort fallback).

The mask models available at runtime are listed in `top_model_serving/registry.json`. Pick one in either app:
- **Qt:** the Models tab;
- **web:** the header dropdowns;
- **CLI:** `--mask-model ID --counter ID`.

Class-agnostic models group stacks on class `instrument`.

## Layout

| path | what |
|---|---|
| `mac/` | Mac runner: `macshim.py` (runs the frozen counter on the CPU, or with `metal.py` CoLSR's forward on the Apple GPU), `qq` (eval / image / feed CLI), `resmon.py`, `modelzoo.py` (model selector), `metal_diag.py` / `metal_masks.py` (GPU parity, timing and CoreML tools), `gui/` (web app + Qt/QML app; the QML has no JavaScript) |
| `quinn_quentin_pool_v1/` | the frozen counter bundle (code, PCA assets, head configs, deploy notes for the Jetson Orin) |
| `colsr/` | `colsr_infer.py` + the CoLSR repo (submodule, pinned at 59143f9) |
| `top_model/` | segcls checkpoints README + sha256 sidecars |
| `top_model_serving/` | ONNX export / check scripts, `registry.json`, `serve_live.py` (the Orin's live path with a segcls model) |
| `data/` | real_v2 labels, exact SAM masks, Mayo reference tables (frames fetched) |
| `docs/` | architecture write-up, H100 estimate |
| `tools/fetch_models.py` | the weights fetcher |
| `mac/packaging/`, `.github/workflows/release-mac.yml` | the macOS app build and its release workflow (see Releases) |

## Releases (macOS app)

The Qt app ships as `HolomedStackCounter.app` for Apple-silicon Macs, attached to a GitHub Release as
`HolomedStackCounter-<version>-macos-arm64.zip` plus its `.sha256`. **The app holds no weights**: v0.3 automatically downloads
the public model archive on first launch, verifies it, unpacks all six mask models and the complete counter into the data
folder, removes the archive and staging files, then opens and loads the counter. No AWS account, key or SSH is needed.
The archive is 2.09 GiB (2.24 GB), installed models about 2.45 GB; allow 4.8 GB free during setup. Progress and a retry
button appear on the setup screen. Closing the app cancels setup and cleans temporary files; relaunching retries safely.
Subsequent launches use the installed models without downloading again. Existing matching models are verified and reused.

The immutable release URL and checksums are pinned in [`models-bundle.json`](models-bundle.json). The public archive is
[holomed-models-0.3.0.tar.gz](https://MODELS_BUCKET.s3.us-west-2.amazonaws.com/releases/0.3.0/holomed-models-0.3.0.tar.gz).
It contains only `phase1` + `phase2` runtime files from `models.json`. Training checkpoints and evaluation data stay out.
The dedicated release bucket grants anonymous GET only for the three published release objects; the data bucket stays private.

**Cut a release:** push a version tag. `.github/workflows/release-mac.yml` builds the app on an Apple-silicon runner, runs the
headless smoke test and publishes the Release named after the tag (a tag with a `-`, like `v1.2.0-rc1`, becomes a
pre-release). Running the workflow by hand (`workflow_dispatch`) builds and tests only, and keeps the zip as a workflow
artifact.

```bash
git tag -a v1.0.0 -m "Stack counter 1.0.0" && git push origin v1.0.0
```

**Build it locally** (same script as CI; about a minute with warm caches, needs the Xcode command line tools):

```bash
git submodule update --init
mac/packaging/build_app.sh                     # -> dist/HolomedStackCounter.app, dist/HolomedStackCounter-<version>-macos-arm64.zip (+ .sha256)
mac/packaging/smoke_test.sh                    # offscreen --selftest with an empty data root, signature, no weights in the bundle
```

How it is built: a relocatable CPython 3.9.25 (python-build-standalone, sha256-pinned) lives inside the bundle, with
`requirements-mac.txt` installed from binary wheels and constrained by `mac/packaging/constraints-mac.txt` (the validated
`colsr-mac` env, package for package; the build fails if they differ). The code is copied from git-tracked files plus the
CoLSR submodule, and a small compiled launcher (`mac/packaging/launcher.c`) runs it in-process. Tk, pip, tests, headers, Qt dev
tools and unused Qt Quick styles are pruned, and universal2 binaries are thinned to arm64.

**Opening it on another Mac (Gatekeeper).** The app is ad-hoc signed, not notarized, so a browser-downloaded copy is
quarantined. macOS 15 then says "Not Opened … Apple could not verify" (only Done / Move to Trash) or "is damaged". Clear
the flag:

```bash
xattr -d com.apple.quarantine ~/Downloads/HolomedStackCounter-*-macos-arm64.zip 2>/dev/null   # before unzipping
ditto -x -k --noqtn ~/Downloads/HolomedStackCounter-*-macos-arm64.zip /Applications       # ditto copies the flag unless --noqtn
xattr -dr com.apple.quarantine /Applications/HolomedStackCounter.app                          # after; the usual fix
```

**"is damaged"** means the files don't match the signature: the download is incomplete or was changed. Re-download and run
the `shasum -c` check from the release notes. Re-sign (`codesign --force --deep -s - /Applications/HolomedStackCounter.app`)
only if that check printed OK and it still says "damaged"; re-signing a bad copy would hide the corruption. Safari unzips
downloads by default and deletes the zip: then clear the flag on `~/Downloads/HolomedStackCounter.app` and move it to
/Applications (or re-download the zip with `gh release download` to verify it).

Without Terminal:
- **macOS 15 and newer:** open the app once, then System Settings → Privacy & Security → **Open Anyway**. The button shows for
  about an hour after the blocked attempt and asks for your Mac login password (or Touch ID).
- **macOS 14 and older:** right-click → Open → Open.

Move the app into /Applications *before* its first launch, or macOS runs it from a temporary read-only location. Each new
version needs this once again. `curl`, `scp` and `git` downloads are never quarantined (nor was `gh release download` in our
test). The full steps are in the release notes
(`mac/packaging/release_notes.md`).

**Data root.** The bundle is read-only, so weights and outputs live in a data root with the repo layout (`colsr/weights/`,
`colsr/CoLSR/checkpoints/bert-base-uncased`, `quinn_quentin_pool_v1/heads/`, `top_model_serving/onnx/`, `out/`):
`$HOLOMED_ROOT` if set, else `~/Library/Application Support/HolomedStackCounter` for the app, else the checkout itself (so a
checkout behaves exactly as before). Fill it with the app's own fetcher:

```bash
/Applications/HolomedStackCounter.app/Contents/MacOS/fetch-models            # public runtime bundle, no credentials
/Applications/HolomedStackCounter.app/Contents/MacOS/fetch-models --list     # status only
/Applications/HolomedStackCounter.app/Contents/MacOS/fetch-models --bundle    # explicitly install / verify the full runtime set
HOLOMED_ROOT=~/holomed-data /Applications/HolomedStackCounter.app/Contents/MacOS/HolomedStackCounter --source file:/path/to/frames
```

`HolomedStackCounter --selftest` (works with `QT_QPA_PLATFORM=offscreen`) imports every module, parses the CoLSR config and
loads both screens, then exits 0. The live cameras also need `ffmpeg` on the PATH (`brew install ffmpeg`; the launcher adds
`/opt/homebrew/bin` and `/usr/local/bin`) and the AGX tunnel; video files and frame folders do not.

To rebuild the model release from the local runtime weights (checks all source checksums before packing):

```bash
python3 tools/model_bundle.py build --version 0.3.0 --url https://MODELS_BUCKET.s3.us-west-2.amazonaws.com/releases/0.3.0/holomed-models-0.3.0.tar.gz
python3 tools/fetch_models.py --bundle --dest /path/to/data-root
python3 -m unittest discover -s tools -p 'test_model_bundle.py'
```

Publish new model sets under a new versioned key, then ship the generated `models-bundle.json` with the app. Never replace
the existing version's archive: apps pin its size, archive SHA-256 and each member's SHA-256. The manifest is bundled
with the code; installation does not trust a remotely downloaded manifest. `docs/iam/public-model-bundle.json` records
the current anonymous-read policy. Legacy per-file fetching (`--group`, `--source`, AWS credentials) remains available.

## Things to know

- **The apps run on the Apple GPU; `qq` runs on the CPU.** The apps default to `metal` (CoLSR's forward on the GPU in
  fp32, the rest on the CPU), which is about twice as fast per update. They fall back to the CPU without a usable GPU, and
  the CPU is one click away in the Models tab. `mac/qq` defaults to the CPU, the parity reference (`--device metal` to
  compare). Parity, timings and the recommendation are in `mac/README.md`
  ("Device"). Plain MPS read every head 0.2–0.7 low because of one in-place op on torch 2.2.1, which `mac/metal.py`
  fixes exactly. CoLSR must stay fp32 with TF32 off: on an H100, TF32 changed counts on 6% of frames, and fp16 failed
  its parity rule on the Orin.
- **The count needs a tight stack mask.** A loose polygon adds about +1 on small stacks.
- **A count at a rounding edge can move between setups.** On torch 2.2.1 the thread count alone moved frame 0492 between
  4.506 (default threads) and 4.500 (4 threads, rounds to 4). On torch 2.8.0 the CPU path is identical at 4 and 8
  threads but not at 6, and the metal path does not change with the thread count. A torch version or the device still
  moves the same few edge frames, so compare parity runs on one setup.
- **Camera login is never in the repo.** Put `user:password` in `~/.config/holomed/cam_auth` (chmod 600) or set
  `$HOLOMED_CAM_AUTH`. The PTZ cams are reached through an SSH tunnel to the AGX (`mac/gui/README.md`).
- **The deploy bundle code is a 2026-10-14 snapshot.** dev-workstation `~/holomed/colsr_fusion/deploy/quinn_quentin_pool_v1`
  has newer Jetson live-loop edits (`live_count.py`, `live_feed.py`); re-validate with `qq eval` before syncing them.
