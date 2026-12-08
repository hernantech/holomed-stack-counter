# Pool v1 counter on the Mac

Runs the counter of record, **Quinn x3 + Quentin-last x3**, on this Mac (M1 Max). That is frozen released CoLSR, the
structure-tensor orientation field, and six QSet heads, with their count expectations averaged and rounded. Same code
and weights as the Mayo eval and the Orin deploy. The apps run CoLSR's forward on the Apple GPU (`metal`); `qq` runs on
the CPU unless given `--device metal` (see "Device").

## Layout (`~/work/holomed/deployment/`)

| path | what |
|---|---|
| `quinn_quentin_pool_v1/` | the deploy folder, a mirror of the team workstation's (`HOLOMED_DEV_REMOTE`) pool v1 deploy folder; its assets and head configs are fetched (`--group pool`). Not edited here. |
| `colsr/` | CoLSR repo (code + `checkpoints/bert-base-uncased`) + `colsr_infer.py` + `weights/colsr_released_model_only.pth` (sha256 `eb242856…91b`) |
| `data/real_v2/` | the 214 1080p real frames the Mayo tables were scored on, SAM 3.1 exact masks, labels (fetched, `--group eval`) |
| `data/cf_root/` | Mayo reference tables (6 heads) for the parity check (fetched, `--group eval`) |
| `mac/macshim.py` | points the deploy code at the above and patches its CUDA-only calls (see its docstring); device selection (`devices()`, `load_counter()`) |
| `mac/metal.py` | the Apple-GPU path: CoLSR's forward on MPS + the one-op MPS fix |
| `mac/metal_diag.py` | GPU tools: the parity bar on two eval outputs (`compare`), per-update timing (`bench`), MPS-vs-CPU drift finders |
| `mac/metal_masks.py` | the RF-DETR mask models on onnxruntime's CoreML EP vs its CPU EP (mask IoU, latency) |
| `mac/qq`, `mac/qq.py` | the CLI |
| `mac/gui/` | live viewer for the two PTZ cameras on the AGX's LAN (web + Qt), with the mask-model and counter selectors |
| `mac/modelzoo.py` | mask-model registry, per-model ONNX masker and lazy loader |
| `top_model_serving/` | the class-agnostic RF-DETR seg-medium ONNX exports + `registry.json` (written by the export job) |
| `out/` | results |

Env: conda `colsr-mac`: py3.9, torch 2.8.0, transformers 4.39.1, timm 0.9.16, opencv 4.9, numpy 1.26.4 (the
`surgcount` versions), plus onnxruntime 1.19.2 for the RF-DETR masks. Torch was 2.2.1 until 2026-10-23 (2.8.0 makes the
GPU path's CoLSR forward 3.5x faster, see "Device"). An env made earlier still has 2.2.1
and stays valid on the CPU; `PYTHONNOUSERSITE=1 pip install -r requirements-mac.txt` brings it to 2.8.0. `mac/qq` runs it with `PYTHONNOUSERSITE=1`,
because `~/.local/lib/python3.9` holds broken packages that otherwise shadow the env's.

## Commands

```bash
cd ~/work/holomed/deployment
./mac/qq eval                       # 204 real_v2 frames, exact masks, then parity vs the Mayo tables
./mac/qq eval --limit 3             # quick smoke
./mac/qq --device metal eval        # the same with CoLSR on the Apple GPU (see "Device"); --device goes first
./mac/qq image FRAME.png --mask STACK_MASK.png      # mask: png/npz, > 0 = stack, any size
./mac/qq image FRAME.png --poly "x,y x,y x,y ..."   # polygon in image pixels (loose: expect ~+1 on small stacks)
./mac/qq image FRAME.png --auto                     # RF-DETR seg-medium stack masks (the live grouping rule)
./mac/qq feed clip.mp4 --mp4        # the Orin live loop, headless: RF-DETR masks -> counter -> tracks -> median of 9
./mac/qq feed rtsp://$CAM_AUTH@127.0.0.1:18554/media/live/1/1   # a PTZ cam through the AGX tunnel
./mac/qq --profile eval --limit 3   # any command + resource log (out/resources/<cmd>_<time>.csv, mean/peak printed)
python mac/resmon.py --pid PID      # profile any running process tree (Ctrl-C prints the summary)
python mac/metal_diag.py compare out/metal/eval_cpu221_t4 out/metal/eval_metal28_t4   # the GPU parity bar on two eval outputs
python mac/metal_diag.py bench --device metal --threads 6 --out t.json             # per-update timing (quiet machine only)
```

`resmon.py` samples every 1 s:
- **process tree:** CPU (100 = one core) and RSS, children such as ffmpeg included;
- **machine:** CPU, split into P- and E-cores, plus RAM and swap;
- **Apple GPU:** utilisation and memory, read from `ioreg` without sudo.

Power, temperatures and ANE / media-engine activity would need `sudo powermetrics` and aren't measured.

## Selecting the mask model, the counter and the device (`mac/gui`)

Both GUIs have three selectors that switch at runtime, and CLI flags for the starting choice (`--mask-model ID`, `--counter ID`, `--device cpu|metal`):

- **Mask model**: the segmenter whose masks are grouped into stacks. `seg7_432` (default, RF-DETR seg-medium, 7 classes, 432 px,
  conf 0.5, the frozen `RfdetrMasker`) plus whatever `deployment/top_model_serving/registry.json` lists: the class-agnostic seg-medium
  exports (one class `instrument`, 864 px, K1 at 1296 px, tau 0.385). Files that are missing show as disabled with the reason; Z1
  (a two-model pipeline) shows as not yet supported. `modelzoo.py` holds the registry, `OnnxMasker` (per-model resolution / classes /
  logit columns / threshold, so the frozen file's `HOLOMED_RES` / `HOLOMED_CLASSES` globals are not used) and a lazy loader that keeps
  the last 3 models (`--mask-cache`).
- **Counter heads**: `pool_v1` (all six, default, bit-identical to before), `quinn_x3`, `quentin_last_x3`, or one of the six heads.
  All six heads always run; a selection only changes which expectations are averaged (`MacCounter.reselect` in `macshim.py`).
- **Device** (`--device`): `metal` (the default where the GPU is usable: CoLSR's forward on the Apple GPU, see "Device" below)
  or `cpu`. Switching reloads
  the counter on the new device in a few seconds while the video plays on.

Switching resets the tracks and the median history. A counter switch re-derives the last count at once (about 0.2 s, no model runs).
A cached mask model is active at once; an uncached one loads on a background thread while the old one and the video keep running, then
the new one takes over and the next update is its first. Details, API and numbers: `gui/README.md`.

## Parity with Mayo: PASS (CPU fp32, 2026-10-14)

`./mac/qq eval` on all 204 real_v2 frames with the exact masks (`out/parity_cpu/`), against the Orin's pre-registered rules:

| | rule | Mac CPU |
|---|---|---|
| per-frame pooled \|Δ\| ≤ 0.05 | ≥ 99 % of frames | **99.5 %** (median 3e-5, max 0.073) |
| rounded counts identical | ≥ 98 % | **203 / 204** |
| unoccluded macro cls MAE | within 0.05 of Mayo's 0.091 | **0.100** |
| ±15-frame centred median | — | 0 errors (same as Mayo) |
| live last-9 median | — | 5 errors / 204 (Mayo tables 4) |

**Re-run on torch 2.8.0 (2026-10-23, default threads = 8, `out/metal/eval_cpu28_default/`): PASS.** |Δ| ≤ 0.05 on
99.5 % of frames, rounded counts 202 / 204 (0517 and 0526), unoccluded macro 0.091, the same as Mayo's. The 4-thread run
is identical on every frame.

The one flip in the 2.2.1 run is frame 0517, a 5-stack with the pool on the 4.5 boundary: Mac 4.49 → 4, Mayo 4.56 → 5. Two heads' third-ranked count swaps at p = 0.07 (3 vs 6), which is a readout tie, not drift. The Orin flagged the same frame. Timing: median 5.7 s/frame (CoLSR forward 4.5 s, heads 1.0 s, field 0.18 s on a parallel thread), with other jobs on the machine.

## Device: the Apple GPU (`metal`, the apps' default) or the CPU (`qq`'s default, the parity reference)

For `qq`, `auto` is the CPU, the parity reference. The apps start on `metal` (`macshim.APP_DEVICE`). `metal` runs **only
CoLSR's forward** (Swin + BERT + the deformable
transformer, about 80 % of the CPU time) on the GPU through PyTorch MPS, in fp32. Its outputs are copied back, and the
post-processing, the six heads and the orientation field run the unchanged CPU code. No op falls back to the CPU: the
evals below ran with `PYTORCH_ENABLE_MPS_FALLBACK=0`.

How to choose it:

- **CLI:** `mac/qq --device metal eval|image|feed ...` (the flag goes before the command).
- **Any launcher, the GUIs included:** `HOLOMED_DEVICE=metal`, because `auto` reads it.
- **From code:** `macshim.load_counter('metal', warm_up=True)`. `macshim.devices()` lists the choices with availability,
  for a selector. The device is fixed when the counter loads.

Without a usable GPU (an Intel Mac, a VM, a CI runner), `metal` falls back to the CPU and says so on stderr and in
`load_report['device_note']`. The first update after loading compiles the GPU kernels; `warm_up=True` does that on a
synthetic frame.

**Why plain MPS read every head 0.2–0.7 low (2026-10-14): one op, not grid_sample.** GroundingDINO's
BiMultiHeadAttention does `attn_weights_l.masked_fill_(attention_mask_v, -inf)` in place, on a transposed
(non-contiguous) tensor. The image mask is all False, so the fill should change nothing. On MPS in torch 2.2.1 it
scrambles the tensor. `mac/metal.py` passes an all-False mask as None on MPS, which is exact; CoLSR never pads.
Every other CoLSR module matched the CPU to fp32 noise (`mac/metal_diag.py modules`). Torch 2.8's MPS gives the same
numbers without the fix (fixed upstream), and the fix stays because it is exact.

### Parity (204 real_v2 frames, exact masks, 2026-10-23, `out/metal/`)

Two bars, each registered before the results it judges (`metal_diag.py compare REF DEV --cpu-alt ALT`). Each compares a
config with a CPU fp32 run at the same thread setting (4 threads). ALT is that CPU at its other thread setting.

**Bar v1** was registered before any GPU eval (`out/metal/BAR_preregistered.md`):

- **(a)** Frames 0492–0494: per-head |Δe| ≤ 0.01.
- **(b)** Rounded counts are identical, except on edge frames, where the CPU pool is within 0.02 of x.5. For torch 2.2.1
  at 4 threads those are 0492, 0509, 0511, 0517, 0521, 0526, 0632 and 0980.
- **(c)** The unoccluded macro MAE is within 0.005.

**Bar v2** was registered after metal 2.2.1 failed v1, and before any metal 2.8 number was seen. It applies to metal 2.8
and later:

- **(a)** Per frame and head, the tolerance is max(0.01, the CPU's own default-vs-4-thread |Δe| + 0.001).
- **(b)** Unchanged.
- **(c)** Two checks: the macro is within 0.005 with the edge frames left out of both runs, and on all frames it is no
  more than 0.005 worse than the CPU's.

| config | reference CPU | (a) max \|Δe\| | (b) count flips (all edge) | (c) macro: all / no edge | v1 | v2 | vs Mayo: rounded, macro |
|---|---|---|---|---|---|---|---|
| CPU 2.2.1, 4 threads | – | – | – | 0.100 / 0.093 | – | – | 201 / 204, 0.100 |
| CPU 2.2.1, default threads | 2.2.1 | 0.025 | 0492, 0509, 0526 | 0.100 / 0.093 | fail | – | 203 / 204, 0.100 |
| metal 2.2.1 | 2.2.1 | 0.025 | 0492, 0509 | 0.091 / 0.093 | **FAIL** | pass (post hoc) | 202 / 204, 0.091 |
| CPU 2.8.0 (8 threads = 4 threads, identical) | 2.2.1 | 0.025 | 0492, 0509 | 0.091 / 0.093 | fail | pass | 202 / 204, 0.091 |
| **metal 2.8.0** | **2.8.0** | 0.000 | 0526 | 0.100 vs 0.091 / 0.093 vs 0.093 | fail | **FAIL** (c, all frames) | 203 / 204, 0.100 |
| metal 2.8.0 | 2.2.1 | 0.025 (tolerance 0.026) | 0492, 0509, 0526 | 0.100 vs 0.100 / 0.093 | fail | pass | 203 / 204, 0.100 |

**Every v1 failure comes from rounding-edge frames.**

- **Frame 0492 (metal 2.2.1).** The 4-thread CPU pool is 4.500 there, rounding to 4. Metal gives 4.506, matching the CPU at
  default threads to four decimals: quentin_last_s1 reads 4.3709 on both.
- **The CPU fails the same way.** The CPU at default threads, checked against itself at 4 threads, fails (a) by the same
  0.0246.
- **(c) cannot absorb a flip that (b) exempts.** One rounding flip among the 36 unoccluded 5-stack frames moves the macro
  by 0.0093.

**Metal 2.8 against CPU 2.8 fails v2 on one frame, 0526.**

- **On the edge frame:** CPU 2.8 reads 4.505 → 5, which is right, and metal reads 4.453 → 4. A third-ranked count swaps at
  p ≈ 0.07.
- **Elsewhere it is exact.** Its heads equal the CPU's to 1e-5 on the smoke frames, and with the edge frames left out the
  macros are identical.
- **Against Mayo:** it agrees on 203 / 204 frames, more than the CPU's 202, because Mayo also reads 0526 as 4.

Torch 2.8's CPU path gives identical results at 4 and 8 threads.

### Timing (2026-10-23 15:00, live app closed, no other jobs; `out/metal/timing_quiet/`)

`metal_diag.py bench --threads 6 --masks` ran 10 real_v2 frames after one warm-up count. It used 6 torch threads, the
GUI's setting, and the seg7_432 masks on the ORT CPU EP at 4 threads, the GUI's setting, timed before each count.

The columns:

- **Stage times:** medians in seconds. The orientation field runs on its own thread in parallel with CoLSR and never
  delays it (field_wait 0).
- **CPU %:** this process, from resmon's 1 s samples; 100 = one core, and Alex's cap is 800.
- **GPU:** ioreg "Device Utilization" for the whole machine.

| config | CoLSR fwd | post | heads | field ∥ | counter | masks | **update** | CPU % mean / peak | GPU % mean / peak | GPU mem GB | warm-up s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu, torch 2.2.1 (shipped) | 4.95 | 0.08 | 0.94 | 0.19 | 5.95 | 0.44 | **6.39** | 547 / 641 | 0 / 3 | 0.7 | 5.7 |
| cpu, torch 2.8 | 4.86 | 0.10 | 1.06 | 0.20 | 6.02 | 0.44 | **6.46** | 282 / 331 | 47 / 79 | 0.9 | 5.0 |
| metal, torch 2.2.1 | 3.76 | 0.09 | 1.04 | 0.17 | 4.91 | 0.41 | **5.32** | 212 / 620 | 78 / 100 | 5.9 | 5.9 |
| **metal, torch 2.8** (CoLSR on the GPU) | 1.08 | 0.10 | 1.36 | 0.22 | 2.64 | 0.70 | **3.34** | 203 / 329 | 62 / 89 | 5.5 | 3.1 |
| metal + heads on the GPU, torch 2.8 | 1.17 | 0.14 | 3.32 | 0.27 | 4.69 | 0.71 | **5.40** | 85 / 312 | 90 / 100 | 4.9 | 5.0 |
| mps (post and heads on the GPU too), torch 2.8 | 0.90 | 4.82 | 2.77 | 0.32 | 8.59 | 0.59 | **9.17** | 46 / 313 | 96 / 100 | 5.6 | 10.3 |
| Core ML CoLSR on the GPU (feature/tablet export), torch 2.8 glue | 1.09 | 0.08 | 0.99 | 1.23 | 2.34 | 0.41 | **2.75** | 201 / 352 | 39 / 100 | 3.5 | 2.2 |

- **The best placement is CoLSR's forward on the GPU and everything else on the CPU: `metal` on torch 2.8.**
  - An update takes 3.3 s against 6.4 s on the CPU (1.9x). The counter alone is 2.3x faster.
  - It uses about 200 % CPU on average, against 550 % for the shipped CPU path.
  - Heads on the GPU are 2.4x slower than on the CPU, and post-processing on the GPU is 48x slower.
  - The orientation field is numpy/OpenCV with no GPU path, and it is already hidden behind CoLSR.
  - Masks on the GPU need CoreML MLProgram, which needs Python 3.11 (next section).
- **Every config stays under the 800 % cap,** at 641 % at most, in this process.
- **Core ML vs MPS for CoLSR's forward** (Core ML: `colsr_fp32.mlpackage` from build/wt-tablet, fp32 mlprogram on the
  GPU, fixed 1x3x750x1333 input; same bench at 15:09):
  - **Forward:** the same speed, 1.09 s against 1.08 s, or 0.87 s for the Core ML predict alone.
  - **Update:** Core ML is 0.6 s faster, 2.75 s against 3.34 s, because the CPU stages keep their CPU-config speed next
    to Core ML but slow down next to MPS.
  - **Orientation field:** it takes 1.2 s next to Core ML, but it is still hidden (field_wait 0.03 s).
  - **GPU memory:** 3.5 GB peak against 5.5 GB.
- **Accuracy is the same** (raw-pool scoring, `out/metal/coreml/scores_raw.json`):
  - Against CPU 2.8, both fail bar v2 on all-frames (c) by the same edge frame, 0526.
  - Against the 10-14 CPU 2.2.1 default-thread run (the Core ML session's reference), both pass v1 and v2. Metal has 0
    count flips and an all-frames head max of 0.018, against Core ML's 2 edge flips and 0.236.
  - Both match Mayo on 203 / 204 frames.
- **Thread count:**
  - Metal 2.8 gives the same expectations at 6 threads as at 4 (|Δe| ≤ 5e-6).
  - The CPU on torch 2.8 is identical at 4 and 8 threads, but 6 threads moves 0493 by 0.008.
- **Not explained yet:** in metal mode the CPU stages run 30–60 % slower than in the CPU config. Heads take 1.36 vs
  1.06 s, and masks 0.70 vs 0.44 s. One guess is that the cores clock down while the GPU works.
- **Possible next speed-up:** run the next frame's masks while the GPU computes CoLSR. This would be a pipeline change in
  the app.
- **Not measured:**
  - Energy. top's "energy impact" here equals its CPU %, with no GPU share, and power needs `sudo powermetrics`.
  - The cause of the 47 % GPU utilisation during the torch 2.8 CPU config. Nothing of ours was on the GPU then.
  - The timings are medians of 10 frames on a quiet machine, apart from background UI processes.

### Recommendation

- **Decided 2026-10-23: the apps default to metal on torch 2.8** (`macshim.APP_DEVICE = 'metal'`). They fall back to the
  CPU where MPS is missing, and the CPU is one click away in the device selector. `qq` keeps `auto` = cpu, the parity
  reference.
- **Make metal on torch 2.8 the apps' default where the GPU is available, falling back to the CPU elsewhere.**
  - It is the fastest placement: 3.3 s against 6.4 s per update, at well under half the CPU.
  - Its Mayo parity matches the CPU's: 203 / 204, macro 0.100.
  - It passes bar v2 against the shipped CPU (2.2.1). Against CPU 2.8 it fails only on edge frame 0526.
  - Its counts don't move with the thread count.
  - Bar v2, stated as it is: metal 2.8 passes against the shipped CPU 2.2.1, and fails against CPU 2.8 only on edge frame
    0526.
  - Still worth doing: a live soak of about an hour on the PTZ feed (steady GPU memory, unaffected video).
- **Metal on torch 2.2.1 isn't worth it:** 5.3 s per update against 6.4 s.
- **Core ML or MPS for the Mac app: ship MPS now.**
  - **MPS's case:** it is already in the app (one torch model, any input size, no extra file), packaged and smoke-tested
    with torch 2.8, and as accurate as Core ML.
  - **Core ML's case:** it is 0.6 s faster per update and uses less GPU memory.
  - **Core ML's cost:** an exported `.mlpackage` to version, fetch and verify as a weight; a re-export whenever CoLSR or
    the caption changes; coremltools 9 in the bundle (untested with torch 2.8); a fixed 16:9 750x1333 input; and the
    tablet session's glue (`tok_from_outputs`) moved into the app.
  - **First fix to try:** the slower CPU stages under MPS. The forwards take the same time, so fixing that would close
    most of the gap.
  - **Core ML's home:** it remains the path for the tablet (iOS).

### Mask models on the GPU (onnxruntime CoreML EP, `mac/metal_masks.py`)

**No win on the app's onnxruntime 1.19.2.**

- **NeuralNetwork format:** slower than the CPU EP (1477 vs 681 ms for seg7_432) and not exact (stack-mask IoU min 0.984).
- **MLProgram:** aborts the process. CoreML's on-device compile throws an uncaught NSException while the session is
  created.

**On onnxruntime 1.31 (a py3.11 throwaway env), MLProgram works and is about 5x faster than the CPU EP.** Stack masks
are exact or nearly so (5 frames per model, with other jobs on the machine):

| model | CPU EP (ORT 1.31) | MLProgram, GPU (ORT 1.31) | stack-mask IoU mean / min |
|---|---|---|---|
| seg7_432 (live default) | 0.34 s | 0.074 s | 1.0 / 1.0 |
| t1s_all, 864 px | 1.84 s | 0.35 s | 0.9993 / 0.9973 |
| k1_r1296_L2, 1296 px | 7.05 s | 1.46 s | 0.9998 / 0.9993 |

- **Setup cost:** each session compiles for 46–62 s, so cache it with the EP's `ModelCacheDirectory` option.
- **Neural Engine:** allowing it (`MLComputeUnits=ALL`) is no faster.
- **Python version blocks it today.** onnxruntime ≥ 1.20 has no Python 3.9 wheels (1.31 needs Python ≥ 3.11), and the
  app is Python 3.9. Every other pinned package has Python 3.11 arm64 wheels, and python-build-standalone has 3.11.14
  for the pinned release. Adopting this means moving the app to Python 3.11, then re-running mask and count parity.
- **Mask parity for a CoreML mask model** (all 204 real_v2 frames):
  - `metal_masks.py` runs the CPU EP and the CoreML EP on the same input and groups each with the live rule. It writes
    each frame's stack mask per EP.
  - Masks: stack-mask IoU (CoreML vs CPU) ≥ 0.98 on every frame and ≥ 0.995 on average, with identical component and
    instance counts on every frame.
  - Counts: run `qq eval --masks <dir>` on both mask sets (CPU fp32, same threads) and apply bar v2 (b) and (c), with the
    CPU-EP masks as the reference.
- **Where it pays:** for seg7_432 the masks are ~0.6 s of a multi-second update, so this matters mostly for the 864 /
  1296 px segcls models (2–7 s on the CPU).

## Caveats (from the training/eval record)

- **The count needs a stack mask, and it's calibrated inside a tight one.** The 0.09 macro error was measured with
  SAM 3.1 exact masks. A loose hand polygon adds about +1 on small stacks.
- **RF-DETR live masks are coarse:** seg-medium labels the AccurateCount hemostat stack as one `tweezer` instance
  (IoU vs exact 0.61 / 0.72 / 0.76 for the 5 / 8 / 13 stacks). The live rule therefore groups every class and calls a
  component a stack only if it holds ≥ 2 CoLSR ring detections.
- Real-footage evidence is 3 physical stacks (5 / 8 / 13); nothing has been tested above 13, or on these PTZ cameras.
- About 5.3 s per update on CPU when the Mac is otherwise idle, and 6–10 s when other work shares the CPU. So the count
  refreshes at roughly 0.1–0.2 Hz.
- Architecture write-up: `docs/pool_v1_architecture/pool_v1_architecture.pdf`.
