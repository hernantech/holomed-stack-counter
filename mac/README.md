# Pool v1 counter on the Mac

Runs the counter of record, **Quinn x3 + Quentin-last x3**, on this Mac (M1 Max). That is frozen released CoLSR, the
structure-tensor orientation field, and six QSet heads, with their count expectations averaged and rounded. Same code
and weights as the Mayo eval and the Orin deploy.

## Layout (`~/work/holomed/deployment/`)

| path | what |
|---|---|
| `quinn_quentin_pool_v1/` | the deploy folder, a mirror of dev-workstation `colsr_fusion/deploy/quinn_quentin_pool_v1/`. Not edited here. |
| `colsr/` | CoLSR repo (code + `checkpoints/bert-base-uncased`) + `colsr_infer.py` + `weights/colsr_released_model_only.pth` (sha256 `eb242856…91b`) |
| `data/real_v2/` | the 214 1080p real frames the Mayo tables were scored on, SAM 3.1 exact masks, labels |
| `data/cf_root/` | Mayo reference tables (6 heads) for the parity check |
| `mac/macshim.py` | points the deploy code at the above and patches its CUDA-only calls (see its docstring) |
| `mac/qq`, `mac/qq.py` | the CLI |
| `mac/gui/` | live viewer for the two PTZ cameras on the AGX's LAN (web + Qt), with the mask-model and counter selectors |
| `mac/modelzoo.py` | mask-model registry, per-model ONNX masker and lazy loader |
| `top_model_serving/` | the class-agnostic RF-DETR seg-medium ONNX exports + `registry.json` (written by the export job) |
| `out/` | results |

Env: conda `colsr-mac`: py3.9, torch 2.2.1, transformers 4.39.1, timm 0.9.16, opencv 4.9, numpy 1.26.4 (the
`surgcount` versions), plus onnxruntime 1.19.2 for the RF-DETR masks. `mac/qq` runs it with `PYTHONNOUSERSITE=1`,
because `~/.local/lib/python3.9` holds broken packages that otherwise shadow the env's.

## Commands

```bash
cd ~/work/holomed/deployment
./mac/qq eval                       # 204 real_v2 frames, exact masks, then parity vs the Mayo tables
./mac/qq eval --limit 3             # quick smoke
./mac/qq image FRAME.png --mask STACK_MASK.png      # mask: png/npz, > 0 = stack, any size
./mac/qq image FRAME.png --poly "x,y x,y x,y ..."   # polygon in image pixels (loose: expect ~+1 on small stacks)
./mac/qq image FRAME.png --auto                     # RF-DETR seg-medium stack masks (the live grouping rule)
./mac/qq feed clip.mp4 --mp4        # the Orin live loop, headless: RF-DETR masks -> counter -> tracks -> median of 9
./mac/qq feed rtsp://$CAM_AUTH@127.0.0.1:18554/media/live/1/1   # a PTZ cam through the AGX tunnel
./mac/qq --profile eval --limit 3   # any command + resource log (out/resources/<cmd>_<time>.csv, mean/peak printed)
python mac/resmon.py --pid PID      # profile any running process tree (Ctrl-C prints the summary)
```

`resmon.py` samples every 1 s:
- **process tree:** CPU (100 = one core) and RSS, children such as ffmpeg included;
- **machine:** CPU, split into P- and E-cores, plus RAM and swap;
- **Apple GPU:** utilisation and memory, read from `ioreg` without sudo.

Power, temperatures and ANE / media-engine activity would need `sudo powermetrics` and aren't measured.

## Selecting the mask model and the counter (`mac/gui`)

Both GUIs have two selectors that switch at runtime, and CLI flags for the starting choice (`--mask-model ID`, `--counter ID`):

- **Mask model**: the segmenter whose masks are grouped into stacks. `seg7_432` (default, RF-DETR seg-medium, 7 classes, 432 px,
  conf 0.5, the frozen `RfdetrMasker`) plus whatever `deployment/top_model_serving/registry.json` lists: the class-agnostic seg-medium
  exports (one class `instrument`, 864 px, K1 at 1296 px, tau 0.385). Files that are missing show as disabled with the reason; Z1
  (a two-model pipeline) shows as not yet supported. `modelzoo.py` holds the registry, `OnnxMasker` (per-model resolution / classes /
  logit columns / threshold, so the frozen file's `HOLOMED_RES` / `HOLOMED_CLASSES` globals are not used) and a lazy loader that keeps
  the last 3 models (`--mask-cache`).
- **Counter heads**: `pool_v1` (all six, default, bit-identical to before), `quinn_x3`, `quentin_last_x3`, or one of the six heads.
  All six heads always run; a selection only changes which expectations are averaged (`MacCounter.reselect` in `macshim.py`).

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

The one flip is frame 0517, a 5-stack with the pool on the 4.5 boundary: Mac 4.49 → 4, Mayo 4.56 → 5. Two heads' third-ranked count swaps at p = 0.07 (3 vs 6), which is a readout tie, not drift. The Orin flagged the same frame. Timing: median 5.7 s/frame (CoLSR forward 4.5 s, heads 1.0 s, field 0.18 s on a parallel thread), with other jobs on the machine.

## Device: CPU, not MPS

On the first three real_v2 frames, **CPU fp32 matches the Mayo tables per head to 0.00**. MPS reads every head
0.2–0.7 low (pool 4.08 against 4.51 on a 5-stack), and it's slower too (8.3 against 5.3 s/frame). So `auto` = CPU.
The likely culprit is the pure-PyTorch deformable attention (grid_sample) on MPS; not chased, since MPS is slower anyway.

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
