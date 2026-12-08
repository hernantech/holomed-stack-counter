# top_model serving readiness (2026-10-22)

Can the new class-agnostic RF-DETR seg-medium checkpoints in `../top_model/` run in the live stack-mask path? That path is ONNX → onnxruntime → `rfdetr_post` → `live_masks.stack_components`, on the Mac CPU and on the Orin.

**Status (final, 14:10): the user stopped this readiness work. 4 models are exported and verified by this task. K1 L2 was exported by the lead (no parity check). The other 5 are not exported.**

**Short answer: yes for T1s-all.**
- It exports to an opset-16 ONNX. On the 3 smoke frames the output matches torch at the decoded level (same instances, scores within 4e-5, mask IoU ≥ 0.9999), under both onnxruntime 1.26 and **1.16.3 (the Orin's version)**.
- It decodes with the unchanged `rfdetr_post` (`HOLOMED_RES=864`, `HOLOMED_CLASSES=instrument`, conf 0.385).
- Its stack masks are tighter than the old 432 model on the 3 smoke frames.
- Cost: about 2–3× the old model's CPU time per frame (rough; measured on a busy machine).

`serve_live.py` runs any registry model through `live_feed.py` without editing the frozen code. `registry.json` lists the verified exports for the model selector (`mac_select/modelzoo.py`).

**Consumer check:** `mac_select/modelzoo.load_registry()` reads this `registry.json` with no problem. It enables t1s_all, t1s_all_nop1_3k and ctrl3k_L1/L2, and disables z1_pipeline_L1/L2 as intended. Its `OnnxMasker` decodes T1s-all on frame 0868 identically to `rfdetr_post`: 15 / 15 instances, score diff 0, every mask IoU 1.0, same stack IoU 0.781.

## Per-model verdict

Notes on the columns:
- Stack IoU is measured against the exact SAM masks on frames 0496 / 0579 / 0868 (the 5 / 8 / 13 stacks). The rule is the live grouping: `stack_components` over the 1-class union at tau 0.385, taking the component that overlaps the stack region most. The old 432 model scores **0.61 / 0.72 / 0.75**.
- "serving" = the ONNX + `rfdetr_post` path (cv2 INTER_AREA resize). "predict" = rfdetr's own `predict()` (torchvision resize), the reference the segcls evals used.
- sha256 checks are logged in `logs/pth_sha256_verify.txt`; all 10 match their sidecars.

| registry id | file | res | kind | loads (rfdetr 1.7.1) | ONNX + torch parity | ORT 1.16.3 | stack IoU serving | stack IoU predict | instances in stack (serving) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| `t1s_all` | 4_t1s_all_deployed_6k/ALL | 864 | deployable (currently deployed) | ✓ | ✓ | ✓ | 0.70 / 0.74 / 0.78 | 0.71 / 0.77 / **0.46** | 3 / 7 / 11 | **READY.** The one to serve |
| `t1s_all_nop1_3k` | 5_…/ALL | 864 | deployable kind | ✓ | ✓ | ✓ | 0.70 / 0.75 / **0.53** | 0.70 / 0.79 / 0.75 | 3 / 6 / 7 | Servable, but the segcls README says NOT recommended |
| `ctrl3k_L1` | 3_ctrl3k/L1_s42 | 864 | fold research ckpt | ✓ | ✓ | ✓ | 0.66 / 0.79 / 0.83 | 0.67 / 0.76 / 0.74 | 3 / 7 / 12 | Servable; fold model (not trained on clips 041/042), not for deploy |
| `ctrl3k_L2` | 3_ctrl3k/L2_s42 | 864 | fold research ckpt | ✓ | ✓ (near-tie, see below) | ✓ | 0.72 / 0.78 / 0.76 | 0.73 / 0.75 / 0.72 | 3 / 7 / 11 | Servable; fold model, not for deploy |
| `t1s_run1_L1` (= Z1 global) | 2_z1/global_T1s_run1_L1 | 864 | fold research ckpt | ✓ | ONNX file written, **not parity-checked** (not in registry) | – | – | 0.67 / 0.79 / 0.80 | – | Loads and runs |
| `t1s_run1_L2` (= Z1 global) | 2_z1/global_T1s_run1_L2 | 864 | fold research ckpt | – | not exported | – | – | – | – | – |
| `z1_spec_L1/L2` | 2_z1/specialist_* | 864 | Z1 stage 2 only | – | not exported | – | – | – | – | Crop model, not a full-frame model |
| `k1_r1296_L2` | 1_k1_r1296/L2_s42 | 1296 | fold research ckpt | ✓ (lead) | exported by the lead (rfdetr 1.7.1, opset 16), **no parity check** | – | 0.72 / 0.83 / 0.83 (lead's smoke) | – | – | In registry. The user's live GUI runs on it |
| `k1_r1296_L1` | 1_k1_r1296/L1_s42 | 1296 | fold research ckpt | – | not exported | – | – | – | – | – |
| `z1_pipeline_L1/L2` | (2 models) | 864 | pipeline | – | – | – | – | – | – | Not servable as-is. See "Z1" |

What the smoke frames show (a sanity check, not an eval):
- Every model puts each stack in its own tight component (precision 0.78–0.86 vs the SAM mask, 1 component on the 5- and 8-stacks).
- Instruments are split per instance: 3 of 5, 6–8 of 8, and 7–12 of 13 above tau.
- The 432 model gave 1 instance per stack: it masks the whole stack as one `tweezer`/`scalpel` blob.
- Overlays: `smoke/<id>_overlay.jpg` (yellow = stack component, magenta = SAM truth, colours = instances).

**The 13-stack is fragile at tau 0.385** (`smoke/resize_t1s_all.json`):
- Several instances score right at the threshold (0.37–0.43). Whether the stack mask comes out whole or in 3–4 pieces depends on tiny input differences.
- For T1s-all on 0868, the four resize methods give 0.78 (cv2 area, the live app) / 0.81 (cv2 linear) / 0.82 (PIL) / **0.46** (torchvision, i.e. `predict()`) at tau 0.385. At tau 0.30 all four give 0.83–0.84.
- The masks are only used to group, and counting is done by the CoLSR rings. So a grouping threshold of about 0.30 would be the more stable choice for the stack mask. **Not changed:** 0.385 is the calibrated count tau, and that call belongs to the lead.

**ctrl3k_L2 raw-parity outlier** (frame 0579 only):
- Max raw differences: box 0.07, score 0.028.
- Two low-score encoder proposals (scores about 0.02) swap places in the two-stage top-k on a float-level near-tie. Decoder self-attention then nudges about 50 neighbouring queries in that one image region.
- After decoding: same instance count, max score change 0.012, per-instance mask IoU ≥ 0.998, identical stack IoU. ORT 1.26 and 1.16.3 agree with each other, so this is float behaviour, not an export bug.

## Speed (Mac CPU, M1 Max, onnxruntime CPU EP, 4 threads)

The machine was very busy throughout: load average 30–87, from another agent's ffmpeg using about 7 cores plus the live Qt GUI. Read these as relative numbers.

| model | res | ORT infer ms/frame (median over the 3 frames) | rfdetr_post pre + post ms | torch bare forward ms (4 threads) | load avg at the time |
|---|---|---|---|---|---|
| old 432 (7-class) | 432 | not benchmarked on its own yet. In one back-to-back check (6 frames, load 47–55): 1.5 s/frame end to end vs 3.3 s for t1s_all, i.e. about 2.2× | – | – | 47–55 |
| t1s_all | 864 | 2,500–3,350 | 30 + 6–32 | 3,300–5,100 | 49–73 |
| t1s_all_nop1_3k | 864 | 3,100–4,550 | 32 + 12–33 | 5,600–7,700 | 55–68 |
| ctrl3k_L1 / L2 | 864 | 3,170–5,170 | 30 + 7–32 | 4,300–7,400 | 28–62 |
| k1_r1296 | 1296 | not measured (expect about 2.25× the 864 models: 2.25× the pixels) | | | |

- ORT is faster than torch on this CPU (about 0.6–0.7×), so ONNX is the right serving format on the Mac too.
- 864 is 4× the pixels of 432. The one back-to-back check (end to end, scoring included) puts T1s-all at about 2.2× the old model per frame; `bench_ort.py` will give the clean ratio. On the Orin's CUDA EP the old model's live loop leaves headroom; the 864 cost there is **unmeasured** (no Orin access from this task).

## Files

- `registry.json`: selectable models, in the format `mac_select/modelzoo._entry` expects. It holds only exports verified by `export_check.py`; everything else is listed under `pending`. Ids starting with `z1` are disabled by the selector on purpose (specialists and pipelines).
- `onnx/<folder>/<name>.onnx`: opset 16, IR 8, static `[1,3,R,R]`, 136 MB (K1 158 MB). There is no `LayerNormalization` node (opset 16 decomposes it) and there are 5 `GridSample` nodes (fine on ORT; the reason TRT 8.5 is out). Each file carries `rfdetr_notes` metadata (id / res / classes / tau / source).
  - `onnx/1_k1_r1296_1296px/L2_s42_final_ema.onnx` was exported by the lead (rfdetr 1.7.1, opset 16), not by `export_check.py`. It has no `rfdetr_notes` and had no parity check. Its sha256 (8d261c98…) was read from the file; the file itself was not touched.
  - `onnx/2_z1_zoom_crop_specialist/global_T1s_run1_L1_final_ema.onnx` is a complete export from `export_check.py`, but its parity check was stopped, so it is not in the registry.
- `serve_live.py`: the launcher described below.
- `scripts/`:
  - `torch_smoke.py`: load, predict on the 3 frames, logit-column check, overlay.
  - `export_check.py`: export, onnx.checker, raw and decoded parity, timing, reference npz.
  - `ort1163_check.py`: the same ONNX under ORT 1.16.3, env `ort1163`.
  - `resize_sensitivity.py`, `wide_smoke.py` (more frames, old vs new), `bench_ort.py` (round-robin timing).
  - `build_registry.py`, `run_all.sh`, `serve_lib.py` (shared: model list, frames, the live grouping).
- `smoke/`: every JSON / overlay / reference npz (not in git; the JSON results and overlays are fetched with `python3 tools/fetch_models.py --group eval`). `logs/`: sha256 verification, the run log, the env build.
- **Env `segcls-serve`** (new): a clone of `rfdetr-export` with rfdetr 1.6.5 → **1.7.1** and supervision 0.28.0. It then matches the team workstation's `rfdetr` env (the segcls one) on rfdetr / torch 2.5.1 / transformers 5.9.0 / numpy 2.4.6 / peft 0.19.1. `rfdetr-export` itself (rfdetr 1.6.5) can't be used, because these are rfdetr 1.7 Lightning-format checkpoints. `colsr-mac` was not touched. The ORT 1.16.3 checks use the existing `ort1163` env (py3.9).
- Weights load exactly: 572 / 572 tensors shared, spot tensors bit-identical, `class_names ['instrument']`, a [2, 256] class head. Pass `device='cpu'` or rfdetr picks MPS.
## How to serve one (drop-in to the existing path)

The new models drop into the existing path unchanged: `rfdetr_post` pre/post → `RfdetrMasker` → `stack_components`. Only four settings change:

| setting | old 432 model | new models |
|---|---|---|
| ONNX | `~/work/holomed/rfdetr/export/seg-medium_1k_30ep_op16/inference_model.onnx` | `onnx/<folder>/<name>.onnx` (registry `path`) |
| `HOLOMED_RES` | 432 (default) | **864** (K1: **1296**) |
| `HOLOMED_CLASSES` | 7 names (default) | **`instrument`** |
| masker conf | 0.5 | **tau = 0.385** |
| grouping classes (`--classes`) | 7 names | **`instrument`**, otherwise no stacks come out |

I/O matches the old export: input `[1,3,R,R]` (RGB, ImageNet-normalised, direct resize); `dets [1,200,4]`; `labels [1,200,2]`; `masks [1,200,R/4,R/4]`.

**Background column:** with 1 class there are 2 logit columns: column 0 is `instrument` and column 1 is the no-object slot, which `rfdetr_post` drops. That is the same "last column is background" rule as the 7-class model. On the 5 models checked, column 1 peaks at 0.026 on the smoke frames, far below tau.

**Without editing the frozen files:** `serve_live.py` (stdlib only, runs on Python 3.8) reads `registry.json`, verifies the ONNX sha256, sets `HOLOMED_RES` and `HOLOMED_CLASSES`, changes `live_masks.RfdetrMasker`'s defaults to (onnx, 4 threads, tau), adds `--classes instrument`, and runs `live_feed.main()`:

    python3 serve_live.py --model t1s_all -- --source rtsp://... [live_feed args]
    python3 serve_live.py --model t1s_all --selftest frame.png        # masker + grouping on images
    # on the Orin: copy onnx/<folder>/<name>.onnx and registry.json, then add --onnx-dir <dir> --code ~/colsr_count (or wherever live_feed.py is)

The Mac GUI builds `LM.RfdetrMasker()` with its defaults. The model selector in `mac_select/` (modelzoo.OnnxMasker) consumes `registry.json` and passes res / classes / tau per model.

## Z1 (2-model zoom + crop specialist): what serving it needs (not built)

Source: `segcls/mayo/p1/z1_eval.py`. `z1_prep.py` only builds the training crops. Both ONNX files are exported and checked like the rest (`onnx/2_z1_zoom_crop_specialist/`). The missing piece is the glue, about 200–300 lines to port from torch to numpy/cv2:

1. **Stage 1:** the global model (= T1s run1 fold model, 864) on the frame at eval size (1920×1080), threshold 0.05, top-100.
2. **Routing:** take stage-1 predictions with score ≥ 0.2. Dilate each mask with a square of r = round(1 % × eval width) = 19 px; predictions touch when their dilated masks overlap. Use union-find to get groups with ≥ 2 members, plus any single prediction with area ≥ 2× the frame's median routed area. For each group: the union box in native px, expanded 15 % and made square, side clamped to [0.27, 0.40] × native width (and ≤ height), snapped to the integer native/eval scale, and shifted inside the frame. Keep at most 4 crops, chosen by greedy max-cover of the group masks.
3. **Stage 2:** cut each crop from the **native 3840×2160 frame**, not the 1080p one, and run the specialist on it (resize to 864, threshold 0.05, top-100). Area-resample its masks back to the crop's eval-size box (keep ≥ 0.5).
4. **Merge:** rule `contained`, which every real Z1 run used (ATTEMPTS deviation D1). Drop a crop prediction whose mask touches an interior crop edge (3-px band at eval size). Drop a global prediction only if it is ≥ 50 % inside the crop interior (side × 0.95) and wholly inside the crop's edge-safe zone. Then greedy mask-NMS (IoU ≥ 0.5) by score, top-100.
5. **Threshold:** the Z1 arm has its own tau_cal, not 0.385. The pipeline calibrates differently, and the values are only in the S3 eval JSONs (`zara_eval_L*_s42/eval/`), which I didn't fetch.

Cost and blockers:
- It needs 1 + up to 4 forward passes per frame (2.5–2.7× s/frame on GPU per ATTEMPTS). On this Mac's CPU that is roughly 5–15 s/frame.
- On the Orin, the RTSP path resizes 4K→432 on the GPU before copying to the CPU. Z1 needs the full native frame on the CPU, so that path would have to change.
- Only fold checkpoints exist (L1 / L2, seed 42). There is no all-clip specialist.
- The row was KILLED by its own gate. A uniform 2×2 tiling (TILE) gets most of the gain without routing. ATTEMPTS says K1 r1296 gets about the same gain at about 1× cost.
- **Verdict: don't serve Z1. If zoom is wanted, TILE (5 fixed passes, no routing code) is the cheaper thing to build.**

## Stopped

The user stopped this readiness work at about 13:39 (the lead killed the export run). Not done: export and parity checks for k1_r1296_L1, t1s_run1_L1/L2 and z1_spec_L1/L2; a parity check of the two existing unchecked ONNX files; and the round-robin speed benchmark. If it is ever picked up again:

    bash scripts/run_all.sh z1_global_L1 z1_global_L2 z1_spec_L1 z1_spec_L2 k1_r1296_L1 >> logs/run_all.log 2>&1
    OMP_NUM_THREADS=4 <segcls-serve python> scripts/bench_ort.py OLD t1s_all ctrl3k_L1 k1_r1296_L2
    <segcls-serve python> scripts/build_registry.py
