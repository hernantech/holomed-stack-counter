# Quinn x3 + Quentin-last x3 — counter of record (v1, frozen 2026-10-14)

Forceps/hemostat stack counter: the frozen released CoLSR detector, a structure-tensor orientation field, and six
set-transformer heads. Each head reads the CoLSR queries plus the field for one stack. The six readouts are averaged
with equal weight. The pool was pre-registered on 2026-10-13.

## What is in here

The weights, head configs and PCA assets are not in git: `python3 tools/fetch_models.py` (groups `phase2` and `pool`,
a team AWS key, see the top-level README) puts them here.

| path | what |
|---|---|
| `heads/quinn_s{0,1,2}/best.pth` | **Quinn** = QSet v1 (`runs/QSet_nonc2k_s*`): set transformer over the frame's top-128 CoLSR queries + recovery slots, best epoch by val NLL |
| `heads/quentin_last_s{0,1,2}/best.pth` | **Quentin-last** = QSet2 at its fixed epoch-40 `last.pth` (`runs/QSet2_nonc2k_s*/last.pth`, byte-identical to the scored `runs/_QSet2_last_s*/best.pth`): per-ROI top-96 queries, 16 field-placed recovery slots, oriented strips |
| `heads/*/args.json`, `final.json` | training args and synthetic val summary (fetched, `--group pool`) |
| `assets/pca.npz` | PCA for the enc1/enc3/proj ROI crops (`cache/released_tokens/pca.npz`; fetched, `--group pool`) |
| `assets/released_tokens_meta.json` | token-cache meta: caption `circular scissor handle .`, K=128 (fetched, `--group pool`) |
| `code/` | snapshot of the inference path: `infer_real.py` (stages), `build_tokens.py` (TokExtractor), `cache_colsr_feats.py`, `train_qset.py` (QSet, QSetData), `train_head.py`, `real_v2.py` (`expect`, ensemble), `orient_field.py` (field), `temporal_occ.py` (temporal median) |
| `SHA256SUMS` | sha256 of every file here |

**Not copied (too big):**
- CoLSR released weights, `colsr_released_model_only.pth` (955 MB, sha256 `eb242856a5175b9edd3d61faad1968e50b9dd77d4a306916fee1a0632a23991b`): `tools/fetch_models.py` item `colsr_released`, into `colsr/weights/`.
- CoLSR code, the `colsr/CoLSR` submodule (config `config/cfg_surgcount_vit_b.py`; needs the MSDeformAttn CUDA op and bert-base-uncased).

## Inference recipe (per frame, per stack)

1. Resize the frame to 1920x1080 (cv2 INTER_AREA from 4K).
2. **Field:** `orient_field.py` structure tensor (sd 1, rho 5, RGB) at native 1080p. The 6-channel field crop is taken at the stack ROI (build_index rule on the mask bbox). Channel 5 is the stack mask.
3. **CoLSR:** one forward on the 1080p frame, **fp32 with TF32 OFF**. On the H100, TF32 changed the count on 116/1811 frames, so expect the same risk from fp16.
   - Quinn: the frame's top-128 queries.
   - Quentin: per-ROI top-96 (`build_tokens.select_roi_tokens`).
   - Both: enc1/enc3/proj ROI crops projected with `pca.npz`.
4. **Heads:** `train_qset.QSetData` (train=False) on the in-memory arrays → each of the 6 heads. Readout = **cls expectation** (`real_v2.expect` of the top-3 count probabilities).
5. **Pool:** mean of the 6 expectations, rounded.
6. **Temporal (recommended):** median over the unoccluded updates in a window around the frame, ±15 frames on real_v2. Live this has to be causal: a trailing window plus an occlusion gate.

Reference implementation of steps 1–5: `infer_real.py` (`run_token_stage`, `qset_inputs`, `run_qset`). It runs CoLSR twice (CoLSR stage + token stage); a live runner should share one forward.

## Performance

**Real footage** (real_v2: the 3 physical stacks 5 / 8 / 13; SAM 3.1 exact stack mask; 185 unoccluded frames). Cells are bias for the 5 / 8 / 13 stacks, with macro MAE in brackets.

| readout | per frame | ±15-frame median (all 204 frames incl. 19 occluded) |
|---|---|---|
| cls (expectation) | −0.19 / 0 / −0.08 (**0.09**) | **0 errors** |
| set | −0.25 / 0 / −0.32 (0.19) | 0 errors |
| dsum | 0 / 0 / −0.65 (0.22) | 0.26 |

- **Hand polygon instead of the exact mask:** it overcounts by about +1 on the small stacks (dsum_poly macro 0.99). Mask quality matters.
- **Ties:** with only 3 physical stacks, anything within 0.3 macro is a tie. Quentin-last x3 alone (0.12) and Quinn x3 dsum (0.16) are statistically the same counter.
- **Untested:**
  - stacks above 13, where synthetic error grows with count;
  - live masks: the exact mask came from SAM 3.1 on a hand-picked clean frame;
  - a live occlusion flag;
  - other cameras and lighting.

## Provenance

- **Training:** Quinn on the local P100s; Quentin on the Mayo H100 (jobs 1599/1601). Train sets n20 + o400 + out + rt230 (non-c2k).
- **Real eval:** Mayo jobs 1764/1774/1775/1809.
