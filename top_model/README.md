# Top 5 segcls phase-1 models (pulled 2026-10-22 ~10:10 PDT)

All five are RF-DETR seg-medium, class-agnostic (one class, `instrument`). Initialised from A5 s2. Train / eval code: `segcls/mayo/p1/arch_lib.py` and `segcls/mayo/t1s/`.
Every file was sha256-checked against its S3 sidecar (`*.sha256` next to each `.pth`).

**Load:** `rfdetr.RFDETRSegMedium(num_classes=1, resolution=<res>, pretrain_weights=<pth>)`, with rfdetr 1.7.1 and `torch.load(..., weights_only=False)`.

**Numbers**
- Scores are on held-out real Mayo clips: L1 = clips 041 + 042, L2 = clip 040. Format is L1 / L2, scored with sc_evallib v1, where ring holes are OPEN in the GT.
- member = member recall at the calibrated tau. merge = merge rate (lower is better).
- Fold models (L1 / L2) are research checkpoints. ALL = trained on every Mayo clip; that is the deployable kind.

| # | Model | Folder | Res | Evidence | AP50 | member | merge | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | **K1 r1296**, ADOPTED 10-22 | `1_k1_r1296_1296px/` (seed 42 fold models) | 1296 | 3 seeds | ≈0.515 / 0.741 (+0.075 / +0.096 vs T1s) | ≈0.47 / 0.68 (+0.08) | ≈0.35 / 0.29 (−0.085) | arm4k +0.14. predict() cost 1.075×; bare forward 1.75× bf16. Trained WITH phase-1. Seeds 43 / 44: `s3://…/segcls/p1/kai/kai_s4{3,4}_r1296_L{1,2}/run/final_ema.pth` |
| 2 | **Z1 zoom + crop specialist**, a 2-model pipeline | `2_z1_zoom_crop_specialist/` | 864 | 1 seed | ≈0.535 / 0.735 (+0.122 / +0.086 vs global) | ≈0.51 / 0.69 (+0.16 / +0.11) | −0.10 | Global model = T1s run1 (included), plus a crop specialist on zoomed stack regions. 2.5-2.7× s/frame. Its own gate stopped it because uniform 2×2 tiles get most of the gain. Pipeline code: `segcls/mayo/p1/z1_prep.py`, `sc_z1_eval_cloud.sh` |
| 3 | **Ctrl3k**: the T1s recipe at 3,000 steps | `3_ctrl3k_t1s_recipe_3k/` (seed 42) | 864 | 2-3 seeds | 0.465 / 0.688 | 0.381 / 0.625 | **0.353 / 0.272** | Fewer merges than the 6k recipe in 4/4 seed-fold pairs (−0.09 to −0.14). Seeds 43 / 44: `p1/ctrl3k/sc_p1_ctrl3k_L{1,2}_s4{3,4}/` |
| 4 | **T1s-all**, CURRENTLY DEPLOYED | `4_t1s_all_deployed_6k/ALL_final_ema.pth` | 864 | LOCO proxy = T1s, 3 seeds | 0.440 / 0.645 | 0.389 / 0.602 | 0.435 / 0.379 | Deploy tau 0.385. 6k steps; dsA + phase-1 + all 7 Mayo clips |
| 5 | **T1s-all-nop1-3k**, candidate, NOT recommended | `5_t1s_all_nop1_3k_candidate/ALL_final_ema.pth` | 864 | report-only sets + X1 LOCO | arm4k 0.617 (T1s-all 0.644); round3 4.1 0.126 (0.139); round3 exposed 0.29 (0.40) | arm4k 0.646 (0.678) | arm4k 0.229 (0.207) | No phase-1 tiles (Alex 10-22: they fill ring holes), dsA 0.69 / Mayo 0.31, 3k steps, tau 0.385. Below T1s-all on every report-only set. Its LOCO evidence (row X1): Mayo AP50 about equal, merge +0.035, round3 exposed 0.46 → 0.29 |

Not included:
- The family classifier is frozen DINOv3 ViT-L (timm weights, no fine-tune) plus a kNN / linear head (D1). Family accuracy 0.93 / 1.00 on predicted masks.
- The mardist normals student S15 (×1.5) is another project; see `mardist/reports/m13_s15_deploy.md`.

Next step for a deployable 1296 model: retrain T1s-all at 1296 and 3k (~4.5 h, next session). Train on a hole-aware rebuild of phase-1, not on no phase-1: row X1 showed removing phase-1 costs merge +0.035 and round3 exposed −0.17.
