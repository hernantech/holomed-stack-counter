# Holomed stack counter: deployment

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

## Quick start (Apple silicon Mac)

```bash
git clone --recurse-submodules <repo> deployment && cd deployment     # colsr/CoLSR is a submodule (upstream, MIT)
conda create -n colsr-mac python=3.9 -y && conda activate colsr-mac
PYTHONNOUSERSITE=1 pip install -r requirements-mac.txt
python tools/fetch_models.py                  # phase1 + phase2 (~1.9 GB): S3 (AWS_PROFILE=holomed) or dev-workstation
python tools/fetch_models.py --group eval     # + the 214 real_v2 frames, for `qq eval`
mac/qq eval                                   # parity with the Mayo tables (expect rounded counts 203/204, macro 0.10)
mac/gui/run_qt.sh --source cam102             # Qt app (or mac/gui/run_gui.sh for the web one)
```

`mac/qq` and the `run_*.sh` launchers set `PYTHONNOUSERSITE=1` themselves.

## Models (`models.json`)

| group | what | where it lands | fetched from |
|---|---|---|---|
| `phase1` | mask ONNX models: `seg7_432` (live default), `t1s_all` (deployable segcls), `k1_r1296_L2`, `ctrl3k_L1/L2`, `t1s_all_nop1_3k` | `top_model_serving/onnx/` | seg7: S3 / dev-workstation. segcls: re-exported from the .pth (`--export-python <segcls-serve python>`), or `--mirror` an existing checkout |
| `phase2` | CoLSR released weights, `bert-base-uncased`, the six QSet heads | `colsr/weights/`, `colsr/CoLSR/checkpoints/`, `quinn_quentin_pool_v1/heads/` | S3 / dev-workstation / Hugging Face |
| `train` | `.pth` checkpoints: 10 segcls (`top_model/`), seg7 432 best EMA | `top_model/`, `checkpoints/` | S3 (exact keys, matched by sha256) / dev-workstation |
| `eval` | real_v2 frames | `data/real_v2/frames1080/` | dev-workstation / S3 tar |

Useful flags: `--list` (status, no transfer), `--group all`, `--only id,id`, `--source s3|dev-workstation|mirror|hf|export`,
`--dest DIR`.

The mask models available at runtime are listed in `top_model_serving/registry.json`. Pick one in either app:
- **Qt:** the Models tab;
- **web:** the header dropdowns;
- **CLI:** `--mask-model ID --counter ID`.

Class-agnostic models group stacks on class `instrument`.

## Layout

| path | what |
|---|---|
| `mac/` | Mac runner: `macshim.py` (runs the frozen counter on CPU), `qq` (eval / image / feed CLI), `resmon.py`, `modelzoo.py` (model selector), `gui/` (web app + Qt/QML app; the QML has no JavaScript) |
| `quinn_quentin_pool_v1/` | the frozen counter bundle (code, PCA assets, head configs, deploy notes for the Jetson Orin) |
| `colsr/` | `colsr_infer.py` + the CoLSR repo (submodule, pinned at 59143f9) |
| `top_model/` | segcls checkpoints README + sha256 sidecars |
| `top_model_serving/` | ONNX export / check scripts, `registry.json`, `serve_live.py` (the Orin's live path with a segcls model) |
| `data/` | real_v2 labels, exact SAM masks, Mayo reference tables (frames fetched) |
| `docs/` | architecture write-up, H100 estimate |
| `tools/fetch_models.py` | the weights fetcher |

## Things to know

- **CPU, not MPS.** On MPS every head reads 0.2–0.7 low. CPU fp32 matches Mayo per head to 0.00. CoLSR must stay fp32
  with TF32 off: on an H100, TF32 changed counts on 6% of frames, and fp16 failed its parity rule on the Orin.
- **The count needs a tight stack mask.** A loose polygon adds about +1 on small stacks.
- **Camera login is never in the repo.** Put `user:password` in `~/.config/holomed/cam_auth` (chmod 600) or set
  `$HOLOMED_CAM_AUTH`. The PTZ cams are reached through an SSH tunnel to the AGX (`mac/gui/README.md`).
- **The deploy bundle code is a 2026-10-14 snapshot.** dev-workstation `~/holomed/colsr_fusion/deploy/quinn_quentin_pool_v1`
  has newer Jetson live-loop edits (`live_count.py`, `live_feed.py`); re-validate with `qq eval` before syncing them.
