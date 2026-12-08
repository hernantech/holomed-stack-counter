# Needlebox v1.35 engine

The v1.35 needle counter box detector behind `server.py` (`holomed-engine/1` on loopback: `GET /models`, `GET /health`,
`POST /infer` raw BGR). Engine name `needlebox`, model `needle_count_v135`, menu id
`engine_needlebox_needle_count_v135`, label "Needlebox v1.35 · visible count", port 8785.

**What the count means.** The cells in which a needle is visible in the frame it was sent. A needle covered by a hand
is not counted: the detector's class 0 means "no visible needle", so a covered cell reads like an empty one and the
answer does not tell them apart. A box that is not found gives no count (null, never zero), and nothing is remembered
between frames: no case record, no carried count, no removal alerts, no "New box". Cell ids are lattice slots, not
the printed cell numbers (the half-turn of the grid is not resolved), and `cells_not_detected` in the metadata counts
slots with no detection, which is not a measure of what a hand covers.

This differs from the older `needle_count` model; the comparison is in `docs/engines.md`, "Needle models". Screens
show the model notice `needlebox-v135-visible-count` (`docs/display.md`).

**Files.** `vendor/` holds the four inference files from `needlebox_model`, with their hashes in `vendor/SOURCE.json`.
`model.json` pins the release archive and every product file. The weights are not in git or in the image.

## Install the weights

```sh
python -m engines.needlebox.fetch_model                      # from HOLOMED_NEEDLE_ARCHIVE_URL, into engines/needlebox/product
python -m engines.needlebox.fetch_model --archive needlebox-v1.35.tar.gz --dest /srv/needlebox/v1.35/product
python -m engines.needlebox.fetch_model --verify-only --dest /srv/needlebox/v1.35/product
```

The download URL is the site config key `HOLOMED_NEEDLE_ARCHIVE_URL` (see the top-level README; `--url` overrides it);
the hash stays pinned in `model.json`, whatever the source. Needs only Python 3.11+ and numpy. The archive hash and each
of the four file hashes are checked; the server checks the
file hashes again before it loads the weights and does not start on a mismatch.

## Run

Container (x86 NVIDIA host, from the repo root; the image is torch 2.9.1 / CUDA 12.9 wheels on `python:3.12-slim`):

```sh
docker build -f engines/needlebox/Dockerfile -t holomed-needlebox:v1.35 .
NB_PRODUCT_DIR=/srv/needlebox/v1.35/product docker compose -f engines/needlebox/compose.yaml up -d
```

The container is `needlebox-v135`: host networking, listening on `127.0.0.1:8785` only, read-only root, no
capabilities, user 10001, four CPUs, 8 GB. `NB_GPU` picks the host GPU (default 0), `NB_ENGINE_PORT` the port. It is
healthy after the weights are loaded and one warm-up frame has run.

Without a container: `NB_PYTHON=/path/to/venv/bin/python engines/needlebox/run_engine.sh --device cuda:0` (the venv needs
torch 2.9.1, torchvision 0.24.1 and `requirements.txt`). `--device cpu` works for checks; a frame then takes seconds.

## Connect the worker

Add `needlebox=http://127.0.0.1:8785` to the worker's `HOLOMED_ENGINES` and restart the worker. The name and port are
the ones the older needle engine used, so a host that already has this entry only needs the engine replaced: stop the
old engine first, because both cannot hold port 8785. The worker must run code that has the v1.35 display
(`needle_visible_display` in `offload/display.py`); older worker code would show this model with the record wording and a
"New box" button.

A feed, or a default such as `HOLOMED_DEFAULT_MASK_MODEL` or `HOLOMED_ENGINE_DEFAULT_MODEL`, that still names
`engine_needlebox_needle_count` is refused with a message naming `needle_count_v135`. Set it to the new id.

## Check

```sh
curl -s 127.0.0.1:8785/health      # ready true, version v1.35, weights_sha256 676272129e12...
curl -s 127.0.0.1:8785/models      # one row, needle_count_v135
HOLOMED_ENGINES=needlebox=http://127.0.0.1:8785 python tools/engine_probe.py --frame frame_with_the_box.jpg
```

The probe sends the frame through the worker's own client, validators and display builder and exits non-zero on any
contract violation. Do not pass `--vote`: this model is read once per frame.
