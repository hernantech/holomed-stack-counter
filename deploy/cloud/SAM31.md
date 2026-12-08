# Optional SAM3.1 cloud image

`Dockerfile.sam31` extends an already built cloud image. The ordinary cloud image,
its model stack, and its entrypoint remain available for rollback. Build and test
the optional image before changing `HOLOMED_IMAGE` or recreating the worker.

The package is the patched official SAM source at
`7f473cfd983d5eb43040ff608f66bff0d7bdcb53`, version
`0.1.0+git7f473cf.hm2`. The patch supplies the `pkg_resources` compatibility
fallback and filters unsupported `init_state` arguments for the multiplex model.
It is not the unrelated PyPI release named `sam3==0.1.4`.
The archived patch is `sam3_7f473cf_hm2.patch` beside the wheels on S3, SHA256
`582c33d5636ab4049af3e15519b5ac2fc49df55b1efe0af8068d46976d6dfda3`.

## Fetch and build

Use an authorized AWS profile (a team AWS key) on the staging machine, and set
`HOLOMED_DATA_BUCKET` in the shell to the team's data bucket (the site config key,
see the top-level README). Credentials are needed only for staging and must not be
passed to Docker. Choose an empty wheel directory outside the source checkout; the
build mounts it as a separate read-only context.

```bash
export SAM31_WHEELS=/srv/holomed-build/sam31-wheels
mkdir -p "$SAM31_WHEELS"
aws --profile holomed s3 cp \
  "s3://$HOLOMED_DATA_BUCKET/rfdetr_runs/segcls/weights/sam3_1/pkg/" \
  "$SAM31_WHEELS/" --recursive --exclude '*' --include '*.whl'
python3 -m pip download --no-deps --only-binary=:all: \
  einops==0.8.1 --dest "$SAM31_WHEELS"

# Resolve and retain the existing base image's ID before the build. For portable
# builds, use its immutable registry reference, REGISTRY/IMAGE@sha256:DIGEST.
docker image inspect holomed-cloud:local --format '{{.Id}}'
docker build --platform linux/amd64 \
  --build-arg CLOUD_BASE=holomed-cloud:local \
  --build-context "sam31_wheels=$SAM31_WHEELS" \
  -f deploy/cloud/Dockerfile.sam31 -t holomed-cloud:sam31-candidate .
docker image inspect holomed-cloud:sam31-candidate --format '{{.Id}}'
docker run --rm --network none --entrypoint python \
  holomed-cloud:sam31-candidate /tmp/sam31/verify_sam31.py \
  --baseline /tmp/sam31/base.json
```

All six added distributions have exact versions and SHA256 hashes in
`requirements-sam31.txt`; installation uses `--no-index --no-deps --require-hashes`.
The archived iopath wheel is required: rebuilding its source distribution can
produce different bytes. `wcwidth` is the archived Linux amd64 CPython 3.10+
wheel. The base image's Python remains 3.10. No wheels or download credentials are
copied into image layers. The resolved inventory is retained at
`/tmp/sam31/resolved-requirements.txt`; archive it with the source commit and image
ID. Full-image reproducibility also depends on retaining the base image, whose
original build has unpinned apt and transitive dependencies.

For dependency staging before the application merge, add `--target sam31-deps`.
This target retains the base application's code. The final `runtime` target
refreshes application code from the build checkout, so build it after merging the
SAM runtime changes and initializing the existing CoLSR submodule. It also copies
`quinn_quentin_pool_v1/` from the checkout, whose assets and head configs are not in
git: run `python3 tools/fetch_models.py --group pool` (a team AWS key) before it.

## Compatibility gate

The additions are sam3, ftfy, iopath, portalocker, wcwidth, and einops. Installation
must leave every existing distribution unchanged, including torch 2.8.0+cu128,
torchvision 0.23.0+cu128, numpy 1.26.4, timm 0.9.16, and transformers 4.39.1.
The build verifies this against a complete pre-install inventory and imports the
SAM predictor builder, image processor, and required timm symbols without a GPU.

Upstream metadata declares `timm>=1.0.17`; this optional image deliberately retains
0.9.16, which supplies the used `DropPath` and `trunc_normal_` APIs. Therefore a
plain `pip check` exits 1 with exactly this known exception:

```text
sam3 0.1.0+git7f473cf.hm2 has requirement timm>=1.0.17, but you have timm 0.9.16.
```

`verify_sam31.py` requires that exact result and rejects any other dependency
conflict. This is an explicit compatibility exception, not a claim of a clean
`pip check` or completed GPU inference validation. No optional training, FA3,
decord, or torchcodec packages are installed. Use `use_fa3=False` and a local
checkpoint; leave `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` enabled.

## Stage the separate checkpoint

The one SAM3.1 checkpoint is the multiplex detector/tracker model. Do not pass it
to the SAM3 image-model builder. It is separate from the existing bundle and is
never baked into an image. Stage it under the host directory mounted at `/data`:

```bash
set -eu
export SAM31_DATA=/data/holomed/data/sam3_1
sudo install -d -o 10001 -g 10001 -m 750 "$SAM31_DATA"
# Run the transfer with the authorized staging identity, then install atomically.
aws --profile holomed s3 cp \
  "s3://$HOLOMED_DATA_BUCKET/rfdetr_runs/segcls/weights/sam3_1/sam3.1_multiplex.pt" \
  /tmp/sam3.1_multiplex.pt.part
test "$(stat -c %s /tmp/sam3.1_multiplex.pt.part)" = 3502755717
printf '%s  %s\n' \
  0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6 \
  /tmp/sam3.1_multiplex.pt.part | sha256sum --check --status
sudo install -o 10001 -g 10001 -m 640 /tmp/sam3.1_multiplex.pt.part \
  "$SAM31_DATA/sam3.1_multiplex.pt.part"
sudo mv "$SAM31_DATA/sam3.1_multiplex.pt.part" "$SAM31_DATA/sam3.1_multiplex.pt"
rm /tmp/sam3.1_multiplex.pt.part
```

The container sees `/data/sam3_1/sam3.1_multiplex.pt` when the host's
`/data/holomed/data` is mounted at `/data`. Adjust the host path to the actual
`HOLOMED_DATA_DIR`; retain the same expected size and hash. Hash verification
must pass before promotion. Building the image and staging the checkpoint do not
restart a service or touch a host Python/ComfyUI environment.
