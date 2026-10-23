#!/usr/bin/env bash
# Pull the model weights from the org S3 bucket with your own AWS key: no aws CLI, boto3 or dev-workstation access needed.
#   tools/fetch_from_s3.sh                  what the apps need (phase1 + phase2). The first run asks for your key if none works.
#   tools/fetch_from_s3.sh --group app      just the Qt app's set (~1.7 GB);  --group all = everything incl. training .pth
#   tools/fetch_from_s3.sh --profile NAME   another AWS profile (default $AWS_PROFILE, else holomed)
# bert-base-uncased is not on S3: it comes from Hugging Face, so run this inside the colsr-mac env (it needs transformers).
# The packaged app has the same thing built in: HolomedStackCounter.app/Contents/MacOS/fetch-models --setup-s3 | --check-s3
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
if ! "$PY" "$HERE/fetch_models.py" --check-s3 "$@"; then
  read -r -p "Your AWS key can't read everything (or there is none). Enter a key now? [y/N] " ans
  [[ "$ans" =~ ^[Yy] ]] || exit 1
  "$PY" "$HERE/fetch_models.py" --setup-s3 "$@" || exit 1
fi
exec "$PY" "$HERE/fetch_models.py" --no-ssh "$@"
