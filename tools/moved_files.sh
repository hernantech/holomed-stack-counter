#!/usr/bin/env bash
# moved_files.sh - files that are not in git (they are fetched from the team's S3 bucket) but that the deploy and build
# scripts ship next to a `git archive`, because the images built there COPY quinn_quentin_pool_v1/ and
# engines/trayvision/. The lists mirror the `pool` and `engines` (tv_namer_h219) groups of models.json: keep them in step.
#
#   bash tools/moved_files.sh GROUP ...           print the files of the groups, relative to the repo root, one per line
#   bash tools/moved_files.sh --check GROUP ...   the same, after checking that each file is there; when one is missing,
#                                                 print the missing files and the fetch commands on stderr and exit 1
# Groups:
#   pool   the pool v1 counter's PCA, token metadata and head configs     python3 tools/fetch_models.py --group pool
#   tv     the TrayVision part namer weights                              python3 tools/fetch_models.py --only tv_namer_h219
# bash 3.2 (macOS) and Linux.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

pool_files() {
    local f head
    for f in meta.json pca.npz released_pca.npz released_tokens_meta.json released_tokens_rq96_meta.json; do
        echo "quinn_quentin_pool_v1/assets/$f"
    done
    for head in quinn_s0 quinn_s1 quinn_s2 quentin_last_s0 quentin_last_s1 quentin_last_s2; do
        echo "quinn_quentin_pool_v1/heads/$head/args.json"
        echo "quinn_quentin_pool_v1/heads/$head/final.json"
    done
}

tv_files() {
    echo engines/trayvision/vendor/eval/app/namer_model_h219.npz
}

fetch_command() {
    case $1 in
        pool) echo 'python3 tools/fetch_models.py --group pool' ;;
        tv) echo 'python3 tools/fetch_models.py --only tv_namer_h219' ;;
    esac
}

CHECK=0
GROUPS_=()
for arg in "$@"; do
    case $arg in
        --check) CHECK=1 ;;
        pool|tv) GROUPS_+=("$arg") ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "moved_files.sh: unknown group or option '$arg' (groups: pool, tv)" >&2; exit 2 ;;
    esac
done
[ ${#GROUPS_[@]} -gt 0 ] || { sed -n '2,12p' "$0" >&2; exit 2; }

FILES=()
MISSING=()
FETCH=()
for group in "${GROUPS_[@]}"; do
    gap=0
    for f in $("${group}_files"); do
        FILES+=("$f")
        if [ "$CHECK" = 1 ] && [ ! -s "$ROOT/$f" ]; then
            MISSING+=("$f")
            gap=1
        fi
    done
    [ "$gap" = 0 ] || FETCH+=("$(fetch_command "$group")")
done

if [ ${#MISSING[@]} -gt 0 ]; then
    {
        echo "These files are not in git and are missing from $ROOT:"
        printf '  %s\n' "${MISSING[@]}"
        echo "Fetch them first, in $ROOT:"
        printf '  %s\n' "${FETCH[@]}"
    } >&2
    exit 1
fi
printf '%s\n' "${FILES[@]}"
