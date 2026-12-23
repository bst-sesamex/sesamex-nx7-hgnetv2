#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s MODEL_DIR [LOOPS=1] [PARALLEL=1] [SAMPBENCH=/userdata/bsnn/app/bsnn-sampbench]\n' "$0" >&2
}

if [[ $# -lt 1 || $# -gt 4 ]]; then
  usage
  exit 2
fi

model_dir=$1
loops=${2:-1}
parallel=${3:-1}
executable=${4:-/userdata/bsnn/app/bsnn-sampbench}
metadata="$model_dir/metadata.bin"

if [[ ! -f "$metadata" ]]; then
  printf 'error: model metadata not found: %s\n' "$metadata" >&2
  exit 2
fi
if [[ ! -x "$executable" ]]; then
  printf 'error: bsnn-sampbench is not executable: %s\n' "$executable" >&2
  exit 2
fi
if ! [[ "$loops" =~ ^[1-9][0-9]*$ && "$parallel" =~ ^[1-9][0-9]*$ ]]; then
  printf 'error: LOOPS and PARALLEL must be positive integers\n' >&2
  exit 2
fi

printf 'Package/runtime smoke test only; sampbench does not consume an image or emit class logits.\n' >&2
exec "$executable" -m "$metadata" -l "$loops" -p "$parallel"
