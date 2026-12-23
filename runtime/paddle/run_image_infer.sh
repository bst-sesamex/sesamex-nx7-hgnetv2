#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s MODEL_DIR INPUT_DIR OUTPUT_DIR [LOOPS=1] [PARALLEL=1] [SAMPBENCH=/userdata/bsnn/app/bsnn-sampbench]\n' "$0" >&2
}

if [[ $# -lt 3 || $# -gt 6 ]]; then
  usage
  exit 2
fi

model_dir=$1
input_dir=$2
output_dir=$3
loops=${4:-1}
parallel=${5:-1}
executable=${6:-/userdata/bsnn/app/bsnn-sampbench}
metadata="$model_dir/metadata.bin"
input_file="$input_dir/linear_in_tid0.bin"
infer_output="$output_dir/linear_out_tid0.brd_infer.bin"
raw_output="$output_dir/linear_out_tid0.brd_infer.raw.bin"

if [[ ! -f "$metadata" ]]; then
  printf 'error: model metadata not found: %s\n' "$metadata" >&2
  exit 2
fi
if [[ ! -f "$input_file" ]]; then
  printf 'error: expected prepared input file: %s\n' "$input_file" >&2
  exit 2
fi
input_bytes=$(wc -c < "$input_file")
if [[ "$input_bytes" -ne 301056 ]]; then
  printf 'error: input is %s bytes; expected 301056 (FP16 NCHW 1x3x224x224)\n' "$input_bytes" >&2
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
if [[ -e "$infer_output" || -e "$raw_output" ]]; then
  printf 'error: target output already exists; use a fresh OUTPUT_DIR: %s\n' "$output_dir" >&2
  exit 2
fi
mkdir -p "$output_dir"

printf 'Running image-specific BSNN inference (prepared input: %s)\n' "$input_file" >&2
log_file=$(mktemp)
trap 'rm -f "$log_file"' EXIT
set +e
"$executable" -m "$metadata" -l "$loops" -p "$parallel" \
  --skip-warmup --inp "$input_dir" --out "$output_dir" --save-output 2>&1 | tee "$log_file"
command_status=${PIPESTATUS[0]}
set -e
if [[ "$command_status" -ne 0 ]]; then
  printf 'error: bsnn-sampbench exited with status %s\n' "$command_status" >&2
  exit "$command_status"
fi
if ! grep -Fqi 'business success!' "$log_file"; then
  printf 'error: sampbench did not report business success!\n' >&2
  exit 1
fi

if [[ ! -f "$infer_output" ]]; then
  printf 'error: sampbench returned success but did not create %s\n' "$infer_output" >&2
  exit 1
fi
if [[ ! -f "$raw_output" ]]; then
  printf 'error: sampbench did not create reference output %s\n' "$raw_output" >&2
  exit 1
fi
for output in "$infer_output" "$raw_output"; do
  output_bytes=$(wc -c < "$output")
  if [[ "$output_bytes" -ne 2000 ]]; then
    printf 'error: %s is %s bytes; expected 2000 (1000 FP16 logits)\n' "$output" "$output_bytes" >&2
    exit 1
  fi
done
if ! cmp -s "$infer_output" "$raw_output"; then
  printf 'error: board inference output differs from sampbench raw output\n' >&2
  exit 1
fi

printf 'PASS: business inference succeeded, output is 2000 bytes and matches raw output.\n'
printf 'Logits: %s\n' "$infer_output"
