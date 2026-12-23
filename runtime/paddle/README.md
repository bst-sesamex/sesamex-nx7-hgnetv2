# Paddle HGNetV2 B0–B6 runtime example

This directory is independent of the existing runtime examples. It supports the
seven Paddle classification variants B0 through B6 without a model-specific
implementation. It does not load Paddle checkpoints on the board.

## Host-side image preparation

The input contract is RGB, short side 232, PIL bicubic resize, floor-ratio
long-side calculation, center crop 224 using Python `round((dimension - 224) / 2)`
(round-to-even), float32 `/255`, ImageNet mean/std normalization, then contiguous
FP16 NCHW `(1, 3, 224, 224)`. The output file is headerless raw tensor data in
C order (301,056 bytes). Preprocessing is on the host so a board does not need
PIL or NumPy. The reusable API is `preprocess_image(image_path)` in
`runtime/paddle/hgnetv2_runtime.py`.

```bash
python3 -m pip install -r runtime/paddle/requirements-host.txt
python3 runtime/paddle/hgnetv2_runtime.py prepare path/to/image.jpg /tmp/hgnetv2_b0.input.f16
```

The command prints the output shape, dtype, layout, byte count and SHA-256.
Use the same file for different candidate packages of one variant when doing
paired comparisons.

## Image-specific board inference

Prepare the exact input basename expected by the NX-7100-D032-L samplebench path. Copy
`custom_input/`, the selected package directory, and `run_image_infer.sh` to the
board using the deployment method already approved for that board:

```bash
mkdir -p custom_input
python3 runtime/paddle/hgnetv2_runtime.py prepare path/to/image.jpg custom_input/linear_in_tid0.bin
```

From the board, run one frame at batch/parallelism 1:

```bash
bash runtime/paddle/run_image_infer.sh \\
  /userdata/models/hgnetv2_b0 /userdata/custom_input /userdata/capture 1 1
```

The wrapper invokes `bsnn-sampbench` v1.5.7 with `--skip-warmup --inp
custom_input --out capture --save-output` (using the supplied paths), checks the
command's success return code and its `business success!` marker, requires both
`linear_out_tid0.brd_infer.bin` and `linear_out_tid0.brd_infer.raw.bin` to be 2,000
bytes (1,000 FP16 logits), then requires them to compare byte-for-byte. A fresh output
directory is required so old capture files cannot be mistaken for this run.

The wrapper defaults to `/userdata/bsnn/app/bsnn-sampbench`; an alternate path
can be passed as the sixth argument. It uses no board Python packages. For the
package-only smoke or device throughput run, use
`run_sampbench.sh MODEL_DIR [LOOPS] [PARALLEL] [SAMPBENCH]`; this mode does not
consume image bytes and is not an image-specific validation.

## Host-side output decoding

Copy `linear_out_tid0.brd_infer.bin` from the board to the host and decode its
raw 1,000 FP16 logits:

```bash
python3 runtime/paddle/hgnetv2_runtime.py postprocess /tmp/capture/linear_out_tid0.brd_infer.bin --raw-dtype float16 --top-k 5
```

The output uses zero-based ImageNet-1k class indices, stable softmax
probabilities and raw logits. No labels are bundled, and top-k indices are not
reported as labeled predictions.

## Tests

```bash
python3 -m pip install -r runtime/paddle/requirements-host.txt
python3 -m unittest discover -s runtime/paddle/tests -v
```

Tests cover preprocessing layout/normalization/serialization, round-to-even crop
behavior, logits validation/decoding, command construction, and the image wrapper
against a synthetic sampbench executable. No board connection or accelerator is
needed for these tests.

## Scope and current limitations

Image-specific one-frame input/output uses the documented v1.5.7 sampbench
`--inp`/`--out`/`--save-output` path; the host Python tool handles preprocessing
and logits decoding, so no board Python packages are required. The wrapper
assumes one FP16 NCHW input file named `linear_in_tid0.bin` and a 1,000-class FP16
output (2,000 bytes). It verifies command success, output size and byte equality
with sampbench's `.raw.bin`; a real-board smoke test is still required for each
compiled package and has not been performed by this host-only implementation.
