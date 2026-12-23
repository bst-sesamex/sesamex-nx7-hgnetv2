English | [简体中文](./PADDLE.md)

# evaluator — direct ONNX/package validation

`evaluate.py` is an independent host evaluator for the fixed NX-7100-D032-L/A2000
classification contract. It checks artifacts before doing any inference:

- exactly 100 concatenated FP16 NCHW inputs, each `[1,3,224,224]`, with the
  panel's `inputs_sha256` and ordered `samples[].input_fp16_sha256` verified;
- a single unquantized FP16 NCHW package input and `[1,1000]` FP16 output from
  `model_info.json`; and
- a valid tar archive with safe paths and exactly one `metadata.bin`. The
  archive's top-level directory may be any safe compiler stem.

The reference uses the unfolded FP32 ONNX and ONNX Runtime's CPU provider.
The exact board FP16 input values are promoted to FP32; the result is saved
as float32. A supplied `--reference` NPY requires `--reference-receipt`,
which binds it to the exact ONNX and input hashes.

## Fixed inputs

[fixed_panel.json](./fixed_panel.json) records the exact order and checksums of
100 ImageNetV2 matched-frequency validation images, not the images or tensors.
Rebuild the input stream from your local dataset copy using Pillow 10.3.0 and
NumPy 1.26.4 (verified versions). Resize RGB bicubically to short side 232 with
the long side rounded down; calculate the 224 center-crop offsets with Python
`round` (ties to even).

```bash
python evaluator/prepare_panel.py --dataset "$IMAGENETV2_DIR" --output INPUTS.f16
```

## Board command

Use an already authenticated SSH ControlMaster and a known-hosts file; the
script does not create/configure SSH keys or relax host checking. It creates a
fresh mode-700 `/userdata/sesamex-evaluator.*` directory, uploads only the
package and input file, verifies remote SHA-256 readback, unpacks the package,
and invokes the board binary. The board capture runs 101 frames (samples 0–99
plus sample 0 again), validates every input hash/order, output byte length,
per-frame output hash, and repeated output readback. The capture is separate
from performance measurements.

```bash
python evaluator/evaluate.py \
  --onnx DIRECT_FP32.onnx \
  --package BOARD.tgz \
  --model-info MODEL_INFO.json \
  --inputs INPUTS.f16 \
  --panel PANEL.json \
  --output evaluator-results-$(date +%Y%m%d-%H%M%S) \
  --ssh-target a2000l \
  --ssh-socket "$HOME/.ssh/a2000l-hgnet.sock" \
  --known-hosts "$HOME/.ssh/known_hosts" \
  --sampbench /userdata/bsnn/app/bsnn-sampbench
```

The board run requires the sampbench JSON contract: `exit_code == 0`, no
runtime error, warmup enabled, exactly 500 measured successful frames, and
matching requested parallelism. It records p1 and p4, three trials each. Each
trial reports both `device_fps` (the JSON performance/device window) and
`wall_fps` (the host/system wall window). Accuracy and runtime are independent:
a board failure returns exit code 3 and writes `quality: NOT_EVALUATED`; it is
not reported as a numerical accuracy failure.

Per-image MAE, cosine, and relative L2 are in `metrics.csv` and `report.json`.
The quality gate is relative-L2 p95 <= 1% and maximum <= 3%; failed quality
returns exit code 2. Zero-norm references are explicitly represented as null
and fail the quality gate rather than producing non-JSON infinity.

For offline scoring, use `--skip-board --board-outputs OUTPUTS.f16`. A precomputed
reference must be generated from the direct ONNX and exact inputs and supplied
with a receipt containing `direct_onnx_sha256`, `inputs_sha256`,
`reference_sha256`, and `[100,1000]` shape.

Synthetic validation tests are in `test_evaluate.py`:

```bash
python3 -m unittest discover -s evaluator -p 'test_*.py'
```
