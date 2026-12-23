[Paddle English](./PADDLE_en.md) | [简体中文](./README.md)

# evaluator — validation

> The current Paddle B0–B6 entry point is [PADDLE_en.md](./PADDLE_en.md): a fixed 100-image panel, identical FP16 input bytes, an unfolded FP32 ONNX reference, per-image MAE/cosine/relative L2, and separate FPS measurements.

## Validation standard

Use the fixed 100-image panel and repeat frame 0 to check capture determinism. Compare board output with the unfolded ONNX Runtime FP32 reference for per-image `[1,1000]` logits:

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

The board relative-L2 gate is P95 ≤ 1% and maximum ≤ 3%; runtime state is reported independently. Run three 500-frame timing trials for each of p=1 and p=4; device FPS, board wall FPS, and end-to-end time are not conflated. These are logit-consistency metrics, not labeled classification accuracy.

## Usage

```bash
python3 prepare_panel.py \
  --dataset /path/to/imagenetv2-matched-frequency-format-val \
  --output INPUTS.f16
python3 evaluate.py --help
```

The fixed order and hashes are in [fixed_panel.json](./fixed_panel.json). The old `eval_collect_board.py` and `eval_validate.py` remain as historical master-era scripts and must not be used to claim current Paddle B0–B6 validation.
