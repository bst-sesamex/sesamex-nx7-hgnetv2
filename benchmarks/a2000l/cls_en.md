English | [简体中文](./cls.md)

# Benchmark — HGNetV2 image classification

| item | value |
|---|---|
| task | Paddle HGNetV2 B0–B6 classification diagnostics |
| chip | NX-7100-D032-L |
| precision | FP16 (BSTNNX `f16`) |
| input | 224×224 RGB, batch 1 |
| metrics | per-image MAE, cosine, relative L2, and separate FPS |
| tool | `bsnn-sampbench`, board hardware pipeline |
| timing | p=1/p=4, three 500-frame trials each |
| runtime | libbsnnrt v1.5.7 |

## Measured FPS

| Model | FPS |
|---|---:|
| `PP-HGNetV2-B0` | 2866.05 |
| `PP-HGNetV2-B1` | 2992.29 |
| `PP-HGNetV2-B2` | 2159.61 |
| `PP-HGNetV2-B3` | 1765.81 |
| `PP-HGNetV2-B4` | 1680.10 |
| `PP-HGNetV2-B5` | 816.83 |
| `PP-HGNetV2-B6` | 495.71 |

> Board wall-clock inference FPS, batch 1, `p=4`; median of three 500-frame trials.

## Reproduce

```bash
python3 ../../evaluator/prepare_panel.py --dataset /path/to/imagenetv2-matched-frequency-format-val --output INPUTS.f16
python3 ../../evaluator/evaluate.py --help
```

Per-image metrics, quality gates, and all candidates: [paddle_diagnostic.md](./paddle_diagnostic.md).
