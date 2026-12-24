English | [简体中文](./README.md)

# benchmarks — On-board FPS

> Paddle HGNetV2 B0–B6 board diagnostics on NX-7100-D032-L.

## Measured FPS

| Model | FPS |
|---|---:|
| `PP-HGNetV2-B0` | **3057.08** |
| `PP-HGNetV2-B1` | **2992.29** |
| `PP-HGNetV2-B2` | **2159.61** |
| `PP-HGNetV2-B3` | **1765.81** |
| `PP-HGNetV2-B4` | **1680.10** |
| `PP-HGNetV2-B5` | **816.83** |
| `PP-HGNetV2-B6` | **495.71** |

> Board wall-clock inference FPS, batch 1, `p=4`; median of three 500-frame trials.

Test conditions and the full 17-candidate comparison: [a2000l/paddle_diagnostic.md](./a2000l/paddle_diagnostic.md).

## Reproduce

```bash
python3 evaluator/prepare_panel.py --dataset /path/to/imagenetv2-matched-frequency-format-val --output INPUTS.f16
python3 evaluator/evaluate.py --help
```

> batch 1; p=1 and p=4 each use three 500-frame trials; FPS excludes preprocessing and postprocessing.
