简体中文 | [English](./README_en.md)

# benchmarks — 板端 FPS 实测

> Paddle HGNetV2 B0–B6 在 NX-7100-D032-L 上的板端诊断结果。

## 实测 FPS

| 模型 | FPS |
|---|---:|
| `PP-HGNetV2-B0` | **2866.05** |
| `PP-HGNetV2-B1` | **2992.29** |
| `PP-HGNetV2-B2` | **2159.61** |
| `PP-HGNetV2-B3` | **1765.81** |
| `PP-HGNetV2-B4` | **1680.10** |
| `PP-HGNetV2-B5` | **816.83** |
| `PP-HGNetV2-B6` | **495.71** |

> 板端推理 FPS，batch 1、并行度 4；每轮 500 帧，取 3 轮中位数。

详细测试条件与 17 个候选见 [a2000l/paddle_diagnostic.md](./a2000l/paddle_diagnostic.md)。

## 复现

```bash
python3 evaluator/prepare_panel.py --dataset /path/to/imagenetv2-matched-frequency-format-val --output INPUTS.f16
python3 evaluator/evaluate.py --help
```

> batch 1，p=1/p=4 各 3 轮，每轮 500 帧；FPS 不含前后处理。
