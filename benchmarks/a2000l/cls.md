[English](./cls_en.md) | 简体中文

# Benchmark — HGNetV2 图像分类

| 项目 | 值 |
|---|---|
| 任务 | Paddle HGNetV2 B0–B6 图像分类诊断 |
| 芯片 | NX-7100-D032-L |
| 精度 | FP16（BSTNNX `f16`） |
| 输入 | 224×224 RGB，batch 1 |
| 指标 | 逐图 MAE、余弦、relative L2 与独立 FPS |
| 工具 | `bsnn-sampbench`，板端硬件管线 |
| 计时 | p=1/p=4，各 3×500 帧 |
| runtime | libbsnnrt v1.5.7 |

## 实测 FPS

| 模型 | FPS |
|---|---:|
| `PP-HGNetV2-B0` | 2866.05 |
| `PP-HGNetV2-B1` | 2992.29 |
| `PP-HGNetV2-B2` | 2159.61 |
| `PP-HGNetV2-B3` | 1765.81 |
| `PP-HGNetV2-B4` | 1680.10 |
| `PP-HGNetV2-B5` | 816.83 |
| `PP-HGNetV2-B6` | 495.71 |

> 板端推理 FPS，batch 1、并行度 4；每轮 500 帧，取 3 轮中位数。

## 复现

```bash
python3 ../../evaluator/prepare_panel.py --dataset /path/to/imagenetv2-matched-frequency-format-val --output INPUTS.f16
python3 ../../evaluator/evaluate.py --help
```

逐图指标、质量门槛与完整候选见 [paddle_diagnostic.md](./paddle_diagnostic.md)。
