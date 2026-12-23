[English](./README_en.md) | 简体中文

# conversion — 模型编译

> 当前主流程：Paddle checkpoint → FP32 ONNX → 受限 LAB 折叠/验证 → BSTNNX FP16，目标芯片 **NX-7100-D032-L**。master 中的 timm 流程和资产目录保留为历史参考。

```
Paddle checkpoint --export_paddle.py--> FP32 ONNX --prepare/fold--> candidate.onnx
    --compile_a2000l.py (bst_run)--> NX-7100-D032-L package
```

| 文件 | 说明 |
|---|---|
| `export_paddle.py` | 独立 Paddle B0–B6 导出入口，严格加载 checkpoint 并记录 provenance |
| `prepare_static.py` | 静态化、输入输出合同和 FP32 参考校验 |
| `fold_lab.py` | 受限 LAB 折叠、depthwise fallback 和审计 JSON |
| `compile_a2000l.py` | NX-7100-D032-L FP16 编译阶段封装 |
| `PADDLE_WORKFLOW.md` | 完整流程、B5 preserve-LAB 规则和验收门槛 |

## 使用方法

```bash
python3 export_paddle.py --help
python3 prepare_static.py --help
python3 fold_lab.py --help
python3 compile_a2000l.py --help
```

FP32 逐图门槛为最大绝对误差 ≤ 1e-3、relative L2 ≤ 1e-4；实板门槛为 relative L2 P95 ≤ 1%、最大值 ≤ 3%。仿真跳过必须记录为 `SKIP`。

## master 兼容布局

`export_onnx_hgnetv2.py`、`compile.sh`、`assets/pt/` 和 `assets/onnx/` 仍保留在原目录位置，便于 master 版面和历史资产校验；它们不代表当前 Paddle B0–B6 的评估入口。

## 预处理说明

当前 Paddle 输入合同：RGB；PIL bicubic resize 短边到 232；中心裁剪 224×224，裁剪偏移遵循 Python `round`；像素 `/255` 后使用 ImageNet mean/std；最后生成 contiguous FP16 NCHW。实现见 [runtime/paddle/hgnetv2_runtime.py](../runtime/paddle/hgnetv2_runtime.py)，固定 100 图的字节 hash 见 [../evaluator/fixed_panel.json](../evaluator/fixed_panel.json)。

## 说明

- 当前诊断覆盖 B0–B6，输出为 `[1,1000]` logits。
- `static` 是静态化/简化基线；`safe` 只折叠可证明等价的 LAB 线性路径；`depthwise-only` 用逐通道 1×1 depthwise fallback 表示 LAB。
- 原始 checkpoint、候选 ONNX、编译包、板端 raw output 和大日志均不入仓；当前诊断报告明确标记为 `NOT_RELEASED`。
