[English](./README_en.md) | 简体中文

# sesamex-nx7-hgnetv2

HGNetV2 图像分类 在 BST **NX-7100-D032-L** 上的部署包 —— Paddle HGNetV2 B0–B6 迁移流程，保留 master 的整体版面和板端 demo 目录。

- **用途**：单标签图像分类，输出 ImageNet-1k 1000 类的 top-5 概率，也常作为下游任务的骨干网络。
- **当前来源**：本地 Paddle B0–B6 checkpoint（diagnostic build，PaddleClas provenance 待核实）
- **工具链**：`bst_ai_tools:2.2.0-a2000l`（bst_run 2.2.0，compile-only `-sr -ss`）
- **板端 runtime**：libbsnnrt v1.5.7（BSNN 0.13 API），OpenCV 4.6，Ubuntu 24.04 aarch64

> HGNetV2（PaddlePaddle）：高效 stem 下采样 + 密集 stage 布局的高性能骨干，当前诊断覆盖 B0–B6，全部为 224×224、1000 类 logits；旧 timm 资产只作为 master 布局中的历史兼容内容。

## 1. 模型与参数

| 参数 | 值 |
|---|---|
| 输入 | 224×224 RGB（PIL bicubic resize 短边到 232 + 中心裁剪 224） |
| 归一化 | /255 后 mean=(0.485, 0.456, 0.406)，std=(0.229, 0.224, 0.225) |
| 输出 | `[1,1000]` logits，CPU 侧 softmax 得概率（demo 直接取 top-5） |
| 类别数 | 1000（ImageNet-1k） |
| 精度 | FP16 |
| batch | 1 |

## 2. 支持的模型与板端 FPS

> 测试条件：NX-7100-D032-L，batch 1，`bsnn-sampbench -p 4`；每轮 500 帧，取 3 轮板端推理 FPS 的中位数。

| 模型 | 参数量 | FPS |
|---|---:|---:|
| `PP-HGNetV2-B0` | 6.00M | 2866.05 |
| `PP-HGNetV2-B1` | 6.34M | 2992.29 |
| `PP-HGNetV2-B2` | 11.22M | 2159.61 |
| `PP-HGNetV2-B3` | 16.29M | 1765.81 |
| `PP-HGNetV2-B4` | 19.80M | 1680.10 |
| `PP-HGNetV2-B5` | 39.57M | 816.83 |
| `PP-HGNetV2-B6` | 75.26M | 495.71 |

> FPS 不含图像解码、预处理和 CPU 后处理。参数量按 Paddle 权重统计，不含 BatchNorm 运行均值和方差。候选对比见[实板报告](./benchmarks/a2000l/paddle_diagnostic.md)。

## 3. 目录结构

```
├── README.md / README_cn.md / README_en.md   本文件（中文 / 中文 / English）
├── use.md                       目录用途速览
├── runtime_envs.md              板端/工具链版本记录
├── LICENSE                      Apache-2.0（代码与配置）
├── manifest.yaml                BSTNNX 版本、现有包校验信息与 Paddle 诊断索引
├── conversion/                  Paddle 导出、LAB 折叠、FP32 验证与 NX-7100-D032-L 编译
├── model/a2000l/                现有仓内编译包（Paddle 诊断中间包不入库）
├── runtime/cpp/                 历史 C++ 板端 demo
├── runtime/python/              历史 Python 板端 demo
├── runtime/paddle/              Paddle 图像预处理与板端 sampbench 示例
├── evaluator/                   固定 100 图、逐图指标与实板评估
├── benchmarks/                  NX-7100-D032-L 诊断 FPS 与结果报告
├── test_data/                   测试图
└── tools/                       校验/下载/部署/benchmark 脚本
```

每个现有编译包固定 5 个文件：`metadata.bin` / `weight_0.bin` / `weight_1.bin` / `low_level_dag_0.bin` / `rvv_lib.bin`。

## 4. 模型转换

> 当前主流程使用本地 Paddle B0–B6 checkpoint；旧 timm exporter 仅保留在仓库中作历史参考，不是当前 Paddle 评估入口。

```bash
# 导出单个 Paddle checkpoint（诊断 factory 明确标记为 diagnostic）
python3 conversion/export_paddle.py --help

# 静态化、LAB 审计/折叠和 FP32 等价验证
python3 conversion/prepare_static.py --help
python3 conversion/fold_lab.py --help
```

完整步骤、输入预处理、B5 的 `--preserve-lab` 约束和 FP32 门槛见 [conversion/PADDLE_WORKFLOW.md](./conversion/PADDLE_WORKFLOW.md)。

旧的 `export_onnx_hgnetv2.py`、`assets/pt/` 和 `assets/onnx/` 仍按 master 的目录布局保留，但不能用于宣称 Paddle B0–B6 的当前验证结果。

## 5. 模型编译

> Paddle ONNX → BSTNNX FP16；在 x86 主机使用 `bst_ai_tools:2.2.0-a2000l`。

```bash
python3 conversion/compile_a2000l.py --help
# 典型底层命令：
# bst_run -m=<candidate>.onnx -t A2000L -it f16 -r <result-dir> \
#   --skip-simulation --no-color
```

编译日志必须分别记录 `compile/dagdump/happy/op_pack`；仿真被跳过时记录为 `SKIP`，不能写成 PASS。每个候选均需通过独立 NX-7100-D032-L 实板评估后才能报告 runtime PASS。

## 6. 板端测试

> 当前 Paddle 评估环境：NX-7100-D032-L、`bsnn-sampbench` v1.5.7、batch 1。

### 6.1 固定 panel 与数值评估

```bash
python3 evaluator/prepare_panel.py \
  --dataset /path/to/imagenetv2-matched-frequency-format-val \
  --output INPUTS.f16
python3 evaluator/evaluate.py --help
```

固定 100 张图片及输入 hash 见 [evaluator/fixed_panel.json](./evaluator/fixed_panel.json)。评估报告同时记录 runtime 状态、逐图 MAE、余弦、relative L2 以及 p=1/p=4 FPS。详细口径见 [evaluator/PADDLE.md](./evaluator/PADDLE.md)。

### 6.2 Paddle runtime demo

```bash
python3 runtime/paddle/hgnetv2_runtime.py prepare image.jpg /tmp/linear_in_tid0.bin
bash runtime/paddle/run_image_infer.sh MODEL_DIR INPUT_DIR OUTPUT_DIR 1 1
python3 runtime/paddle/hgnetv2_runtime.py postprocess \
  OUTPUT_DIR/linear_out_tid0.brd_infer.bin --raw-dtype float16 --top-k 5
```

该 wrapper 会检查输入/输出大小、`business success!` 以及 raw 与 board 输出是否逐字节一致。

### 6.3 历史 C++ / Python demo

`runtime/cpp/` 与 `runtime/python/` 保留 master 的目录和调用方式，作为历史参考；它们不代表当前 Paddle B0–B6 的评估入口。

## 7. 可视化示例

当前 Paddle HGNetV2 分类输出是 `[1,1000]` logits，不包含检测框、分割掩膜或姿态关键点；仓库不把未重新生成的图片冒充 Paddle B0–B6 可视化结果。下面保留 master 版面的历史 timm demo 图片，便于目录和示例兼容，不属于当前诊断证据。

| | 文件 |
|---|---|
| 历史 C++ demo 输出（top-5 叠印） | [test_data/hgnetv2_b0_cpp_a2000l.jpg](./test_data/hgnetv2_b0_cpp_a2000l.jpg) |
| 历史 Python demo 输出（top-5 叠印） | [test_data/hgnetv2_b0_py_a2000l.jpg](./test_data/hgnetv2_b0_py_a2000l.jpg) |

当前 Paddle runtime 的可复现命令见第 6.2 节；其输出校验和后处理示例见 [runtime/paddle/README.md](./runtime/paddle/README.md)。

## 8. 验证标准

在固定 100 张图上，逐图对比板端 FP16 与未折叠 ONNX Runtime FP32 的 `[1,1000]` logits。复现方法见[评估说明](./evaluator/README.md)。

| 模型 | 最低余弦相似度 | 最大 MAE | 结果 |
|---|---:|---:|---|
| `PP-HGNetV2-B0` | 0.999906 | 0.022087 | PASS |
| `PP-HGNetV2-B1` | 0.999983 | 0.008447 | PASS |
| `PP-HGNetV2-B2` | 0.999979 | 0.008492 | PASS |
| `PP-HGNetV2-B3` | 0.999979 | 0.008136 | PASS |
| `PP-HGNetV2-B4` | 0.999996 | 0.004086 | PASS |
| `PP-HGNetV2-B5` | 0.999996 | 0.003742 | PASS |
| `PP-HGNetV2-B6` | 0.999996 | 0.002271 | PASS |

PASS 表示实板运行成功且通过数值门槛。判定门槛、平均 MAE 和全部 17 个候选见[实板报告](./benchmarks/a2000l/paddle_diagnostic.md)。这些指标衡量的是 logits 一致性，不是分类准确率。

## 9. 许可

- **代码/配置/文档**（runtime、conversion、evaluator、tools）：Apache-2.0，见 [LICENSE](./LICENSE)。
- **当前 Paddle checkpoint 与诊断产物**：在 PaddleClas 精确来源和分发许可核实前，不将 checkpoint、ONNX、编译包或原始板端输出作为正式仓库资产发布。
- **master 中原有 timm 资产**：仍按原目录保留，供历史兼容和完整性校验使用；当前 Paddle 诊断结果不依赖它们。
