[English](./PADDLE_en.md) | 简体中文

# evaluator — 直接 ONNX / 板端包验证

`evaluate.py` 是固定 NX-7100-D032-L/A2000 分类模型契约的独立主机评估器。执行推理前会检查：

- 恰好 100 个连续 FP16 NCHW 输入，每个 `[1,3,224,224]`，校验 `panel.inputs_sha256` 以及有序的 `samples[].input_fp16_sha256`；
- `model_info.json` 中单个未量化 FP16 NCHW 输入和 `[1,1000]` FP16 输出；
- 合法 tar 包、安全成员路径以及恰好一个 `metadata.bin`。编译器 tar 的顶层目录可以是任意安全 stem。

ONNX 参考使用未折叠的 FP32 ONNX 和 ONNX Runtime CPU provider。输入为板端所用的同一批 FP16 值提升至 FP32，参考结果以 float32 保存。使用 `--reference` 时必须同时提供 `--reference-receipt`，receipt 会把参考 NPY 的 hash 绑定到当前 ONNX 和输入 hash。

## 固定输入

[fixed_panel.json](./fixed_panel.json) 记录 ImageNetV2 matched-frequency 验证集的 100 张图、固定顺序和校验和，不包含图像或张量。将数据集解压到本地后，按以下命令生成原始输入；复现过的环境为 Pillow 10.3.0、NumPy 1.26.4。使用 RGB、bicubic 短边 232，长边向下取整，224 中心裁剪偏移用 `round`（ties-to-even）。

```bash
python evaluator/prepare_panel.py --dataset "$IMAGENETV2_DIR" --output INPUTS.f16
```

## 板端命令

使用已经认证的 SSH ControlMaster 和 known-hosts；脚本不会创建/修改 SSH key，也不会放宽 host 检查。板端创建新的 mode-700 `/userdata/sesamex-evaluator.*` 目录，仅上传 package 和输入，验证远端 SHA-256，然后解包并调用板端 binary。捕获阶段单独运行 101 帧（样本 0–99，再重复样本 0），验证每帧输入 hash/顺序、输出长度、输出 hash 和重复读回；捕获与性能测量相互独立。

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

板端要求 sampbench JSON 满足：`exit_code == 0`、没有 runtime error、启用 warmup、恰好 500 个成功测量帧，并且并行度与请求一致。记录 p1 和 p4，每种三次。每次同时记录 `device_fps`（设备时间窗）与 `wall_fps`（主机/系统 wall 时间窗）。精度与运行时状态分离：板端失败返回 exit code 3，并写入 `quality: NOT_EVALUATED`，不会伪装成数值精度失败。

每图 MAE、cosine、relative L2 写入 `metrics.csv` 和 `report.json`。质量门限为 relative-L2 p95 <= 1%、max <= 3%；质量失败返回 exit code 2。零范数参考明确写为 null 并使质量 gate 失败，不生成非法 JSON infinity。

离线评分使用 `--skip-board --board-outputs OUTPUTS.f16`。预计算参考必须来自当前 direct ONNX 和原始输入，并提供包含 `direct_onnx_sha256`、`inputs_sha256`、`reference_sha256` 和 `[100,1000]` shape 的 receipt。

合成单元测试位于 `test_evaluate.py`：

```bash
python3 -m unittest discover -s evaluator -p 'test_*.py'
```
