# Paddle HGNetV2 → NX-7100-D032-L FP16（候选构建流程）

这份流程适用于 PP-HGNetV2 B0–B6。它尚未替换仓库里的 timm 发布资产；离线诊断构建不代表 PaddleClas 正式模型通过验收。

## 导出、折叠和编译

在仓库根目录运行下列命令。`WORK` 指向仓库外已存在的工作目录，`WEIGHTS` 指向本地权重目录，`INPUTS` 指向按固定清单生成的 100 帧小端 FP16 NCHW 输入。`PADDLECLAS` 和 `REVISION` 指向与本地 checkpoint 匹配的干净 PaddleClas checkout 和完整提交 ID。诊断环境使用 Paddle 2.5.0、Paddle2ONNX 1.1.0，CPU 侧验证用 ONNX Runtime 1.18.1，编译镜像为 `bst_ai_tools:2.2.0-a2000l`。Paddle 导出与主机 ONNX Runtime 验证可在不同环境中运行。

```sh
variant=b0
checkpoint=PP-HGNetV2-B0_pretrained.pdparams
lab=31
export_dir="$WORK/$variant"
stem="pp-hgnetv2-$variant"

python conversion/export_paddle.py --variant "$variant" \
  --weights "$WEIGHTS/$checkpoint" --panel-inputs "$INPUTS" \
  --paddleclas-dir "$PADDLECLAS" --revision "$REVISION" --output "$export_dir"

python conversion/prepare_static.py --export-dir "$export_dir" \
  --inputs "$INPUTS" --output "$WORK/$variant-static"
python conversion/compile_a2000l.py --onnx "$WORK/$variant-static/$stem-static.onnx" \
  --verified "$WORK/$variant-static/fp32-verification.json" \
  --output "$WORK/$variant-static-build"

# 仅对含 LAB 的型号运行。对照策略可将 safe 改为 depthwise-only。
strategy=safe
python conversion/prepare_static.py --export-dir "$export_dir" \
  --inputs "$INPUTS" --output "$WORK/$variant-lab-source" --preserve-lab
python conversion/fold_lab.py "$WORK/$variant-lab-source/$stem-static.onnx" \
  "$WORK/$stem-$strategy.onnx" --expected-lab "$lab" \
  --lab-scales "$export_dir/export.json" --audit "$WORK/$variant-$strategy-audit.json" \
  --strategy "$strategy"
python conversion/prepare_static.py --export-dir "$export_dir" \
  --inputs "$INPUTS" --candidate "$WORK/$stem-$strategy.onnx" --simplify-candidate \
  --output "$WORK/$variant-$strategy-verified"
python conversion/compile_a2000l.py \
  --onnx "$WORK/$variant-$strategy-verified/$stem-$strategy.onnx" \
  --verified "$WORK/$variant-$strategy-verified/fp32-verification.json" \
  --output "$WORK/$variant-$strategy-build"
```

`--preserve-lab` 将常量归一化，但不运行可能提前删掉乘加的优化。B5 中部分 LAB 的 scale 正好等于 1：默认简化会删掉这些 `Mul`，使基于导出收据的成对匹配失败。应先保留全部 86 对，折叠并生成审计后再简化。B4、B6 不含 LAB，仅构建静态基线。折叠不跨有实际 padding 的卷积、非线性或残差相加；不能安全吸收的 LAB 用等价的 depthwise 1×1 表示。尤其不要在 LAB 后给 MaxPool 显式补零并当作 SAME MaxPool 越界语义：越界元素不应作为值为 0 的元素参与最大值。

编译输入必须对应 104 帧 FP32 验证收据中的候选哈希。四个综合探针与固定 100 帧均参加误差检查，逐帧最大相对 L2 ≤ `1e-4`、最大单项绝对误差 ≤ `1e-3`。这是变换回归，不是 FP16 实板精度。

## 实板验收

参照 [Paddle 评估入口](../evaluator/PADDLE.md)。同一型号所有候选都使用同一份 **未折叠 direct FP32 ONNX** 和同一份输入。板端原始 logits 与这份参考逐图对比；有认证的 SSH 会话、完整板端输出和独立 FPS 数据后才能标记实板结果。`compile/dagdump/happy/op_pack=PASS` 或 `sim/compare=SKIP` 都不等于板端运行通过。

## 当前诊断证据（未发布）

七个模型均由本地 Paddle checkpoint 严格加载后重新导出，但网络定义来自诊断构造，并未验证匹配的 PaddleClas 源码修订。下表是 104 帧的最大逐帧相对 L2，数值为比例而非百分数。列中的候选均完成 NX-7100-D032-L FP16 编译打包，仿真与比较阶段跳过；另行完成的 17 组实板运行与数值结果见 [NX-7100-D032-L 实板诊断报告](../benchmarks/a2000l/paddle_diagnostic.md)。

| 型号 | LAB | Paddle → Direct | Direct → 静态基线 | Direct → Safe | Direct → Depthwise |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 31 | 6.69e-6 | 2.64e-6 | 6.00e-6 | 2.78e-6 |
| B1 | 31 | 5.20e-6 | 2.86e-6 | 3.79e-6 | 2.87e-6 |
| B2 | 42 | 5.25e-6 | 2.47e-6 | 2.24e-6 | 2.52e-6 |
| B3 | 48 | 3.19e-6 | 1.80e-6 | 2.60e-6 | 1.82e-6 |
| B4 | 0 | 5.78e-6 | 4.67e-6 | — | — |
| B5 | 86 | 3.43e-6 | 5.21e-6 | 5.11e-6 | 5.20e-6 |
| B6 | 0 | 7.29e-6 | 3.85e-6 | — | — |

本表 B0–B3 的折叠从通过验证的静态基线开始；B5 Safe 使用保留 LAB 的静态源，吸收 21 处、65 处用 depthwise；B5 Depthwise 先从 direct 折叠，再简化。上述收据和候选包不在仓库内。正式替换前仍需验证 PaddleClas 来源与权重分发许可、以正式导出完成实板 100 图与 FPS、确认 Git 资产政策。
