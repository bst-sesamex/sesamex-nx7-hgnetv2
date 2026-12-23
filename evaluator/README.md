[Paddle English](./PADDLE_en.md) | 简体中文

# evaluator — 精度验证

> 当前 Paddle B0–B6 入口是 [PADDLE.md](./PADDLE.md)：固定 100 图、同一批 FP16 输入、未折叠 FP32 ONNX 参考、逐图 MAE/余弦/relative L2 和独立 FPS。

## 验证标准

固定 100 张图并重复第 0 帧检查 capture 确定性。板端输出与未折叠 ONNX Runtime FP32 参考逐图比较 `[1,1000]` logits：

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

relative L2 的实板门槛为 P95 ≤ 1%、最大值 ≤ 3%；运行状态必须独立报告。p=1/p=4 各运行 3 轮、每轮 500 个计时帧；device FPS、board wall FPS 和端到端时间不混写。这些是 logits 一致性指标，不是带标签分类准确率。

## 使用方法

```bash
python3 prepare_panel.py \
  --dataset /path/to/imagenetv2-matched-frequency-format-val \
  --output INPUTS.f16
python3 evaluate.py --help
```

固定顺序和 hash 见 [fixed_panel.json](./fixed_panel.json)。旧的 `eval_collect_board.py` 和 `eval_validate.py` 保留为 master 时代的历史脚本，不应被用于宣称 Paddle B0–B6 当前验证结果。
