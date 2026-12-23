# Paddle HGNetV2 B0–B6：NX-7100-D032-L FP16 实板诊断 / Board diagnostics

**实板结果，不是模型发布。** 下表基于本地 Paddle B0–B6 checkpoint 严格加载后新导出的诊断网络。没有复用旧 timm 或 NX3/NX5 ONNX。匹配的 PaddleClas 源码修订与权重分发许可尚未核实，因此这些包不会替换现有发布资产。

**Real board results, not a model release.** These packages were newly exported from a diagnostic Paddle implementation with strictly loaded local B0–B6 checkpoints. No legacy ONNX was used. The matching PaddleClas source revision and weight distribution permission have not been verified.

## 结果 / Results

所有 17 个候选均通过运行与数值门槛：完整 100 图，relative L2 P95 ≤ 1%、最差 ≤ 3%。相同型号的所有候选共享未折叠 FP32 ONNX 参考和同一份 [固定输入](../../evaluator/fixed_panel.json)。误差衡量的是 1000 个 logits 的数值一致性，不是有标签准确率。

All 17 candidates passed both runtime and the numerical gate (relative L2 P95 ≤ 1%, max ≤ 3%). Each variant used identical FP16 input bytes for all its candidates and a single unfolded CPU FP32 ONNX reference. This is logit agreement, not labeled classification accuracy.

| Variant | Candidate | Mean MAE | Mean / min cosine | Rel. L2 P95 / max (%) | Wall FPS p1 / p4 | Device FPS p1 / p4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B0 | static | 0.009433 | 0.999987 / 0.999855 | 0.826 / 1.712 | 1906.67 / 2978.30 | 3090.25 / 3043.47 |
| B0 | safe | 0.008357 | 0.999990 / 0.999926 | 0.736 / 1.236 | 1907.35 / 3051.52 | 3144.50 / 3119.31 |
| B0 | **depthwise-only** | 0.008421 | 0.999990 / 0.999906 | 0.670 / 1.377 | 1832.70 / 2866.05 | 2936.06 / 2930.82 |
| B1 | static | 0.005963 | 0.999995 / 0.999985 | 0.396 / 0.548 | 1856.67 / 2896.97 | 3017.26 / 2965.85 |
| B1 | **safe** | 0.004981 | 0.999997 / 0.999983 | 0.342 / 0.580 | 1867.62 / 2992.29 | 3047.81 / 3068.43 |
| B1 | depthwise-only | 0.006176 | 0.999997 / 0.999981 | 0.405 / 0.610 | 1841.85 / 2897.56 | 2947.37 / 2971.86 |
| B2 | static | 0.004129 | 0.999997 / 0.999986 | 0.346 / 0.527 | 1498.66 / 2123.43 | 2156.25 / 2159.98 |
| B2 | **safe** | 0.004006 | 0.999997 / 0.999979 | 0.336 / 0.665 | 1523.17 / 2159.61 | 2205.61 / 2193.54 |
| B2 | depthwise-only | 0.004083 | 0.999997 / 0.999986 | 0.340 / 0.527 | 1468.48 / 2065.23 | 2094.20 / 2098.76 |
| B3 | static | 0.003249 | 0.999998 / 0.999985 | 0.305 / 0.552 | 1288.92 / 1738.38 | 1751.60 / 1763.44 |
| B3 | **safe** | 0.002857 | 0.999998 / 0.999979 | 0.261 / 0.656 | 1327.40 / 1765.81 | 1820.37 / 1793.72 |
| B3 | depthwise-only | 0.003203 | 0.999998 / 0.999988 | 0.310 / 0.500 | 1261.27 / 1664.97 | 1686.60 / 1689.73 |
| B4 | **static** | 0.002165 | 0.999999 / 0.999996 | 0.218 / 0.274 | 1257.79 / 1680.10 | 1698.01 / 1703.13 |
| B5 | **static** | 0.001652 | 0.999999 / 0.999996 | 0.205 / 0.310 | 703.12 / 816.83 | 819.08 / 822.39 |
| B5 | safe | 0.001662 | 0.999999 / 0.999996 | 0.211 / 0.321 | 705.30 / 818.44 | 824.72 / 823.47 |
| B5 | depthwise-only | 0.001663 | 0.999999 / 0.999995 | 0.215 / 0.334 | 687.49 / 796.29 | 800.65 / 801.82 |
| B6 | **static** | 0.000615 | 0.999999 / 0.999996 | 0.218 / 0.296 | 452.10 / 495.71 | 497.29 / 497.66 |

粗体为各型号的诊断建议：先取通过门槛且 relative L2 P95 最低的候选，同值优先更低 max，再比较 p4 墙钟 FPS。B0 的 safe 版最差误差比 depthwise 更低，且 FPS 更高；B1–B3 的 safe 降低了 P95，但不保证最低最差误差；B5 无需为降低误差而折叠。B4/B6 没有 LAB。

Bold rows are diagnostic selections among passing candidates (lowest relative L2 P95, then max, then highest p4 wall FPS). The B0 safe path has better worst-case error and higher FPS than depthwise-only; the B5 baseline is more accurate than either fold on this panel. B4 and B6 have no LAB.

## 测试口径 / Method

- NX-7100-D032-L, `bsnn-sampbench` v1.5.7, compiler image `bst_ai_tools:2.2.0-a2000l`, batch 1. Each candidate ran 100 fixed images plus the first frame repeated for bitwise capture checking.
- For each candidate, p1 and p4 each ran 3 trials of 500 measured frames with warmup outside the measured window. FPS columns are medians, with the device execution and board wall-clock windows reported separately. They exclude image decoding, preprocessing, and CPU postprocessing and are **not end-to-end FPS**.
- See the [build workflow](../../conversion/PADDLE_WORKFLOW.md), [evaluator guide](../../evaluator/PADDLE_en.md), and [image runtime example](../../runtime/paddle/README.md). `evaluate.py` writes per-image metrics and raw evidence to a local run directory. Raw outputs, images, and model binaries are not part of this Git preview.
