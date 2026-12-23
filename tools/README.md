简体中文 | [English](./README_en.md)

# tools — 辅助脚本

| 脚本 | 用途 |
|---|---|
| `verify_models.py` | 校验每个编译包的文件集与 SHA256，对照 `manifest.yaml` |
| `verify_assets.py` | 校验 `conversion/assets/` 内 safetensors 与 onnx 的 SHA256，对照 `MANIFEST.txt` |
| `download_assets.sh` | 资产校验的快捷入口 |
| `deploy_to_board.sh <board-host> [chip]` | 通过已配置的严格 SSH 公钥连接推包到板端并本地编译 |
| `benchmark_all.sh [chip] [loops]` | 板端对历史包跑 `bsnn-sampbench` |

典型流程：

```bash
python3 verify_models.py
bash download_assets.sh
bash deploy_to_board.sh <board-host> a2000l
# 当前 Paddle 评估请使用 evaluator/prepare_panel.py 和 evaluator/evaluate.py
```
