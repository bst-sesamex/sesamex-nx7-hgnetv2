简体中文 | [English](./README.md)

# tools — Helper scripts

| script | purpose |
|---|---|
| `verify_models.py` | check each package's file set + SHA256 against `manifest.yaml` |
| `verify_assets.py` | check safetensors/onnx SHA256 under `conversion/assets/` against `MANIFEST.txt` |
| `download_assets.sh` | shortcut for the asset check |
| `deploy_to_board.sh <board-host> [chip]` | push packages over the configured, strict SSH public-key connection and build there |
| `benchmark_all.sh [chip] [loops]` | run `bsnn-sampbench` on historical packages |

Typical flow:

```bash
python3 verify_models.py
bash download_assets.sh
bash deploy_to_board.sh <board-host> a2000l
# use evaluator/prepare_panel.py and evaluator/evaluate.py for current Paddle evaluation
```
