English | [简体中文](./README.md)

# conversion — model compilation

> Current path: Paddle checkpoint → FP32 ONNX → constrained LAB folding/verification → BSTNNX FP16 for **NX-7100-D032-L**. The master-shaped timm path and asset directories remain as historical reference.

```
Paddle checkpoint --export_paddle.py--> FP32 ONNX --prepare/fold--> candidate.onnx
    --compile_a2000l.py (bst_run)--> NX-7100-D032-L package
```

| file | description |
|---|---|
| `export_paddle.py` | independent Paddle B0–B6 export, strict checkpoint loading, and provenance record |
| `prepare_static.py` | static preparation, I/O contract, and FP32 reference checks |
| `fold_lab.py` | constrained LAB folding, depthwise fallback, and audit JSON |
| `compile_a2000l.py` | NX-7100-D032-L FP16 compilation wrapper |
| `PADDLE_WORKFLOW.md` | complete workflow, B5 preserve-LAB rule, and gates |

## Usage

```bash
python3 export_paddle.py --help
python3 prepare_static.py --help
python3 fold_lab.py --help
python3 compile_a2000l.py --help
```

The FP32 per-image gates are max absolute error ≤ 1e-3 and relative L2 ≤ 1e-4. The board gates are relative L2 P95 ≤ 1% and maximum ≤ 3%. A skipped simulation must be recorded as `SKIP`.

## Master-compatible layout

`export_onnx_hgnetv2.py`, `compile.sh`, `assets/pt/`, and `assets/onnx/` remain in their original locations for the master layout and historical asset checks; they are not the current Paddle B0–B6 evaluation entry point.

## Preprocessing

The current Paddle input contract is RGB; PIL bicubic short-side resize to 232; 224×224 center crop using Python `round` crop offsets; `/255` followed by ImageNet mean/std; and contiguous FP16 NCHW output. See [runtime/paddle/hgnetv2_runtime.py](../runtime/paddle/hgnetv2_runtime.py); fixed-panel byte hashes are in [../evaluator/fixed_panel.json](../evaluator/fixed_panel.json).

## Notes

- The diagnostic covers B0–B6 and emits `[1,1000]` logits.
- `static` is the static/simplified baseline; `safe` folds only provably equivalent LAB linear paths; `depthwise-only` represents LAB with per-channel 1×1 depthwise fallbacks.
- Checkpoints, candidate ONNX files, compiled packages, raw board outputs, and large logs stay outside Git; the current diagnostic report is explicitly `NOT_RELEASED`.
