English | [简体中文](./README.md)

# sesamex-nx7-hgnetv2

HGNetV2 image classification on BST **NX-7100-D032-L** — Paddle B0–B6 migration workflow, retaining the master-shaped layout and board demo directories.

- **Task**: single-label image classification, ImageNet-1k 1000 classes, top-5 probabilities; also widely used as a backbone for downstream tasks.
- **Current source**: local Paddle B0–B6 checkpoints (diagnostic build; exact PaddleClas provenance pending)
- **Toolchain**: `bst_ai_tools:2.2.0-a2000l` (bst_run 2.2.0, compile-only `-sr -ss`)
- **Board runtime**: libbsnnrt v1.5.7 (BSNN 0.13 API), OpenCV 4.6, Ubuntu 24.04 aarch64

> HGNetV2 (PaddlePaddle): high-performance backbone with an efficient stem and dense stage layout; the current diagnostic covers B0–B6 with 224×224 inputs and 1000-class logits; old timm assets remain only as historical compatibility content in the master-shaped tree.

## 1. Model and parameters

| Item | Value |
|---|---|
| Input | 224×224 RGB (PIL bicubic short-side resize to 232 + center crop 224) |
| Normalization | /255 then mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225) |
| Output | `[1,1000]` logits; softmax / top-5 on CPU |
| Classes | 1000 (ImageNet-1k) |
| Precision | FP16 |
| batch | 1 |

## 2. Supported models and board FPS

> Test conditions: NX-7100-D032-L, batch 1, `bsnn-sampbench -p 4`; median board wall-clock inference FPS across three 500-frame trials.

| Model | Params | FPS |
|---|---:|---:|
| `PP-HGNetV2-B0` | 6.00M | 2866.05 |
| `PP-HGNetV2-B1` | 6.34M | 2992.29 |
| `PP-HGNetV2-B2` | 11.22M | 2159.61 |
| `PP-HGNetV2-B3` | 16.29M | 1765.81 |
| `PP-HGNetV2-B4` | 19.80M | 1680.10 |
| `PP-HGNetV2-B5` | 39.57M | 816.83 |
| `PP-HGNetV2-B6` | 75.26M | 495.71 |

> FPS excludes image decoding, preprocessing, and CPU postprocessing. Parameter counts come from the Paddle checkpoints and exclude BatchNorm running statistics. See the [board report](./benchmarks/a2000l/paddle_diagnostic.md) for the candidate comparison.

## 3. Directory layout

```
├── README.md / README_cn.md / README_en.md   this file (Chinese / Chinese / English)
├── use.md                       directory overview
├── runtime_envs.md              board / toolchain version log
├── LICENSE                      Apache-2.0 (code and configuration)
├── manifest.yaml                BSTNNX version, existing package checks, and Paddle diagnostic index
├── conversion/                  Paddle export, LAB folding, FP32 verification, and NX-7100-D032-L compilation
├── model/a2000l/                existing in-repo packages (Paddle diagnostic intermediates stay outside Git)
├── runtime/cpp/                 historical C++ board demo
├── runtime/python/              historical Python board demo
├── runtime/paddle/              Paddle preprocessing and board sampbench example
├── evaluator/                   fixed 100-image panel, per-image metrics, and board evaluation
├── benchmarks/                  NX-7100-D032-L diagnostic FPS and result reports
├── test_data/                   test images
└── tools/                       verify / download / deploy / benchmark scripts
```

Each existing compiled package has exactly five files: `metadata.bin` / `weight_0.bin` / `weight_1.bin` / `low_level_dag_0.bin` / `rvv_lib.bin`.

## 4. Model conversion

> The current path uses the local Paddle B0–B6 checkpoints. The old timm exporter remains in the master-shaped tree as historical reference and is not the current Paddle evaluation entry point.

```bash
# export one Paddle checkpoint (the diagnostic factory is explicitly marked diagnostic)
python3 conversion/export_paddle.py --help

# static preparation, LAB audit/folding, and FP32 equivalence verification
python3 conversion/prepare_static.py --help
python3 conversion/fold_lab.py --help
```

See [conversion/PADDLE_WORKFLOW.md](./conversion/PADDLE_WORKFLOW.md) for the complete procedure, preprocessing contract, B5 `--preserve-lab` rule, and FP32 gates.

The old `export_onnx_hgnetv2.py`, `assets/pt/`, and `assets/onnx/` remain in the master-shaped layout as historical reference; they must not be used to claim current Paddle B0–B6 validation.

## 5. Model compilation

> Paddle ONNX → BSTNNX FP16 using `bst_ai_tools:2.2.0-a2000l` on x86.

```bash
python3 conversion/compile_a2000l.py --help
# typical low-level command:
# bst_run -m=<candidate>.onnx -t A2000L -it f16 -r <result-dir> \
#   --skip-simulation --no-color
```

Compile logs must record `compile/dagdump/happy/op_pack` separately. A skipped simulation is recorded as `SKIP`, never as PASS. Every candidate needs an independent NX-7100-D032-L board evaluation before it can be reported as runtime PASS.

## 6. Board test

> Current Paddle evaluation environment: NX-7100-D032-L, `bsnn-sampbench` v1.5.7, batch 1.

### 6.1 Fixed panel and numerical evaluation

```bash
python3 evaluator/prepare_panel.py \
  --dataset /path/to/imagenetv2-matched-frequency-format-val \
  --output INPUTS.f16
python3 evaluator/evaluate.py --help
```

The fixed 100-image order and input hashes are in [evaluator/fixed_panel.json](./evaluator/fixed_panel.json). Reports contain runtime state, per-image MAE, cosine, relative L2, and p=1/p=4 FPS. See [evaluator/PADDLE_en.md](./evaluator/PADDLE_en.md) for the exact contract.

### 6.2 Paddle runtime demo

```bash
python3 runtime/paddle/hgnetv2_runtime.py prepare image.jpg /tmp/linear_in_tid0.bin
bash runtime/paddle/run_image_infer.sh MODEL_DIR INPUT_DIR OUTPUT_DIR 1 1
python3 runtime/paddle/hgnetv2_runtime.py postprocess \
  OUTPUT_DIR/linear_out_tid0.brd_infer.bin --raw-dtype float16 --top-k 5
```

The wrapper checks input/output sizes, the `business success!` marker, and byte equality of raw and board output files.

### 6.3 Historical C++ / Python demos

`runtime/cpp/` and `runtime/python/` retain the master directory and invocation style as historical references; they are not the current Paddle B0–B6 evaluation entry point.

## 7. Visual examples

The current Paddle HGNetV2 classifier outputs `[1,1000]` logits; it does not produce detection boxes, segmentation masks, or pose keypoints. The repository does not present unre-generated images as Paddle B0–B6 visual evidence. The master-shaped historical timm demo images below are retained for directory and example compatibility and are not part of the current diagnostic evidence.

| | File |
|---|---|
| Historical C++ demo output (top-5 overlay) | [test_data/hgnetv2_b0_cpp_a2000l.jpg](./test_data/hgnetv2_b0_cpp_a2000l.jpg) |
| Historical Python demo output (top-5 overlay) | [test_data/hgnetv2_b0_py_a2000l.jpg](./test_data/hgnetv2_b0_py_a2000l.jpg) |

The current Paddle runtime command is in §6.2; output validation and postprocessing are documented in [runtime/paddle/README.md](./runtime/paddle/README.md).

## 8. Validation standard

Compare board FP16 and unfolded ONNX Runtime FP32 logits (`[1,1000]`) on the same fixed 100 images. See the [evaluation guide](./evaluator/README_en.md) for reproduction steps.

| Model | Min cosine similarity | Max MAE | Result |
|---|---:|---:|---|
| `PP-HGNetV2-B0` | 0.999906 | 0.022087 | PASS |
| `PP-HGNetV2-B1` | 0.999983 | 0.008447 | PASS |
| `PP-HGNetV2-B2` | 0.999979 | 0.008492 | PASS |
| `PP-HGNetV2-B3` | 0.999979 | 0.008136 | PASS |
| `PP-HGNetV2-B4` | 0.999996 | 0.004086 | PASS |
| `PP-HGNetV2-B5` | 0.999996 | 0.003742 | PASS |
| `PP-HGNetV2-B6` | 0.999996 | 0.002271 | PASS |

PASS means the candidate ran on the board and met the numerical acceptance thresholds. See the [board report](./benchmarks/a2000l/paddle_diagnostic.md) for the thresholds, mean MAE, and all 17 candidates. These metrics measure logit agreement, not classification accuracy.

## 9. License

- **Code/config/docs** (runtime, conversion, evaluator, tools): Apache-2.0, see [LICENSE](./LICENSE).
- **Current Paddle checkpoints and diagnostic outputs**: checkpoints, ONNX files, compiled packages, and raw board outputs are not formal repository assets until the exact PaddleClas source and distribution permission are verified.
- **The original timm assets in the master-shaped tree** remain for historical compatibility and integrity checks; the current Paddle diagnostic results do not depend on them.
