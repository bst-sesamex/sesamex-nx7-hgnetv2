简体中文 | [English](./use.md)

# use — Directory guide

1. `model/`
   - Six historical NX-7100-D032-L BSTNNX FP16 packages in the master-shaped tree, five files each; Paddle diagnostic intermediates stay outside Git
2. `runtime/`
   - The current entry point is `paddle/`; `cpp/` and `python/` retain the master historical board demos
3. `conversion/`
   - Paddle B0–B6 export, constrained LAB folding, FP32 equivalence checks, and NX-7100-D032-L FP16 compilation; the old timm entry point is historical only
4. `evaluator/`
   - Fixed 100-image panel, FP32 reference, per-image MAE/cosine/relative L2, and separate FPS
5. `benchmarks/`
   - NX-7100-D032-L Paddle diagnostics and reproduction method
6. `test_data/`
   - Test images
7. `tools/`
   - Package integrity check, asset check, board deploy, benchmark scripts
