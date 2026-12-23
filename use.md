简体中文 | [English](./use_en.md)

# use — 目录说明

1. `model/`
   - master 布局中的 6 个历史 NX-7100-D032-L BSTNNX FP16 包，每包 5 个文件；Paddle 诊断中间包不入 Git
2. `runtime/`
   - 当前入口为 `paddle/`；`cpp/` 和 `python/` 保留 master 的历史板端 demo
3. `conversion/`
   - Paddle B0–B6 导出、受限 LAB 折叠、FP32 等价验证和 NX-7100-D032-L FP16 编译；旧 timm 入口仅作历史参考
4. `evaluator/`
   - 固定 100 图、FP32 参考、逐图 MAE/余弦/relative L2 与独立 FPS
5. `benchmarks/`
   - NX-7100-D032-L Paddle 诊断结果与复现方法
6. `test_data/`
   - 测试图
7. `tools/`
   - 包完整性校验、资产校验、上板部署、benchmark 脚本
