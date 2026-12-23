简体中文 | [English](./runtime_envs_en.md)

# runtime_envs — 实测环境记录

## 板端 runtime

```
libbsnnrt: v1.5.7 (2026-12-1)   — BSNN runtime 0.13 API
chip: BST NX-7100-D032-L EVB S 32G, aarch64
OS:   Ubuntu 24.04.5 LTS
compiler: g++ 13.3.0, cmake 3.28.3
OpenCV: 4.6.0
numpy: 1.26.4 (Python demo)
benchmark tool: /userdata/bsnn/app/bsnn-sampbench
```

## 主机编译工具链

```
docker image: bst_ai_tools:2.2.0-a2000l   (bst_run 2.2.0, compile-only -sr -ss)
precision:    f16
```

## Paddle 诊断导出环境

```
Paddle:       2.5.0
Paddle2ONNX:  1.1.0
ONNX Runtime: 1.18.1（CPU FP32 参考）
model source: diagnostic factory; matching PaddleClas revision 未核实
```

## 历史 timm 资产环境

```
timm 1.0.12, torch 2.6.0, onnx 1.16.2, safetensors（仅用于 master 兼容资产）
```
