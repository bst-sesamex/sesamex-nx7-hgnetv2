简体中文 | [English](./README_en.md)

# runtime — 板端部署 demo

> 当前 Paddle 入口在 `paddle/`；master 的 C++/Python 目录和版面保留为历史参考。

| 目录 | 说明 |
|---|---|
| `paddle/` | Paddle 预处理、sampbench wrapper、FP16 logits 后处理 |
| `cpp/` | 历史 C++ demo，CMake，链接 libbsnnrt 与 OpenCV |
| `python/` | 历史 Python demo，ctypes 直调 libbsnnrt |

## Paddle demo

```bash
python3 paddle/hgnetv2_runtime.py prepare image.jpg /tmp/linear_in_tid0.bin
bash paddle/run_image_infer.sh MODEL_DIR INPUT_DIR OUTPUT_DIR 1 1
python3 paddle/hgnetv2_runtime.py postprocess OUTPUT_DIR/linear_out_tid0.brd_infer.bin --raw-dtype float16 --top-k 5
```

wrapper 会检查输入/输出大小、`business success!` 和 raw/board 输出的字节一致性。

## C++ demo

以下命令保留 master 的历史 demo 版面；它们针对仓内历史包，不代表当前 Paddle B0–B6 诊断入口。

```bash
cd cpp && bash build.sh
./build/hgnetv2_demo -i ../../test_data/sample.jpg -m ../../model/a2000l/<historical-variant>
./build/hgnetv2_demo -i ../../test_data/sample.jpg -m ../../model/a2000l/<historical-variant> --loop 100
```

## Python demo

```bash
cd python
python3 pybsnn_demo.py -i ../../test_data/sample.jpg -m ../../model/a2000l/<historical-variant>
python3 pybsnn_demo.py -i ../../test_data/sample.jpg -m ../../model/a2000l/<historical-variant> --loop 100
```

> 前置条件：C++ demo 需要板端 libbsnnrt 与 OpenCV 4.x；Python demo 需要 numpy、cv2 和 ctypes。当前 Paddle 评估请使用上面的 `paddle/` wrapper。
