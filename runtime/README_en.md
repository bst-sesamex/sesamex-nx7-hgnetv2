[简体中文](./README.md) | English

# runtime — On-board demos

> The current Paddle entry point is `paddle/`; the master C++/Python directories and layout remain as historical reference.

| directory | description |
|---|---|
| `paddle/` | Paddle preprocessing, sampbench wrapper, and FP16 logits postprocessing |
| `cpp/` | historical C++ demo, CMake, libbsnnrt + OpenCV |
| `python/` | historical Python demo calling libbsnnrt via ctypes |

## Paddle demo

```bash
python3 paddle/hgnetv2_runtime.py prepare image.jpg /tmp/linear_in_tid0.bin
bash paddle/run_image_infer.sh MODEL_DIR INPUT_DIR OUTPUT_DIR 1 1
python3 paddle/hgnetv2_runtime.py postprocess OUTPUT_DIR/linear_out_tid0.brd_infer.bin --raw-dtype float16 --top-k 5
```

The wrapper checks input/output sizes, the `business success!` marker, and byte equality of raw and board output files.

## C++ demo

The following commands retain the master historical demo layout; they target the in-repository historical packages and are not the current Paddle B0–B6 diagnostic entry point.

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

> Prerequisites: the C++ demo needs board libbsnnrt and OpenCV 4.x; the Python demo needs numpy, cv2, and ctypes. Use the `paddle/` wrapper above for current Paddle evaluation.
