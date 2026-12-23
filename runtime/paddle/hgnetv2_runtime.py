#!/usr/bin/env python3
"""Host-side image preparation and output decoding for Paddle HGNetV2 B0-B6.

Board inference is deliberately kept outside Python: the samplebench subcommand
runs the installed NX-7100-D032-L bsnn-sampbench tool against a model package. It is a
package/runtime smoke test and benchmark, not image-specific inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

import numpy as np
from PIL import Image

INPUT_SIZE = 224
RESIZE_SHORT_SIDE = 232
NUM_CLASSES = 1000
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


def preprocess_image(image_path: os.PathLike[str] | str) -> np.ndarray:
    """Return one normalized FP16 NCHW tensor with shape (1, 3, 224, 224).

    Resize uses PIL bicubic with the shorter side set to 232 and the other
    dimension floored using integer arithmetic. Center-crop offsets use Python
    round-to-even, matching the established Paddle validation preprocessing.
    Pixel values are converted to RGB float32, divided by 255, normalized with
    ImageNet mean/std, then cast to float16.
    """
    path = Path(image_path)
    with Image.open(path) as source:
        image = source.convert("RGB")

    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image dimensions: {width}x{height}")

    if width <= height:
        resized_width = RESIZE_SHORT_SIDE
        resized_height = (height * RESIZE_SHORT_SIDE) // width
    else:
        resized_height = RESIZE_SHORT_SIDE
        resized_width = (width * RESIZE_SHORT_SIDE) // height

    # PIL can reject zero-sized dimensions for degenerate inputs. For valid
    # images, floor-ratio scaling yields at least the requested short side.
    image = image.resize((resized_width, resized_height), resample=Image.Resampling.BICUBIC)
    left = round((resized_width - INPUT_SIZE) / 2)
    top = round((resized_height - INPUT_SIZE) / 2)
    image = image.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))

    pixels = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    normalized = (pixels - MEAN) / STD
    tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...], dtype=np.float16)
    if tensor.shape != (1, 3, INPUT_SIZE, INPUT_SIZE):
        raise RuntimeError(f"preprocessor returned unexpected shape {tensor.shape}")
    return tensor


def save_input_tensor(image_path: os.PathLike[str] | str,
                      output_path: os.PathLike[str] | str) -> dict[str, Any]:
    """Write raw contiguous FP16 NCHW bytes and return reproducibility metadata."""
    tensor = preprocess_image(image_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    raw = tensor.tobytes(order="C")
    output.write_bytes(raw)
    return {
        "path": str(output),
        "shape": list(tensor.shape),
        "dtype": "float16",
        "layout": "NCHW",
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_logits(path: os.PathLike[str] | str, raw_dtype: str = "float16") -> np.ndarray:
    """Read exactly 1000 logits from .npy or headerless FP16/FP32 binary."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        logits = np.load(path, allow_pickle=False)
    else:
        dtype_by_name = {"float16": np.dtype("<f2"), "float32": np.dtype("<f4")}
        try:
            dtype = dtype_by_name[raw_dtype]
        except KeyError as exc:
            raise ValueError(f"unsupported raw dtype {raw_dtype!r}") from exc
        expected_size = NUM_CLASSES * dtype.itemsize
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(f"raw logits file is {actual_size} bytes; expected {expected_size}")
        logits = np.fromfile(path, dtype=dtype)

    logits = np.asarray(logits)
    if logits.shape == (1, NUM_CLASSES):
        logits = logits[0]
    if logits.shape != (NUM_CLASSES,):
        raise ValueError(f"expected logits shape ({NUM_CLASSES},) or (1, {NUM_CLASSES}), got {logits.shape}")
    if not np.issubdtype(logits.dtype, np.number):
        raise ValueError(f"logits must be numeric, got {logits.dtype}")
    logits = logits.astype(np.float32, copy=False)
    if not np.isfinite(logits).all():
        raise ValueError("logits contain NaN or infinity")
    return logits


def decode_logits(logits: np.ndarray, top_k: int = 5) -> dict[str, Any]:
    """Return top-k class indices and stable softmax probabilities."""
    values = np.asarray(logits)
    if values.shape == (1, NUM_CLASSES):
        values = values[0]
    if values.shape != (NUM_CLASSES,):
        raise ValueError(f"expected {NUM_CLASSES} logits, got shape {values.shape}")
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError(f"logits must be numeric, got {values.dtype}")
    values = values.astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("logits contain NaN or infinity")
    if not 1 <= top_k <= NUM_CLASSES:
        raise ValueError(f"top_k must be in [1, {NUM_CLASSES}]")

    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    probabilities = exp_values / np.sum(exp_values, dtype=np.float64)
    # Stable sorting makes the lower index win exact ties.
    indices = np.argsort(-values, kind="stable")[:top_k]
    return {
        "top_k": [
            {"class_index": int(index), "probability": float(probabilities[index]),
             "logit": float(values[index])}
            for index in indices
        ]
    }


def run_sampbench(model_dir: os.PathLike[str] | str, executable: str,
                  loops: int = 1, parallel: int = 1) -> int:
    """Run board bsnn-sampbench against a package metadata file."""
    if loops < 1:
        raise ValueError("loops must be >= 1")
    if parallel < 1:
        raise ValueError("parallel must be >= 1")

    metadata = Path(model_dir) / "metadata.bin"
    if not metadata.is_file():
        raise FileNotFoundError(f"model metadata not found: {metadata}")
    command = [executable, "-m", str(metadata), "-l", str(loops), "-p", str(parallel)]
    print("Running board package smoke/benchmark:", " ".join(command), file=sys.stderr)
    print("Note: bsnn-sampbench does not consume the prepared image or return logits.", file=sys.stderr)
    completed = subprocess.run(command, check=False)
    return completed.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="make an FP16 NCHW input file on the host")
    prepare.add_argument("image", type=Path)
    prepare.add_argument("output", type=Path, help="headerless raw FP16 NCHW output")

    post = subparsers.add_parser("postprocess", help="decode 1000 raw class logits")
    post.add_argument("logits", type=Path, help=".npy logits or raw headerless binary")
    post.add_argument("--raw-dtype", choices=("float16", "float32"), default="float16",
                      help="dtype for headerless binary input (default: float16)")
    post.add_argument("--top-k", type=int, default=5)

    bench = subparsers.add_parser("sampbench", help="run board bsnn-sampbench package smoke/benchmark")
    bench.add_argument("model_dir", type=Path, help="directory containing metadata.bin and package files")
    bench.add_argument("--executable", default="/userdata/bsnn/app/bsnn-sampbench")
    bench.add_argument("--loops", type=int, default=1)
    bench.add_argument("--parallel", type=int, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "prepare":
            print(json.dumps(save_input_tensor(args.image, args.output), indent=2))
            return 0
        if args.command == "postprocess":
            result = decode_logits(read_logits(args.logits, args.raw_dtype), args.top_k)
            print(json.dumps(result, indent=2))
            return 0
        if args.command == "sampbench":
            return run_sampbench(args.model_dir, args.executable, args.loops, args.parallel)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
