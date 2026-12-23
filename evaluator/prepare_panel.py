#!/usr/bin/env python3
"""Rebuild the fixed 100-frame FP16 input stream from a local ImageNetV2 copy."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

from evaluate import SAMPLE_COUNT, read_json, sha256_file


def pack_panel(dataset, manifest):
    # Share the inference demo's preprocessing rather than duplicating its
    # resize/crop rounding rules. Resolve relative to this script, not cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from runtime.paddle.hgnetv2_runtime import preprocess_image

    panel = read_json(manifest)
    records = panel.get("samples")
    if not isinstance(records, list) or len(records) != SAMPLE_COUNT:
        raise ValueError("expected a fixed manifest with exactly 100 images")
    root = dataset.resolve(strict=True)
    result = bytearray()
    seen = set()
    for record in records:
        name = record["sample"]
        if not re.fullmatch(r"[0-9]{1,3}/[a-f0-9]{40}\.jpeg", name) or name in seen:
            raise ValueError(f"invalid or duplicate panel image: {name!r}")
        seen.add(name)
        path = (root / name).resolve(strict=True)
        path.relative_to(root)
        if sha256_file(path) != record["image_sha256"]:
            raise ValueError(f"image bytes differ from the recorded panel: {name}")
        blob = preprocess_image(path).astype("<f2", copy=False).tobytes(order="C")
        if hashlib.sha256(blob).hexdigest() != record["input_fp16_sha256"]:
            raise ValueError(f"FP16 input bytes differ from the recorded panel: {name}")
        result.extend(blob)
    if hashlib.sha256(result).hexdigest() != panel["inputs_sha256"]:
        raise ValueError("combined input stream does not match the recorded panel")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="ImageNetV2 matched-frequency-format-val directory")
    parser.add_argument("--panel", type=Path, default=Path(__file__).with_name("fixed_panel.json"))
    parser.add_argument("--output", type=Path, required=True, help="new compact FP16 output file")
    args = parser.parse_args()
    data = pack_panel(args.dataset, args.panel)
    with args.output.open("xb") as stream:
        stream.write(data)
    print(f"validated {SAMPLE_COUNT} images and wrote {len(data)} bytes")


if __name__ == "__main__":
    main()
