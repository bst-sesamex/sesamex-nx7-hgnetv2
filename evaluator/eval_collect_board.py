#!/usr/bin/env python3
"""Board-side collector: run a compiled BSTNNX package over an image set and
save the raw outputs to npz (to be compared against the ONNX reference with
eval_validate.py --compare).

Run ON THE BOARD:
    python3 eval_collect_board.py --model ../model/a2000l/<variant> \
        --task det --images /data/coco/val100 --limit 100 --save-out raw_board.npz

Task presets:
    det     640 letterbox, RGB/255 (yolov5 / yolov13)
    cls224h resize 256 + center crop 224, mean/std = 0.5 (legacy)
    cls224  resize short side + center crop, ImageNet mean/std
"""
import argparse
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime", "python"))
from bsnn_runtime import BSNNModel

EXTS = (".jpg", ".jpeg", ".png", ".bmp")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HALF = np.full(3, 0.5, dtype=np.float32)


def preprocess_det(img_bgr, size):
    ih, iw = img_bgr.shape[:2]
    r = min(size / ih, size / iw)
    nh, nw = int(round(ih * r)), int(round(iw * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[None]


def preprocess_cls(img_bgr, size, resize_side, mean, std):
    h, w = img_bgr.shape[:2]
    scale = resize_side / float(min(h, w))
    nh, nw = max(int(round(h * scale)), size), max(int(round(w * scale)), size)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    top = (nh - size) // 2
    left = (nw - size) // 2
    crop = resized[top:top + size, left:left + size]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb / 255.0 - mean) / std
    return rgb.transpose(2, 0, 1)[None]


def pick_images(image_dir, limit=100, seed=0):
    files = []
    for root, _, names in os.walk(image_dir):
        for n in sorted(names):
            if n.lower().endswith(EXTS):
                files.append(os.path.join(root, n))
    files.sort()
    rng = random.Random(seed)
    if len(files) > limit:
        files = rng.sample(files, limit)
        files.sort()
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="compiled package dir (metadata.bin inside)")
    ap.add_argument("--images", required=True)
    ap.add_argument("--task", choices=("det", "cls224", "cls224h"), required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-out", required=True)
    args = ap.parse_args()

    model = BSNNModel(args.model)
    dims = list(model.in_attrs[0].dims)
    size = next((d for d in dims if d not in (1, 3)), 640)
    mean, std = (HALF, HALF) if args.task == "cls224h" else (MEAN, STD)
    rs = {224: 256, 256: 292, 384: 404}.get(size, int(size * 1.15))
    print(f"model={args.model} task={args.task} input={size}")

    images = pick_images(args.images, args.limit, args.seed)
    print(f"images={len(images)}")

    outs_all, meta = [], []
    for i, p in enumerate(images):
        img = cv2.imread(p)
        if img is None:
            continue
        if args.task == "det":
            x = preprocess_det(img, size)
        else:
            x = preprocess_cls(img, size, rs, mean, std)
        data = x.astype(np.float16).tobytes()
        outs = model.inference([data])
        arrs = []
        for j, o in enumerate(outs):
            attr = model.out_attrs[j]
            dt = np.float16 if attr.dtype == 2 else np.float32
            arrs.append(np.frombuffer(o, dtype=dt).astype(np.float32).reshape(-1))
        outs_all.append(arrs)
        meta.append([list(attr.dims) for attr in model.out_attrs])
        if (i + 1) % 10 == 0:
            print(f"  [{i + 1}/{len(images)}]")
    model.close()

    np.savez(args.save_out, outs=np.array(outs_all, dtype=object),
             meta=np.array(meta, dtype=object), images=np.array(images))
    print("saved", args.save_out)


if __name__ == "__main__":
    main()
