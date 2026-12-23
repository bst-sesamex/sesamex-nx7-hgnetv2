#!/usr/bin/env python3
"""MAE + cosine similarity 验证（复用我们仓库口径）。

  板端: python3 eval_collect.py --model yolov5s --task det --images eval_coco100 --save-out raw.npz
  PC  : python3 eval_validate.py --backend onnx --model yolov5s.onnx --task det --images eval_coco100 --save-out ref.npz
  打分: python3 eval_validate.py --compare ref.npz raw.npz
"""
import argparse
import os
import random
import sys

import cv2
import numpy as np

EXTS = (".jpg", ".jpeg", ".png", ".bmp")
COSINE_PASS = 0.99
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HALF = np.full(3, 0.5, dtype=np.float32)


def preprocess_det(img_bgr):
    ih, iw = img_bgr.shape[:2]
    r = min(640 / ih, 640 / iw)
    nh, nw = int(round(ih * r)), int(round(iw * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    top, left = (640 - nh) // 2, (640 - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[None].astype(np.float32)


def preprocess_cls(img_bgr, size, resize_side, mean, std, interp):
    h, w = img_bgr.shape[:2]
    scale = resize_side / float(min(h, w))
    nh, nw = max(int(round(h * scale)), size), max(int(round(w * scale)), size)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=interp)
    top = (nh - size) // 2
    left = (nw - size) // 2
    crop = resized[top:top + size, left:left + size]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb / 255.0 - mean) / std
    return rgb.transpose(2, 0, 1)[None].astype(np.float32)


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


def collect_onnx(onnx_path, images, task):
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ishape = sess.get_inputs()[0].shape
    size = ishape[2] if isinstance(ishape[2], int) else 224
    input_name = sess.get_inputs()[0].name

    def prep(img):
        if task == "det":
            return preprocess_det(img)
        mean, std = (HALF, HALF) if task == "cls224h" else (MEAN, STD)
        rs = {224: 256, 256: 292, 384: 404}.get(size, int(size * 1.15))
        return preprocess_cls(img, size, rs, mean, std, cv2.INTER_CUBIC)

    outs_all, meta = [], []
    for i, p in enumerate(images):
        img = cv2.imread(p)
        if img is None:
            continue
        x = prep(img)
        outs = sess.run(None, {input_name: x})
        outs_all.append([np.asarray(o, dtype=np.float32).reshape(-1) for o in outs])
        meta.append([list(o.shape) for o in outs])
        if (i + 1) % 20 == 0:
            print(f"  [{i + 1}/{len(images)}]")
    return outs_all, meta


def collect_npz(pack):
    outs = pack["outs"]
    meta = pack["meta"]
    return [[np.asarray(a, dtype=np.float32) for a in row] for row in outs], meta


def mae_cos(x, y):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    mae = float(np.abs(x - y).mean())
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    cos = float(np.dot(x, y) / (nx * ny)) if nx > 0 and ny > 0 else float("nan")
    return mae, cos


def compare(refpack, boardpack):
    refs, ref_meta = collect_npz(refpack)
    boards, board_meta = collect_npz(boardpack)
    n = min(len(refs), len(boards))
    print(f"images compared: {n}")
    per_tensor = {}
    for i in range(n):
        for j, (r, b) in enumerate(zip(refs[i], boards[i])):
            mae, cos = mae_cos(r, b)
            per_tensor.setdefault(j, []).append((mae, cos))
    all_pass = True
    worst = (None, 0.0)
    for j in sorted(per_tensor):
        maes = [t[0] for t in per_tensor[j]]
        coss = [t[1] for t in per_tensor[j] if not np.isnan(t[1])]
        mae = float(np.mean(maes))
        cos = float(np.min(coss)) if coss else float("nan")
        ok = (not np.isnan(cos)) and cos >= COSINE_PASS
        all_pass &= ok
        if not np.isnan(cos) and cos < (worst[1] if worst[1] else 2.0):
            worst = (j, cos)
        print(f"  tensor{j}: MAE={mae:.6f} min_cosine={cos:.6f} {'PASS' if ok else 'FAIL'}")
    print("RESULT:", "PASS" if all_pass else "FAIL")
    return all_pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("onnx",), default="onnx")
    ap.add_argument("--model", required="--compare" not in sys.argv)
    ap.add_argument("--images")
    ap.add_argument("--task", choices=("det", "cls224", "cls224h"), default=None)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-out")
    ap.add_argument("--compare", nargs=2, metavar=("REF.npz", "BOARD.npz"))
    args = ap.parse_args()

    if args.compare:
        ref = np.load(args.compare[0], allow_pickle=True)
        board = np.load(args.compare[1], allow_pickle=True)
        compare(ref, board)
        return

    task = args.task
    if task is None:
        task = "det" if "yolo" in os.path.basename(args.model) else "cls224"
    images = pick_images(args.images, args.limit, args.seed)
    print(f"backend=onnx model={args.model} task={task} images={len(images)}")
    outs, meta = collect_onnx(args.model, images, task)
    if args.save_out:
        np.savez(args.save_out, outs=np.array(outs, dtype=object), meta=np.array(meta, dtype=object),
                 images=np.array(images))
        print("saved", args.save_out)


if __name__ == "__main__":
    main()
