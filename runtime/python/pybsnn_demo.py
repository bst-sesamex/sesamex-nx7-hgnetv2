#!/usr/bin/env python3
"""hgnetv2 classification demo on BST NX-7100-D032-L (BSNN runtime via ctypes).

The compiled packages are the full classification graph export:
  output [1, 1000]  ImageNet logits; softmax / Top-K run here on CPU.

Input normalization (ImageNet recipe):
    mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225)

Usage (on the board):
    python3 pybsnn_demo.py -i sample.jpg -m /path/to/<variant>
    python3 pybsnn_demo.py -i sample.jpg -m /path/to/<variant> --loop 100
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bsnn_runtime import (BSNNModel, BSNN_TENSOR_FP16, BSNN_TENSOR_FP32,
                          BSNN_TENSOR_NCHW, BSNN_TENSOR_NHWC)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HALF = np.full(3, 0.5, dtype=np.float32)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "imagenet_names.txt")) as f:
    IMAGENET_NAMES = [line.strip() for line in f if line.strip()]


class ClsDemo(object):
    def __init__(self, model_path, norm="imagenet", out_path=None):
        self.model = BSNNModel(model_path)
        self.norm = norm
        self.out_path = out_path
        for a in self.model.in_attrs:
            print(f"[cls] input  {a}")
        for a in self.model.out_attrs:
            print(f"[cls] output {a}")
        dims = self.model.in_attrs[0].dims
        hw = [d for d in dims if d not in (1, 3)]
        self.img_size = hw[0] if hw else 224

    def close(self):
        if self.model is not None:
            self.model.close()
            self.model = None

    def preprocess(self, img_bgr):
        sz = self.img_size
        # resize short side to 256 then center crop 224 at 224 input;
        # at other resolutions, resize short side to sz*256/224 and crop
        ih, iw = img_bgr.shape[:2]
        scale = (sz * 256.0 / 224.0) / min(ih, iw)
        nh, nw = int(round(ih * scale)), int(round(iw * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = (nh - sz) // 2, (nw - sz) // 2
        crop = resized[top:top + sz, left:left + sz]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean, std = (HALF, HALF) if self.norm == "half" else (IMAGENET_MEAN, IMAGENET_STD)
        rgb = (rgb - mean) / std
        nchw = rgb.transpose(2, 0, 1)[None]  # [1,3,S,S]
        return nchw.astype(np.float16).tobytes()

    def run(self, image_path, loop=1):
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(image_path)
        data = self.preprocess(img)

        t0 = time.perf_counter()
        outs = self.model.inference([data])
        infer_ms = (time.perf_counter() - t0) * 1000.0
        print(f"-> bsnn model inference time : {infer_ms:.3f} ms "
              f"({1000.0 / infer_ms:.2f} FPS)")

        attr = self.model.out_attrs[0]
        dt = np.float16 if attr.dtype == BSNN_TENSOR_FP16 else np.float32
        logits = np.frombuffer(outs[0], dtype=dt).astype(np.float32).reshape(-1)
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        top5 = probs.argsort()[::-1][:5]
        print("-> Classification top5:")
        for i in top5:
            print(f"  {self._name(int(i)):30s} id={int(i):3d}  p={probs[i]:.4f}")
        if img is not None and self.out_path:
            ann = img.copy()
            self._draw_cls_top5(ann, [(int(i), float(probs[i])) for i in top5])
            os.makedirs(os.path.dirname(os.path.abspath(self.out_path)), exist_ok=True)
            cv2.imwrite(self.out_path, ann)
            print(f"-> Saved result to: {self.out_path}")
        return probs

    @staticmethod
    def _draw_cls_top5(img, top5):
        """Print the top-5 in the top-right corner of the output image."""
        fs, th, pad, gap = 0.45, 1, 4, 2
        lines = [f"{ClsDemo._name(int(i))} {p:.4f}" for i, p in top5]
        if not lines:
            return

        max_w, line_h, base = 0, 0, 0
        for s in lines:
            (tw, thh), b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            max_w = max(max_w, tw)
            line_h = max(line_h, thh)
            base = max(base, b)

        panel_w = max_w + 2 * pad
        panel_h = len(lines) * line_h + (len(lines) - 1) * gap + 2 * pad
        x1 = max(0, img.shape[1] - panel_w - pad)
        y1 = pad
        cv2.rectangle(img, (x1, y1), (x1 + panel_w, y1 + panel_h),
                      (0, 0, 0), -1)
        y = y1 + pad
        for s in lines:
            cv2.putText(img, s, (x1 + pad, y + line_h - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th,
                        cv2.LINE_AA)
            y += line_h + gap


    @staticmethod
    def _name(cid):
        if 0 <= cid < len(IMAGENET_NAMES):
            return IMAGENET_NAMES[cid]
        return f"class_{cid}"


def resolve_default_model(default_variant):
    cand = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         f"../../model/a2000l/{default_variant}"))
    return cand if os.path.isdir(cand) else f"./{default_variant}"


def main():
    ap = argparse.ArgumentParser(description="hgnetv2 A2000 python demo")
    ap.add_argument("-i", "--image", default=None, help="default: ../../test_data/sample.jpg")
    ap.add_argument("-m", "--model", default=None, help="default: the first package under model/a2000l")
    ap.add_argument("--norm", default="imagenet", choices=["imagenet", "half"],
                    help="input normalization: imagenet for these variants (half kept for compatibility)")
    ap.add_argument("--loop", type=int, default=1,
                    help="inference repetitions for timing")
    ap.add_argument("-o", "--output", default=None,
                    help="annotated output image (top-5 overlay); default: none")
    args = ap.parse_args()

    if args.image is None:
        cand = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "../../test_data/sample.jpg"))
        args.image = cand if os.path.isfile(cand) else "./sample.jpg"
    if args.model is None:
        root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "../../model/a2000l"))
        variants = sorted(os.listdir(root)) if os.path.isdir(root) else []
        if variants:
            args.model = os.path.join(root, variants[0])
        else:
            ap.error("no model package found; pass -m")
    print(f"[Info] model: {args.model}")

    demo = ClsDemo(args.model, args.norm, out_path=args.output)
    try:
        for _ in range(max(1, args.loop)):
            demo.run(args.image)
        print("SUCCESS")
    finally:
        demo.close()


if __name__ == "__main__":
    main()
