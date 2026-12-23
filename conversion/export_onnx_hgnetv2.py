#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export HGNetV2 timm checkpoints (.safetensors) to ONNX (1000-class logits).

Loads with timm.create_model + the safetensors state dict, exports the full
classification graph (input 224x224 native, opset 17). Softmax / Top-K run
on the deployment CPU.

Usage:
    python export_onnx_hgnetv2.py                      # every variant below
    python export_onnx_hgnetv2.py --only small         # name substring filter
    python export_onnx_hgnetv2.py --weights assets/pt --out-dir assets/onnx

Environment: timm, safetensors, torch, onnx (timm >= 1.0).
"""
import argparse
import os

import torch

# timm model name = safetensors file name (without extension)
VARIANTS = [
    "hgnetv2_b0.ssld_stage1_in22k_in1k",
    "hgnetv2_b1.ssld_stage1_in22k_in1k",
    "hgnetv2_b2.ssld_stage1_in22k_in1k",
    "hgnetv2_b3.ssld_stage1_in22k_in1k",
    "hgnetv2_b4.ssld_stage1_in22k_in1k",
    "hgnetv2_b5.ssld_stage1_in22k_in1k",
]


def export_one(key, weights_dir, out_dir):
    import timm
    from safetensors.torch import load_file

    path = os.path.join(weights_dir, key + ".safetensors")
    sd = load_file(path)
    m = timm.create_model(key, pretrained=False)
    try:
        m.load_state_dict(sd, strict=True)
    except RuntimeError:
        # some releases prefix keys with "timm."
        clean = {k.replace("timm.", "").replace("_model.", ""): v
                 for k, v in sd.items()}
        m.load_state_dict(clean, strict=True)
    m.eval()

    h = m.default_cfg["input_size"][1]
    x = torch.randn(1, 3, h, h)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, key + ".onnx")
    torch.onnx.export(
        m, x, out,
        opset_version=17,
        input_names=["input"], output_names=["output"],
        do_constant_folding=True,
        dynamic_axes=None,
    )
    print("exported", out)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="", help="substring filter on variant name")
    ap.add_argument("--weights", default=os.path.join(here, "assets", "pt"))
    ap.add_argument("--out-dir", default=os.path.join(here, "assets", "onnx"))
    args = ap.parse_args()

    for key in VARIANTS:
        if args.only and args.only not in key:
            continue
        export_one(key, args.weights, args.out_dir)


if __name__ == "__main__":
    main()
