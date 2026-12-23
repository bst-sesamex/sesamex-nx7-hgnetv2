#!/usr/bin/env python3
"""Export an eval-mode PP-HGNetV2 from an explicitly identified Paddle source."""
import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import onnx
from onnx import TensorProto
import paddle
import paddle2onnx


# Counts include the classifier head's LAB as well as the stem/stage blocks.
VARIANTS = {f'b{i}': n for i, n in enumerate((31, 31, 42, 48, 0, 86, 0))}
INPUT_SHAPE = (1, 3, 224, 224)
OUTPUT_SHAPE = (1, 1000)
BACKBONE = 'ppcls.arch.backbone.legendary_models.pp_hgnet_v2'


def sha256(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
        return h.hexdigest()


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def load_model(args, state):
    if args.diagnostic_factory:
        spec = importlib.util.spec_from_file_location('diagnostic_factory', str(args.diagnostic_factory.resolve()))
        factory = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = factory  # required by Paddle's dy2static source inspection
        spec.loader.exec_module(factory)
        return factory.construct(state), {'kind': 'diagnostic', 'factory_sha256': sha256(args.diagnostic_factory)}
    if not args.paddleclas_dir or not re.fullmatch(r'[0-9a-f]{40}', args.revision or ''):
        raise ValueError('set --paddleclas-dir and a full --revision, or use --diagnostic-factory')
    upstream = args.paddleclas_dir.resolve()
    if git(upstream, 'rev-parse', 'HEAD') != args.revision or git(upstream, 'status', '--porcelain'):
        raise ValueError('PaddleClas checkout must be clean and match --revision')
    sys.path.insert(0, str(upstream))
    module = importlib.import_module(BACKBONE)
    source = Path(module.__file__).resolve()
    source.relative_to(upstream)
    factory = getattr(module, 'PPHGNetV2_' + args.variant.upper())
    kwargs = {'pretrained': False}
    sig = inspect.signature(factory)
    if 'class_num' in sig.parameters:
        kwargs['class_num'] = 1000
    if 'use_ssld' in sig.parameters:
        kwargs['use_ssld'] = False
    return factory(**kwargs), {'kind': 'paddleclas', 'revision': args.revision,
                               'backbone_sha256': sha256(source)}


def strict_load(model, state, variant):
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    extra = sorted(set(state) - set(expected))
    wrong = [k for k in sorted(set(state) & set(expected))
             if tuple(state[k].shape) != tuple(expected[k].shape) or
             str(state[k].dtype).split('.')[-1] != str(expected[k].dtype).split('.')[-1]]
    if missing or extra or wrong:
        raise ValueError(f'checkpoint mismatch missing={missing} extra={extra} dtype_or_shape={wrong}')
    scales = sorted(k for k in state if k == 'lab.scale' or k.endswith('.lab.scale'))
    if len(scales) != VARIANTS[variant] or any(k[:-5] + 'bias' not in state for k in scales):
        raise ValueError('unexpected LAB inventory')
    physical = {k: (expected[k].name, expected[k[:-5] + 'bias'].name) for k in scales}
    model.set_state_dict(state)
    model.eval()
    return physical


def check_onnx(path):
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph, full_check=True)
    inputs, outputs = list(graph.graph.input), list(graph.graph.output)
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError('expected exactly one input and one output')
    for tensor, shape in zip(inputs + outputs, (INPUT_SHAPE, OUTPUT_SHAPE)):
        t = tensor.type.tensor_type
        if t.elem_type != TensorProto.FLOAT or tuple(d.dim_value for d in t.shape.dim) != shape:
            raise ValueError(f'wrong ONNX dtype or shape: {tensor}')
    return graph, inputs[0].name, outputs[0].name


def probes():
    rng = np.random.RandomState(601)
    yield np.zeros(INPUT_SHAPE, dtype=np.float32)
    yield np.full(INPUT_SHAPE, -0.8, dtype=np.float32)
    border = np.zeros(INPUT_SHAPE, dtype=np.float32)
    border[0, :, 0, 0], border[0, :, -1, -1] = 2.0, -1.5
    border[0, :, 0, 14], border[0, :, -1, 12] = -1.5, 2.0
    yield border
    yield rng.uniform(-2.0, 2.0, INPUT_SHAPE).astype(np.float32)


def evaluate_native(model, inputs, path):
    frames = np.memmap(str(inputs), dtype='<f2', mode='r')
    if frames.size != 100 * np.prod(INPUT_SHAPE):
        raise ValueError('expected a 100-frame compact FP16 panel')
    frames = frames.reshape((100,) + INPUT_SHAPE)
    results = []
    with paddle.no_grad():
        for frame in list(probes()) + list(frames):
            logits = model(paddle.to_tensor(frame.astype(np.float32))).numpy()
            if logits.shape != OUTPUT_SHAPE or logits.dtype != np.float32 or not np.isfinite(logits).all():
                raise ValueError('bad native Paddle logits')
            results.append(logits)
    np.save(str(path), np.stack(results), allow_pickle=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--paddleclas-dir', type=Path)
    p.add_argument('--revision')
    p.add_argument('--diagnostic-factory', type=Path, help='offline experiment only; never eligible for release')
    p.add_argument('--panel-inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    paddle.set_device('cpu')
    checkpoint = paddle.load(str(a.weights))
    model, source = load_model(a, checkpoint)
    names = strict_load(model, checkpoint, a.variant)
    del checkpoint
    a.output.mkdir(parents=True)
    evaluate_native(model, a.panel_inputs, a.output / 'paddle-fp32.npy')
    static = a.output / 'native' / 'inference'
    static.parent.mkdir()
    paddle.jit.save(model, str(static), input_spec=[paddle.static.InputSpec(INPUT_SHAPE, 'float32', 'image')])
    raw = a.output / f'pp-hgnetv2-{a.variant}-direct.onnx'
    subprocess.run([sys.executable, '-m', 'paddle2onnx.command', '--model_dir', str(static.parent),
                    '--model_filename', 'inference.pdmodel', '--params_filename', 'inference.pdiparams',
                    '--opset_version', '17', '--enable_onnx_checker', 'True', '--save_file', str(raw)], check=True)
    graph, input_name, output_name = check_onnx(raw)
    report = {'variant': a.variant, 'source': source, 'weights_sha256': sha256(a.weights),
              'paddle_version': paddle.__version__, 'paddle2onnx_version': paddle2onnx.__version__,
              'onnx_sha256': sha256(raw), 'input': input_name, 'output': output_name,
              'input_shape': INPUT_SHAPE, 'output_shape': OUTPUT_SHAPE,
              'opsets': {o.domain: o.version for o in graph.opset_import}, 'lab_parameters': names,
              'panel_inputs_sha256': sha256(a.panel_inputs),
              'native_reference_sha256': sha256(a.output / 'paddle-fp32.npy'),
              'synthetic_probes_before_panel': 4}
    with (a.output / 'export.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    print(f'{a.variant}: {source["kind"]}, {len(names)} LAB, {input_name} -> {output_name}', flush=True)


if __name__ == '__main__':
    main()
