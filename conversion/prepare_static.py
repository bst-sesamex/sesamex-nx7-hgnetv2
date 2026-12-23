#!/usr/bin/env python3
"""Normalize a direct ONNX for the toolchain and verify its FP32 lineage."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import onnxsim


SHAPE = (1, 3, 224, 224)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def samples(inputs):
    yield np.zeros(SHAPE, dtype=np.float32)
    yield np.full(SHAPE, -0.8, dtype=np.float32)
    border = np.zeros(SHAPE, dtype=np.float32)
    border[0, :, 0, 0], border[0, :, -1, -1] = 2.0, -1.5
    border[0, :, 0, 14], border[0, :, -1, 12] = -1.5, 2.0
    yield border
    yield np.random.RandomState(601).uniform(-2.0, 2.0, SHAPE).astype(np.float32)
    for frame in np.memmap(inputs, dtype='<f2', mode='r', shape=(100,) + SHAPE):
        yield frame.astype(np.float32)


def infer(path, inputs):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    s = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    x, = s.get_inputs()
    y, = s.get_outputs()
    if (tuple(x.shape) != SHAPE or tuple(y.shape) != (1, 1000)
            or x.type != 'tensor(float)' or y.type != 'tensor(float)'):
        raise ValueError('expected FP32 NCHW [1,3,224,224] input and FP32 [1,1000] logits')
    return np.stack([s.run([y.name], {x.name: frame})[0] for frame in samples(inputs)])


def compare(expected, actual):
    if expected.shape != actual.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError('bad FP32 evidence')
    a, b = (x.reshape(104, 1000).astype(np.float64) for x in (expected, actual))
    maximum = float(np.abs(a-b).max())
    relative = float((np.linalg.norm(a-b, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-12)).max())
    if maximum > 1e-3 or relative > 1e-4:
        raise ValueError(f'FP32 non-equivalence: max abs={maximum:.6g} max relative L2={relative:.6g}')
    return {'max_abs': maximum, 'max_relative_l2': relative, 'frames': 104}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export-dir', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--candidate', type=Path, help='verify an existing candidate instead of simplifying the direct graph')
    p.add_argument('--simplify-candidate', action='store_true',
                   help='simplify a folded graph after recording its LAB audit; verify the simplified output')
    p.add_argument('--preserve-lab', action='store_true',
                   help='normalize a direct export without optimizer passes that may eliminate LAB pairs')
    a = p.parse_args()
    if a.simplify_candidate and a.candidate is None:
        p.error('--simplify-candidate requires --candidate')
    if a.preserve_lab and a.candidate is not None:
        p.error('--preserve-lab applies to the direct export, not --candidate')
    receipt = json.loads((a.export_dir / 'export.json').read_text())
    direct = a.export_dir / f'pp-hgnetv2-{receipt["variant"]}-direct.onnx'
    reference = a.export_dir / 'paddle-fp32.npy'
    for p, key in [(direct, 'onnx_sha256'), (reference, 'native_reference_sha256'), (a.inputs, 'panel_inputs_sha256')]:
        if sha256(p) != receipt[key]:
            raise ValueError(f'input identity mismatch: {key}')
    if a.inputs.stat().st_size != 100 * int(np.prod(SHAPE)) * 2:
        raise ValueError('invalid input stream length')
    a.output.mkdir(parents=True)
    expected = infer(direct, a.inputs)
    native_check = compare(np.load(reference, allow_pickle=False), expected)
    if a.candidate and not a.simplify_candidate:
        candidate = a.candidate
        onnx.checker.check_model(str(candidate), full_check=True)
    else:
        source = a.candidate or direct
        filename = a.candidate.name if a.candidate else f'pp-hgnetv2-{receipt["variant"]}-static.onnx'
        candidate = a.output / filename
        m, ok = onnxsim.simplify(onnx.load(source), perform_optimization=not a.preserve_lab)
        if not ok:
            raise ValueError('onnxsim verification failed')
        onnx.checker.check_model(m, full_check=True)
        onnx.save(m, candidate)
    candidate_check = compare(expected, infer(candidate, a.inputs))
    result = {'variant': receipt['variant'], 'source': receipt['source'],
              'direct_sha256': receipt['onnx_sha256'], 'candidate_sha256': sha256(candidate),
              'inputs_sha256': receipt['panel_inputs_sha256'], 'native_vs_direct': native_check,
              'direct_vs_candidate': candidate_check, 'ort_version': ort.__version__,
              'onnxsim_version': onnxsim.__version__}
    (a.output / 'fp32-verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(receipt['variant'], native_check, candidate_check, flush=True)


if __name__ == '__main__':
    main()
