#!/usr/bin/env python3
"""Build one verified static FP32 ONNX as an NX-7100-D032-L FP16 package."""
import argparse
from pathlib import Path
import json
import re
import subprocess

from prepare_static import sha256


IMAGE = 'bst_ai_tools:2.2.0-a2000l'
STAGES = ('compile', 'dagdump', 'happy', 'op_pack')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onnx', type=Path, required=True)
    p.add_argument('--verified', type=Path, required=True, help='FP32 verification receipt')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    graph = a.onnx.resolve(strict=True)
    root = a.output.resolve()
    verified = json.loads(a.verified.read_text())
    if verified['candidate_sha256'] != sha256(graph):
        raise ValueError('ONNX does not match the FP32 verification receipt')
    for key in ('native_vs_direct', 'direct_vs_candidate'):
        result = verified[key]
        if not (result['frames'] == 104 and 0 <= result['max_abs'] <= 1e-3 and
                0 <= result['max_relative_l2'] <= 1e-4):
            raise ValueError(f'FP32 verification did not pass: {key}')
    if not re.fullmatch(r'pp-hgnetv2-b[0-6]-[a-z0-9-]+\.onnx', graph.name):
        raise ValueError('unexpected model filename')
    root.mkdir(parents=True)
    image_id = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', IMAGE], text=True).strip()
    flags = ['-m', '/onnx/' + graph.name, '-t', 'A2000L', '-it', 'f16',
             '-r', '/results', '--skip-simulation', '--no-color']
    cmd = ['docker', 'run', '--rm', '--network', 'none', '-v', f'{graph.parent}:/onnx:ro',
           '-v', f'{root}:/results', image_id, 'bst_run', *flags]
    log = root / 'compile.log'
    with log.open('xb') as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    status = dict(re.findall(r'^\s*(compile|dagdump|happy|op_pack|sim|compare)\s*:\s*(PASS|SKIP|FAIL)\s*$',
                             log.read_text(errors='replace'), re.MULTILINE))
    response = {'toolchain': IMAGE, 'image_id': image_id, 'flags': flags, 'exit': proc.returncode,
                'stages': status, 'onnx_sha256': verified['candidate_sha256'], 'variant': verified['variant']}
    result = root / graph.stem
    package = result / (graph.stem + '.tgz')
    info = result / 'model_info.json'
    passed = proc.returncode == 0 and all(status.get(k) == 'PASS' for k in STAGES) and package.is_file() and info.is_file()
    if passed:
        response.update(package=str(package.relative_to(root)), package_sha256=sha256(package),
                        model_info=str(info.relative_to(root)), model_info_sha256=sha256(info))
    (root / 'compile.json').write_text(json.dumps(response, indent=2) + '\n')
    print(verified['variant'], graph.stem, status, flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
