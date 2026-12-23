#!/usr/bin/env python3
"""Validate direct ONNX against an A2000 package and benchmark it over SSH.

The evaluator deliberately keeps input validation, reference execution, board
transport, board-result validation, and numerical scoring as independent steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
import tarfile
import uuid
from pathlib import Path
from typing import Any, Sequence

import numpy as np

INPUT_SHAPE = (1, 3, 224, 224)
OUTPUT_SHAPE = (1, 1000)
SAMPLE_COUNT = 100
MEASURED_FRAMES = 500
PARALLELISM = (1, 4)
TRIALS = 3
QUALITY_P95_LIMIT_PERCENT = 1.0
QUALITY_MAX_LIMIT_PERCENT = 3.0


class EvaluationError(RuntimeError):
    """An invalid artifact or failed evaluation stage."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise EvaluationError(f"expected a JSON object in {path}")
    return value


def validate_model_info(path: Path) -> dict[str, Any]:
    info = read_json(path)
    ins = info.get("input_tensors")
    outs = info.get("output_tensors")
    if not isinstance(ins, list) or len(ins) != 1:
        raise EvaluationError("model-info must contain exactly one input tensor")
    if not isinstance(outs, list) or len(outs) != 1:
        raise EvaluationError("model-info must contain exactly one output tensor")
    inp, out = ins[0], outs[0]
    if not isinstance(inp, dict) or not isinstance(out, dict):
        raise EvaluationError("invalid input_tensors/output_tensors entries")
    if tuple(inp.get("dims", ())) != INPUT_SHAPE:
        raise EvaluationError(f"package input dims must be {INPUT_SHAPE}; got {inp.get('dims')}")
    if inp.get("data_type") != "DT_FP16":
        raise EvaluationError("package input must be DT_FP16")
    if inp.get("data_order") != "NCHW":
        raise EvaluationError("package input must use NCHW order")
    if tuple(inp.get("pitches", inp.get("dims", ()))) != INPUT_SHAPE:
        raise EvaluationError("package input must be compact (pitches equal dims)")
    if tuple(out.get("dims", ())) != OUTPUT_SHAPE:
        raise EvaluationError(f"package output dims must be {OUTPUT_SHAPE}; got {out.get('dims')}")
    if out.get("data_type") != "DT_FP16":
        raise EvaluationError("package output must be DT_FP16")
    if out.get("data_order") != "NCHW":
        raise EvaluationError("package output must use NCHW order")
    if tuple(out.get("pitches", out.get("dims", ()))) != OUTPUT_SHAPE:
        raise EvaluationError("package output must be compact (pitches equal dims)")
    if inp.get("quantized", False) or out.get("quantized", False):
        raise EvaluationError("package input/output must be unquantized FP16")
    return info


def validate_package(path: Path) -> tuple[str, str]:
    """Validate the deployment tarball and return its metadata path/hash."""
    if not path.is_file() or path.stat().st_size == 0:
        raise EvaluationError(f"package is missing or empty: {path}")
    metadata_members: list[str] = []
    try:
        with tarfile.open(path, mode="r:*") as archive:
            members = archive.getmembers()
            if not members:
                raise EvaluationError("package archive is empty")
            for member in members:
                # Reject path traversal and links: the archive is only staged,
                # but a target-side unpacker must not be exposed to unsafe paths.
                pure = Path(member.name)
                if pure.is_absolute() or ".." in pure.parts or not pure.parts:
                    raise EvaluationError(f"unsafe package member path: {member.name}")
                if member.issym() or member.islnk() or member.isdev():
                    raise EvaluationError(f"unsupported package member type: {member.name}")
                if not (member.isfile() or member.isdir()):
                    raise EvaluationError(f"unsupported package member type: {member.name}")
                if member.isfile() and pure.name == "metadata.bin":
                    metadata_members.append(pure.as_posix())
    except (tarfile.TarError, OSError) as exc:
        raise EvaluationError(f"invalid package archive {path}: {exc}") from exc
    if len(metadata_members) != 1:
        raise EvaluationError(f"package must contain exactly one metadata.bin; found {len(metadata_members)}")
    return sha256_file(path), metadata_members[0]


def validate_panel(panel_path: Path, inputs_path: Path) -> tuple[dict[str, Any], list[str]]:
    panel = read_json(panel_path)
    records = panel.get("samples")
    if not isinstance(records, list) or len(records) != SAMPLE_COUNT:
        raise EvaluationError(f"panel must contain exactly {SAMPLE_COUNT} samples")
    expected_bytes = SAMPLE_COUNT * math.prod(INPUT_SHAPE) * np.dtype(np.float16).itemsize
    if not inputs_path.is_file() or inputs_path.stat().st_size != expected_bytes:
        actual = inputs_path.stat().st_size if inputs_path.exists() else "missing"
        raise EvaluationError(f"FP16 input byte size is {actual}; expected {expected_bytes}")
    full_digest = sha256_file(inputs_path)
    if panel.get("inputs_sha256") != full_digest:
        raise EvaluationError("panel inputs_sha256 does not match inputs.f16")
    data = inputs_path.read_bytes()
    per_item = math.prod(INPUT_SHAPE) * np.dtype(np.float16).itemsize
    names: list[str] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise EvaluationError(f"panel sample {index} is not an object")
        name = record.get("sample")
        item_hash = record.get("input_fp16_sha256")
        if not isinstance(name, str) or not name or name in seen:
            raise EvaluationError(f"panel sample {index} has invalid or duplicate sample name")
        if not isinstance(item_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", item_hash):
            raise EvaluationError(f"panel sample {index} has invalid input_fp16_sha256")
        actual_hash = hashlib.sha256(data[index * per_item:(index + 1) * per_item]).hexdigest()
        if actual_hash != item_hash:
            raise EvaluationError(f"panel sample {index} FP16 input hash mismatch: {name}")
        seen.add(name)
        names.append(name)
    return panel, names


def validate_onnx(session: Any) -> tuple[Any, Any]:
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise EvaluationError("direct ONNX must have exactly one input and one output")
    inp, out = inputs[0], outputs[0]
    if tuple(inp.shape) != INPUT_SHAPE:
        raise EvaluationError(f"ONNX input shape must be {INPUT_SHAPE}; got {inp.shape}")
    if tuple(out.shape) != OUTPUT_SHAPE:
        raise EvaluationError(f"ONNX output shape must be {OUTPUT_SHAPE}; got {out.shape}")
    if inp.type != "tensor(float)" or out.type != "tensor(float)":
        raise EvaluationError(f"direct ONNX input and logits must be FP32; got {inp.type} and {out.type}")
    return inp, out


def run_onnx_reference(onnx_path: Path, inputs_path: Path, output_path: Path) -> np.ndarray:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise EvaluationError("onnxruntime is required unless --reference is supplied") from exc
    try:
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    except Exception as exc:  # ORT raises several provider/model-specific errors.
        raise EvaluationError(f"cannot load direct ONNX with ORT CPU: {exc}") from exc
    inp, _out = validate_onnx(session)
    raw = np.fromfile(inputs_path, dtype='<f2').reshape(SAMPLE_COUNT, *INPUT_SHAPE[1:])
    rows = []
    for index in range(SAMPLE_COUNT):
        feed = raw[index:index + 1].astype(np.float32)
        try:
            result = session.run(None, {inp.name: feed})
        except Exception as exc:
            raise EvaluationError(f"ORT CPU inference failed on sample {index}: {exc}") from exc
        output = np.asarray(result[0])
        if output.shape != OUTPUT_SHAPE or not np.isfinite(output).all():
            raise EvaluationError(f"ORT output for sample {index} is invalid: shape={output.shape}")
        rows.append(output.astype(np.float32, copy=False).reshape(1000))
    reference = np.stack(rows).astype(np.float32, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, reference, allow_pickle=False)
    return reference


def load_reference(path: Path, receipt_path: Path, onnx_hash: str, input_hash: str) -> np.ndarray:
    receipt = read_json(receipt_path)
    ref_hash = sha256_file(path)
    required = {
        "direct_onnx_sha256": onnx_hash,
        "inputs_sha256": input_hash,
        "reference_sha256": ref_hash,
        "shape": [SAMPLE_COUNT, OUTPUT_SHAPE[1]],
    }
    for key, expected in required.items():
        if receipt.get(key) != expected:
            raise EvaluationError(f"reference receipt {key} mismatch (expected {expected})")
    try:
        values = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise EvaluationError(f"cannot load reference array {path}: {exc}") from exc
    if values.shape != (SAMPLE_COUNT, OUTPUT_SHAPE[1]) or values.dtype.kind != "f":
        raise EvaluationError("reference array must be a floating [100,1000] NPY")
    values = values.astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        raise EvaluationError("reference array contains non-finite values")
    return values


def make_reference_receipt(path: Path, onnx_hash: str, input_hash: str) -> dict[str, Any]:
    return {
        "direct_onnx_sha256": onnx_hash,
        "inputs_sha256": input_hash,
        "reference_sha256": sha256_file(path),
        "shape": [SAMPLE_COUNT, OUTPUT_SHAPE[1]],
        "reference_dtype": "float32",
        "reference_method": "onnxruntime-cpu, each exact FP16 input upcast to ONNX input dtype",
    }


def score_outputs(reference: np.ndarray, board: np.ndarray, sample_names: Sequence[str]) -> dict[str, Any]:
    """Return deterministic per-sample metrics and aggregate threshold decision."""
    if reference.shape != (SAMPLE_COUNT, 1000) or board.shape != reference.shape:
        raise EvaluationError("reference and board arrays must both have shape [100,1000]")
    if len(sample_names) != SAMPLE_COUNT:
        raise EvaluationError("sample name count does not match output count")
    reference = np.asarray(reference, dtype=np.float64)
    board = np.asarray(board, dtype=np.float64)
    if not np.isfinite(reference).all() or not np.isfinite(board).all():
        raise EvaluationError("cannot score non-finite output values")
    differences = board - reference
    rows: list[dict[str, Any]] = []
    relative_l2: list[float] = []
    for index, (ref, got) in enumerate(zip(reference, board)):
        ref_norm = float(np.linalg.norm(ref))
        diff_norm = float(np.linalg.norm(got - ref))
        got_norm = float(np.linalg.norm(got))
        if ref_norm == 0.0:
            rel = 0.0 if diff_norm == 0.0 else math.inf
        else:
            rel = diff_norm / ref_norm * 100.0
        cosine = None if ref_norm == 0.0 or got_norm == 0.0 else float(np.dot(ref, got) / (ref_norm * got_norm))
        row = {
            "sample": sample_names[index],
            "mae": float(np.mean(np.abs(differences[index]))),
            "cosine": cosine,
            "relative_l2_percent": rel if math.isfinite(rel) else None,
        }
        rows.append(row)
        relative_l2.append(rel)
    rel = np.asarray(relative_l2, dtype=np.float64)
    if not np.isfinite(rel).all():
        p95 = maximum = math.inf
    else:
        p95 = float(np.percentile(rel, 95))
        maximum = float(np.max(rel))
    cosine_values = [row["cosine"] for row in rows if row["cosine"] is not None]
    mae_values = np.asarray([row["mae"] for row in rows], dtype=np.float64)
    quality_pass = p95 <= QUALITY_P95_LIMIT_PERCENT and maximum <= QUALITY_MAX_LIMIT_PERCENT
    return {
        "samples": SAMPLE_COUNT,
        "per_image": rows,
        "aggregates": {
            "mae": {"mean": float(mae_values.mean()), "p95": float(np.percentile(mae_values, 95)), "max": float(mae_values.max())},
            "cosine": {
                "valid_samples": len(cosine_values),
                "mean": float(np.mean(cosine_values)) if cosine_values else None,
                "p05": float(np.percentile(cosine_values, 5)) if cosine_values else None,
                "min": float(np.min(cosine_values)) if cosine_values else None,
            },
            "relative_l2_percent": {
                "mean": float(np.mean(rel)) if np.isfinite(rel).all() else None,
                "p95": p95 if math.isfinite(p95) else None,
                "max": maximum if math.isfinite(maximum) else None,
            },
        },
        "quality": {
            "status": "PASS" if quality_pass else "FAIL",
            "criterion": f"relative L2 p95 <= {QUALITY_P95_LIMIT_PERCENT:g}% and max <= {QUALITY_MAX_LIMIT_PERCENT:g}%",
            "p95_limit_percent": QUALITY_P95_LIMIT_PERCENT,
            "max_limit_percent": QUALITY_MAX_LIMIT_PERCENT,
        },
    }


def _ssh_base(target: str, socket: Path, known_hosts: Path) -> list[str]:
    if not socket.exists():
        raise EvaluationError(f"ControlMaster socket does not exist: {socket}")
    if not known_hosts.is_file():
        raise EvaluationError(f"known-hosts file does not exist: {known_hosts}")
    return [
        "ssh", "-S", str(socket), "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={known_hosts}",
        "-o", "GlobalKnownHostsFile=/dev/null", "-o", "ConnectTimeout=10", target,
    ]


def _run(command: Sequence[str], *, input_data: bytes | None = None, timeout: int = 120) -> subprocess.CompletedProcess[bytes]:
    try:
        result = subprocess.run(command, input=input_data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EvaluationError(f"command failed to start or timed out: {command[0]}: {exc}") from exc
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")[-4000:]
        raise EvaluationError(f"command exited {result.returncode}: {shlex.join(command)}\n{stderr}")
    return result


def ssh_stage_and_run(
    *, target: str, socket: Path, known_hosts: Path, package_path: Path, input_path: Path,
    panel: dict[str, Any], sampbench: str, output_dir: Path,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Stage artifacts in a fresh board directory, read back, then benchmark."""
    base = _ssh_base(target, socket, known_hosts)
    # -O is a client option and must precede the target. This uses only the
    # caller's already-authenticated master; it never creates a master.
    _run(base[:-1] + ["-O", "check", target], timeout=15)
    job_result = _run(base + ["umask 077; mktemp -d /userdata/sesamex-evaluator.XXXXXXXX"], timeout=20)
    job = job_result.stdout.decode("utf-8", errors="strict").strip()
    if not re.fullmatch(r"/userdata/sesamex-evaluator\.[A-Za-z0-9]+", job):
        raise EvaluationError(f"board returned an unexpected job directory: {job!r}")
    qjob = shlex.quote(job)
    _run(base + [f"chmod 700 {qjob}"])
    package_hash, metadata_rel = validate_package(package_path)
    staged = ((package_path, "package.tgz"), (input_path, "inputs.f16"))
    for source, name in staged:
        remote_path = f"{job}/{name}"
        remote_command = f"umask 077; cat > {shlex.quote(remote_path)}; sha256sum {shlex.quote(remote_path)}"
        got = _run(base + [remote_command], input_data=source.read_bytes(), timeout=240).stdout.decode().split()[0]
        expected = package_hash if name == "package.tgz" else sha256_file(input_path)
        if got != expected:
            raise EvaluationError(f"board upload hash mismatch for {name}")

    expected_hashes = "\n".join(str(r["input_fp16_sha256"]) for r in panel["samples"]) + "\n"
    remote_hash_path = f"{job}/inputs.sha256.expected"
    _run(base + [f"umask 077; cat > {shlex.quote(remote_hash_path)}"], input_data=expected_hashes.encode(), timeout=30)
    bench = shlex.quote(sampbench)
    metadata = shlex.quote(f"{job}/unpacked/{metadata_rel}")
    script = r'''set -eu
job=$1; app=$2; metadata=$3
cd "$job"
mkdir unpacked custom_input capture logs
# Compiler packages can use any safe stem; validate_package already checked
# member paths and determined the one metadata.bin path.
tar -xzf package.tgz -C unpacked
[ -s "$metadata" ]
: > outputs.f16
: > inputs.sha256
: > outputs.sha256
i=0
while [ "$i" -lt 101 ]; do
  index=$i; [ "$i" -lt 100 ] || index=0
  dd if=inputs.f16 of=custom_input/linear_in_tid0.bin bs=301056 skip="$index" count=1 status=none
  [ "$(wc -c < custom_input/linear_in_tid0.bin)" -eq 301056 ]
  actual=$(sha256sum custom_input/linear_in_tid0.bin | cut -d ' ' -f1)
  expected=$(sed -n "$((index + 1))p" inputs.sha256.expected)
  [ "$actual" = "$expected" ] || { echo "input order/hash mismatch at $i" >&2; exit 31; }
  printf '%s\n' "$actual" >> inputs.sha256
  out="capture/$i"; mkdir "$out"
  if ! "$app" -m "$metadata" -l 1 -p 1 --skip-warmup --inp custom_input --out "$out" --save-output > "logs/$i.log" 2>&1; then
    echo "board inference failed at frame $i" >&2; exit 32
  fi
  grep -q 'business success!' "logs/$i.log"
  f="$out/linear_out_tid0.brd_infer.bin"
  [ "$(wc -c < "$f")" -eq 2000 ]
  cmp -s "$f" "$out/linear_out_tid0.brd_infer.raw.bin"
  sha256sum "$f" | cut -d ' ' -f1 >> outputs.sha256
  cat "$f" >> outputs.f16
  i=$((i + 1))
done
[ "$(wc -c < outputs.f16)" -eq 202000 ]
head -n 100 inputs.sha256 > inputs.sha256.first100
cmp -s inputs.sha256.first100 inputs.sha256.expected
[ "$(sed -n '1p' outputs.sha256)" = "$(sed -n '101p' outputs.sha256)" ] || { echo 'repeated readback mismatch' >&2; exit 33; }
# Benchmark one input file; save JSON evidence for p1 and p4 x three trials.
for p in 1 4; do
  for trial in 1 2 3; do
    name="fps-p${p}-${trial}"
    if ! "$app" -m "$metadata" --inp custom_input -l 500 -p "$p" --json "$name.json" > "logs/$name.log" 2>&1; then
      echo "sampbench failed: $name" >&2; exit 34
    fi
    grep -q 'business success!' "logs/$name.log"
    grep -Eq 'FPS = [0-9]+([.][0-9]+)?' "logs/$name.log"
  done
done
'''
    run_script = f"sh -s -- {qjob} {bench} {metadata}"
    _run(base + [run_script], input_data=script.encode("utf-8"), timeout=1200)

    capture_raw = _run(base + [f"cat {qjob}/outputs.f16"], timeout=60).stdout
    expected_out_bytes = (SAMPLE_COUNT + 1) * OUTPUT_SHAPE[1] * np.dtype(np.float16).itemsize
    if len(capture_raw) != expected_out_bytes:
        raise EvaluationError(f"board output byte size {len(capture_raw)}; expected {expected_out_bytes}")
    board_input_hashes = _run(base + [f"cat {qjob}/inputs.sha256"], timeout=30).stdout.decode().splitlines()
    expected_input_hashes = [str(r["input_fp16_sha256"]) for r in panel["samples"]]
    if board_input_hashes != expected_input_hashes + [expected_input_hashes[0]]:
        raise EvaluationError("board per-frame input hash/order receipt mismatch")
    board_output_hashes = _run(base + [f"cat {qjob}/outputs.sha256"], timeout=30).stdout.decode().splitlines()
    chunk_bytes = OUTPUT_SHAPE[1] * np.dtype(np.float16).itemsize
    actual_output_hashes = [hashlib.sha256(capture_raw[i * chunk_bytes:(i + 1) * chunk_bytes]).hexdigest()
                            for i in range(SAMPLE_COUNT + 1)]
    if board_output_hashes != actual_output_hashes:
        raise EvaluationError("board output hash receipt does not match readback bytes/order")
    all_outputs = np.frombuffer(capture_raw, dtype=np.float16).reshape(SAMPLE_COUNT + 1, 1000)
    if not np.isfinite(all_outputs).all():
        raise EvaluationError("board output contains non-finite FP16 values")
    if not np.array_equal(all_outputs[0], all_outputs[-1]):
        raise EvaluationError("board repeated readback output differs for sample 0")
    board_outputs = all_outputs[:SAMPLE_COUNT].astype(np.float32)

    fps_rows = []
    for parallel in PARALLELISM:
        for trial in range(1, TRIALS + 1):
            name = f"fps-p{parallel}-{trial}.json"
            remote_path = f"{job}/{name}"
            raw = _run(base + [f"cat {shlex.quote(remote_path)}"], timeout=60).stdout
            try:
                result = json.loads(raw.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise EvaluationError(f"invalid sampbench JSON for p{parallel} trial {trial}: {exc}") from exc
            model = _validate_bench_json(result, parallel)
            fps_rows.append({"parallel": parallel, "trial": trial, "device_fps": model["device_fps"],
                             "wall_fps": model["wall_fps"], "execution_count": model["execution_count"],
                             "elapsed_us": model["elapsed_us"], "result": result})
            (output_dir / name).write_bytes(raw)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("outputs.f16", "inputs.sha256", "outputs.sha256", "logs/0.log", "logs/100.log"):
        raw = _run(base + [f"cat {shlex.quote(job + '/' + name)}"], timeout=60).stdout
        (output_dir / name.replace("/", ".")).write_bytes(raw)
    return board_outputs, fps_rows, {"job_dir": job, "target": target, "package_sha256_board": package_hash}


def _validate_bench_json(result: Any, expected_parallel: int) -> dict[str, Any]:
    if not isinstance(result, dict) or not isinstance(result.get("models"), list) or len(result["models"]) != 1:
        raise EvaluationError("sampbench JSON must contain exactly one model")
    model = result["models"][0]
    config = model.get("config", {})
    performance = model.get("performance", {})
    system = result.get("summary", {})
    if model.get("exit_code") != 0 or model.get("error") is not None:
        raise EvaluationError(f"sampbench runtime failed: {model.get('error') or model.get('exit_code')}")
    if config.get("loop_count") != MEASURED_FRAMES or config.get("parallel") != expected_parallel:
        raise EvaluationError("sampbench JSON loop_count/parallel does not match requested benchmark")
    if config.get("warmup") is not True:
        raise EvaluationError("sampbench benchmark did not enable warmup")
    engines = performance.get("engines")
    if not isinstance(engines, list) or not engines:
        raise EvaluationError("sampbench JSON is missing per-engine performance")
    execution_count = sum(int(engine.get("execution_count", 0)) for engine in engines if isinstance(engine, dict))
    elapsed_us = float(performance.get("elapsed_us", 0))
    device_fps = float(performance.get("fps", 0))
    wall_fps = float(performance.get("wall_fps", system.get("system_fps", 0)))
    successful = system.get("successful_frames")
    if execution_count != MEASURED_FRAMES or successful != MEASURED_FRAMES:
        raise EvaluationError(f"sampbench did not measure {MEASURED_FRAMES} successful frames")
    if elapsed_us <= 0 or not math.isfinite(device_fps) or device_fps <= 0 or not math.isfinite(wall_fps) or wall_fps <= 0:
        raise EvaluationError("sampbench JSON contains invalid timing/FPS values")
    return {"device_fps": device_fps, "wall_fps": wall_fps,
            "execution_count": execution_count, "elapsed_us": elapsed_us}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, type=Path, help="direct FP32 ONNX model")
    parser.add_argument("--package", required=True, type=Path, help="compiled board .tgz")
    parser.add_argument("--model-info", required=True, type=Path, help="compiler model_info.json")
    parser.add_argument("--inputs", required=True, type=Path, help="100 concatenated FP16 NCHW inputs")
    parser.add_argument("--panel", required=True, type=Path, help="input manifest with hashes/order")
    parser.add_argument("--output", required=True, type=Path, help="new local output directory")
    parser.add_argument("--ssh-target", required=True, help="existing SSH host alias")
    parser.add_argument("--ssh-socket", required=True, type=Path, help="existing authenticated ControlMaster socket")
    parser.add_argument("--known-hosts", type=Path, default=Path.home() / ".ssh/known_hosts",
                        help="strict SSH host-key database (default: ~/.ssh/known_hosts)")
    parser.add_argument("--sampbench", required=True, help="absolute board path to bsnn-sampbench")
    parser.add_argument("--reference", type=Path, help="optional precomputed float reference .npy")
    parser.add_argument("--reference-receipt", type=Path,
                        help="required provenance JSON when --reference is used")
    parser.add_argument("--skip-board", action="store_true", help="offline validation/scoring only (requires board outputs)")
    parser.add_argument("--board-outputs", type=Path, help="raw board outputs .f16 for offline scoring")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        for path, label in ((args.onnx, "ONNX"), (args.package, "package"), (args.model_info, "model-info"),
                            (args.inputs, "inputs"), (args.panel, "panel")):
            if not path.is_file():
                raise EvaluationError(f"{label} file does not exist: {path}")
        model_info = validate_model_info(args.model_info)
        package_hash, _package_metadata = validate_package(args.package)
        panel, sample_names = validate_panel(args.panel, args.inputs)
        onnx_hash = sha256_file(args.onnx)
        input_hash = panel["inputs_sha256"]
        args.output.mkdir(parents=True, exist_ok=False)

        if args.reference:
            if not args.reference_receipt:
                raise EvaluationError("--reference requires --reference-receipt with ONNX/input hashes")
            reference = load_reference(args.reference, args.reference_receipt, onnx_hash, input_hash)
            np.save(args.output / "reference.npy", reference, allow_pickle=False)
        else:
            reference = run_onnx_reference(args.onnx, args.inputs, args.output / "reference.npy")
            receipt = make_reference_receipt(args.output / "reference.npy", onnx_hash, input_hash)
            (args.output / "reference.receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        board_meta: dict[str, Any] = {"runtime_status": "NOT_RUN"}
        if args.skip_board:
            if not args.board_outputs:
                raise EvaluationError("--skip-board requires --board-outputs")
            raw = args.board_outputs.read_bytes()
            needed = SAMPLE_COUNT * OUTPUT_SHAPE[1] * np.dtype(np.float16).itemsize
            if len(raw) != needed:
                raise EvaluationError(f"board output byte size {len(raw)}; expected {needed}")
            board_outputs = np.frombuffer(raw, dtype=np.float16).reshape(SAMPLE_COUNT, 1000).astype(np.float32)
        else:
            try:
                board_outputs, fps_rows, board_meta = ssh_stage_and_run(
                    target=args.ssh_target, socket=args.ssh_socket, known_hosts=args.known_hosts,
                    package_path=args.package, input_path=args.inputs, panel=panel,
                    sampbench=args.sampbench, output_dir=args.output)
            except EvaluationError as exc:
                runtime_failure = {
                    "schema_version": 1,
                    "artifact_sha256": {"onnx": onnx_hash, "package": package_hash, "inputs": input_hash,
                                        "model_info": sha256_file(args.model_info), "panel": sha256_file(args.panel)},
                    "board": {"runtime_status": "FAILED", "error": str(exc)},
                    "accuracy": None,
                    "quality": {"status": "NOT_EVALUATED", "reason": "board runtime/capture did not complete"},
                }
                (args.output / "report.json").write_text(
                    json.dumps(runtime_failure, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                print("runtime: FAILED", file=sys.stderr)
                print("quality: NOT_EVALUATED (no valid board outputs)", file=sys.stderr)
                print(f"report: {args.output / 'report.json'}", file=sys.stderr)
                return 3
            board_meta["runtime_status"] = "PASS"
            board_meta["fps_trials"] = fps_rows
        try:
            scored = score_outputs(reference, board_outputs, sample_names)
        except EvaluationError as exc:
            invalid_output = {
                "schema_version": 1,
                "artifact_sha256": {"onnx": onnx_hash, "package": package_hash, "inputs": input_hash,
                                    "model_info": sha256_file(args.model_info), "panel": sha256_file(args.panel)},
                "board": board_meta,
                "accuracy": None,
                "quality": {"status": "NOT_EVALUATED", "reason": f"invalid output for scoring: {exc}"},
            }
            (args.output / "report.json").write_text(
                json.dumps(invalid_output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"runtime: {board_meta['runtime_status']}")
            print("quality: NOT_EVALUATED (invalid output)", file=sys.stderr)
            print(f"report: {args.output / 'report.json'}", file=sys.stderr)
            return 1
        report = {
            "schema_version": 1,
            "artifact_sha256": {"onnx": onnx_hash, "package": package_hash, "inputs": input_hash,
                                "model_info": sha256_file(args.model_info), "panel": sha256_file(args.panel)},
            "model": {"name": model_info.get("model_name"), "input_shape": list(INPUT_SHAPE),
                      "input_dtype": "float16", "input_layout": "NCHW", "output_shape": list(OUTPUT_SHAPE)},
            "panel_samples": SAMPLE_COUNT,
            "board": board_meta,
            "accuracy": scored,
        }
        (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (args.output / "metrics.csv").open("w", encoding="utf-8") as stream:
            stream.write("sample,mae,cosine,relative_l2_percent\n")
            for row in scored["per_image"]:
                cosine = "" if row["cosine"] is None else f"{row['cosine']:.9g}"
                rel = "" if row["relative_l2_percent"] is None else f"{row['relative_l2_percent']:.9g}"
                stream.write(f"{json.dumps(row['sample'], ensure_ascii=False)},{row['mae']:.9g},{cosine},{rel}\n")
        print(f"runtime: {board_meta['runtime_status']}")
        rel_summary = scored["aggregates"]["relative_l2_percent"]
        p95_text = "undefined" if rel_summary["p95"] is None else f"{rel_summary['p95']:.4g}"
        max_text = "undefined" if rel_summary["max"] is None else f"{rel_summary['max']:.4g}"
        print(f"quality: {scored['quality']['status']} (relative L2 p95={p95_text}%, max={max_text}%)")
        print(f"report: {args.output / 'report.json'}")
        return 0 if scored["quality"]["status"] == "PASS" else 2
    except EvaluationError as exc:
        print(f"evaluation error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
