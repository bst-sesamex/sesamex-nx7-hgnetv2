import hashlib
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import evaluate


class EvaluatorValidationTests(unittest.TestCase):
    def test_direct_reference_rejects_fp16_io(self):
        inp = SimpleNamespace(shape=evaluate.INPUT_SHAPE, type="tensor(float)")
        out = SimpleNamespace(shape=evaluate.OUTPUT_SHAPE, type="tensor(float)")
        session = SimpleNamespace(get_inputs=lambda: [inp], get_outputs=lambda: [out])
        self.assertEqual(evaluate.validate_onnx(session), (inp, out))
        for tensor in (inp, out):
            tensor.type = "tensor(float16)"
            with self.assertRaisesRegex(evaluate.EvaluationError, "must be FP32"):
                evaluate.validate_onnx(session)
            tensor.type = "tensor(float)"

    def test_model_info_contract_accepts_compiler_fp16_nchw(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_info.json"
            path.write_text(json.dumps({
                "model_name": "arbitrary-stem",
                "input_tensors": [{"dims": [1, 3, 224, 224], "data_type": "DT_FP16", "data_order": "NCHW"}],
                "output_tensors": [{"dims": [1, 1000], "data_type": "DT_FP16", "data_order": "NCHW"}],
            }))
            self.assertEqual(evaluate.validate_model_info(path)["model_name"], "arbitrary-stem")

    def test_model_info_rejects_wrong_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_info.json"
            path.write_text(json.dumps({
                "input_tensors": [{"dims": [1, 3, 224, 223], "data_type": "DT_FP16", "data_order": "NCHW"}],
                "output_tensors": [{"dims": [1, 1000], "data_type": "DT_FP16", "data_order": "NCHW"}],
            }))
            with self.assertRaises(evaluate.EvaluationError):
                evaluate.validate_model_info(path)

    def test_package_accepts_noncanonical_top_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.tgz"
            with tarfile.open(path, "w:gz") as archive:
                metadata = Path(directory) / "metadata.bin"
                metadata.write_bytes(b"compiled-metadata")
                info = tarfile.TarInfo("custom_safe_stem/metadata.bin")
                info.size = metadata.stat().st_size
                with metadata.open("rb") as stream:
                    archive.addfile(info, stream)
            digest, metadata_rel = evaluate.validate_package(path)
            self.assertEqual(metadata_rel, "custom_safe_stem/metadata.bin")
            self.assertEqual(digest, evaluate.sha256_file(path))

    def test_package_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.tgz"
            with tarfile.open(path, "w:gz") as archive:
                info = tarfile.TarInfo("../escape")
                info.size = 1
                import io
                archive.addfile(info, io.BytesIO(b"x"))
            with self.assertRaises(evaluate.EvaluationError):
                evaluate.validate_package(path)

    def test_panel_checks_global_and_per_input_hashes_in_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chunk_size = int(np.prod(evaluate.INPUT_SHAPE)) * 2
            inputs = np.arange(evaluate.SAMPLE_COUNT * 12, dtype=np.float16).tobytes()
            inputs += bytes(evaluate.SAMPLE_COUNT * chunk_size - len(inputs))
            input_path = root / "inputs.f16"
            input_path.write_bytes(inputs)
            records = []
            for index in range(evaluate.SAMPLE_COUNT):
                block = inputs[index * chunk_size:(index + 1) * chunk_size]
                records.append({"sample": f"sample-{index}", "input_fp16_sha256": hashlib.sha256(block).hexdigest()})
            panel_path = root / "panel.json"
            panel_path.write_text(json.dumps({"inputs_sha256": hashlib.sha256(inputs).hexdigest(), "samples": records}))
            _, names = evaluate.validate_panel(panel_path, input_path)
            self.assertEqual(names[0], "sample-0")
            self.assertEqual(names[-1], "sample-99")
            # Same overall bytes, wrong manifest order/hash assignment must fail.
            records[0], records[1] = records[1], records[0]
            panel_path.write_text(json.dumps({"inputs_sha256": hashlib.sha256(inputs).hexdigest(), "samples": records}))
            with self.assertRaises(evaluate.EvaluationError):
                evaluate.validate_panel(panel_path, input_path)

    def test_relative_l2_quality_threshold_and_per_sample_metrics(self):
        reference = np.ones((100, 1000), dtype=np.float32)
        board = reference * np.float32(1.002)
        result = evaluate.score_outputs(reference, board, [f"i-{i}" for i in range(100)])
        self.assertEqual(result["quality"]["status"], "PASS")
        self.assertAlmostEqual(result["aggregates"]["relative_l2_percent"]["p95"], 0.2, places=4)
        self.assertEqual(result["per_image"][17]["sample"], "i-17")
        self.assertEqual(len(result["per_image"]), 100)
        bad = reference * np.float32(1.04)
        failed = evaluate.score_outputs(reference, bad, [f"i-{i}" for i in range(100)])
        self.assertEqual(failed["quality"]["status"], "FAIL")
        self.assertGreater(failed["aggregates"]["relative_l2_percent"]["max"], 3)

    def test_zero_reference_is_quality_failure_not_non_json_number(self):
        reference = np.ones((100, 1000), dtype=np.float32)
        reference[0] = 0
        board = reference.copy()
        board[0, 0] = 1
        result = evaluate.score_outputs(reference, board, [f"i-{i}" for i in range(100)])
        self.assertIsNone(result["per_image"][0]["relative_l2_percent"])
        self.assertEqual(result["quality"]["status"], "FAIL")
        json.dumps(result, allow_nan=False)

    def test_sampbench_measurement_is_independent_and_strict(self):
        result = {
            "models": [{
                "exit_code": 0, "error": None,
                "config": {"loop_count": 500, "parallel": 4, "warmup": True},
                "performance": {"fps": 900.0, "wall_fps": 850.0, "elapsed_us": 555555,
                                "engines": [{"execution_count": 500}]},
            }],
            "summary": {"successful_frames": 500},
        }
        validated = evaluate._validate_bench_json(result, 4)
        self.assertEqual(validated["device_fps"], 900.0)
        self.assertEqual(validated["wall_fps"], 850.0)
        result["summary"]["successful_frames"] = 499
        with self.assertRaises(evaluate.EvaluationError):
            evaluate._validate_bench_json(result, 4)

    def test_reference_receipt_is_bound_to_onnx_and_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference_path = root / "reference.npy"
            values = np.zeros((100, 1000), dtype=np.float32)
            np.save(reference_path, values, allow_pickle=False)
            onnx_hash, input_hash = "a" * 64, "b" * 64
            receipt = evaluate.make_reference_receipt(reference_path, onnx_hash, input_hash)
            receipt_path = root / "reference.receipt.json"
            receipt_path.write_text(json.dumps(receipt))
            loaded = evaluate.load_reference(reference_path, receipt_path, onnx_hash, input_hash)
            self.assertEqual(loaded.shape, (100, 1000))
            with self.assertRaises(evaluate.EvaluationError):
                evaluate.load_reference(reference_path, receipt_path, "c" * 64, input_hash)


if __name__ == "__main__":
    unittest.main()
