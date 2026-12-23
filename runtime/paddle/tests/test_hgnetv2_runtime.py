import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hgnetv2_runtime as runtime


class PreprocessTests(unittest.TestCase):
    def test_rgb_resize_crop_normalize_fp16_nchw(self):
        with tempfile.TemporaryDirectory() as temporary:
            image_path = Path(temporary) / "constant.png"
            Image.new("RGB", (400, 300), color=(255, 0, 128)).save(image_path)

            tensor = runtime.preprocess_image(image_path)

            self.assertEqual(tensor.shape, (1, 3, 224, 224))
            self.assertEqual(tensor.dtype, np.float16)
            self.assertTrue(tensor.flags.c_contiguous)
            expected = np.asarray(
                [(1.0 - 0.485) / 0.229,
                 (0.0 - 0.456) / 0.224,
                 (128.0 / 255.0 - 0.406) / 0.225], dtype=np.float16
            )
            np.testing.assert_array_equal(tensor[0, :, 100, 100], expected)

    def test_floor_ratio_resize_and_round_to_even_center_crop(self):
        # 408x300 becomes 315x232; left offset is round(91/2) == 46,
        # unlike floor division (45). This exercises the half-pixel tie.
        with tempfile.TemporaryDirectory() as temporary:
            image_path = Path(temporary) / "odd.png"
            pixels = np.random.default_rng(7).integers(0, 256, (300, 408, 3), dtype=np.uint8)
            Image.fromarray(pixels, mode="RGB").save(image_path)
            tensor = runtime.preprocess_image(image_path)

            resized = Image.fromarray(pixels, mode="RGB").resize((315, 232), resample=Image.Resampling.BICUBIC)
            expected_pixels = np.asarray(resized.crop((46, 4, 46 + 224, 4 + 224)), dtype=np.float32) / 255.0
            expected = ((expected_pixels - runtime.MEAN) / runtime.STD).transpose(2, 0, 1)[None].astype(np.float16)
            self.assertEqual(tensor.shape, (1, 3, 224, 224))
            np.testing.assert_array_equal(tensor, expected)

    def test_save_raw_fp16_and_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            image_path = Path(temporary) / "image.png"
            output_path = Path(temporary) / "nested" / "input.bin"
            Image.new("RGB", (232, 232), color=(9, 8, 7)).save(image_path)

            metadata = runtime.save_input_tensor(image_path, output_path)

            self.assertEqual(metadata["bytes"], 1 * 3 * 224 * 224 * 2)
            self.assertEqual(metadata["dtype"], "float16")
            self.assertEqual(metadata["layout"], "NCHW")
            self.assertEqual(len(metadata["sha256"]), 64)
            self.assertEqual(output_path.stat().st_size, metadata["bytes"])
            expected = runtime.preprocess_image(image_path)
            np.testing.assert_array_equal(np.fromfile(output_path, dtype=np.float16).reshape(expected.shape), expected)


class PostprocessTests(unittest.TestCase):
    def test_topk_and_softmax_probabilities(self):
        logits = np.zeros((1, runtime.NUM_CLASSES), dtype=np.float16)
        logits[0, 9] = 8
        logits[0, 2] = 4
        result = runtime.decode_logits(logits, top_k=2)
        self.assertEqual([item["class_index"] for item in result["top_k"]], [9, 2])
        self.assertGreater(result["top_k"][0]["probability"], result["top_k"][1]["probability"])

        all_classes = runtime.decode_logits(np.zeros(runtime.NUM_CLASSES, dtype=np.float32), top_k=runtime.NUM_CLASSES)
        self.assertEqual(all_classes["top_k"][0]["class_index"], 0)
        self.assertAlmostEqual(sum(item["probability"] for item in all_classes["top_k"]), 1.0, places=6)

    def test_rejects_wrong_shape_nonfinite_and_bad_topk(self):
        with self.assertRaises(ValueError):
            runtime.decode_logits(np.zeros(999, dtype=np.float32))
        bad = np.zeros(runtime.NUM_CLASSES, dtype=np.float32)
        bad[3] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            runtime.decode_logits(bad)
        with self.assertRaises(ValueError):
            runtime.decode_logits(np.zeros(runtime.NUM_CLASSES, dtype=np.float32), top_k=0)

    def test_reads_npy_and_headerless_fp16(self):
        with tempfile.TemporaryDirectory() as temporary:
            npy_path = Path(temporary) / "logits.npy"
            raw_path = Path(temporary) / "logits.bin"
            logits = np.arange(runtime.NUM_CLASSES, dtype=np.float16)
            np.save(npy_path, logits.reshape(1, -1))
            logits.tofile(raw_path)
            np.testing.assert_array_equal(runtime.read_logits(npy_path), logits.astype(np.float32))
            np.testing.assert_array_equal(runtime.read_logits(raw_path), logits.astype(np.float32))

            raw_path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "expected"):
                runtime.read_logits(raw_path)


class ImageInferenceWrapperTests(unittest.TestCase):
    def test_prepared_input_wrapper_with_synthetic_sampbench(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_dir = root / "model"
            input_dir = root / "custom_input"
            output_dir = root / "capture"
            model_dir.mkdir()
            input_dir.mkdir()
            (model_dir / "metadata.bin").write_bytes(b"metadata")
            (input_dir / "linear_in_tid0.bin").write_bytes(bytes(301056))

            fake_tool = root / "fake_sampbench"
            fake_tool.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "required = ['-m', sys.argv[2], '-l', '2', '-p', '1', '--skip-warmup', '--inp', sys.argv[9], '--out', sys.argv[11], '--save-output']\n"
                "if args != required: raise SystemExit('unexpected samplebench arguments: ' + repr(args))\n"
                "out = Path(args[args.index('--out') + 1])\n"
                "out.mkdir(parents=True, exist_ok=True)\n"
                "payload = bytes([37]) * 2000\n"
                "(out / 'linear_out_tid0.brd_infer.bin').write_bytes(payload)\n"
                "(out / 'linear_out_tid0.brd_infer.raw.bin').write_bytes(payload)\n"
                "import os\n"
                "if os.environ.get('FAKE_BUSINESS_SUCCESS'): print('business success!')\n"
            )
            fake_tool.chmod(0o755)

            result = subprocess.run(
                ["bash", str(Path(__file__).resolve().parents[1] / "run_image_infer.sh"),
                 str(model_dir), str(input_dir), str(output_dir), "2", "1", str(fake_tool)],
                check=False, capture_output=True, text=True,
                env={**os.environ, "FAKE_BUSINESS_SUCCESS": "1"},
            )

            self.assertEqual(result.returncode, 0, msg=result.stderr + result.stdout)
            infer = output_dir / "linear_out_tid0.brd_infer.bin"
            raw = output_dir / "linear_out_tid0.brd_infer.raw.bin"
            self.assertEqual(infer.stat().st_size, 2000)
            self.assertEqual(infer.read_bytes(), raw.read_bytes())
            self.assertIn("PASS", result.stdout)

            no_marker_output = root / "capture-no-marker"
            no_marker_result = subprocess.run(
                ["bash", str(Path(__file__).resolve().parents[1] / "run_image_infer.sh"),
                 str(model_dir), str(input_dir), str(no_marker_output), "2", "1", str(fake_tool)],
                check=False, capture_output=True, text=True,
                env={key: value for key, value in os.environ.items() if key != "FAKE_BUSINESS_SUCCESS"},
            )
            self.assertEqual(no_marker_result.returncode, 1)
            self.assertIn("did not report business success!", no_marker_result.stderr)


class SampbenchTests(unittest.TestCase):
    def test_builds_known_board_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary) / "b0"
            model_dir.mkdir()
            (model_dir / "metadata.bin").write_bytes(b"metadata")
            completed = type("Completed", (), {"returncode": 0})()
            with patch.object(runtime.subprocess, "run", return_value=completed) as run:
                status = runtime.run_sampbench(model_dir, "/userdata/bsnn/app/bsnn-sampbench", 3, 1)
            self.assertEqual(status, 0)
            run.assert_called_once_with([
                "/userdata/bsnn/app/bsnn-sampbench", "-m", str(model_dir / "metadata.bin"),
                "-l", "3", "-p", "1",
            ], check=False)

    def test_missing_model_metadata_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileNotFoundError):
                runtime.run_sampbench(temporary, "bsnn-sampbench")


if __name__ == "__main__":
    unittest.main()
