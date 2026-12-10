import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from utils.file_handling import digest, load_frozen_predictions, read_json, write_json


def write_fixture(folder):
    """Generate a short colour-field AVI and a separate contact waveform."""
    video = folder / "synthetic.avi"
    fps = 25
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (96, 64))
    if not writer.isOpened():
        raise RuntimeError("Synthetic fixture writer could not open MJPG")
    colour = np.array([[168,113,85], [159,107,81], [73,107,145], [106,149,86],
                       [78,139,143], [156,82,69], [149,143,72], [112,81,147]], dtype=float)
    try:
        for i in range(540):
            pulse = np.sin(2 * np.pi * 1.5 * i / fps)
            rgb = colour + pulse * np.array([3., 13., -8.])
            pixels = np.broadcast_to(rgb.reshape(2, 1, 4, 1, 3), (2, 32, 4, 24, 3)).reshape(64, 96, 3)
            writer.write(np.ascontiguousarray(np.rint(pixels[:, :, ::-1]), dtype=np.uint8))
    finally:
        writer.release()
    t = np.arange(550) / fps
    ref = folder / "synthetic_reference.txt"
    ref.write_text("\n".join(" ".join(map(repr, map(float, row))) for row in
                              (np.sin(2*np.pi*1.5*t), np.full(len(t), 90.), t)), encoding="utf-8")
    return video, ref


class CLITests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Video decoder is Windows Media Foundation")
    def test_isolated_demo_visuals_and_reference_boundary(self):
        with tempfile.TemporaryDirectory(prefix="rppg_test_") as tmp:
            sandbox = Path(tmp)
            package = sandbox / "standalone"
            package.mkdir()
            source = Path(__file__).resolve().parents[1]
            for name in ("main.py", "config.py"):
                shutil.copy2(source / name, package / name)
            for name in ("pipeline", "utils"):
                shutil.copytree(source / name, package / name, ignore=shutil.ignore_patterns("__pycache__"))
            env = os.environ | {"MPLCONFIGDIR": str(sandbox / "matplotlib"), "OPENBLAS_NUM_THREADS": "1"}
            video, ref = write_fixture(sandbox)
            run = sandbox / "prediction"

            def invoke(*args):
                return subprocess.run([sys.executable, "-B", "-E", str(package / "main.py"), *map(str, args)],
                                      cwd=sandbox, env=env, capture_output=True, text=True, timeout=120)

            result = invoke("--video", video, "--output", run, "--save-visuals")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn("Warning", result.stderr)
            self.assertIn("[9/9]", result.stdout)
            self.assertFalse((run / "stage10_evaluation").exists())
            overlays = {
                "stage01_video_extraction/original_frame.png", "stage02_superpixel_segmentation/segmentation.png",
                "stage03_rgb_extraction/mean_superpixel_colours.png", "stage04_colour_grouping/soft_membership_heatmaps.png",
                "stage05_temporal_signals/all_group_rgb.png", "stage06_pos_signal_extraction/pos_block.png",
                "stage07_frequency_analysis/frequency_spectra.png", "stage08_spectral_aggregation/spectral_aggregation.png",
                "stage09_heart_rate_estimation/heart_rate.png", "complete_pipeline/complete_pipeline_visual.png"}
            for name in overlays:
                self.assertGreater((run / name).stat().st_size, 256, name)
            self.assertGreater((run / "complete_pipeline/methodology_flowchart.svg").stat().st_size, 256)
            prediction_file = run / "stage09_heart_rate_estimation" / "predictions.csv"
            receipt_path = Path("complete_pipeline/prediction_receipt.json")
            receipt = read_json(run / receipt_path)
            self.assertEqual(receipt["sha256"][prediction_file.relative_to(run).as_posix()], digest(prediction_file))
            with prediction_file.open(newline="", encoding="utf-8") as stream:
                predictions = list(csv.DictReader(stream))
            self.assertEqual(len(predictions), 2)
            with (run / "stage03_rgb_extraction/superpixel_rgb.csv").open(newline="", encoding="utf-8") as stream:
                self.assertEqual(max(int(row["frame"]) for row in csv.DictReader(stream)), 539)
            with (run / "stage04_colour_grouping/superpixel_membership.csv").open(newline="", encoding="utf-8") as stream:
                self.assertEqual(max(int(row["frame"]) for row in csv.DictReader(stream)), 539)
            self.assertAlmostEqual(float(predictions[0]["predicted_bpm"]), 90., delta=3.)
            rerun = invoke("--video", video, "--output", run)
            self.assertNotEqual(rerun.returncode, 0)
            self.assertIn("Output already exists", rerun.stderr)
            rejected = invoke("--video", video, "--reference", ref)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Use evaluate", rejected.stderr)
            eval_run = invoke("evaluate", "--predictions", run, "--reference", ref, "--save-visuals")
            self.assertEqual(eval_run.returncode, 0, eval_run.stdout + eval_run.stderr)
            evaluation_dir = run / "stage10_evaluation"
            self.assertGreater((evaluation_dir / "evaluation.png").stat().st_size, 256)
            evaluation_receipt = read_json(evaluation_dir / "evaluation_receipt.json")
            self.assertEqual(evaluation_receipt["prediction_receipt_sha256"], digest(run / receipt_path))
            with (evaluation_dir / "evaluation_metrics.csv").open(newline="", encoding="utf-8") as stream:
                primary = next(csv.DictReader(stream))
            self.assertEqual(primary["jointly_supported"], "1")
            self.assertEqual(primary["within_5_bpm"], "1")
            legacy_run = sandbox / "legacy_prediction"
            legacy_checksums = {}
            for path, checksum in receipt["sha256"].items():
                legacy_path = path.replace("stage09_", "stage9_", 1)
                destination = legacy_run / legacy_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(run / path, destination)
                legacy_checksums[legacy_path] = checksum
            write_json(legacy_run / receipt_path, receipt | {"sha256": legacy_checksums})
            self.assertEqual(load_frozen_predictions(legacy_run), load_frozen_predictions(run))
            with prediction_file.open("a", encoding="utf-8") as stream:
                stream.write("tampered")
            corrupted = invoke("evaluate", "--predictions", run, "--reference", sandbox / "absent.txt",
                               "--output", sandbox / "invalid")
            self.assertNotEqual(corrupted.returncode, 0)
            self.assertIn("Prediction receipt failed integrity validation", corrupted.stderr)
            self.assertFalse((sandbox / "invalid").exists())
