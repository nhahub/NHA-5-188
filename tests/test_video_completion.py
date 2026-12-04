import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend.main import model_directory
from fall_detection.video import process


class VideoCompletionTests(unittest.TestCase):
    def run_clip(self, decoded, reported):
        class Capture:
            remaining = decoded
            released = False

            def isOpened(self):
                return True

            def get(self, prop):
                return 30 if prop == 1 else reported

            def read(self):
                self.remaining -= 1
                return (self.remaining >= 0, None)

            def release(self):
                self.released = True

        capture = Capture()
        cv2 = SimpleNamespace(VideoCapture=lambda _: capture, CAP_PROP_FPS=1, CAP_PROP_FRAME_COUNT=2)
        result = SimpleNamespace(boxes=SimpleNamespace(id=None), keypoints=None)
        model = SimpleNamespace(task="pose", track=lambda *a, **kw: [result])
        report = {"frames": 0, "frames_with_pose": 0, "events": []}
        try:
            with patch.dict("sys.modules", {"cv2": cv2, "ultralytics": SimpleNamespace(YOLO=lambda _: model)}):
                process("clip.mp4", "unused.pt", None, False, {}, "", report)
            return report
        finally:
            self.assertTrue(capture.released)

    def test_small_shortfall_returns_results_and_warning(self):
        report = self.run_clip(498, 500)
        self.assertEqual(report["frames"], 498)
        self.assertEqual(report["reported_frames"], 500)
        self.assertIn("2 missing", report["warnings"][0])
        self.assertTrue(report["frame_count_mismatch"])

    def test_complete_clip_has_no_warning(self):
        report = self.run_clip(500, 500)
        self.assertNotIn("warnings", report)
        self.assertFalse(report["frame_count_mismatch"])

    def test_truncation_is_not_hidden(self):
        for decoded, reported in [(490, 500), (98, 100), (996, 1000), (0, 500)]:
            with self.subTest(decoded=decoded, reported=reported), self.assertRaises(OSError):
                self.run_clip(decoded, reported)

    def test_missing_metadata_does_not_reject_readable_clip(self):
        self.assertEqual(self.run_clip(10, 0)["frames"], 10)


class ModelLocationTests(unittest.TestCase):
    def test_explicit_then_training_then_saved_package(self):
        with tempfile.TemporaryDirectory() as directory:
            trained = Path(directory) / "stage4"
            saved = Path(directory) / "saved"
            with patch("backend.main.DEFAULT_MODEL_DIR", trained), patch("backend.main.SAVED_MODEL_DIR", saved), patch.dict(os.environ, {}, clear=True):
                self.assertEqual(model_directory(), saved)
                trained.mkdir()
                self.assertEqual(model_directory(), trained)
                with patch.dict(os.environ, {"FALL_MODEL_DIR": "explicit-package"}):
                    self.assertEqual(model_directory(), Path("explicit-package"))


if __name__ == "__main__":
    unittest.main()
