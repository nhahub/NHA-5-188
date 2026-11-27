import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from fall_detection.episodes import FallMonitor, Pose
from fall_detection.live_features import PoseWindows, tracked_row
from fall_detection.stage3 import Config, feature_columns, make_dataset


class LiveFeaturesTests(unittest.TestCase):
    def test_live_full_windows_match_offline_including_ground_runs_and_gaps(self):
        config = Config(fps=None)
        rows = []
        for frame in range(1, 127):
            if frame == 81:
                continue
            points = np.full((17, 2), (100.0, 100.0))
            points[[5, 6]] = (110, 100)
            points[[11, 12]] = (200, 101)
            box = (80, 90, 220, 130)
            if frame < 9 or frame >= 113:
                points[[5, 6]] = (110, 100)
                points[[11, 12]] = (110, 200)
                box = (80, 90, 140, 250)
            confidence = np.ones(17)
            if frame == 67:
                confidence[[5, 6]] = 0.1
            rows.append(tracked_row(1, frame, frame / 30, (480, 640), box, points, confidence))

        offline = make_dataset(pd.DataFrame(rows), config)["windows"]
        expected = offline.loc[~offline.is_partial_window, feature_columns()]
        live = PoseWindows(config)
        windows = [result for row in rows if (result := live.add(row)) is not None]
        self.assertGreater(len(windows), 3)
        self.assertTrue((expected.ground_run_end_s > 1).any())
        np.testing.assert_allclose(pd.DataFrame(windows, dtype=float), expected, equal_nan=True)

    def test_order_matches_stage3_allowlist(self):
        path = Path(__file__).resolve().parents[1] / "data" / "stage3" / "feature_columns 2.json"
        self.assertEqual(feature_columns(), json.loads(path.read_text(encoding="utf-8-sig")))

    def test_model_signal_latches_until_recovery(self):
        monitor = FallMonitor()
        horizontal = Pose(0.70, 75, 1.8, 0.15)
        upright = Pose(0.45, 10, 0.4, 0.35)
        self.assertEqual(monitor.update(0, {1: horizontal}, {1}), [1])
        self.assertEqual(monitor.update(0.1, {1: horizontal}, {1}), [])
        self.assertEqual(monitor.update(0.2, {1: horizontal}, set()), [])
        self.assertTrue(monitor.tracks[1].fallen)
        for i in range(3, 11):
            monitor.update(i / 10, {1: upright}, set())
        self.assertFalse(monitor.tracks[1].fallen)
        self.assertEqual(monitor.update(1.1, {1: horizontal}, {1}), [1])


if __name__ == "__main__":
    unittest.main()
