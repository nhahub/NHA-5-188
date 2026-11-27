import unittest

import numpy as np

from fall_detection.episodes import FallMonitor, Pose


class FallMonitorTests(unittest.TestCase):
    def setUp(self):
        self.monitor = FallMonitor()
        self.upright = Pose(0.45, 10, 0.4, 0.4)
        self.lying = Pose(0.72, 75, 1.8, 0.1)

    def feed(self, start, stop, pose, person=1):
        events = []
        for tick in range(start, stop):
            events.extend(self.monitor.update(tick / 10, {person: pose}))
        return events

    def test_episode_persists_until_recovery_and_rearms(self):
        self.assertEqual(self.feed(0, 10, self.upright), [])
        self.assertEqual(self.feed(10, 30, self.lying), [1])
        self.assertTrue(self.monitor.tracks[1].fallen)
        self.assertEqual(self.feed(30, 40, self.upright), [])
        self.assertFalse(self.monitor.tracks[1].fallen)
        self.assertEqual(self.feed(40, 60, self.lying), [1])

    def test_later_track_cannot_inherit_upright_history(self):
        self.feed(0, 10, self.upright)
        self.assertEqual(self.feed(10, 40, self.lying, person=2), [])
        self.assertNotIn(1, self.monitor.tracks)

    def test_steady_activity_and_existing_lying_pose_do_not_emit(self):
        self.assertEqual(self.feed(0, 40, self.lying), [])
        self.assertEqual(self.feed(40, 80, self.upright), [])

    def test_slow_transition_outlives_the_upright_window(self):
        self.feed(0, 10, self.upright)
        self.feed(10, 25, Pose(0.55, 45, 0.8, 0.26))
        self.assertEqual(self.feed(25, 45, self.lying), [])

    def test_hybrid_can_trigger_when_the_classifier_is_negative(self):
        events = []
        for index in range(25):
            pose = self.upright if index < 10 else self.lying
            events.extend(self.monitor.update(index / 10, {1: pose}, set(), hybrid=True))
        self.assertEqual(events, [1])

    def test_missing_pose_interrupts_candidate(self):
        self.feed(0, 10, self.upright)
        self.feed(10, 12, self.lying)
        self.feed(12, 35, None)
        self.assertEqual(self.feed(35, 50, self.lying), [])

    def test_small_person_uses_drop_relative_to_standing_height(self):
        self.feed(0, 10, Pose(0.60, 10, 0.4, 0.12))
        self.assertEqual(self.feed(10, 25, Pose(0.65, 75, 1.8, 0.09)), [1])

    def test_vertical_collapse_detects_fall_at_shallow_camera_angle(self):
        self.feed(0, 10, Pose(0.60, 10, 0.4, 0.12))
        self.assertEqual(self.feed(10, 25, Pose(0.60, 75, 1.8, 0.04)), [1])

    def test_low_confidence_keypoints_are_rejected(self):
        points = np.zeros((17, 2))
        points[[5, 6]] = [10, 20]
        points[[11, 12]] = [10, 50]
        confidence = np.ones(17)
        pose = Pose.from_keypoints(points, confidence, (0, 0, 20, 60), 100)
        self.assertEqual(pose.hip_y, 0.50)
        self.assertTrue(pose.upright)
        confidence[11] = 0.1
        self.assertIsNone(Pose.from_keypoints(points, confidence, (0, 0, 20, 60), 100))


if __name__ == "__main__":
    unittest.main()
