import unittest

from fall_detection.episodes import Pose
from fall_detection.review import DropReview


class DropReviewTests(unittest.TestCase):
    def test_overhead_collapse_can_be_flagged_without_wide_box_or_horizontal_torso(self):
        review = DropReview()
        for time in (0, 0.1, 0.2):
            self.assertFalse(review.observe(time, Pose(0.52, 11, 0.34, 0.65, 0.22)))
        collapsed = Pose(0.65, 3, 0.49, 0.34, 0.56)
        for time in (0.3, 0.4, 0.5):
            self.assertFalse(review.observe(time, collapsed))
        self.assertTrue(review.observe(0.6, collapsed))

    def test_fallen_posture_requires_recent_motion(self):
        review = DropReview()
        self.assertFalse(review.confirm_posture(0, True))
        review.observe(0, Pose(0.52, 11, 0.34, 0.65, 0.22))
        review.observe(0.1, Pose(0.65, 3, 0.49, 0.34, 0.56))
        self.assertFalse(review.confirm_posture(0.1, False))
        self.assertTrue(review.confirm_posture(0.1, True))
        self.assertFalse(review.confirm_posture(0.2, True))

    def test_box_top_can_substitute_for_occluded_head_keypoints(self):
        review = DropReview()
        upright = Pose(0.53, 11, 0.34, 0.63, box_top_y=0.22)
        collapsed = Pose(0.65, 3, 0.49, 0.34, box_top_y=0.49)
        for time in (0, 0.1, 0.2):
            self.assertFalse(review.observe(time, upright))
        for time in (0.3, 0.4, 0.5):
            self.assertFalse(review.observe(time, collapsed))
        self.assertTrue(review.observe(0.6, collapsed))

    def test_compact_drop_can_be_flagged_without_horizontal_torso(self):
        review = DropReview()
        standing = Pose(0.33, 17, 0.6, 0.8)
        for time in (0, 0.1, 0.2):
            self.assertFalse(review.observe(time, standing))
        fallen = Pose(0.68, 12, 0.9, 0.35)
        self.assertFalse(review.observe(0.3, fallen))
        self.assertFalse(review.observe(0.4, fallen))
        self.assertTrue(review.observe(0.5, fallen))
        self.assertFalse(review.observe(0.6, fallen))

    def test_drop_out_of_lower_frame_can_be_flagged(self):
        review = DropReview()
        for time in (0, 0.1, 0.2):
            self.assertFalse(review.observe(time, Pose(0.54, 8, 0.3, 0.88)))
        for time in (0.3, 0.4):
            self.assertFalse(review.observe(time, Pose(0.9, 4, 0.34, 0.98)))
        self.assertTrue(review.observe(0.5, Pose(0.98, 3, 0.35, 0.90)))

    def test_a_track_gap_or_small_change_does_not_flag(self):
        review = DropReview()
        self.assertFalse(review.observe(0, Pose(0.4, 8, 0.45, 0.6)))
        self.assertFalse(review.observe(0.1, Pose(0.5, 16, 0.65, 0.43)))
        self.assertFalse(review.observe(0.4, Pose(0.75, 45, 0.8, 0.35)))
        self.assertFalse(review.observe(0.5, Pose(0.75, 45, 0.8, 0.35)))


if __name__ == "__main__":
    unittest.main()
