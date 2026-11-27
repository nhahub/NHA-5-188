"""Flag rapid drops for human review in recorded video."""

from collections import deque
from dataclasses import dataclass, field

from .episodes import Pose


@dataclass
class DropReview:
    upright: deque[tuple[float, Pose]] = field(default_factory=deque)
    candidate_since: float | None = None
    overhead_since: float | None = None
    last_pose_at: float | None = None
    last_drop_at: float | None = None
    flagged: bool = False

    def observe(self, time: float, pose: Pose | None) -> bool:
        if pose is None:
            return False
        if self.last_pose_at is not None and time - self.last_pose_at > 0.15:
            self.upright.clear()
            self.candidate_since = None
            self.overhead_since = None
            self.last_drop_at = None
        self.last_pose_at = time
        while self.upright and time - self.upright[0][0] > 1.5:
            self.upright.popleft()
        if self.flagged:
            return False

        compact_drop = any(
            time - observed_at <= 1.0
            and pose.hip_y - previous.hip_y >= 0.28 * previous.box_height
            and pose.box_height <= 0.60 * previous.box_height
            for observed_at, previous in self.upright
        )
        drops_out_of_frame = pose.hip_y >= 0.85 and any(
            time - observed_at <= 0.65
            and previous.box_height >= 0.72
            and pose.hip_y - previous.hip_y >= 0.34 * previous.box_height
            for observed_at, previous in self.upright
        )
        foreshortened_drop = any(
            self.upper_body_dropped(pose, previous)
            and pose.hip_y - previous.hip_y >= 0.15 * previous.box_height
            and pose.box_height <= 0.65 * previous.box_height
            and pose.box_ratio >= 1.25 * previous.box_ratio
            for _, previous in self.upright
        )
        if compact_drop or drops_out_of_frame or foreshortened_drop:
            self.last_drop_at = time
        if pose.upright:
            self.upright.append((time, pose))
        if not foreshortened_drop:
            self.overhead_since = None
        elif self.overhead_since is None:
            self.overhead_since = time
        elif time - self.overhead_since >= 0.25:
            self.flagged = True
            return True
        if not (compact_drop or drops_out_of_frame):
            self.candidate_since = None
            return False
        if self.candidate_since is None:
            self.candidate_since = time
        if time - self.candidate_since < 0.15:
            return False
        self.flagged = True
        return True

    @staticmethod
    def upper_body_dropped(pose: Pose, previous: Pose) -> bool:
        min_drop = 0.35 * previous.box_height
        return (
            pose.head_y is not None and previous.head_y is not None
            and pose.head_y - previous.head_y >= min_drop
        ) or (
            pose.box_top_y is not None and previous.box_top_y is not None
            and pose.box_top_y - previous.box_top_y >= min_drop
        )

    def confirm_posture(self, time: float, fallen_posture: bool) -> bool:
        """Use the independent posture score only after a recent tracked descent."""
        if self.flagged or not fallen_posture or self.last_drop_at is None:
            return False
        if time - self.last_drop_at > 3:
            return False
        self.flagged = True
        return True
