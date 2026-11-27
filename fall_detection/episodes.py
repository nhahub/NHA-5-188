"""Track fall episodes from time-stamped, normalized pose measurements."""

from collections import deque
from dataclasses import dataclass, field
from math import atan2, degrees


@dataclass(frozen=True)
class Pose:
    hip_y: float
    torso_angle: float
    box_ratio: float
    box_height: float
    head_y: float | None = None
    box_top_y: float | None = None

    @property
    def upright(self):
        return self.torso_angle <= 35 and self.box_ratio < 1

    @property
    def horizontal(self):
        return self.torso_angle >= 55 and self.box_ratio >= 1

    @classmethod
    def from_keypoints(cls, points, confidence, box, frame_height):
        required = (5, 6, 11, 12)  # COCO left/right shoulders and hips
        if any(not confidence[i] >= 0.40 for i in required):
            return None
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            return None
        shoulder = (points[5] + points[6]) / 2
        hip = (points[11] + points[12]) / 2
        dx, dy = hip - shoulder
        if abs(dx) + abs(dy) < 1:
            return None
        nose_y = float(points[0][1])
        head_y = nose_y / frame_height if confidence[0] >= 0.40 and 0 <= nose_y <= frame_height else None
        return cls(float(hip[1] / frame_height),
                   degrees(atan2(abs(dx), abs(dy))),
                   float((x2 - x1) / (y2 - y1)),
                   float((y2 - y1) / frame_height), head_y, float(y1 / frame_height))


@dataclass
class FallEpisode:
    recent_upright: deque[tuple[float, Pose]] = field(default_factory=deque)
    candidate_since: float | None = None
    recovery_since: float | None = None
    fallen: bool = False
    last_pose_at: float | None = None

    def observe(self, timestamp: float, pose: Pose | None, model_fall: bool | None = None) -> bool:
        """Return True once, when a new fall episode is confirmed."""
        if self.last_pose_at is not None and timestamp - self.last_pose_at > 0.35:
            self.recent_upright.clear()
            self.candidate_since = None
            self.recovery_since = None
        if pose is None:
            self.candidate_since = None
            self.recovery_since = None
            if model_fall and not self.fallen:
                self.fallen = True
                return True
            return False
        self.last_pose_at = timestamp
        if self.fallen:
            if not pose.upright:
                self.recovery_since = None
                return False
            if self.recovery_since is None:
                self.recovery_since = timestamp
            if timestamp - self.recovery_since < 0.6:
                return False
            self.fallen = False
            self.recovery_since = None

        if model_fall is not None:
            self.fallen = model_fall
            return model_fall

        while self.recent_upright and timestamp - self.recent_upright[0][0] > 1.2:
            self.recent_upright.popleft()
        if pose.upright:
            self.recent_upright.append((timestamp, pose))

        if not pose.horizontal:
            self.candidate_since = None
            return False
        if self.candidate_since is None:
            if any(
                pose.hip_y - previous.hip_y >= 0.30 * previous.box_height
                or pose.box_height <= 0.60 * previous.box_height
                for _, previous in self.recent_upright
            ):
                self.candidate_since = timestamp
            return False
        if timestamp - self.candidate_since < 0.4:
            return False
        self.fallen = True
        self.candidate_since = None
        self.recent_upright.clear()
        return True


class FallMonitor:
    def __init__(self):
        self.tracks: dict[int, FallEpisode] = {}

    def update(self, timestamp: float, poses: dict[int, Pose | None], model_falls=None, *, hybrid=False) -> list[int]:
        events = []
        for track_id, pose in poses.items():
            episode = self.tracks.setdefault(track_id, FallEpisode())
            signal = None if model_falls is None else track_id in model_falls
            if hybrid and signal is False:
                signal = None
            if episode.observe(timestamp, pose, signal):
                events.append(track_id)
        for track_id, episode in list(self.tracks.items()):
            if track_id in poses:
                continue
            episode.observe(timestamp, None)
            if episode.last_pose_at is None or timestamp - episode.last_pose_at > 2:
                del self.tracks[track_id]
        return events
