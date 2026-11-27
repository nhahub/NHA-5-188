"""Compute the team's Stage 3 windows incrementally for live Stage 4 scoring."""

from dataclasses import dataclass, field

import pandas as pd

from .stage3 import CORE, KP, Config, feature_columns, frame_features, summarize_window


@dataclass
class PoseWindows:
    config: Config
    rows: list[dict] = field(default_factory=list)
    previous: dict[int, tuple[float, float]] = field(default_factory=dict)

    def add(self, row):
        self.rows.append(row)
        if len(self.rows) < self.config.window_frames:
            return None
        features = self._score_window(self.rows)
        del self.rows[:self.config.stride_frames]
        return features

    def _score_window(self, rows):
        frames = frame_features(pd.DataFrame(rows), self.config)
        first_id = int(frames.frame_id.iloc[0])
        first_time = float(frames.timestamp_s.iloc[0])
        # Consecutive horizontal runs can start before this bounded buffer.
        if frames.ground_candidate.iloc[0] == 1:
            carried = self.previous.get(first_id)
            prior = self.previous.get(first_id - 1)
            offset = 0.0
            if carried is not None:
                offset = carried[1]
            elif prior is not None and 0 < first_time - prior[0] <= self.config.max_gap_s:
                offset = prior[1] + first_time - prior[0]
            prefix = frames.ground_candidate.eq(1)
            prefix.iloc[1:] = prefix.iloc[1:] & frames.continuous_from_previous.iloc[1:]
            frames.loc[prefix.cummin(), "ground_run_s"] += offset
        self.previous = {
            int(row.frame_id): (float(row.timestamp_s), float(row.ground_run_s))
            for row in frames.itertuples() if row.ground_candidate == 1
        }
        if not frames.continuous_from_previous.iloc[1:].all():
            return None
        if not frames[CORE].notna().mean().ge(self.config.min_core_fraction).all():
            return None
        return {
            name: None if pd.isna(value) else float(value)
            for name, value in summarize_window(frames).items()
        }


def tracked_row(track_id, frame_id, timestamp, shape, box, points, confidence):
    height, width = shape[:2]
    row = dict(sequence_id="video", camera_id="input", person_id=str(track_id),
               frame_id=frame_id, timestamp_s=timestamp, frame_height=height, frame_width=width)
    row.update(zip(("x1", "y1", "x2", "y2"), box))
    for name, (x, y), conf in zip(KP, points, confidence, strict=True):
        row.update({f"{name}_x": x, f"{name}_y": y, f"{name}_conf": conf})
    return row


def model_config(classifier):
    if tuple(feature_columns()) != classifier.features:
        raise ValueError("The model does not match the Stage 3 feature contract.")
    if classifier.stride_frames > classifier.window_frames:
        raise ValueError("The live Stage 4 stride cannot exceed the window length.")
    return Config(fps=None, window_frames=classifier.window_frames,
                  stride_frames=classifier.stride_frames)
