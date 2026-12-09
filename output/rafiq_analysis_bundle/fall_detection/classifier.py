"""Load the Stage 4 handoff and score a single pose window."""

import json
import math
from pathlib import Path

import joblib
import pandas as pd

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "stage4"


class FallClassifier:
    def __init__(self, directory: Path):
        config = json.loads((directory / "model_config.json").read_text(encoding="utf-8"))
        self.features = tuple(config["feature_columns"])
        self.threshold = float(config["threshold"])
        self.version = config["model_version"]
        self.window_frames = int(config.get("window_frames", 30))
        self.stride_frames = int(config.get("stride_frames", 15))
        if not self.features or len(set(self.features)) != len(self.features):
            raise ValueError("Model configuration must contain unique, ordered features.")
        if not 0 <= self.threshold <= 1:
            raise ValueError("Model threshold must be between zero and one.")
        self.model = joblib.load(directory / "fall_classifier.joblib")
        if tuple(self.model.feature_names_in_) != self.features or list(self.model.classes_) != [0, 1]:
            raise ValueError("Model and configuration disagree on the feature or class contract.")
        self.posture_model = None
        if "fallen_posture" in config:
            self.posture_threshold = float(config["fallen_posture"]["threshold"])
            self.posture_model = joblib.load(directory / "fallen_posture.joblib")
            if (not 0 <= self.posture_threshold <= 1
                    or tuple(self.posture_model.feature_names_in_) != self.features
                    or list(self.posture_model.classes_) != [0, 1]):
                raise ValueError("The fallen-posture model does not match its configuration.")

    def predict(self, features: dict[str, float | None]) -> dict:
        missing = set(self.features) - features.keys()
        unexpected = features.keys() - set(self.features)
        if missing or unexpected:
            raise ValueError(f"Missing features: {sorted(missing)}. Unexpected features: {sorted(unexpected)}.")
        if any(value is not None and not math.isfinite(value) for value in features.values()):
            raise ValueError("Feature values must be finite numbers or null.")
        window = pd.DataFrame([features], columns=self.features, dtype=float)
        score = float(self.model.predict_proba(window)[0, 1])
        result = {
            "prediction": "Fall" if score >= self.threshold else "Not Fall",
            "fall_score": score,
            "threshold": self.threshold,
            "model_version": self.version,
        }
        if self.posture_model is not None:
            fallen_score = float(self.posture_model.predict_proba(window)[0, 1])
            result.update(fallen_score=fallen_score, fallen_threshold=self.posture_threshold,
                          fallen_posture=fallen_score >= self.posture_threshold)
        return result
