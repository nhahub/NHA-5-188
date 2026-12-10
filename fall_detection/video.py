"""Run pose-based fall monitoring on a video file or a local camera."""

import argparse
from base64 import b64encode
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic
from urllib.request import Request, urlopen

from .episodes import FallMonitor, Pose

BASELINE = "pose-rules-v1"


def check_video_completion(report, expected_frames):
    """Allow a tiny container/decoder discrepancy, never silently accept truncation."""
    if not math.isfinite(expected_frames) or expected_frames <= 0:
        return
    expected = int(expected_frames)
    decoded = report["frames"]
    missing = expected - decoded
    report["reported_frames"] = expected
    report["frame_count_mismatch"] = missing != 0
    if missing <= 0:
        return
    # Both limits apply: at most 3 frames and at most 1% of the clip.
    tolerance = min(3, int(expected * 0.01))
    if missing > tolerance:
        raise OSError(f"Video ended early: decoded {decoded} of {expected} reported frames.")
    report.setdefault("warnings", []).append(
        f"Decoded {decoded} of {expected} reported frames ({missing} missing at the end). "
        "Results cover decoded frames only; the final frames could not be verified."
    )


def save_history(api_url, person_id, event):
    payload = {
        "person_id": person_id,
        "event_type": "fall_detected",
        "source": "model",
        "notes": f"{BASELINE}, track {event['track_id']}, source time {event['seconds']:.2f}s",
    }
    if event["occurred_at"] is not None:
        payload["occurred_at"] = event["occurred_at"]
    if "fall_score" in event:
        payload["confidence"] = event["fall_score"]
    request = Request(
        f"{api_url.rstrip('/')}/history/events",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + os.environ["FALL_API_TOKEN"]} if os.environ.get("FALL_API_TOKEN") else {})},
        method="POST",
    )
    with urlopen(request, timeout=5) as response:
        return json.load(response)["id"]


def track_profiles(values):
    profiles = {}
    for entry in values:
        track, separator, person = entry.partition("=")
        if not separator or not track.isdecimal() or not person.isdecimal() or int(person) < 1:
            raise ValueError(f"Expected TRACK_ID=PROFILE_ID, received {entry!r}")
        if int(track) in profiles:
            raise ValueError(f"Track {track} was mapped twice")
        profiles[int(track)] = int(person)
    if len(set(profiles.values())) != len(profiles):
        raise ValueError("Map each profile to at most one track per run")
    return profiles


def process(source, weights, output, preview, profiles, api_url, report, classifier=None, *,
            include_event_images=False, live=False, on_event=None, identify=None, hybrid=False,
            device=None, image_size=None, review_drops=False, on_progress=None):
    import cv2
    from ultralytics import YOLO
    config = None
    if classifier is not None:
        from .live_features import PoseWindows, model_config, tracked_row

        config = model_config(classifier)
    if live and isinstance(source, str):
        capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000
        ])
    else:
        capture = cv2.VideoCapture(source)
    writer = None
    monitor = FallMonitor()
    started = monotonic()
    track_ids = set()
    stopped = False
    windows = {}
    if review_drops:
        from .review import DropReview

        report["review_candidates"] = []
        reviews = {}

    def publish(track_id, timestamp, prediction, frame, box, *, for_review=False):
        event = {
            "track_id": track_id,
            "seconds": round(timestamp, 3),
            "occurred_at": datetime.now(timezone.utc).isoformat() if live or isinstance(source, int) else None,
            "person_id": profiles.get(track_id),
        }
        if prediction is not None:
            event.update(fall_score=prediction["fall_score"], model_version=prediction["model_version"])
            if for_review and "fallen_score" in prediction:
                event["fallen_score"] = prediction["fallen_score"]
        if include_event_images:
            height, width = frame.shape[:2]
            scale = min(1.0, 640 / width)
            image = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
            x1, y1, x2, y2 = (round(float(value) * scale) for value in box)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 175, 255), 3)
            cv2.putText(image, f"Track {track_id}", (max(x1, 0), max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 175, 255), 2)
            ok, encoded = cv2.imencode(".jpg", image)
            if ok:
                event["image_jpeg"] = b64encode(encoded.tobytes()).decode("ascii")
        if for_review:
            report["review_candidates"].append(event)
            return
        if on_event is not None:
            event["suggested_person_id"] = identify.suggest(track_id) if identify is not None else None
            on_event(event)
        else:
            report["events"].append(event)
        if event["person_id"] is not None:
            try:
                event["history_id"] = save_history(api_url, event["person_id"], event)
            except (OSError, ValueError, KeyError) as exc:
                event["history_error"] = str(exc)

    def score(features):
        if features is None:
            return None
        report["windows_scored"] += 1
        return classifier.predict(features)
    try:
        if not capture.isOpened():
            if isinstance(source, int):
                raise OSError(
                    f"Cannot open camera {source}. Check Windows camera access "
                    "and close other apps using the camera."
                )
            raise OSError("Cannot open the live video source." if live else f"Cannot open video source: {source}")
        model = YOLO(weights)
        if model.task != "pose":
            raise ValueError("Fall monitoring requires pose weights, such as yolo11n-pose.pt.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not 0 < fps < float("inf"):
            fps = 30.0
        expected_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if on_progress is not None:
            total = int(expected_frames) if 0 < expected_frames < 10_000_000 else None
            on_progress(0, total)
        if live:
            from .capture import LatestFrameCapture

            capture = LatestFrameCapture(capture)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = monotonic() - started if live or isinstance(source, int) else report["frames"] / fps
            report["frames"] += 1
            settings = {"imgsz": 640, "conf": 0.10} if config is not None else {}
            if device is not None:
                settings["device"] = device
            if image_size is not None:
                settings["imgsz"] = image_size
            result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                 classes=[0], verbose=False, **settings)[0]
            poses = {}
            boxes = {}
            positives = {}
            posture_predictions = {}
            if result.boxes.id is not None and result.keypoints is not None:
                for track_id, box, points, conf in zip(
                    result.boxes.id.int().cpu().tolist(), result.boxes.xyxy.cpu().numpy(),
                    result.keypoints.xy.cpu().numpy(), result.keypoints.conf.cpu().numpy(),
                ):
                    poses[track_id] = Pose.from_keypoints(points, conf, box, frame.shape[0])
                    boxes[track_id] = box
                    if config is not None:
                        if track_id not in windows:
                            windows[track_id] = PoseWindows(config)
                        features = windows[track_id].add(tracked_row(
                            track_id, report["frames"], timestamp, frame.shape, box, points, conf
                        ))
                        prediction = score(features)
                        if prediction is not None and prediction["prediction"] == "Fall":
                            positives[track_id] = prediction
                        if review_drops and prediction is not None and prediction.get("fallen_posture"):
                            posture_predictions[track_id] = prediction
            if not live:
                track_ids.update(poses)
            report["frames_with_pose"] += int(any(pose is not None for pose in poses.values()))
            if identify is not None:
                identify.observe(timestamp, frame, boxes)
            for track_id in monitor.update(timestamp, poses, positives if config is not None else None, hybrid=hybrid):
                publish(track_id, timestamp, positives.get(track_id), frame, boxes[track_id])
            if review_drops:
                for track_id, pose in poses.items():
                    if track_id not in reviews:
                        reviews[track_id] = DropReview()
                    review = reviews[track_id]
                    posture = posture_predictions.get(track_id)
                    if review.observe(timestamp, pose):
                        publish(track_id, timestamp, None, frame, boxes[track_id], for_review=True)
                    elif posture is not None and review.confirm_posture(timestamp, True):
                        publish(track_id, timestamp, posture, frame, boxes[track_id], for_review=True)
                for track_id in reviews.keys() - monitor.tracks.keys():
                    del reviews[track_id]
            if config is not None:
                for track_id in windows.keys() - monitor.tracks.keys():
                    del windows[track_id]
            if on_progress is not None and report["frames"] % 15 == 0:
                on_progress(report["frames"], total)
            if output or preview:
                annotated = result.plot()
                for track_id, box in boxes.items():
                    episode = monitor.tracks[track_id]
                    if episode.fallen:
                        x1, y1, x2, y2 = map(int, box)
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(annotated, f"FALLEN #{track_id}", (x1, max(20, y1 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if output:
                    if writer is None:
                        height, width = annotated.shape[:2]
                        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps, (width, height))
                        if not writer.isOpened():
                            raise OSError(f"Cannot write video: {output}")
                    writer.write(annotated)
                if preview:
                    cv2.imshow("Fall monitoring", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        stopped = True
                        break
        if not report["frames"]:
            raise OSError("No frames decoded from the video source.")
        if not live and isinstance(source, str) and not stopped:
            check_video_completion(report, expected_frames)
    finally:
        report["track_ids"] = sorted(track_ids)
        report["processing_seconds"] = round(monotonic() - started, 3)
        if review_drops:
            report["review_candidates"] = [
                candidate for candidate in report["review_candidates"]
                if not any(event["track_id"] == candidate["track_id"]
                           and abs(event["seconds"] - candidate["seconds"]) <= 2
                           for event in report["events"])
            ]
        capture.release()
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Video path or camera index")
    parser.add_argument("--weights", help="YOLO pose checkpoint")
    parser.add_argument("--stage4", action="store_true", help="Use the trained Stage 4 classifier")
    parser.add_argument("--model-dir", type=Path, help="Stage 4 model package directory")
    parser.add_argument("--output", type=Path, help="Annotated MP4")
    parser.add_argument("--events", type=Path, help="JSON event report")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--profile", action="append", default=[], metavar="TRACK_ID=PROFILE_ID")
    args = parser.parse_args()
    if args.model_dir and not args.stage4:
        parser.error("--model-dir requires --stage4")
    path = Path(args.source)
    if not path.is_file() and not args.source.isdecimal():
        parser.error(f"Video does not exist: {path}")
    if args.output and args.output.suffix.lower() != ".mp4":
        parser.error("--output must use the .mp4 extension")
    if args.events and args.events.suffix.lower() != ".json":
        parser.error("--events must use the .json extension")
    paths = [p.resolve() for p in (path, args.output, args.events) if p is not None]
    if len(set(paths)) != len(paths):
        parser.error("Source and output paths must be distinct")
    try:
        profiles = track_profiles(args.profile)
    except ValueError as exc:
        parser.error(str(exc))

    source = str(path) if path.is_file() else int(args.source)
    for output in (args.output, args.events):
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
    report = {"method": BASELINE, "frames": 0, "frames_with_pose": 0, "events": []}
    try:
        classifier = None
        if args.stage4:
            from .classifier import DEFAULT_MODEL_DIR, FallClassifier

            model_dir = args.model_dir or Path(os.environ.get("FALL_MODEL_DIR", str(DEFAULT_MODEL_DIR)))
            classifier = FallClassifier(model_dir)
            report.update(method=classifier.version, windows_scored=0)
        weights = args.weights or ("yolo11l-pose.pt" if classifier is not None else "yolo11n-pose.pt")
        process(source, weights, args.output, args.preview or isinstance(source, int),
                profiles, args.api_url, report, classifier)
    except (OSError, ValueError) as exc:
        report["error"] = str(exc)
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        serialized = json.dumps(report, indent=2)
        if args.events:
            args.events.write_text(serialized, encoding="utf-8")
        print(serialized)
    return int(any("history_error" in event for event in report["events"]))


if __name__ == "__main__":
    raise SystemExit(main())
