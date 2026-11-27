"""Run one local CCTV monitor and queue alerts in the care-home database."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
from time import sleep
from urllib.parse import urlsplit

from sqlmodel import Session

from backend import database
from backend.models import CameraFall, Location

from .classifier import DEFAULT_MODEL_DIR, FallClassifier
from .video import process


def persist_alert(location_id, camera, event):
    with Session(database.engine) as session:
        alert = CameraFall(
            location_id=location_id, suggested_person_id=event["suggested_person_id"],
            notes=camera, confidence=event.get("fall_score"),
            occurred_at=datetime.fromisoformat(event["occurred_at"]) if event["occurred_at"] else datetime.now(timezone.utc),
        )
        session.add(alert)
        session.commit()
        session.refresh(alert)
        print(f"Camera alert {alert.id} queued for location {location_id}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--location", required=True, type=int, help="Existing location ID")
    parser.add_argument("--camera", required=True, help="Display name, e.g. Common room")
    parser.add_argument("--weights", default="yolo11n-pose.pt")
    parser.add_argument("--device", help="Inference device, e.g. cpu or 0 for a CUDA GPU")
    parser.add_argument("--imgsz", type=int, help="Optional inference size to benchmark, e.g. 416")
    parser.add_argument("--stage4", action="store_true", help="Combine Stage 4 with the pose rule")
    parser.add_argument("--identify", action="store_true", help="Suggest identities using enrolled faces")
    parser.add_argument("--replay", type=Path, help="Process a local test clip once instead of joining CCTV")
    args = parser.parse_args()
    if args.imgsz is not None and not 256 <= args.imgsz <= 1280:
        parser.error("--imgsz must be between 256 and 1280.")
    source = os.environ.get("FALL_CAMERA_URL", "")
    if not args.replay and urlsplit(source).scheme not in {"rtsp", "rtsps"}:
        parser.error("Set FALL_CAMERA_URL to the RTSP feed.")
    if args.replay and not args.replay.is_file():
        parser.error("The replay file was not found.")
    database.create_db_and_tables()
    with Session(database.engine) as session:
        if session.get(Location, args.location) is None:
            parser.error("Create the location from the dashboard first.")

    classifier = None
    if args.stage4:
        classifier = FallClassifier(Path(os.environ.get("FALL_MODEL_DIR", str(DEFAULT_MODEL_DIR))))
    try:
        while True:
            identifier = None
            if args.identify:
                from .resident_suggestions import ResidentSuggestions

                with Session(database.engine) as session:
                    identifier = ResidentSuggestions(session, args.location)
            report = {"frames": 0, "frames_with_pose": 0, "windows_scored": 0, "events": []}
            try:
                process(str(args.replay) if args.replay else source, args.weights, None, False, {}, "", report,
                        classifier, live=not args.replay, hybrid=True, identify=identifier,
                        device=args.device, image_size=args.imgsz,
                        on_event=lambda event: persist_alert(args.location, args.camera, event))
            except OSError:
                if args.replay:
                    raise
            if args.replay:
                print(f'Processed {report["frames"]} frames in {report["processing_seconds"]:.2f}s.')
                return
            print("Camera connection lost. Reconnecting in 2 seconds.", flush=True)
            sleep(2)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
