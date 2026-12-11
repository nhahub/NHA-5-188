"""Browser camera streaming with per-connection tracking and bounded frame traffic."""
import asyncio
import base64
import json
import math
import os
from time import monotonic
from pathlib import Path

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool
from sqlmodel import Session

from . import database
from .auth import require_user, check_profile
from .models import CameraFall
from .vision_routes import vision_available
from .care import Assignment, assign_resident
from fall_detection.episodes import FallMonitor, Pose

router = APIRouter()
# Each connection owns a model/tracker. Bound GPU/CPU memory consumption.
active_accounts = set()


class LiveDetector:
    def __init__(self):
        from ultralytics import YOLO
        local_weights = Path(__file__).resolve().parents[1] / "artifacts" / "yolo11n-pose.pt"
        self.model = YOLO(os.environ.get("FALL_LIVE_POSE_WEIGHTS") or (str(local_weights) if local_weights.is_file() else "yolo11n-pose.pt"))
        if self.model.task != "pose":
            raise ValueError("Live monitoring requires pose weights.")
        self.monitor = FallMonitor()
        self.previous = None

    def process(self, packet):
        import cv2
        import numpy as np
        timestamp = float(packet["timestamp"])
        if not math.isfinite(timestamp) or timestamp < 0 or (
            self.previous is not None and timestamp <= self.previous
        ):
            raise ValueError("Invalid frame timestamp.")
        gap = timestamp - self.previous if self.previous is not None else 0
        self.previous = timestamp
        data = base64.b64decode(packet["image"], validate=True)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or max(frame.shape[:2]) > 1280:
            raise ValueError("Send a JPEG frame no larger than 1280 pixels.")
        result = self.model.track(frame, persist=True, tracker="bytetrack.yaml",
                                  classes=[0], verbose=False, imgsz=640)[0]
        poses, boxes = {}, []
        if result.boxes.id is not None and result.keypoints is not None:
            for track, box, points, confidence in zip(
                result.boxes.id.int().cpu().tolist(), result.boxes.xyxy.cpu().numpy(),
                result.keypoints.xy.cpu().numpy(), result.keypoints.conf.cpu().numpy(),
            ):
                poses[track] = Pose.from_keypoints(points, confidence, box, frame.shape[0])
                boxes.append({"track_id": track, "box": box.tolist()})
        falls = list(self.monitor.update(timestamp, poses))
        return {"tracks": boxes, "falls": falls, "slow": gap > 0.35,
                "width": frame.shape[1], "height": frame.shape[0], "method": "pose-rules-v1"}


@router.websocket("/profiles/{person_id}/live")
async def live(websocket: WebSocket, person_id: int):
    origin = websocket.headers.get("origin")
    expected = ("https" if websocket.url.scheme == "wss" else "http") + "://" + websocket.headers.get("host", "")
    if origin != expected:
        await websocket.close(code=1008)
        return
    try:
        with Session(database.engine) as session:
            user = require_user(websocket, session)
            profile = check_profile(session, user, person_id)
            location_id = profile.location_id
            account_id = user.id
    except HTTPException:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    if not vision_available():
        await websocket.send_json({"error": "Install requirements-vision.txt and restart the server."})
        await websocket.close()
        return
    if account_id in active_accounts or len(active_accounts) >= 2:
        await websocket.send_json({"error": "Live camera capacity reached. Stop another camera and retry."})
        await websocket.close()
        return
    active_accounts.add(account_id)
    try:
        detector = await run_in_threadpool(LiveDetector)
        await websocket.send_json({"ready": True})
        while True:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=30)
            if len(raw) > 1_500_000:
                raise ValueError("Frame exceeds the size limit.")
            with Session(database.engine) as session:
                user = require_user(websocket, session)
                check_profile(session, user, person_id)
            started = monotonic()
            result = await run_in_threadpool(detector.process, json.loads(raw))
            result["processing_ms"] = round((monotonic() - started) * 1000)
            result["event_ids"] = []
            with Session(database.engine) as session:
                for track in result["falls"]:
                    event = CameraFall(location_id=location_id, notes=f"Browser webcam · track {track} · pose rules; profile camera")
                    session.add(event)
                    session.flush()
                    assign_resident(event.id, Assignment(person_id=person_id), session, user)
                    result["event_ids"].append(event.id)
                session.commit()
            await websocket.send_json(result)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("Live monitoring stopped: %s", type(exc).__name__)
        try:
            await websocket.send_json({"error": "Monitoring stopped. Check your session, camera connection and local pose weights, then restart."})
            await websocket.close(code=1011)
        except (RuntimeError, WebSocketDisconnect):
            pass
    finally:
        active_accounts.discard(account_id)
