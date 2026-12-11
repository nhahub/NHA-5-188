"""Video analysis routes used by the local dashboard."""

from importlib.util import find_spec
from io import BytesIO
import logging
import os
from pathlib import Path
from threading import Lock
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile
from fastapi.responses import Response

from .auth import Account, require_user
from fall_detection.video import BASELINE, process

router = APIRouter(tags=["Vision"])
logger = logging.getLogger(__name__)
analysis_lock = Lock()
analysis_progress = {"frames": 0, "total": None}
analysis_owner = None
UPLOAD_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "uploads"
LOCAL_POSE_WEIGHTS = Path(__file__).resolve().parents[1] / "artifacts" / "yolo11l-pose.pt"
LOCAL_RULES_WEIGHTS = Path(__file__).resolve().parents[1] / "artifacts" / "yolo11n-pose.pt"
MAX_BYTES = 100 * 1024 * 1024
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def vision_available():
    return all(find_spec(name) is not None for name in ("cv2", "ultralytics", "lap"))


def face_available():
    if find_spec("cv2") is None:
        return False
    try:
        import cv2
        return hasattr(cv2, "face")
    except ImportError:
        return False


@router.post("/vision/face-preview", response_class=Response)
def face_preview(photo: UploadFile, references: UploadFile):
    if not face_available() or not vision_available():
        raise HTTPException(503, "Face preview requires the optional OpenCV contrib environment.")
    import cv2
    import numpy as np

    from fall_detection.vision import MATCH_THRESHOLD, prepare_face, train_faces

    photo_bytes = photo.file.read(8 * 1024 * 1024 + 1)
    zip_bytes = references.file.read(20 * 1024 * 1024 + 1)
    if len(photo_bytes) > 8 * 1024 * 1024 or len(zip_bytes) > 20 * 1024 * 1024:
        raise HTTPException(413, "Limit the photo to 8 MB and the reference ZIP to 20 MB.")
    photos = BytesIO(zip_bytes)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    try:
        with ZipFile(photos) as archive:
            members = archive.infolist()
            if len(members) > 100 or sum(item.file_size for item in members) > 40 * 1024 * 1024:
                raise HTTPException(413, "Limit the reference archive to 100 entries and 40 MB expanded.")
        recognizer, names = train_faces(photos, detector)
        image = cv2.imdecode(np.frombuffer(photo_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The photo could not be opened.")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        for x, y, w, h in boxes:
            index, distance = recognizer.predict(prepare_face(gray[y:y+h, x:x+w]))
            label = names[index] if distance < MATCH_THRESHOLD else "Unknown"
            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 175, 255), 3)
            cv2.putText(image, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 175, 255), 2)
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise ValueError("The preview could not be encoded.")
    except (BadZipFile, ValueError, RuntimeError, cv2.error) as exc:
        raise HTTPException(422, "Upload a readable photo and a ZIP with usable face reference images.") from exc
    return Response(encoded.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Faces-Detected": str(len(boxes))})


@router.get("/video/progress")
def video_progress(user: Account = Depends(require_user)):
    if analysis_owner != user.id:
        return {"frames": 0, "total": None, "running": False}
    return {**analysis_progress, "running": analysis_lock.locked()}


def update_progress(frames, total):
    global analysis_progress
    analysis_progress = {"frames": frames, "total": total}


@router.post("/video/analyze")
def analyze(request: Request, file: UploadFile, mode: str = "stage4", fast: bool = False, user: Account = Depends(require_user)):
    global analysis_owner
    if mode not in {"stage4", "hybrid", "rules"}:
        raise HTTPException(422, "Choose Stage 4, combined detection, or pose rules.")
    model = request.app.state.classifier if mode != "rules" else None
    if mode != "rules" and model is None:
        raise HTTPException(503, "Load a trained Stage 4 model before choosing Stage 4.")
    if not vision_available():
        raise HTTPException(503, "Install requirements-vision.txt and restart the server.")
    extension = Path(file.filename or "").suffix.lower()
    if extension not in VIDEO_TYPES:
        raise HTTPException(415, "Upload an MP4, AVI, MOV, MKV, WebM, or M4V video.")
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "Video exceeds the 100 MB limit.")
    if not analysis_lock.acquire(blocking=False):
        raise HTTPException(409, "A video is already being analyzed. Try again when it finishes.")
    analysis_owner = user.id
    update_progress(0, None)
    target = UPLOAD_DIR / f"{uuid4().hex}{extension}"
    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        written = 0
        with target.open("xb") as output:
            while chunk := file.file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_BYTES:
                    raise HTTPException(413, "Video exceeds the 100 MB limit.")
                output.write(chunk)
        method = f"{model.version} + pose rules" if mode == "hybrid" else model.version if model else BASELINE
        report = {"method": method, "mode": mode,
                  "frames": 0, "frames_with_pose": 0, "events": []}
        if model:
            report["windows_scored"] = 0
        local_weights = LOCAL_POSE_WEIGHTS if model and not fast else LOCAL_RULES_WEIGHTS
        weights = os.environ.get("FALL_POSE_WEIGHTS") or (str(local_weights) if local_weights.is_file() else (
            local_weights.name
        ))
        try:
            process(str(target), weights, None, False, {}, "", report, model,
                    include_event_images=True, hybrid=mode == "hybrid",
                    review_drops=mode == "hybrid", on_progress=update_progress)
        except (OSError, ValueError) as exc:
            logger.exception("Video analysis could not complete")
            detail = str(exc)
            if detail.startswith("Cannot open video source"):
                message = "Could not open this video. Try a playable MP4 or WebM file."
            elif detail.startswith("Video ended early"):
                message = "The video could not be decoded completely. Try exporting it again as MP4."
            elif "pose weights" in detail.lower() or "pose.pt" in detail.lower():
                message = "The pose model could not be loaded. Run python -m fall_detection.setup_models on the server, then restart it."
            else:
                message = "Video analysis failed. Check the server log for the cause."
            raise HTTPException(422, message) from exc
        return report
    finally:
        try:
            target.unlink(missing_ok=True)
        finally:
            analysis_lock.release()
