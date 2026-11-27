"""Annotate a local image, video, or webcam stream with person detections."""

import argparse
from pathlib import Path
import zipfile

import cv2
import numpy as np
from ultralytics import YOLO

MATCH_THRESHOLD = 80


def prepare_face(gray_face):
    gray_face = cv2.resize(gray_face, (160, 160))
    return cv2.equalizeHist(gray_face)


def train_faces(path, face_detector):
    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "Face identification requires OpenCV contrib. "
            "See the optional face environment instructions in README.md."
        )
    train_faces = []
    train_labels = []
    name_to_id = {}

    with zipfile.ZipFile(path) as archive:
        for item in archive.namelist():
            parts = item.replace("\\", "/").strip("/").split("/")
            if len(parts) < 2 or not item.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                continue

            name = parts[0]
            image_bytes = np.frombuffer(archive.read(item), dtype=np.uint8)
            photo = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
            if photo is None:
                continue

            gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
            )
            if len(faces) == 0:
                print(f"Skipped {item}: no face found")
                continue

            # Each reference photo should contain one person.
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            if name not in name_to_id:
                name_to_id[name] = len(name_to_id)

            train_faces.append(prepare_face(gray[y:y+h, x:x+w]))
            train_labels.append(name_to_id[name])

    if not train_faces:
        raise ValueError("No usable faces found in the ZIP file.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(train_faces, np.array(train_labels, dtype=np.int32))
    id_to_name = {number: name for name, number in name_to_id.items()}
    return recognizer, id_to_name


def annotate_frame(frame, person_model, face_detector, recognizer, id_to_name):
    output = frame.copy()
    height, width = frame.shape[:2]

    result = person_model.predict(
        frame, classes=[0], conf=0.35, imgsz=320, verbose=False
    )[0]

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        person_crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(person_crop, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
        )

        label = "Person"
        if len(faces):
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            cv2.rectangle(
                output,
                (x1 + fx, y1 + fy),
                (x1 + fx + fw, y1 + fy + fh),
                (255, 180, 0),
                2,
            )

            if recognizer is not None:
                face = prepare_face(gray[fy:fy+fh, fx:fx+fw])
                person_id, distance = recognizer.predict(face)
                label = (
                    id_to_name[person_id]
                    if distance < MATCH_THRESHOLD
                    else "Unknown"
                )
            else:
                label = "Person / face detected"

        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            output, label, (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2
        )

    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Image or video path, or a camera index")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--faces", type=Path, help="Optional ZIP containing person-name/photo files")
    parser.add_argument("--output", type=Path, help="Save a still image or annotated MP4")
    args = parser.parse_args()

    source = Path(args.source)
    is_image = source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if not source.is_file() and not args.source.isdecimal():
        parser.error(f"Source does not exist: {source}")
    if args.output and not is_image and args.output.suffix.lower() != ".mp4":
        parser.error("Video output must use the .mp4 extension")
    if args.output:
        if source.resolve() == args.output.resolve():
            parser.error("Output must be different from the source")
        args.output.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise RuntimeError("OpenCV face detector could not be loaded.")
    recognizer, labels = train_faces(args.faces, detector) if args.faces else (None, {})

    if is_image:
        frame = cv2.imread(str(source))
        if frame is None:
            parser.error(f"Could not read image: {source}")
        annotated = annotate_frame(frame, model, detector, recognizer, labels)
        if args.output:
            if not cv2.imwrite(str(args.output), annotated):
                raise OSError(f"Could not write image: {args.output}")
        else:
            cv2.imshow("Person detection", annotated)
            cv2.waitKey()
            cv2.destroyAllWindows()
        return

    capture = cv2.VideoCapture(str(source) if source.is_file() else int(args.source))
    writer = None
    try:
        if not capture.isOpened():
            parser.error(f"Could not open source: {args.source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
        if not ok:
            parser.error(f"No frames could be read: {args.source}")
        while ok:
            annotated = annotate_frame(frame, model, detector, recognizer, labels)
            if args.output:
                if writer is None:
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                        fps if fps > 0 else 30, (width, height),
                    )
                    if not writer.isOpened():
                        raise OSError(f"Could not open video output: {args.output}")
                writer.write(annotated)
            # Keep a preview for webcam recordings so the operator can stop them.
            if not args.output or not source.is_file():
                cv2.imshow("Person detection", annotated)
                if cv2.waitKey(max(1, round(1000 / fps)) if fps > 0 else 1) & 0xFF == ord("q"):
                    break
            ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.output or not source.is_file():
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
