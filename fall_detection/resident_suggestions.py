"""Location-scoped, optional resident suggestions from enrolled face references."""

from collections import deque

from sqlmodel import select

from backend.models import ElderlyProfile, ResidentFace


class ResidentSuggestions:
    def __init__(self, session, location_id):
        import cv2
        import numpy as np

        from .vision import prepare_face

        if not hasattr(cv2, "face"):
            raise RuntimeError("Resident suggestions require OpenCV contrib.")
        self.cv2 = cv2
        self.prepare_face = prepare_face
        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        faces = session.exec(select(ResidentFace).join(
            ElderlyProfile, ResidentFace.person_id == ElderlyProfile.id
        ).where(ElderlyProfile.location_id == location_id)).all()
        self.enabled = bool(faces)
        if self.enabled:
            samples = [cv2.imdecode(np.frombuffer(face.image, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) for face in faces]
            self.recognizer.train(samples, np.array([face.person_id for face in faces], dtype=np.int32))
        self.recent = {}
        self.last_scan = float("-inf")

    def observe(self, timestamp, frame, boxes):
        if not self.enabled or timestamp - self.last_scan < 0.5:
            return
        self.last_scan = timestamp
        for track_id in self.recent.keys() - boxes.keys():
            del self.recent[track_id]
        height, width = frame.shape[:2]
        for track_id, box in boxes.items():
            x1, y1, x2, y2 = map(int, box)
            crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
            candidate = None
            if crop.size:
                gray = self.cv2.cvtColor(crop, self.cv2.COLOR_BGR2GRAY)
                faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
                if len(faces) == 1:
                    x, y, w, h = faces[0]
                    profile, distance = self.recognizer.predict(self.prepare_face(gray[y:y+h, x:x+w]))
                    if distance < 55:
                        candidate = int(profile)
            history = self.recent.setdefault(track_id, deque(maxlen=6))
            history.append(candidate)

    def suggest(self, track_id):
        # A resident can remain temporarily face-down or turned away.
        seen = [candidate for candidate in self.recent.get(track_id, ()) if candidate is not None]
        if len(seen) >= 3 and len(set(seen)) == 1:
            return seen[0]
        return None
