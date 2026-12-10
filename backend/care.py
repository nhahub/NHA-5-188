"""Resident contacts, consented face enrollment, and review of live-camera alerts."""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlmodel import Session, func, select
from typing import Literal

from .auth import Account, require_user, check_location, check_profile
from .database import get_session
from .models import CameraFall, CareContact, ElderlyProfile, FallEvent, FamilyFollowup, Location, ResidentFace

router = APIRouter(tags=["Care"])


class ContactInput(BaseModel):
    location_id: int
    person_id: int | None = None
    role: Literal["nurse", "doctor", "caregiver", "other", "family"]
    name: str = Field(min_length=1, max_length=120)
    phone: str = Field(pattern=r"^\+?[0-9 ()-]{7,25}$")
    notify: bool = False


@router.post("/care/contacts", status_code=201)
def add_contact(data: ContactInput, session: Session = Depends(get_session), user: Account = Depends(require_user)):
    check_location(session, user, data.location_id)
    if session.get(Location, data.location_id) is None:
        raise HTTPException(404, "Location not found.")
    if data.role == "family":
        profile = session.get(ElderlyProfile, data.person_id) if data.person_id else None
        if profile is None or profile.location_id != data.location_id:
            raise HTTPException(422, "Choose a resident at this location for a family contact.")
    elif data.person_id is not None:
        raise HTTPException(422, "Assign staff contacts to a location.")
    if data.notify and data.role not in ("nurse", "family"):
        raise HTTPException(422, "Notifications are available for nurses and family contacts.")
    contact = CareContact(**data.model_dump())
    session.add(contact)
    session.commit()
    session.refresh(contact)
    return contact


@router.get("/care/locations/{location_id}/contacts")
def location_contacts(location_id: int, session: Session = Depends(get_session), user: Account = Depends(require_user)):
    check_location(session, user, location_id)
    return session.exec(select(CareContact).where(CareContact.location_id == location_id)).all()


@router.delete("/care/contacts/{contact_id}", status_code=204)
def remove_contact(contact_id: int, session: Session = Depends(get_session), user: Account = Depends(require_user)):
    contact = session.get(CareContact, contact_id)
    if contact is None:
        raise HTTPException(404, "Contact not found.")
    check_location(session, user, contact.location_id)
    session.delete(contact)
    session.commit()


@router.put("/care/profiles/{person_id}/faces")
def enroll_faces(person_id: int, photos: list[UploadFile] = File(), session: Session = Depends(get_session), user: Account = Depends(require_user)):
    check_profile(session, user, person_id)
    if session.get(ElderlyProfile, person_id) is None:
        raise HTTPException(404, "Resident not found.")
    if not 3 <= len(photos) <= 10:
        raise HTTPException(422, "Select 3 to 10 consented reference photos of this resident.")
    try:
        import cv2
    except ImportError as exc:
        raise HTTPException(503, "Install the optional OpenCV contrib environment.") from exc
    import numpy as np
    from fall_detection.vision import prepare_face

    if not hasattr(cv2, "face"):
        raise HTTPException(503, "Install the optional OpenCV contrib environment.")
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    samples = []
    for photo in photos:
        data = photo.file.read(4 * 1024 * 1024 + 1)
        if len(data) > 4 * 1024 * 1024:
            raise HTTPException(413, "Each photo must be under 4 MB.")
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise HTTPException(422, "Every reference must be a readable image.")
        faces = detector.detectMultiScale(image, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces) != 1:
            raise HTTPException(422, "Every reference must contain exactly one visible face.")
        x, y, w, h = faces[0]
        sample = prepare_face(image[y:y+h, x:x+w])
        ok, encoded = cv2.imencode(".png", sample)
        if not ok:
            raise HTTPException(422, "Could not encode a reference face.")
        samples.append(encoded.tobytes())
    if len(set(samples)) != len(samples):
        raise HTTPException(422, "Choose distinct photos of the resident.")
    for row in session.exec(select(ResidentFace).where(ResidentFace.person_id == person_id)):
        session.delete(row)
    session.add_all([ResidentFace(person_id=person_id, image=sample) for sample in samples])
    session.commit()
    return {"enrolled": len(samples)}


@router.delete("/care/profiles/{person_id}/faces", status_code=204)
def delete_faces(person_id: int, session: Session = Depends(get_session), user: Account = Depends(require_user)):
    check_profile(session, user, person_id)
    for row in session.exec(select(ResidentFace).where(ResidentFace.person_id == person_id)):
        session.delete(row)
    session.commit()


@router.get("/care/locations/{location_id}/camera-events")
def camera_events(location_id: int, session: Session = Depends(get_session), user: Account = Depends(require_user)):
    check_location(session, user, location_id)
    statement = select(CameraFall, FamilyFollowup.alert_status).outerjoin(
        FamilyFollowup, FamilyFollowup.camera_event_id == CameraFall.id
    ).where(CameraFall.location_id == location_id).order_by(
        CameraFall.id.desc()
    ).limit(100)
    return [{**event.model_dump(), "family_alert_status": family_status}
            for event, family_status in session.exec(statement)]


@router.get("/care/locations/{location_id}/fall-counts")
def resident_fall_counts(location_id: int, session: Session = Depends(get_session), user: Account = Depends(require_user)):
    check_location(session, user, location_id)
    counts = {}
    for event in (FallEvent, CameraFall):
        statement = select(event.person_id, func.count()).where(
            event.location_id == location_id, event.person_id.is_not(None),
            event.event_type == "fall_detected"
        ).group_by(event.person_id)
        for person_id, count in session.exec(statement):
            counts[person_id] = counts.get(person_id, 0) + count
    return counts


class Assignment(BaseModel):
    person_id: int


@router.put("/care/camera-events/{event_id}/resident")
def assign_resident(event_id: int, data: Assignment, session: Session = Depends(get_session), user: Account = Depends(require_user)):
    event = session.get(CameraFall, event_id)
    profile = session.get(ElderlyProfile, data.person_id)
    if event is None or profile is None or event.location_id != profile.location_id:
        raise HTTPException(404, "Choose a resident at the event location.")
    check_location(session, user, event.location_id)
    if event.person_id is not None and event.person_id != data.person_id:
        raise HTTPException(409, "This fall was already assigned to a resident.")
    if event.person_id == data.person_id:
        return event
    event.person_id = profile.id
    opted_in = session.exec(select(CareContact.id).where(
        CareContact.person_id == profile.id, CareContact.role == "family", CareContact.notify.is_(True)
    ).limit(1)).first()
    if opted_in is not None:
        session.add(FamilyFollowup(camera_event_id=event_id, person_id=profile.id,
                                   location_id=event.location_id, occurred_at=event.occurred_at))
    session.commit()
    session.refresh(event)
    return event

