from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from sqlmodel import Session, select

from fall_detection.classifier import DEFAULT_MODEL_DIR, FallClassifier

from .auth import Account, LocationOwner, check_location, check_profile, owned_ids, require_user
from .auth import router as auth_router
from .database import create_db_and_tables, get_session
from .live import router as live_router
from .models import CameraFall, Location, ElderlyProfile, FallEvent, WorkspaceDetails
from .medical import router as medical_router, migrate as migrate_medical
from .care import router as care_router
from .profile_photos import ProfilePhoto, decode_photo
from .profile_photos import router as photos_router
from .vision_routes import router as vision_router, face_available, vision_available
from .schemas import (
    LocationCreate, LocationRead,
    ProfileCreate, ProfileRead,
    EventCreate, EventRead, PredictionRequest, PredictionRead,
)

logger = logging.getLogger(__name__)
SAVED_MODEL_DIR = Path(__file__).resolve().parents[1] / "analysis" / "model_results"


def model_directory():
    """Honor explicit configuration, then new training output, then the saved package."""
    configured = os.environ.get("FALL_MODEL_DIR")
    if configured:
        return Path(configured)
    if DEFAULT_MODEL_DIR.exists():
        return DEFAULT_MODEL_DIR
    return SAVED_MODEL_DIR


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()
    migrate_medical()
    directory = model_directory()
    app.state.classifier = None
    try:
        app.state.classifier = FallClassifier(directory)
        logger.info("Loaded fall classifier %s from %s", app.state.classifier.version, directory)
    except FileNotFoundError:
        logger.warning("Fall model package is missing or incomplete at %s", directory)
    except Exception:
        logger.exception("Could not load the fall model package at %s", directory)
    yield


app = FastAPI(
    title="DEPI Fall Detection API",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(auth_router)
app.include_router(live_router)
app.include_router(photos_router)
app.include_router(vision_router, dependencies=[Depends(require_user)])
app.include_router(care_router)
app.include_router(medical_router)
app.mount("/app", StaticFiles(directory=Path(__file__).resolve().parents[1] / "frontend", html=True), name="dashboard")


@app.get("/")
def home():
    return {"message": "Fall Detection API is running"}


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model_loaded": request.app.state.classifier is not None,
        "camera_enabled": vision_available(),
        "video_analysis_available": vision_available(),
        "face_preview_available": face_available() and vision_available(),
    }


@app.post("/predict", response_model=PredictionRead)
def predict(data: PredictionRequest, request: Request, user: Account = Depends(require_user)):
    classifier = request.app.state.classifier
    if classifier is None:
        raise HTTPException(503, "Fall classifier is unavailable.")
    try:
        return classifier.predict(data.features)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


# LOCATIONS

@app.post("/locations", response_model=LocationRead, status_code=201)
def create_location(
    data: LocationCreate,
    session: Session = Depends(get_session),
    user: Account = Depends(require_user),
):
    expected = "home" if user.role == "guardian" else "nursing_home"
    if data.location_type != expected:
        raise HTTPException(422, "Choose the location type for your account.")
    location = Location(**data.model_dump())
    session.add(location)
    session.flush()
    session.add(LocationOwner(location_id=location.id, account_id=user.id))
    session.commit()
    session.refresh(location)
    return location


@app.get("/locations", response_model=list[LocationRead])
def list_locations(session: Session = Depends(get_session), user: Account = Depends(require_user)):
    return session.exec(select(Location).where(Location.id.in_(owned_ids(user)))).all()


@app.put("/locations/{location_id}/workspace")
def save_workspace(location_id: int, details: WorkspaceDetails, session: Session = Depends(get_session), user: Account = Depends(require_user)):
    check_location(session, user, location_id)
    if session.get(Location, location_id) is None:
        raise HTTPException(404, "Location not found")
    if details.location_id != location_id:
        raise HTTPException(422, "Location does not match")
    if details.logo and (not details.logo.startswith(("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")) or len(details.logo) > 700000):
        raise HTTPException(422, "Logo must be a PNG, JPEG or WebP image under 500 KB")
    session.merge(details)
    session.commit()
    return details


@app.get("/locations/{location_id}/workspace")
def get_workspace(location_id: int, session: Session = Depends(get_session), user: Account = Depends(require_user)):
    check_location(session, user, location_id)
    if session.get(Location, location_id) is None:
        raise HTTPException(404, "Location not found")
    return session.get(WorkspaceDetails, location_id) or {"location_id": location_id}


# PROFILES

@app.post("/profiles", response_model=ProfileRead, status_code=201)
def create_profile(
    data: ProfileCreate,
    session: Session = Depends(get_session),
    user: Account = Depends(require_user),
):
    check_location(session, user, data.location_id)
    if session.get(Location, data.location_id) is None:
        raise HTTPException(404, "Location not found")

    validate_profile_photo(data.face_image_path)
    image = decode_photo(data.avatar_data) if data.avatar_data else None
    profile = ElderlyProfile(**data.model_dump(exclude={"avatar_data"}))
    session.add(profile)
    session.flush()
    if image:
        session.add(ProfilePhoto(person_id=profile.id, image=image))
        profile.face_image_path = f"/profiles/{profile.id}/photo"
    session.commit()
    session.refresh(profile)
    return profile


@app.get("/profiles", response_model=list[ProfileRead])
def list_profiles(
    location_id: Optional[int] = None,
    session: Session = Depends(get_session),
    user: Account = Depends(require_user),
):
    statement = select(ElderlyProfile).where(ElderlyProfile.location_id.in_(owned_ids(user)))

    if location_id is not None:
        statement = statement.where(
            ElderlyProfile.location_id == location_id
        )

    return session.exec(statement).all()


def validate_profile_photo(photo: Optional[str]):
    if photo is None:
        return
    import base64
    import binascii
    allowed = {"data:image/png;base64": b"\x89PNG\r\n\x1a\n", "data:image/jpeg;base64": b"\xff\xd8\xff", "data:image/webp;base64": b"RIFF"}
    try:
        header, encoded = photo.split(",", 1)
        raw = base64.b64decode(encoded, validate=True)
        if header not in allowed or len(raw) > 500 * 1024 or not raw.startswith(allowed[header]):
            raise ValueError()
        if header == "data:image/webp;base64" and raw[8:12] != b"WEBP":
            raise ValueError()
    except (ValueError, binascii.Error):
        raise HTTPException(422, "Choose a valid PNG, JPEG or WebP image under 500 KB.")


@app.put("/profiles/{person_id}", response_model=ProfileRead)
def update_profile(person_id: int, data: ProfileCreate, session: Session = Depends(get_session)):
    profile = session.get(ElderlyProfile, person_id)
    if profile is None or profile.location_id != data.location_id:
        raise HTTPException(404, "Resident not found at this location")
    validate_profile_photo(data.face_image_path)
    for field, value in data.model_dump().items():
        setattr(profile, field, value)
    session.add(profile)
    session.commit()
    session.refresh(profile)
    return profile


# HISTORY

@app.post("/history/events", response_model=EventRead, status_code=201)
def create_event(
    data: EventCreate,
    session: Session = Depends(get_session),
    user: Account = Depends(require_user),
):
    person = check_profile(session, user, data.person_id)

    if person is None:
        raise HTTPException(404, "Profile not found")

    event = FallEvent(
        person_id=person.id,
        location_id=person.location_id,
        event_type=data.event_type,
        confidence=data.confidence,
        source=data.source,
        alert_status=(
            "pending"
            if data.event_type == "fall_detected"
            else "not_required"
        ),
        notes=data.notes,
        occurred_at=data.occurred_at or datetime.now(timezone.utc),
    )

    session.add(event)
    session.commit()
    session.refresh(event)
    return event


@app.get(
    "/history/person/{person_id}",
    response_model=list[EventRead],
)
def person_history(
    person_id: int,
    session: Session = Depends(get_session),
    user: Account = Depends(require_user),
):
    check_profile(session, user, person_id)
    if session.get(ElderlyProfile, person_id) is None:
        raise HTTPException(404, "Profile not found")

    statement = (
        select(FallEvent)
        .where(FallEvent.person_id == person_id)
        .order_by(FallEvent.occurred_at.desc())
    )
    events = list(session.exec(statement).all())
    events.extend(session.exec(select(CameraFall).where(CameraFall.person_id == person_id)).all())
    return sorted(events, key=lambda event: (event.occurred_at, event.id), reverse=True)


@app.get(
    "/history/location/{location_id}",
    response_model=list[EventRead],
)
def location_history(
    location_id: int,
    session: Session = Depends(get_session),
    user: Account = Depends(require_user),
):
    check_location(session, user, location_id)
    if session.get(Location, location_id) is None:
        raise HTTPException(404, "Location not found")

    statement = (
        select(FallEvent)
        .where(FallEvent.location_id == location_id)
        .order_by(FallEvent.occurred_at.desc())
    )
    events = list(session.exec(statement).all())
    events.extend(session.exec(select(CameraFall).where(CameraFall.location_id == location_id)).all())
    return sorted(events, key=lambda event: (event.occurred_at, event.id), reverse=True)
