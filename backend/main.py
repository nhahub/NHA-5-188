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

from .database import create_db_and_tables, get_session
from .models import CameraFall, Location, ElderlyProfile, FallEvent
from .care import router as care_router
from .vision_routes import router as vision_router, face_available, vision_available
from .schemas import (
    LocationCreate, LocationRead,
    ProfileCreate, ProfileRead,
    EventCreate, EventRead, PredictionRequest, PredictionRead,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()
    directory = Path(os.environ.get("FALL_MODEL_DIR", str(DEFAULT_MODEL_DIR)))
    app.state.classifier = None
    try:
        app.state.classifier = FallClassifier(directory)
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
app.include_router(vision_router)
app.include_router(care_router)
app.mount("/app", StaticFiles(directory=Path(__file__).resolve().parents[1] / "frontend", html=True), name="dashboard")


@app.get("/")
def home():
    return {"message": "Fall Detection API is running"}


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model_loaded": request.app.state.classifier is not None,
        "camera_enabled": False,
        "video_analysis_available": vision_available(),
        "face_preview_available": face_available() and vision_available(),
    }


@app.post("/predict", response_model=PredictionRead)
def predict(data: PredictionRequest, request: Request):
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
):
    location = Location(**data.model_dump())
    session.add(location)
    session.commit()
    session.refresh(location)
    return location


@app.get("/locations", response_model=list[LocationRead])
def list_locations(session: Session = Depends(get_session)):
    return session.exec(select(Location)).all()


# PROFILES

@app.post("/profiles", response_model=ProfileRead, status_code=201)
def create_profile(
    data: ProfileCreate,
    session: Session = Depends(get_session),
):
    if session.get(Location, data.location_id) is None:
        raise HTTPException(404, "Location not found")

    profile = ElderlyProfile(**data.model_dump())
    session.add(profile)
    session.commit()
    session.refresh(profile)
    return profile


@app.get("/profiles", response_model=list[ProfileRead])
def list_profiles(
    location_id: Optional[int] = None,
    session: Session = Depends(get_session),
):
    statement = select(ElderlyProfile)

    if location_id is not None:
        statement = statement.where(
            ElderlyProfile.location_id == location_id
        )

    return session.exec(statement).all()


# HISTORY

@app.post("/history/events", response_model=EventRead, status_code=201)
def create_event(
    data: EventCreate,
    session: Session = Depends(get_session),
):
    person = session.get(ElderlyProfile, data.person_id)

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
):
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
):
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
