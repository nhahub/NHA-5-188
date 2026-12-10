import base64
import pytest
from fastapi import HTTPException
from sqlmodel import Session, SQLModel, create_engine
from backend.main import create_profile, update_profile
from backend.models import Location
from backend.schemas import ProfileCreate


def test_resident_photo_and_edit_keep_location():
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    photo = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nexample").decode()
    with Session(engine) as session:
        loc = Location(name="Home", location_type="nursing_home")
        session.add(loc); session.commit(); session.refresh(loc)
        resident = create_profile(ProfileCreate(location_id=loc.id, full_name="Resident", age=72, face_image_path=photo), session)
        updated = update_profile(resident.id, ProfileCreate(location_id=loc.id, full_name="New name", age=73, face_image_path=photo), session)
        assert (updated.full_name, updated.age, updated.face_image_path) == ("New name", 73, photo)
        with pytest.raises(HTTPException):
            update_profile(resident.id, ProfileCreate(location_id=loc.id + 1, full_name="Wrong"), session)
        with pytest.raises(HTTPException):
            create_profile(ProfileCreate(location_id=loc.id, full_name="Invalid", face_image_path="data:image/png;base64,aGVsbG8="), session)
