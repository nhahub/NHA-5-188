from contextlib import contextmanager
from unittest.mock import patch
import sqlite3

import pytest
from fastapi import HTTPException
from sqlmodel import SQLModel, Session, create_engine
from starlette.requests import Request

from backend import care, medical
from backend.models import Location


def test_staff_roles_and_notification_rules():
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        location = Location(name="Care home", location_type="nursing_home")
        session.add(location)
        session.commit()
        session.refresh(location)
        for role in ("nurse", "doctor", "caregiver", "other"):
            contact = care.add_contact(care.ContactInput(location_id=location.id, role=role, name=role, phone="01234567890"), session)
            assert contact.role == role
        with pytest.raises(HTTPException):
            care.add_contact(care.ContactInput(location_id=location.id, role="doctor", name="Doctor", phone="01234567890", notify=True), session)


def test_medical_changes_accept_doctor_at_residents_location():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript("""CREATE TABLE location(id INTEGER PRIMARY KEY, location_type TEXT);
        CREATE TABLE carecontact(id INTEGER PRIMARY KEY, name TEXT, location_id INTEGER, role TEXT, person_id INTEGER);
        INSERT INTO location VALUES(1, 'nursing_home');
        INSERT INTO carecontact VALUES(1, 'Doctor', 1, 'doctor', NULL);""")
    @contextmanager
    def fake_database():
        yield db
    request = Request({"type": "http", "method": "PUT", "scheme": "http", "server": ("localhost", 8001),
                       "client": ("127.0.0.1", 1234), "path": "/medical/1/profile", "root_path": "",
                       "headers": [(b"x-care-contact", b"1")], "path_params": {"resident": 1}})
    with patch.object(medical, "database", fake_database):
        assert medical.staff(request, 1)["contact"] == 1
        with pytest.raises(HTTPException):
            medical.staff(request, 2)
    db.close()
