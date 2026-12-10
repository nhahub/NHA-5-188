"""Location-scoped medical care. Schedule times are explicitly UTC."""
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Request
from pydantic import BaseModel, Field, model_validator

from .database import DATABASE_FILE

router = APIRouter(prefix="/medical", tags=["Medical"])
tables = {"conditions": "medical_condition", "injuries": "medical_injury", "allergies": "medical_allergy"}


@contextmanager
def database():
    db = sqlite3.connect(DATABASE_FILE, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            yield db
    finally:
        db.close()


def migrate():
    with database() as db:
        db.executescript((Path(__file__).parent / "migrations/001_medical.sql").read_text())


def staff(request: Request, location: int):
    hosts = {"localhost", "127.0.0.1", "::1"}
    if (not request.client or request.client.host not in hosts or request.url.hostname not in hosts
            or request.headers.get("origin", str(request.base_url).rstrip("/")) != str(request.base_url).rstrip("/")):
        raise HTTPException(403, "Open the staff workspace on the local workstation.")
    if request.method == "GET":
        return {"location": location}
    with database() as db:
        nurse = db.execute("""SELECT c.id,c.name FROM carecontact c JOIN location l ON l.id=c.location_id
            WHERE c.id=? AND c.location_id=? AND (c.role IN ('nurse','doctor','caregiver','other') OR
            (l.location_type='home' AND c.role='family' AND c.person_id=?))""",
            (request.headers.get("x-care-contact"), location, request.path_params.get("resident"))).fetchone()
    if not nurse:
        raise HTTPException(422, "Select the responsible care contact from this location's care contacts.")
    return {"location": location, "id": f"{nurse['name']} (contact {nurse['id']})", "contact": nurse["id"]}


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def authorize(db, resident, user):
    if not db.execute("SELECT 1 FROM elderlyprofile WHERE id=? AND location_id=?", (resident, user["location"])).fetchone():
        raise HTTPException(404, "Resident unavailable")
    db.execute("INSERT OR IGNORE INTO medical_staff VALUES(?,?)", (user["id"], user.get("contact")))


def audit(db, resident, user, action):
    db.execute("INSERT INTO medical_update(resident,actor,action,at) VALUES(?,?,?,?)",
               (resident, user["id"], action, now().isoformat()))


class Profile(BaseModel):
    revision: int
    history: str
    notes: str
    doctor: str
    emergency: str
    conditions: list[str]
    injuries: list[str]
    allergies: list[str]


@router.put("/{resident}/profile")
def save_profile(resident: int, body: Profile, user=Depends(staff)):
    with database() as db:
        authorize(db, resident, user)
        result = db.execute("UPDATE medical_profile SET history=?,notes=?,doctor=?,emergency=?,revision=revision+1 WHERE resident=? AND revision=?",
                            (body.history, body.notes, body.doctor, body.emergency, resident, body.revision))
        if not result.rowcount:
            raise HTTPException(409, "Profile changed. Reload before editing.")
        for key, table in tables.items():
            db.execute(f"DELETE FROM {table} WHERE resident=?", (resident,))
            db.executemany(f"INSERT INTO {table}(resident,description) VALUES(?,?)",
                           [(resident, value.strip()) for value in getattr(body, key) if value.strip()])
        audit(db, resident, user, "Medical profile updated")
    return {"saved": True}


class Prescription(BaseModel):
    name: str = Field(min_length=1)
    dosage: str = Field(min_length=1)
    instructions: str = Field(min_length=1)
    frequency: Literal["Daily", "Weekly"]
    times: list[str] = Field(min_length=1, max_length=24)
    start: date
    end: date | None = None
    prescriber: str = ""
    notes: str = ""

    @model_validator(mode="after")
    def validate_schedule(self):
        import re
        if (self.end and self.end < self.start or len(set(self.times)) != len(self.times)
                or any(not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", t) for t in self.times)
                or not all(x.strip() for x in (self.name, self.dosage, self.instructions))):
            raise ValueError("Check prescription, date range and unique HH:MM times")
        return self


@router.post("/{resident}/medications", status_code=201)
def prescribe(resident: int, body: Prescription, user=Depends(staff)):
    with database() as db:
        authorize(db, resident, user)
        mid = db.execute("INSERT INTO medication(resident,name,dosage,instructions,frequency,start,end,prescriber,notes,next_day,actor) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                         (resident, body.name, body.dosage, body.instructions, body.frequency, str(body.start),
                          str(body.end) if body.end else None, body.prescriber, body.notes, str(max(body.start,now().date())), user["id"])).lastrowid
        db.executemany("INSERT INTO medication_schedule(medication,time) VALUES(?,?)", [(mid,t) for t in body.times])
        audit(db, resident, user, "Added medication: " + body.name)
    return {"id": mid}


def materialize(db, location, today):
    for med in db.execute("SELECT m.* FROM medication m JOIN elderlyprofile p ON p.id=m.resident WHERE p.location_id=? AND next_day<=? AND (end IS NULL OR next_day<=end)", (location,str(today + timedelta(days=1)))).fetchall():
        day = date.fromisoformat(med["next_day"])
        limit = min(today + timedelta(days=1), date.fromisoformat(med["end"]) if med["end"] else date.max)
        step = 7 if med["frequency"] == "Weekly" else 1
        day += timedelta(days=(date.fromisoformat(med["start"]) - day).days % step)
        while day <= limit:
            db.execute("INSERT OR IGNORE INTO medication_dose(schedule,at) SELECT id,? || 'T' || time || ':00' FROM medication_schedule WHERE medication=?", (str(day),med["id"]))
            day += timedelta(days=step)
        db.execute("UPDATE medication SET next_day=? WHERE id=?", (str(day), med["id"]))


@router.get("/overview")
def overview(day: date | None = None, user=Depends(staff), resident_id: int | None = None):
    stamp = now()
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        materialize(db, user["location"], stamp.date())
        if day and day > stamp.date() + timedelta(days=1):
            db.execute("""INSERT OR IGNORE INTO medication_dose(schedule,at)
                SELECT s.id,? || 'T' || s.time || ':00' FROM medication_schedule s
                JOIN medication m ON m.id=s.medication JOIN elderlyprofile p ON p.id=m.resident
                WHERE p.location_id=? AND m.start<=? AND (m.end IS NULL OR m.end>=?)
                AND (m.frequency='Daily' OR (julianday(?)-julianday(m.start)) % 7=0)""",
                (str(day),user["location"],str(day),str(day),str(day)))
        def rows(sql, *args):
            return [dict(r) for r in db.execute(sql,args)]
        residents = rows("SELECT p.id,p.full_name,p.emergency_contact_name,p.emergency_contact_phone,m.* FROM elderlyprofile p JOIN medical_profile m ON m.resident=p.id WHERE location_id=? AND (? IS NULL OR p.id=?)", user["location"],resident_id,resident_id)
        for r in residents:
            for key,table in tables.items():
                r[key] = [v[0] for v in db.execute(f"SELECT description FROM {table} WHERE resident=?", (r["id"],))]
            r["medications"] = rows("SELECT * FROM medication WHERE resident=?",r["id"])
            for med in r["medications"]:
                med["times"] = [v[0] for v in db.execute("SELECT time FROM medication_schedule WHERE medication=? ORDER BY time",(med["id"],))]
            r["updates"] = rows("SELECT action,actor,at FROM medical_update WHERE resident=? ORDER BY id DESC LIMIT 30",r["id"])
        doses = rows("""SELECT d.id,d.at,m.name,m.dosage,m.instructions,m.resident,p.full_name,a.status,a.actor,a.at AS recorded
            FROM medication_dose d JOIN medication_schedule s ON s.id=d.schedule JOIN medication m ON m.id=s.medication
            JOIN elderlyprofile p ON p.id=m.resident LEFT JOIN medication_administration a ON a.dose=d.id
            WHERE p.location_id=? AND (? IS NULL OR p.id=?) AND (substr(d.at,1,10)=? OR (a.dose IS NULL AND d.at<=?)) ORDER BY d.at""",
            user["location"],resident_id,resident_id,str(day or stamp.date()),stamp.isoformat())
        for d in doses:
            d["overdue"] = not d["status"] and d["at"] < stamp.replace(second=0).isoformat()
            d["status"] = d["status"] or ("Due" if d["at"] <= stamp.isoformat() else "Upcoming")
        return {"residents": residents,"doses": doses}


class Decision(BaseModel):
    status: Literal["Given","Skipped","Missed"]


@router.post("/{resident}/doses/{dose}")
def confirm(resident: int,dose: int,body: Decision,user=Depends(staff)):
    with database() as db:
        authorize(db,resident,user)
        stamp = now().isoformat()
        row = db.execute("""SELECT d.at FROM medication_dose d JOIN medication_schedule s ON s.id=d.schedule
            JOIN medication m ON m.id=s.medication WHERE d.id=? AND m.resident=?""",(dose,resident)).fetchone()
        if not row or row[0] > stamp:
            raise HTTPException(409,"Dose unavailable or not due")
        if not db.execute("INSERT OR IGNORE INTO medication_administration VALUES(?,?,?,?)",(dose,body.status,stamp,user["id"])).rowcount:
            raise HTTPException(409,"Dose already recorded")
    return {"saved": True}
