import tempfile
import unittest
from pathlib import Path
from datetime import date, datetime
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError
from backend import medical as m


class MedicationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for mock in (patch.object(m,"DATABASE_FILE",Path(tmp.name)/"care.db"),
                     patch.object(m,"now",return_value=datetime(2026,1,1,12))):
            mock.start()
            self.addCleanup(mock.stop)
        with m.database() as db:
            db.executescript("""CREATE TABLE elderlyprofile(id INTEGER PRIMARY KEY,location_id INTEGER,full_name TEXT,emergency_contact_name TEXT,emergency_contact_phone TEXT);
            CREATE TABLE carecontact(id INTEGER PRIMARY KEY);
            INSERT INTO elderlyprofile VALUES(1,1,'Resident',NULL,NULL);""")
        m.migrate()
        self.user = {"id":"care-worker","location":1}
        self.rx = dict(name="Test",dosage="As prescribed",instructions="Test instructions",frequency="Daily",
                       times=["09:00","12:00","20:00"],start=date(2026,1,1),end=date(2026,1,1))

    def test_schedule_and_confirmation(self):
        m.prescribe(1,m.Prescription(**self.rx),self.user)
        def read():
            return m.overview(None,self.user)["doses"]
        first=read()
        self.assertEqual([d["status"] for d in first],["Due","Due","Upcoming"])
        self.assertEqual([d["overdue"] for d in first],[True,False,False])
        self.assertEqual(first,read())
        for index,status in enumerate(("Given","Skipped")):
            decision=m.Decision(status=status)
            m.confirm(1,first[index]["id"],decision,self.user)
            with self.assertRaises(HTTPException):
                m.confirm(1,first[index]["id"],decision,self.user)
            row=read()[index]
            self.assertEqual((row["status"],row["actor"],row["recorded"]),(status,"care-worker","2026-01-01T12:00:00"))
        with self.assertRaises(HTTPException):
            m.confirm(1,first[2]["id"],m.Decision(status="Given"),self.user)
        self.assertFalse(m.overview(date(2026,1,2),self.user)["doses"])

    def test_scope_dates_and_times(self):
        for invalid in ({"end":date(2025,1,1)},{"times":["24:00"]},{"times":["08:00","08:00"]}):
            with self.assertRaises(ValidationError):
                m.Prescription(**(self.rx|invalid))
        with self.assertRaises(HTTPException):
            m.prescribe(1,m.Prescription(**self.rx),self.user|{"location":2})
