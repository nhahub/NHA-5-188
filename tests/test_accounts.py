import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from backend import database
from backend.main import app
from backend.models import Location, CameraFall
from backend.auth import Account, LoginSession


class AccountsTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(self.engine)
        def sessions():
            with Session(self.engine) as session:
                yield session
        app.dependency_overrides[database.get_session] = sessions
        self.addCleanup(app.dependency_overrides.clear)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.addCleanup(self.engine.dispose)

    def signup(self, email="a@example.com", role="guardian"):
        response = self.client.post("/auth/signup", json={"email": email, "password": "test-password-123", "name": "Test", "role": role})
        self.assertEqual(response.status_code, 201, response.text)
        return self.client.get("/locations").json()[0]["id"]

    def test_login_expiry_and_logout(self):
        self.assertEqual(self.client.get("/profiles").status_code, 401)
        self.signup()
        self.assertEqual(self.client.get("/auth/me").json()["role"], "guardian")
        with Session(self.engine) as session:
            account = session.exec(select(Account)).one()
            self.assertNotIn("test-password", account.password_hash)
            login = session.exec(select(LoginSession)).one()
            login.expires = 0
            session.commit()
        self.assertEqual(self.client.get("/profiles").status_code, 401)
        self.assertEqual(self.client.post("/auth/signin", json={"email": "a@example.com", "password": "wrong-password"}).status_code, 401)
        self.assertEqual(self.client.post("/auth/signin", json={"email": "A@example.com", "password": "test-password-123"}).status_code, 200)
        self.client.post("/auth/signout")
        self.assertEqual(self.client.get("/profiles").status_code, 401)

    def test_tenants_and_multiple_residents(self):
        first = self.signup(role="nursing_home")
        ids = []
        for name in ["Resident A", "Resident B"]:
            response = self.client.post("/profiles", json={"location_id": first, "full_name": name})
            self.assertEqual(response.status_code, 201)
            ids.append(response.json()["id"])
        self.assertEqual(len(self.client.get("/profiles").json()), 2)
        contact = self.client.post("/care/contacts", json={"location_id": first, "role": "nurse", "name": "Nurse", "phone": "123456789"}).json()["id"]
        with Session(self.engine) as session:
            event = CameraFall(location_id=first)
            session.add(event); session.commit(); session.refresh(event)
            event_id = event.id
            session.add(Location(name="Legacy private", location_type="home")); session.commit()
        self.client.post("/auth/signout")
        second = self.signup("b@example.com")
        self.assertNotEqual(first, second)
        self.assertEqual(len(self.client.get("/locations").json()), 1)
        self.assertEqual(self.client.get("/profiles").json(), [])
        for path in [f"/history/person/{ids[0]}", f"/history/location/{first}",
                     f"/locations/{first}/workspace",
                     f"/care/locations/{first}/contacts", f"/care/locations/{first}/camera-events",
                     f"/care/locations/{first}/fall-counts"]:
            self.assertEqual(self.client.get(path).status_code, 404, path)
        self.assertEqual(self.client.put(f"/locations/{first}/workspace", json={"location_id": first}).status_code, 404)
        self.assertEqual(self.client.post("/profiles", json={"location_id": first, "full_name": "Bad"}).status_code, 404)
        self.assertEqual(self.client.post("/history/events", json={"person_id": ids[0]}).status_code, 404)
        self.assertEqual(self.client.delete(f"/care/contacts/{contact}").status_code, 404)
        self.assertEqual(self.client.delete(f"/care/profiles/{ids[0]}/faces").status_code, 404)
        self.assertEqual(self.client.put(f"/care/camera-events/{event_id}/resident", json={"person_id": ids[0]}).status_code, 404)

    def test_duplicate_signup_and_cross_origin(self):
        self.signup()
        self.assertEqual(self.client.post("/auth/signup", json={"email": "A@example.com", "password": "test-password-123", "name": "X", "role": "guardian"}).status_code, 409)
        self.assertEqual(self.client.post("/auth/signout", headers={"Origin": "https://other.example"}).status_code, 403)

    def test_live_saves_profile_alert_and_rejects_other_profile(self):
        location_id = self.signup()
        person_id = self.client.post("/profiles", json={"location_id": location_id, "full_name": "Resident A"}).json()["id"]
        other_id = self.client.post("/profiles", json={"location_id": location_id, "full_name": "Resident B"}).json()["id"]
        self.client.post("/care/contacts", json={"location_id": location_id, "person_id": person_id, "role": "family", "name": "Family", "phone": "123456789", "notify": True})
        class Detector:
            def process(self, packet):
                return {"tracks": [], "falls": [7], "slow": False}
        with patch("backend.live.database.engine", self.engine), patch("backend.live.vision_available", return_value=True), patch("backend.live.LiveDetector", Detector):
            with self.client.websocket_connect(f"/profiles/{person_id}/live", headers={"origin": "http://testserver"}) as socket:
                self.assertTrue(socket.receive_json()["ready"])
                socket.send_json({"image": "dummy", "timestamp": 1})
                self.assertEqual(len(socket.receive_json()["event_ids"]), 1)
            from starlette.websockets import WebSocketDisconnect
            with self.assertRaises(WebSocketDisconnect):
                with self.client.websocket_connect("/profiles/999/live", headers={"origin": "http://testserver"}):
                    pass
        with Session(self.engine) as session:
            event = session.exec(select(CameraFall)).one()
            self.assertEqual(event.location_id, location_id)
            self.assertEqual(event.person_id, person_id)
            self.assertEqual(event.alert_status, "pending")
            from backend.models import FamilyFollowup
            followup = session.exec(select(FamilyFollowup)).one()
            self.assertEqual(followup.person_id, person_id)
            self.assertEqual(followup.camera_event_id, event.id)
        self.assertEqual(len(self.client.get(f"/history/person/{person_id}").json()), 1)
        self.assertEqual(self.client.get(f"/history/person/{other_id}").json(), [])
        self.client.post("/auth/signout")
        self.signup("other@example.com")
        with patch("backend.live.database.engine", self.engine):
            with self.assertRaises(WebSocketDisconnect):
                with self.client.websocket_connect(f"/profiles/{person_id}/live", headers={"origin": "http://testserver"}):
                    pass


if __name__ == "__main__":
    unittest.main()
