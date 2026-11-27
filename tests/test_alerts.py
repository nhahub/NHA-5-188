import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
import unittest

from sqlmodel import Session, SQLModel, create_engine

from backend.alerts import deliver_pending
from backend.models import ElderlyProfile, FallEvent, Location


class AlertDeliveryTests(unittest.TestCase):
    def test_retry_then_acknowledge_once(self):
        requests = []
        statuses = iter((503, 204))

        class Receiver(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.headers["Idempotency-Key"], self.headers["Authorization"], body))
                self.send_response(next(statuses))
                self.end_headers()

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Receiver)
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/alerts"
        engine = create_engine("sqlite://")
        SQLModel.metadata.create_all(engine)
        with Session(engine) as session:
            location = Location(name="Test", location_type="home")
            session.add(location)
            session.commit()
            profile = ElderlyProfile(full_name="Test", location_id=location.id)
            session.add(profile)
            session.commit()
            event = FallEvent(person_id=profile.id, location_id=location.id, event_type="fall_detected")
            other = FallEvent(person_id=profile.id, location_id=location.id, event_type="no_fall")
            session.add_all([event, other])
            session.commit()
            event_id = event.id
            self.assertEqual(deliver_pending(session, url, "test-token"), 1)
            self.assertEqual(session.get(FallEvent, event_id).alert_status, "pending")
            self.assertEqual(deliver_pending(session, url, "test-token"), 0)
            self.assertEqual(session.get(FallEvent, event_id).alert_status, "sent")
            self.assertEqual(deliver_pending(session, url, "test-token"), 0)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(requests[0][1], "Bearer test-token")
        self.assertEqual(requests[0][2]["event_id"], event_id)


if __name__ == "__main__":
    unittest.main()
