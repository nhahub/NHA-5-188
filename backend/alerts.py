"""Deliver pending fall alerts to an explicitly configured webhook."""

import argparse
import hashlib
import json
import os
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from sqlmodel import or_, select

from .database import create_db_and_tables, get_session
from .models import CameraFall, CareContact, FallEvent, FamilyFollowup


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def deliver_pending(session, webhook_url, token=None):
    """Attempt each pending event once and mark acknowledged events as sent."""
    opener = build_opener(RejectRedirects())
    pending = []
    for event_type in (CameraFall, FallEvent, FamilyFollowup):
        for event_id in session.exec(select(event_type.id).where(
            event_type.event_type == "fall_detected", event_type.alert_status == "pending"
        )).all():
            pending.append((event_type, event_id))
    failed = 0
    for event_type, event_id in pending:
        event = session.get(event_type, event_id)
        if event is None or event.alert_status != "pending":
            continue
        created_at = event.created_at.isoformat()
        key = hashlib.sha256(f"{event.id}:{created_at}".encode()).hexdigest()
        nurses = CareContact.role == "nurse"
        family = (CareContact.role == "family") & (CareContact.person_id == event.person_id)
        recipients = nurses
        if event_type is FamilyFollowup:
            key = "family-" + key
            recipients = family
        elif event_type is CameraFall:
            key = "camera-" + key
        else:
            recipients = or_(nurses, family)
        contacts = session.exec(select(CareContact).where(
            CareContact.location_id == event.location_id, CareContact.notify.is_(True), recipients
        )).all()
        payload = {
            "event_id": event.id,
            "event_type": event.event_type,
            "person_id": event.person_id,
            "location_id": event.location_id,
            "occurred_at": event.occurred_at.isoformat(),
        }
        if event_type is CameraFall:
            payload.update(origin="camera", suggested_person_id=event.suggested_person_id, camera=event.notes)
        elif event_type is FamilyFollowup:
            if not contacts:
                event.alert_status = "not_required"
                session.commit()
                continue
            payload.update(origin="family_followup", camera_event_id=event.camera_event_id)
        if contacts:
            payload["recipients"] = [{"role": contact.role, "phone": contact.phone} for contact in contacts]
        headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": key,
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(webhook_url, json.dumps(payload).encode(), headers, method="POST")
        # Release the read transaction while the receiver is responding.
        session.rollback()
        try:
            with opener.open(request, timeout=5) as response:
                if not 200 <= response.status < 300:
                    raise OSError(f"Unexpected HTTP status {response.status}")
        except HTTPError as exc:
            exc.close()
            failed += 1
            print(f"Alert {event_id} remains pending (HTTP {exc.code}).", flush=True)
            continue
        except (URLError, OSError):
            failed += 1
            print(f"Alert {event_id} remains pending (receiver unavailable).", flush=True)
            continue

        event = session.get(event_type, event_id, populate_existing=True)
        if event is not None and event.alert_status == "pending":
            event.alert_status = "sent"
            session.commit()
        print(f"Alert {event_id} acknowledged by the receiver.", flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Process the current queue and exit")
    parser.add_argument("--interval", type=int, default=1, help="Seconds between queue checks")
    args = parser.parse_args()
    webhook_url = os.environ.get("FALL_ALERT_WEBHOOK_URL", "")
    endpoint = urlsplit(webhook_url)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname or endpoint.username:
        parser.error("Set FALL_ALERT_WEBHOOK_URL to the HTTP(S) receiver address without embedded credentials.")
    if args.interval < 1:
        parser.error("--interval must be positive")
    token = os.environ.get("FALL_ALERT_WEBHOOK_TOKEN")

    create_db_and_tables()
    try:
        while True:
            sessions = get_session()
            try:
                failed = deliver_pending(next(sessions), webhook_url, token)
            finally:
                sessions.close()
            if args.once:
                return int(failed > 0)
            sleep(args.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
