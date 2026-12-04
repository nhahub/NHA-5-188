"""Explicit local-admin migration of a legacy location to an existing account."""
import argparse
from sqlmodel import Session, select
from .auth import Account, LocationOwner
from .database import create_db_and_tables, engine
from .models import Location


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--email", required=True)
    parser.add_argument("--location", required=True, type=int)
    args = parser.parse_args()
    create_db_and_tables()
    with Session(engine) as session:
        account = session.exec(select(Account).where(Account.email == args.email.strip().lower())).first()
        location = session.get(Location, args.location)
        if account is None or location is None:
            parser.error("Account or location does not exist.")
        if session.get(LocationOwner, location.id) is not None:
            parser.error("This location already has an owner; no changes made.")
        expected = "home" if account.role == "guardian" else "nursing_home"
        if location.location_type != expected:
            parser.error("The account role does not match the location type.")
        session.add(LocationOwner(location_id=location.id, account_id=account.id))
        session.commit()
        print("Location and its care records assigned to the selected account.")


if __name__ == "__main__":
    main()
