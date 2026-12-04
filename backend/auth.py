"""Account sessions and explicit location ownership for the dashboard."""
import hashlib
import hmac
import os
import secrets
import time
from threading import Lock
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import IntegrityError
from sqlmodel import SQLModel, Session, select
from sqlmodel import Field as DBField

from .database import get_session
from .models import Location, ElderlyProfile


class Account(SQLModel, table=True):
    id: int | None = DBField(default=None, primary_key=True)
    email: str = DBField(unique=True, index=True)
    name: str
    role: str
    password_hash: str


class LoginSession(SQLModel, table=True):
    token_hash: str = DBField(primary_key=True)
    account_id: int = DBField(foreign_key="account.id")
    expires: float


class LocationOwner(SQLModel, table=True):
    location_id: int = DBField(primary_key=True, foreign_key="location.id")
    account_id: int = DBField(foreign_key="account.id", index=True)


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=10, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value):
        value = value.strip().lower()
        if value.count("@") != 1 or not all(value.split("@")) or any(c.isspace() for c in value):
            raise ValueError("Enter a valid email address")
        return value


class Signup(Credentials):
    name: str = Field(min_length=1, max_length=150)
    role: Literal["guardian", "nursing_home"]


router = APIRouter(prefix="/auth", tags=["Accounts"])
COOKIE = "rafiq_session"
attempts = {}
attempt_lock = Lock()


def throttle(request: Request):
    """Small single-process pilot limit; put shared limits at the proxy when scaling."""
    now = time.monotonic()
    key = request.client.host if request.client else "unknown"
    with attempt_lock:
        for expired in [ip for ip, (_, deadline) in attempts.items() if deadline <= now]:
            del attempts[expired]
        count, deadline = attempts.get(key, (0, now + 60))
        if count >= 30 or (key not in attempts and len(attempts) >= 4096):
            raise HTTPException(429, "Too many attempts. Wait a minute and try again.", headers={"Retry-After": "60"})
        attempts[key] = (count + 1, deadline)


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def password_hash(password, salt=None):
    salt = salt or secrets.token_hex(16)
    result = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1)
    return salt + ":" + result.hex()


def public_account(account):
    return {"id": account.id, "name": account.name, "email": account.email, "role": account.role}


def require_user(request: Request, session: Session = Depends(get_session)):
    token = request.cookies.get(COOKIE, "")
    if request.headers.get("authorization", "").startswith("Bearer "):
        token = request.headers["authorization"][7:]
    login = session.get(LoginSession, digest(token)) if token else None
    if login is None or login.expires <= time.time():
        raise HTTPException(401, "Sign in to continue.")
    account = session.get(Account, login.account_id)
    if account is None:
        raise HTTPException(401, "Sign in to continue.")
    return account


def owned_ids(user):
    return select(LocationOwner.location_id).where(LocationOwner.account_id == user.id)


def check_location(session, user, location_id):
    owner = session.get(LocationOwner, location_id)
    if owner is None or owner.account_id != user.id:
        raise HTTPException(404, "Location not found.")


def check_profile(session, user, person_id):
    profile = session.get(ElderlyProfile, person_id)
    if profile is None:
        raise HTTPException(404, "Profile not found.")
    check_location(session, user, profile.location_id)
    return profile


def start_session(session, account, response):
    token = secrets.token_urlsafe(32)
    session.add(LoginSession(token_hash=digest(token), account_id=account.id, expires=time.time() + 86400))
    session.commit()
    response.set_cookie(COOKIE, token, httponly=True, samesite="strict", max_age=86400,
                        secure=os.environ.get("FALL_COOKIE_SECURE") == "1")
    return public_account(account)


@router.post("/signup", status_code=201, dependencies=[Depends(throttle)])
def signup(data: Signup, response: Response, session: Session = Depends(get_session)):
    account = Account(email=data.email, name=data.name.strip(), role=data.role,
                      password_hash=password_hash(data.password))
    if not account.name:
        raise HTTPException(422, "Enter your name.")
    try:
        session.add(account)
        session.flush()
        location = Location(name=account.name + ("'s home" if data.role == "guardian" else ""),
                            location_type="home" if data.role == "guardian" else "nursing_home")
        session.add(location)
        session.flush()
        session.add(LocationOwner(location_id=location.id, account_id=account.id))
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(409, "An account already uses that email.")
    return start_session(session, account, response)


@router.post("/signin", dependencies=[Depends(throttle)])
def signin(data: Credentials, response: Response, session: Session = Depends(get_session)):
    account = session.exec(select(Account).where(Account.email == data.email)).first()
    stored = account.password_hash if account else "0" * 32 + ":" + "0" * 128
    if not hmac.compare_digest(password_hash(data.password, stored.split(":")[0]), stored):
        raise HTTPException(401, "Incorrect email or password.")
    return start_session(session, account, response)


@router.get("/me")
def me(user: Account = Depends(require_user)):
    return public_account(user)


@router.post("/signout", status_code=204)
def signout(request: Request, response: Response, session: Session = Depends(get_session)):
    token = request.cookies.get(COOKIE, "")
    login = session.get(LoginSession, digest(token))
    if login:
        session.delete(login)
        session.commit()
    response.delete_cookie(COOKIE)
