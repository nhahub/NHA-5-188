"""Private display photos, separate from face-recognition enrollment."""
import base64
import binascii
from io import BytesIO

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlmodel import Session, SQLModel, Field as DBField

from .auth import Account, check_profile, require_user
from .database import get_session


class ProfilePhoto(SQLModel, table=True):
    person_id: int = DBField(primary_key=True, foreign_key="elderlyprofile.id")
    image: bytes


class PhotoInput(BaseModel):
    avatar_data: str = Field(max_length=3_000_000)


def decode_photo(value):
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        header, encoded = value.split(",", 1)
        if header not in {"data:image/jpeg;base64", "data:image/png;base64", "data:image/webp;base64"}:
            raise ValueError("Unsupported image")
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(BytesIO(raw)) as original:
            if original.width * original.height > 16_000_000:
                raise ValueError("Image too large")
            photo = ImageOps.exif_transpose(original).convert("RGB")
            photo.thumbnail((512, 512))
            output = BytesIO()
            photo.save(output, format="JPEG", quality=85)
            return output.getvalue()
    except (ValueError, OSError, binascii.Error, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Choose a readable JPEG, PNG or WebP profile photo.") from exc


router = APIRouter(tags=["Profiles"])


@router.get("/profiles/{person_id}/photo")
def get_photo(person_id: int, session: Session = Depends(get_session), user: Account = Depends(require_user)):
    check_profile(session, user, person_id)
    photo = session.get(ProfilePhoto, person_id)
    if photo is None:
        raise HTTPException(404, "Profile photo not found.")
    return Response(photo.image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.put("/profiles/{person_id}/photo", status_code=204)
def put_photo(person_id: int, data: PhotoInput, session: Session = Depends(get_session), user: Account = Depends(require_user)):
    profile = check_profile(session, user, person_id)
    image = decode_photo(data.avatar_data)
    photo = session.get(ProfilePhoto, person_id)
    if photo is None:
        photo = ProfilePhoto(person_id=person_id, image=image)
    else:
        photo.image = image
    session.add(photo)
    profile.face_image_path = f"/profiles/{person_id}/photo"
    session.add(profile)
    session.commit()
