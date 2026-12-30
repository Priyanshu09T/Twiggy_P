"""User profile endpoints and account creation."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.auth import create_access_token, hash_token, require_current_user
from app.core.database import get_db
from app.models import User, UserProfile
from app.schemas.commerce import (
    UserCreateResponse,
    UserProfileInput,
    UserProfileRead,
    UserRead,
)

router = APIRouter(prefix="/api/users", tags=["users"])


@router.post("", response_model=UserCreateResponse, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: UserProfileInput, session: Session = Depends(get_db)
) -> UserCreateResponse:
    """Create a user and return a one-time bearer token."""
    user_id = str(uuid.uuid4())
    access_token = create_access_token()
    user = User(id=user_id, token_hash=hash_token(access_token))
    profile = UserProfile(user_id=user_id, **payload.model_dump())
    session.add_all([user, profile])
    session.commit()
    return UserCreateResponse(
        user_id=user_id,
        access_token=access_token,
        profile=UserProfileRead(user_id=user_id, **payload.model_dump()),
    )


@router.get("/{user_id}", response_model=UserRead)
def get_user(
    user_id: str,
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> UserRead:
    """Return the authenticated user's profile only."""
    if current_user.id != user_id:
        raise HTTPException(status_code=404, detail="User not found")
    profile = session.get(UserProfile, user_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="User profile not found")
    return UserRead(user_id=user_id, email=current_user.email, profile=profile)


@router.put("/{user_id}/profile", response_model=UserProfileRead)
def update_user_profile(
    user_id: str,
    payload: UserProfileInput,
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> UserProfile:
    """Replace the authenticated user's dietary and delivery profile."""
    if current_user.id != user_id:
        raise HTTPException(status_code=404, detail="User not found")
    profile = session.get(UserProfile, user_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="User profile not found")
    for key, value in payload.model_dump().items():
        setattr(profile, key, value)
    session.commit()
    return profile
