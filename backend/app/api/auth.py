"""Email/password registration, login, session inspection, and logout routes."""

import threading
import time
import uuid
from collections import defaultdict, deque

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.auth import (
    DUMMY_PASSWORD_HASH,
    create_access_token,
    hash_password,
    hash_token,
    normalize_email,
    require_current_user,
    verify_password,
)
from app.core.database import get_db
from app.models import User, UserProfile
from app.schemas.commerce import (
    AuthLoginRequest,
    AuthRegisterRequest,
    AuthResponse,
    UserProfileRead,
    UserRead,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])

_LOGIN_RATE_LIMIT_MAX_FAILURES = 10
_LOGIN_RATE_LIMIT_WINDOW_SECONDS = 300.0
_failed_logins: dict[str, deque[float]] = defaultdict(deque)
_rate_limit_lock = threading.Lock()


def _rate_limit_key(request: Request, email: str) -> str:
    client_ip = request.client.host if request.client else "unknown"
    return f"{client_ip}:{email}"


def _prune_failures(bucket: deque[float], now: float) -> None:
    cutoff = now - _LOGIN_RATE_LIMIT_WINDOW_SECONDS
    while bucket and bucket[0] <= cutoff:
        bucket.popleft()


def _check_login_rate_limit(key: str) -> None:
    now = time.monotonic()
    with _rate_limit_lock:
        bucket = _failed_logins.get(key)
        if bucket is None:
            return
        _prune_failures(bucket, now)
        if not bucket:
            _failed_logins.pop(key, None)
            return
        if len(bucket) >= _LOGIN_RATE_LIMIT_MAX_FAILURES:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed login attempts. Please try again later.",
            )


def _record_login_failure(key: str) -> None:
    now = time.monotonic()
    with _rate_limit_lock:
        bucket = _failed_logins[key]
        _prune_failures(bucket, now)
        bucket.append(now)


def _clear_login_failures(key: str) -> None:
    with _rate_limit_lock:
        _failed_logins.pop(key, None)


def clear_login_rate_limits() -> None:
    """Reset the in-memory login failure window (intended for tests)."""
    with _rate_limit_lock:
        _failed_logins.clear()


@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
)
def register(
    payload: AuthRegisterRequest,
    session: Session = Depends(get_db),
) -> AuthResponse:
    """Register a new email/password account and return a one-time bearer token."""
    email = normalize_email(payload.email)
    existing = session.scalar(
        select(User.id).where(func.lower(User.email) == email)
    )
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user_id = str(uuid.uuid4())
    access_token = create_access_token()
    profile_data = payload.model_dump(exclude={"email", "password"})
    user = User(
        id=user_id,
        email=email,
        password_hash=hash_password(payload.password),
        token_hash=hash_token(access_token),
    )
    profile = UserProfile(user_id=user_id, **profile_data)
    session.add_all([user, profile])
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc

    return AuthResponse(
        user_id=user_id,
        email=email,
        access_token=access_token,
        profile=UserProfileRead(user_id=user_id, **profile_data),
    )


@router.post("/login", response_model=AuthResponse)
def login(
    payload: AuthLoginRequest,
    request: Request,
    session: Session = Depends(get_db),
) -> AuthResponse:
    """Verify email/password credentials and return a fresh bearer token."""
    email = normalize_email(payload.email)
    key = _rate_limit_key(request, email)
    _check_login_rate_limit(key)

    user = session.scalar(select(User).where(func.lower(User.email) == email))
    if user is None or not user.password_hash:
        verify_password(payload.password, DUMMY_PASSWORD_HASH)
        _record_login_failure(key)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not verify_password(payload.password, user.password_hash):
        _record_login_failure(key)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    profile = session.get(UserProfile, user.id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token()
    user.token_hash = hash_token(access_token)
    session.commit()
    _clear_login_failures(key)

    return AuthResponse(
        user_id=user.id,
        email=user.email,
        access_token=access_token,
        profile=UserProfileRead.model_validate(profile),
    )


@router.get("/me", response_model=UserRead)
def get_me(
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> UserRead:
    """Return the authenticated user's account metadata and profile."""
    profile = session.get(UserProfile, current_user.id)
    if profile is None:
        raise HTTPException(status_code=404, detail="User profile not found")
    return UserRead(
        user_id=current_user.id,
        email=current_user.email,
        profile=UserProfileRead.model_validate(profile),
    )


@router.post("/logout", status_code=status.HTTP_200_OK)
def logout(
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> dict[str, str]:
    """Revoke the active bearer token server-side by rotating its stored digest."""
    current_user.token_hash = hash_token(create_access_token())
    session.commit()
    return {"status": "logged_out"}
