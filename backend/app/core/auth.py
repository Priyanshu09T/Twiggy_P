"""Bearer-token and password authentication for commerce user contexts."""

import base64
import hashlib
import hmac
import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models import User

bearer_scheme = HTTPBearer(auto_error=False)

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_MAXMEM = 32 * 1024 * 1024
_SALT_BYTES = 16


def normalize_email(email: str) -> str:
    """Trim whitespace and lowercase an email address consistently."""
    return email.strip().lower()


def _b64_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode((encoded + padding).encode("ascii"))


def hash_password(password: str) -> str:
    """Hash a password with RFC 7914 scrypt and a fresh per-user salt."""
    salt = secrets.token_bytes(_SALT_BYTES)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
        maxmem=_SCRYPT_MAXMEM,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64_encode(salt)}${_b64_encode(derived)}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = _b64_decode(parts[4])
        expected = _b64_decode(parts[5])
        if n <= 1 or r <= 0 or p <= 0 or not salt or not expected:
            return False
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
            maxmem=max(_SCRYPT_MAXMEM, 256 * n * r),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(derived, expected)


DUMMY_PASSWORD_HASH = hash_password(secrets.token_urlsafe(24))


def hash_token(token: str) -> str:
    """Return a stable one-way digest suitable for storage and lookup."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_access_token() -> str:
    """Generate an unguessable bearer token; only its digest is persisted."""
    return secrets.token_urlsafe(32)


def resolve_user_from_token(session: Session, token: str) -> User | None:
    """Resolve a bearer token through the application's persisted-token auth."""
    return session.scalar(select(User).where(User.token_hash == hash_token(token)))


def optional_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Security(bearer_scheme)
    ],
    session: Session = Depends(get_db),
) -> User | None:
    """Resolve a user if a token is supplied, rejecting invalid tokens."""
    if credentials is None:
        return None
    user = resolve_user_from_token(session, credentials.credentials)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_current_user(
    user: User | None = Depends(optional_current_user),
) -> User:
    """Require a valid user token for user-owned resources."""
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer token required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
