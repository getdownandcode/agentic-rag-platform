"""Password hashing, opaque session cookies, validation, and CSRF guards."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from urllib.parse import urlsplit

from fastapi import Request, Response
from starlette.datastructures import Headers

AUTH_COOKIE_NAME = "rag_session"
AUTH_RATE_WINDOW_SECONDS = 900

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_MAXMEM = 32 * 1024 * 1024


def normalize_email(email: str) -> str:
    """Validate and normalize an email address to trimmed lowercase."""
    if not isinstance(email, str):
        raise ValueError("Email must be a string.")
    normalized = email.strip().lower()
    if len(normalized) < 3 or len(normalized) > 254:
        raise ValueError("Email must be between 3 and 254 characters.")
    if any(ch.isspace() for ch in normalized):
        raise ValueError("Email must not contain whitespace.")
    local, sep, domain = normalized.partition("@")
    if (
        sep != "@"
        or not local
        or not domain
        or "@" in domain
        or "." not in domain
        or domain.startswith(".")
        or domain.endswith(".")
        or ".." in domain
    ):
        raise ValueError("Enter a valid email address.")
    return normalized


def validate_password(password: str) -> str:
    """Validate password length bounds without stripping user whitespace."""
    if not isinstance(password, str):
        raise ValueError("Password must be a string.")
    if len(password) < 8 or len(password) > 256:
        raise ValueError("Password must be between 8 and 256 characters.")
    return password


def hash_password(password: str) -> str:
    """Hash a password with scrypt and a random 16-byte salt."""
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        if n < 2 or (n & (n - 1)) != 0 or r < 1 or p < 1 or n > 2**20 or r > 64 or p > 16:
            return False
        salt = bytes.fromhex(parts[4])
        expected_dk = bytes.fromhex(parts[5])
        if not salt or not expected_dk:
            return False
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=_SCRYPT_MAXMEM,
            dklen=len(expected_dk),
        )
    except (ValueError, TypeError, OverflowError):
        return False
    return hmac.compare_digest(derived, expected_dk)


def hash_session_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest stored server-side for an opaque token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def mint_session_token() -> tuple[str, str]:
    """Generate a random session token and its SHA-256 hex digest."""
    raw_token = secrets.token_urlsafe(32)
    return raw_token, hash_session_token(raw_token)


def _is_secure_request(request: Request) -> bool:
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip()
    return request.url.scheme == "https" or forwarded_proto.lower() == "https"


def attach_auth_cookie(
    response: Response,
    raw_token: str,
    request: Request,
    ttl_seconds: int,
) -> None:
    """Attach the HttpOnly session cookie to an outgoing response."""
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=raw_token,
        max_age=ttl_seconds,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_is_secure_request(request),
    )


def clear_auth_cookie(response: Response, request: Request) -> None:
    """Clear the HttpOnly session cookie from the browser."""
    response.delete_cookie(
        key=AUTH_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_is_secure_request(request),
    )


def client_ip_hash(request: Request, salt: str | bytes) -> str:
    """Hash the client IP with an app-scoped salt so raw IPs are never stored."""
    salt_bytes = salt.encode("utf-8") if isinstance(salt, str) else salt
    # Ordinary forwarding headers are caller-controlled unless the ASGI server
    # has validated its proxy peer. Uvicorn then exposes the trusted client in
    # request.client. Vercel overwrites its dedicated platform header.
    forwarded = (
        request.headers.get("x-vercel-forwarded-for", "") if os.environ.get("VERCEL") == "1" else ""
    )
    if forwarded.strip():
        raw_ip = forwarded.split(",", 1)[0].strip()
    elif request.client is not None and request.client.host:
        raw_ip = request.client.host.strip()
    else:
        raw_ip = "unknown"
    return hmac.new(salt_bytes, raw_ip.encode("utf-8"), hashlib.sha256).hexdigest()[:24]


def same_origin_mutation(scope) -> bool:
    """Defend cookie-authenticated browser mutations beyond SameSite=Lax alone."""
    if scope["method"] not in {"POST", "PUT", "PATCH", "DELETE"}:
        return True
    headers = Headers(scope=scope)
    origin = headers.get("origin")
    if not origin:
        # Direct API clients do not supply Fetch Metadata; browser cross-site
        # navigations/forms, when supplied, should never mutate this workspace.
        return headers.get("sec-fetch-site") not in {"cross-site", "same-site"}
    try:
        requested = urlsplit(origin)
    except ValueError:
        return False
    host = headers.get("host", "")
    scheme = scope.get("scheme", "https")
    if os.environ.get("VERCEL") == "1":
        # Vercel's HTTPS frontend supplies the request's original Host. Do not
        # allow a separate client-controlled forwarded host to authorize Origin.
        scheme = "https"
    return bool(
        requested.scheme == scheme
        and requested.netloc.casefold() == host.casefold()
        and not (requested.path or requested.query or requested.fragment)
    )
