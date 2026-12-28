"""PostgreSQL-backed email/password authentication and opaque sessions."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone

import bcrypt

from .persistence import connection

SESSION_COOKIE = "workforce_session"
SESSION_DAYS = 7
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def normalize_email(email: str) -> str:
    return str(email or "").strip().lower()


def validate_registration(email: str, password: str, confirmation: str) -> str:
    normalized = normalize_email(email)
    if len(normalized) > 254 or not _EMAIL_RE.fullmatch(normalized):
        raise ValueError("Enter a valid email address.")
    if not isinstance(password, str) or len(password) < 12 or len(password.encode("utf-8")) > 72:
        raise ValueError("Password must be at least 12 characters and no more than 72 UTF-8 bytes.")
    if password != confirmation:
        raise ValueError("Password confirmation does not match.")
    return normalized


def _session_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def register(email: str, password: str, confirmation: str) -> dict:
    normalized = validate_registration(email, password, confirmation)
    user_id = str(uuid.uuid4())
    password_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("ascii")
    try:
        with connection() as db, db.cursor() as cur:
            cur.execute("INSERT INTO public.ai_users(user_id,email,password_hash) VALUES (%s,%s,%s)",
                        (user_id, normalized, password_hash))
            db.commit()
    except Exception as exc:
        if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
            raise ValueError("An account already exists for this email address.") from exc
        raise
    return {"user_id": user_id, "email": normalized}


def authenticate(email: str, password: str) -> dict | None:
    normalized = normalize_email(email)
    with connection() as db, db.cursor() as cur:
        cur.execute("SELECT user_id,email,password_hash,is_active FROM public.ai_users WHERE email=%s", (normalized,))
        row = cur.fetchone()
    if not row or not row[3]:
        return None
    try:
        valid = bcrypt.checkpw(str(password).encode("utf-8"), row[2].encode("ascii"))
    except (ValueError, TypeError):
        valid = False
    if not valid:
        return None
    return {"user_id": str(row[0]), "email": row[1]}


def create_session(user_id: str) -> tuple[str, datetime]:
    token = secrets.token_urlsafe(48)
    expires = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
    with connection() as db, db.cursor() as cur:
        cur.execute("INSERT INTO public.ai_auth_sessions(session_hash,user_id,expires_at) VALUES (%s,%s,%s)",
                    (_session_hash(token), user_id, expires))
        db.commit()
    return token, expires


def resolve_session(token: str | None) -> dict | None:
    if not token or len(token) > 256:
        return None
    with connection() as db, db.cursor() as cur:
        cur.execute("""SELECT U.user_id,U.email FROM public.ai_auth_sessions S
            JOIN public.ai_users U ON U.user_id=S.user_id
            WHERE S.session_hash=%s AND S.expires_at>now() AND U.is_active=TRUE""", (_session_hash(token),))
        row = cur.fetchone()
        if not row:
            return None
        cur.execute("UPDATE public.ai_auth_sessions SET expires_at=%s WHERE session_hash=%s",
                    (datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS), _session_hash(token)))
        db.commit()
    return {"user_id": str(row[0]), "email": row[1]}


def revoke_session(token: str | None) -> None:
    if not token or len(token) > 256:
        return
    with connection() as db, db.cursor() as cur:
        cur.execute("DELETE FROM public.ai_auth_sessions WHERE session_hash=%s", (_session_hash(token),))
        db.commit()


def is_secure_cookie() -> bool:
    return os.getenv("HR_COOKIE_SECURE", "").strip().lower() in {"1", "true", "yes"}
