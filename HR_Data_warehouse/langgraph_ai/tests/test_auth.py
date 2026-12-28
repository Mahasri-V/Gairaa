"""Unit tests for bcrypt accounts and opaque database-backed sessions."""

from datetime import datetime, timezone, timedelta

import pytest

from langgraph_ai import auth


class AuthDatabase:
    def __init__(self):
        self.users = {}
        self.sessions = {}
        self.commits = 0

    def cursor(self):
        return AuthCursor(self)

    def commit(self):
        self.commits += 1

    def close(self):
        pass


class AuthCursor:
    def __init__(self, db): self.db = db; self.row = None
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def execute(self, sql, params=()):
        query = " ".join(sql.lower().split())
        self.row = None
        if query.startswith("insert into public.ai_users"):
            user_id, email, password_hash = params
            if email in self.db.users:
                raise RuntimeError("unique violation")
            self.db.users[email] = [user_id, email, password_hash, True]
        elif query.startswith("select user_id,email,password_hash,is_active"):
            self.row = self.db.users.get(params[0])
        elif query.startswith("insert into public.ai_auth_sessions"):
            session_hash, user_id, expires = params
            self.db.sessions[session_hash] = [user_id, expires]
        elif query.startswith("select u.user_id,u.email from public.ai_auth_sessions"):
            session = self.db.sessions.get(params[0])
            user = next((item for item in self.db.users.values() if session and item[0] == session[0]), None)
            if session and user and session[1] > datetime.now(timezone.utc) and user[3]:
                self.row = (user[0], user[1])
        elif query.startswith("update public.ai_auth_sessions"):
            expiry, key = params
            if key in self.db.sessions: self.db.sessions[key][1] = expiry
        elif query.startswith("delete from public.ai_auth_sessions"):
            self.db.sessions.pop(params[0], None)
    def fetchone(self): return self.row


@pytest.fixture
def auth_db(monkeypatch):
    db = AuthDatabase()
    from contextlib import contextmanager
    @contextmanager
    def connection(): yield db
    monkeypatch.setattr(auth, "connection", connection)
    return db


def test_registration_normalizes_email_hashes_password_and_rejects_duplicate(auth_db):
    user = auth.register("  Person@Example.COM ", "correct horse battery 21", "correct horse battery 21")
    assert user["email"] == "person@example.com"
    stored_hash = auth_db.users[user["email"]][2]
    assert stored_hash != "correct horse battery 21"
    assert stored_hash.startswith("$2b$")
    assert auth.authenticate("PERSON@example.com", "correct horse battery 21")["user_id"] == user["user_id"]
    assert auth.authenticate("person@example.com", "wrong password") is None
    with pytest.raises(ValueError, match="already exists"):
        auth.register("person@example.com", "correct horse battery 21", "correct horse battery 21")


@pytest.mark.parametrize("email,password,confirmation,message", [
    ("bad-email", "correct horse battery 21", "correct horse battery 21", "valid email"),
    ("a@example.org", "short", "short", "at least 12"),
    ("a@example.org", "correct horse battery 21", "different password 21", "does not match"),
])
def test_registration_validates_inputs(email, password, confirmation, message):
    with pytest.raises(ValueError, match=message):
        auth.validate_registration(email, password, confirmation)


def test_opaque_session_resolves_and_logout_revokes(auth_db):
    user = auth.register("person@example.com", "correct horse battery 21", "correct horse battery 21")
    token, expiry = auth.create_session(user["user_id"])
    assert token not in auth_db.sessions
    assert auth.resolve_session(token) == user
    assert expiry > datetime.now(timezone.utc) + timedelta(days=6)
    auth.revoke_session(token)
    assert auth.resolve_session(token) is None
