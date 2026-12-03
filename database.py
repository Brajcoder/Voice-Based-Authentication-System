"""
Database management module for PostgreSQL (Supabase) in Voice-Based Authentication.
Uses SQLAlchemy + psycopg with connection pooling and ORM schema initialization.
"""

import io
import math
import os
import pickle
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from sqlalchemy import create_engine, text

_PG_ENGINE = None


def normalize_database_url(url: str | None) -> str | None:
    """Normalize postgres:// or postgresql:// URLs to SQLAlchemy's psycopg v3 driver."""
    if not url:
        return None
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def get_sqlalchemy_engine(url: str | None = None):
    """Create a SQLAlchemy Engine for PostgreSQL using DATABASE_URL."""
    raw_url = url or os.environ.get("DATABASE_URL")
    target = normalize_database_url(raw_url)
    if not target:
        raise RuntimeError(
            "DATABASE_URL is required. Set your PostgreSQL / Supabase connection string in .env."
        )
    if not target.startswith("postgresql"):
        raise ValueError("Only PostgreSQL DATABASE_URL connections are supported.")
    return create_engine(target, pool_pre_ping=True, future=True)


def _get_engine():
    global _PG_ENGINE
    if _PG_ENGINE is None:
        _PG_ENGINE = get_sqlalchemy_engine()
    return _PG_ENGINE


def _use_postgres() -> bool:
    return _PG_ENGINE is not None


def _init_postgres(engine) -> None:
    """Create PostgreSQL tables in Supabase / PostgreSQL from SQLAlchemy ORM models."""
    from models import Base

    Base.metadata.create_all(bind=engine)


def init_db(app=None):
    """Initialize PostgreSQL database connection and ensure ORM tables exist."""
    global _PG_ENGINE
    db_url = os.environ.get("DATABASE_URL")
    if app is not None and app.config.get("DATABASE_URL"):
        db_url = app.config["DATABASE_URL"]
    _PG_ENGINE = get_sqlalchemy_engine(db_url)
    _init_postgres(_PG_ENGINE)
    if app is not None:
        app.logger.info("Connected to PostgreSQL/Supabase database.")


def store_challenge(owner, subject, token, phrase, lifetime):
    now = int(time.time())
    with _get_engine().begin() as conn:
        conn.execute(text("DELETE FROM voice_challenges WHERE expires_at <= :now"), {"now": now})
        conn.execute(
            text(
                """
                INSERT INTO voice_challenges (owner, subject, token, phrase, expires_at)
                VALUES (:owner, :subject, :token, :phrase, :expires_at)
                ON CONFLICT (owner) DO UPDATE SET
                    subject = EXCLUDED.subject,
                    token = EXCLUDED.token,
                    phrase = EXCLUDED.phrase,
                    expires_at = EXCLUDED.expires_at
                """
            ),
            {"owner": owner, "subject": subject, "token": token, "phrase": phrase, "expires_at": now + lifetime},
        )


def consume_challenge(owner, subject, token):
    """Read and delete atomically so only one request can consume the challenge token."""
    with _get_engine().begin() as conn:
        row = conn.execute(
            text(
                """
                DELETE FROM voice_challenges
                WHERE owner = :owner AND subject = :subject AND token = :token AND expires_at > :now
                RETURNING phrase
                """
            ),
            {"owner": owner, "subject": subject, "token": token, "now": int(time.time())},
        ).fetchone()
    return row[0] if row else None


def embeddings_list_to_bytes(embeddings: list) -> bytes:
    """Serialize a list of numpy arrays to binary bytes for BYTEA storage."""
    clean_list = [np.asarray(e, dtype=np.float32) for e in embeddings]
    return pickle.dumps(clean_list)


def bytes_to_embeddings_list(data: bytes | memoryview | None) -> list:
    """Deserialize binary bytes from PostgreSQL BYTEA to a list of numpy embedding arrays."""
    if not data:
        return []
    raw = bytes(data)

    try:
        obj = pickle.loads(raw)
        if isinstance(obj, list):
            return [np.asarray(x, dtype=np.float32) for x in obj]
        if isinstance(obj, np.ndarray):
            if obj.ndim == 2:
                return [row.astype(np.float32) for row in obj]
            if obj.ndim == 1:
                return [obj.astype(np.float32)]
    except Exception:
        pass

    try:
        arr = np.load(io.BytesIO(raw), allow_pickle=True)
        if isinstance(arr, np.ndarray):
            if arr.ndim == 2:
                return [row.astype(np.float32) for row in arr]
            if arr.ndim == 1:
                return [arr.astype(np.float32)]
            if arr.dtype == object:
                return [np.asarray(x, dtype=np.float32) for x in arr.tolist()]
    except Exception:
        pass

    return []


def create_user(username: str, password_hash: str) -> int | None:
    """Create a new user with hashed password; return id or None if username exists."""
    with _get_engine().begin() as conn:
        row = conn.execute(
            text(
                """
                INSERT INTO users (username, password_hash)
                VALUES (:username, :password_hash)
                ON CONFLICT (username) DO NOTHING
                RETURNING id
                """
            ),
            {"username": username.strip(), "password_hash": password_hash},
        ).fetchone()
    return int(row[0]) if row else None


def get_user_by_username(username: str):
    """Retrieve user record by username."""
    with _get_engine().connect() as conn:
        return conn.execute(
            text("SELECT * FROM users WHERE username = :username"),
            {"username": username.strip()},
        ).mappings().fetchone()


def get_user_by_id(user_id: int):
    """Retrieve user record by ID."""
    with _get_engine().connect() as conn:
        return conn.execute(
            text("SELECT * FROM users WHERE id = :id"),
            {"id": user_id},
        ).mappings().fetchone()


def save_voice_embedding(
    user_id: int,
    embedding_bytes: bytes | None = None,
    embeddings_list_bytes: bytes | None = None,
) -> bool:
    """Save serialized voice embedding(s) and update enrollment status."""
    with _get_engine().begin() as conn:
        if embeddings_list_bytes is not None and embedding_bytes is not None:
            res = conn.execute(
                text(
                    """
                    UPDATE users
                    SET voice_embedding = :emb, voice_embeddings_list = :embs,
                        is_enrolled = 1, enrolled_at = CURRENT_TIMESTAMP
                    WHERE id = :id
                    """
                ),
                {"emb": embedding_bytes, "embs": embeddings_list_bytes, "id": user_id},
            )
        elif embeddings_list_bytes is not None:
            res = conn.execute(
                text(
                    """
                    UPDATE users
                    SET voice_embeddings_list = :embs, is_enrolled = 1, enrolled_at = CURRENT_TIMESTAMP
                    WHERE id = :id
                    """
                ),
                {"embs": embeddings_list_bytes, "id": user_id},
            )
        else:
            res = conn.execute(
                text(
                    """
                    UPDATE users
                    SET voice_embedding = :emb, is_enrolled = 1, enrolled_at = CURRENT_TIMESTAMP
                    WHERE id = :id
                    """
                ),
                {"emb": embedding_bytes, "id": user_id},
            )
    return res.rowcount > 0


def save_voice_enrollment(
    user_id: int,
    username: str,
    embedding_bytes: bytes,
    embeddings_list_bytes: bytes,
    details: str,
) -> bool:
    """Save voice enrollment embeddings and log the event in a single DB transaction."""
    with _get_engine().begin() as conn:
        res = conn.execute(
            text(
                """
                UPDATE users
                SET voice_embedding = :emb, voice_embeddings_list = :embs,
                    is_enrolled = 1, enrolled_at = CURRENT_TIMESTAMP
                WHERE id = :id
                """
            ),
            {"emb": embedding_bytes, "embs": embeddings_list_bytes, "id": user_id},
        )
        if res.rowcount > 0:
            conn.execute(
                text(
                    """
                    INSERT INTO auth_logs (user_id, username, event_type, success, score, details)
                    VALUES (:user_id, :username, 'voice_enroll', 1, NULL, :details)
                    """
                ),
                {"user_id": user_id, "username": username, "details": details},
            )
    return res.rowcount > 0


def save_voice_embeddings_list(
    user_id: int,
    embeddings_list_bytes: bytes,
    latest_embedding_bytes: bytes | None = None,
) -> bool:
    """Save serialized list of embeddings and optional single latest embedding."""
    return save_voice_embedding(
        user_id=user_id,
        embedding_bytes=latest_embedding_bytes,
        embeddings_list_bytes=embeddings_list_bytes,
    )


def delete_voice_embedding(user_id: int) -> bool:
    """Remove voice enrollment data and reset lockout counters for a user."""
    with _get_engine().begin() as conn:
        res = conn.execute(
            text(
                """
                UPDATE users
                SET voice_embedding = NULL, voice_embeddings_list = NULL,
                    is_enrolled = 0, enrolled_at = NULL,
                    voice_fail_count = 0, voice_locked_until = NULL
                WHERE id = :id
                """
            ),
            {"id": user_id},
        )
    return res.rowcount > 0


class VoiceLockStatus:
    """Represents voice lockout state."""

    def __init__(self, locked: bool, remaining_minutes: int = 0):
        self.locked = bool(locked)
        self.remaining_minutes = int(remaining_minutes)

    def __bool__(self):
        return self.locked

    def __iter__(self):
        return iter((self.locked, self.remaining_minutes))

    def __getitem__(self, index):
        return (self.locked, self.remaining_minutes)[index]

    def __repr__(self):
        return f"VoiceLockStatus(locked={self.locked}, remaining_minutes={self.remaining_minutes})"


class VoiceFailResult:
    """Represents result of incrementing voice failure count."""

    def __init__(self, count: int, locked: bool, remaining_minutes: int = 0):
        self.count = int(count)
        self.locked = bool(locked)
        self.remaining_minutes = int(remaining_minutes)

    def __bool__(self):
        return self.locked

    def __int__(self):
        return self.count

    def __iter__(self):
        return iter((self.count, self.locked, self.remaining_minutes))

    def __getitem__(self, index):
        return (self.count, self.locked, self.remaining_minutes)[index]

    def __repr__(self):
        return f"VoiceFailResult(count={self.count}, locked={self.locked}, remaining_minutes={self.remaining_minutes})"


def _parse_timestamp(val) -> datetime | None:
    """Safely parse a timestamp value into a UTC datetime."""
    if val is None:
        return None
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc)
        return val.astimezone(timezone.utc)
    if isinstance(val, str):
        try:
            dt = datetime.fromisoformat(val)
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        except ValueError:
            pass
    return None


def is_voice_locked(user_id: int) -> VoiceLockStatus:
    """Check if a user is currently locked out from voice authentication."""
    with _get_engine().connect() as conn:
        row = conn.execute(
            text("SELECT voice_locked_until FROM users WHERE id = :id"),
            {"id": user_id},
        ).mappings().fetchone()
    if not row or row["voice_locked_until"] is None:
        return VoiceLockStatus(locked=False, remaining_minutes=0)

    locked_until_dt = _parse_timestamp(row["voice_locked_until"])
    if not locked_until_dt:
        return VoiceLockStatus(locked=False, remaining_minutes=0)

    now = datetime.now(timezone.utc)
    if now < locked_until_dt:
        rem_sec = (locked_until_dt - now).total_seconds()
        rem_min = max(1, math.ceil(rem_sec / 60))
        return VoiceLockStatus(locked=True, remaining_minutes=rem_min)

    reset_voice_fail(user_id)
    return VoiceLockStatus(locked=False, remaining_minutes=0)


def increment_voice_fail(user_id: int) -> VoiceFailResult:
    """Increment voice failure counter; lock for 15 minutes after 5 consecutive failures."""
    with _get_engine().connect() as conn:
        row = conn.execute(
            text("SELECT voice_fail_count, voice_locked_until FROM users WHERE id = :id"),
            {"id": user_id},
        ).mappings().fetchone()
    if not row:
        return VoiceFailResult(count=0, locked=False, remaining_minutes=0)

    current_lock = is_voice_locked(user_id)
    if current_lock:
        return VoiceFailResult(
            count=row["voice_fail_count"] or 5,
            locked=True,
            remaining_minutes=current_lock.remaining_minutes,
        )

    new_count = (row["voice_fail_count"] or 0) + 1
    with _get_engine().begin() as conn:
        if new_count >= 5:
            lock_until = datetime.now(timezone.utc) + timedelta(minutes=15)
            conn.execute(
                text("UPDATE users SET voice_fail_count = :c, voice_locked_until = :lu WHERE id = :id"),
                {"c": new_count, "lu": lock_until, "id": user_id},
            )
            return VoiceFailResult(count=new_count, locked=True, remaining_minutes=15)
        conn.execute(
            text("UPDATE users SET voice_fail_count = :c WHERE id = :id"),
            {"c": new_count, "id": user_id},
        )
    return VoiceFailResult(count=new_count, locked=False, remaining_minutes=0)


def reset_voice_fail(user_id: int) -> bool:
    """Reset failed voice attempts count and clear voice lockout for a user."""
    with _get_engine().begin() as conn:
        res = conn.execute(
            text("UPDATE users SET voice_fail_count = 0, voice_locked_until = NULL WHERE id = :id"),
            {"id": user_id},
        )
    return res.rowcount > 0


def record_auth_event(
    user_id: int | None,
    username: str | None,
    event_type: str,
    success: bool,
    score: float | None = None,
    details: str | None = None,
) -> None:
    """Persist an authentication, enrollment, or verification event to auth_logs."""
    with _get_engine().begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO auth_logs (user_id, username, event_type, success, score, details)
                VALUES (:user_id, :username, :event_type, :success, :score, :details)
                """
            ),
            {
                "user_id": user_id,
                "username": username,
                "event_type": event_type,
                "success": 1 if success else 0,
                "score": score,
                "details": details,
            },
        )


def get_user_auth_history(user_id: int, limit: int = 15) -> list[dict]:
    """Retrieve recent authentication and voice verification events for a user."""
    with _get_engine().connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT event_type, success, score, details, created_at
                FROM auth_logs
                WHERE user_id = :user_id
                ORDER BY id DESC
                LIMIT :limit
                """
            ),
            {"user_id": user_id, "limit": limit},
        ).mappings().fetchall()
    return [
        {
            "event_type": row["event_type"],
            "success": bool(row["success"]),
            "score": row["score"],
            "details": row["details"],
            "created_at": str(row["created_at"]),
        }
        for row in rows
    ]
