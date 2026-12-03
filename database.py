"""
Database management module for SQLite in Voice-Based Authentication.
Handles connection lifecycles, user storage, and voice embedding persistence.
"""

import sqlite3
import os
import io
import pickle
import math
import time
from datetime import datetime, timezone, timedelta
import numpy as np
from flask import g, current_app

DB_NAME = "voice_auth.db"
_PG_ENGINE = None
_ACTIVE_BACKEND = "sqlite"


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
    """Create a SQLAlchemy Engine for PostgreSQL or SQLite."""
    from sqlalchemy import create_engine

    target = normalize_database_url(url or os.environ.get("DATABASE_URL"))
    if not target:
        target = f"sqlite:///{get_db_path()}"
    return create_engine(target, pool_pre_ping=True, future=True)


def _use_postgres() -> bool:
    return _ACTIVE_BACKEND == "postgres" and _PG_ENGINE is not None


def get_db_path() -> str:
    """Get absolute path to SQLite database."""
    base_dir = os.path.abspath(os.path.dirname(__file__))
    return os.path.join(base_dir, DB_NAME)


def get_db() -> sqlite3.Connection:
    """
    Get a database connection for the current request context.
    If called outside request context, opens a standalone connection.
    """
    # Check if inside Flask application context
    try:
        if "db" not in g:
            db = sqlite3.connect(get_db_path(), detect_types=sqlite3.PARSE_DECLTYPES)
            db.row_factory = sqlite3.Row
            g.db = db
        return g.db
    except RuntimeError:
        # Outside Flask application context
        db = sqlite3.connect(get_db_path(), detect_types=sqlite3.PARSE_DECLTYPES)
        db.row_factory = sqlite3.Row
        return db


def close_db(e=None):
    """Close the database connection at the end of the request."""
    try:
        db = g.pop("db", None)
        if db is not None:
            db.close()
    except RuntimeError:
        pass


def _init_postgres(engine) -> None:
    """Create PostgreSQL tables in Supabase / PostgreSQL from SQLAlchemy ORM models."""
    from models import Base

    Base.metadata.create_all(bind=engine)


def init_db(app=None):
    """Initialize database tables (Supabase PostgreSQL when DATABASE_URL is reachable, else SQLite)."""
    global _PG_ENGINE, _ACTIVE_BACKEND
    _ACTIVE_BACKEND = "sqlite"
    _PG_ENGINE = None

    is_testing = bool(app is not None and app.config.get("TESTING"))
    db_url = os.environ.get("DATABASE_URL", "").strip()
    if not is_testing and db_url.startswith(("postgres://", "postgresql://")):
        try:
            engine = get_sqlalchemy_engine(db_url)
            _init_postgres(engine)
            _PG_ENGINE = engine
            _ACTIVE_BACKEND = "postgres"
            if app is not None:
                app.logger.info("Connected to PostgreSQL/Supabase database.")
            return
        except Exception as exc:
            if os.environ.get("REQUIRE_POSTGRES") == "1":
                raise
            if app is not None:
                app.logger.warning(
                    "PostgreSQL connection failed (%s); falling back to local SQLite %s.",
                    exc,
                    DB_NAME,
                )

    db = sqlite3.connect(get_db_path())
    cursor = db.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            voice_embedding BLOB,
            voice_embeddings_list BLOB,
            voice_fail_count INTEGER DEFAULT 0,
            voice_locked_until TIMESTAMP,
            is_enrolled INTEGER DEFAULT 0,
            enrolled_at TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    db.execute("""CREATE TABLE IF NOT EXISTS voice_challenges (
        owner TEXT PRIMARY KEY, subject TEXT NOT NULL, token TEXT NOT NULL,
        phrase TEXT NOT NULL, expires_at INTEGER NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS auth_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        username TEXT,
        event_type TEXT NOT NULL,
        success INTEGER NOT NULL,
        score REAL,
        details TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    # Check if new columns exist (for migration of existing databases)
    cursor.execute("PRAGMA table_info(users)")
    columns = [row[1] for row in cursor.fetchall()]
    if "voice_embeddings_list" not in columns:
        cursor.execute("ALTER TABLE users ADD COLUMN voice_embeddings_list BLOB")
    if "voice_fail_count" not in columns:
        cursor.execute("ALTER TABLE users ADD COLUMN voice_fail_count INTEGER DEFAULT 0")
    if "voice_locked_until" not in columns:
        cursor.execute("ALTER TABLE users ADD COLUMN voice_locked_until TIMESTAMP")

    db.commit()
    db.close()

    if app is not None:
        app.teardown_appcontext(close_db)


def store_challenge(owner, subject, token, phrase, lifetime):
    now = int(time.time())
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.begin() as conn:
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
        return

    db = get_db()
    with db:
        db.execute("DELETE FROM voice_challenges WHERE expires_at <= ?", (now,))
        db.execute("""INSERT OR REPLACE INTO voice_challenges
                   (owner, subject, token, phrase, expires_at) VALUES (?, ?, ?, ?, ?)""",
                   (owner, subject, token, phrase, now + lifetime))


def consume_challenge(owner, subject, token):
    """Read and delete under a write lock so only one request can use the token."""
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.begin() as conn:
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

    db = get_db()
    with db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("""SELECT phrase FROM voice_challenges
                         WHERE owner=? AND subject=? AND token=? AND expires_at>?""",
                         (owner, subject, token, int(time.time()))).fetchone()
        if row:
            db.execute("DELETE FROM voice_challenges WHERE owner=?", (owner,))
    return row["phrase"] if row else None


def embeddings_list_to_bytes(embeddings: list) -> bytes:
    """Serialize a list of numpy arrays to binary bytes for SQLite BLOB storage."""
    clean_list = [np.asarray(e, dtype=np.float32) for e in embeddings]
    return pickle.dumps(clean_list)


def bytes_to_embeddings_list(data: bytes | None) -> list:
    """
    Deserialize binary bytes from SQLite BLOB to a list of numpy embedding arrays.
    Supports pickle and np.load (2D, 1D, or object array) for robust compatibility.
    """
    if not data:
        return []

    # Try pickle first
    try:
        obj = pickle.loads(data)
        if isinstance(obj, list):
            return [np.asarray(x, dtype=np.float32) for x in obj]
        elif isinstance(obj, np.ndarray):
            if obj.ndim == 2:
                return [row.astype(np.float32) for row in obj]
            elif obj.ndim == 1:
                return [obj.astype(np.float32)]
    except Exception:
        pass

    # Fallback to np.load
    try:
        bio = io.BytesIO(data)
        arr = np.load(bio, allow_pickle=True)
        if isinstance(arr, np.ndarray):
            if arr.ndim == 2:
                return [row.astype(np.float32) for row in arr]
            elif arr.ndim == 1:
                return [arr.astype(np.float32)]
            elif arr.dtype == object:
                return [np.asarray(x, dtype=np.float32) for x in arr.tolist()]
    except Exception:
        pass

    return []


def create_user(username: str, password_hash: str) -> int | None:
    """
    Create a new user with hashed password.
    Returns the user id if successful, or None if username already exists.
    """
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.begin() as conn:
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

    db = get_db()
    cursor = db.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username.strip(), password_hash),
        )
        db.commit()
        return cursor.lastrowid
    except sqlite3.IntegrityError:
        return None


def get_user_by_username(username: str):
    """Retrieve user record by username."""
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.connect() as conn:
            return conn.execute(
                text("SELECT * FROM users WHERE username = :username"),
                {"username": username.strip()},
            ).mappings().fetchone()

    db = get_db()
    cursor = db.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ?", (username.strip(),))
    return cursor.fetchone()


def get_user_by_id(user_id: int):
    """Retrieve user record by ID."""
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.connect() as conn:
            return conn.execute(
                text("SELECT * FROM users WHERE id = :id"),
                {"id": user_id},
            ).mappings().fetchone()

    db = get_db()
    cursor = db.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    return cursor.fetchone()


def save_voice_embedding(
    user_id: int,
    embedding_bytes: bytes | None = None,
    embeddings_list_bytes: bytes | None = None,
) -> bool:
    """
    Save the serialized voice embedding(s) and update enrollment status.
    Supports storing up to 3 voice embeddings in voice_embeddings_list while
    maintaining backward compatibility with the single voice_embedding column.
    """
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.begin() as conn:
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

    db = get_db()
    cursor = db.cursor()
    if embeddings_list_bytes is not None and embedding_bytes is not None:
        cursor.execute(
            """
            UPDATE users
            SET voice_embedding = ?, voice_embeddings_list = ?, is_enrolled = 1, enrolled_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (embedding_bytes, embeddings_list_bytes, user_id),
        )
    elif embeddings_list_bytes is not None:
        cursor.execute(
            """
            UPDATE users
            SET voice_embeddings_list = ?, is_enrolled = 1, enrolled_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (embeddings_list_bytes, user_id),
        )
    else:
        cursor.execute(
            """
            UPDATE users
            SET voice_embedding = ?, is_enrolled = 1, enrolled_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (embedding_bytes, user_id),
        )
    db.commit()
    return cursor.rowcount > 0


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
    """
    Remove voice enrollment data for a user.
    Clears voice_embedding, voice_embeddings_list, and failure/lockout counters.
    """
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.begin() as conn:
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

    db = get_db()
    cursor = db.cursor()
    cursor.execute(
        """
        UPDATE users
        SET voice_embedding = NULL, voice_embeddings_list = NULL,
            is_enrolled = 0, enrolled_at = NULL,
            voice_fail_count = 0, voice_locked_until = NULL
        WHERE id = ?
        """,
        (user_id,),
    )
    db.commit()
    return cursor.rowcount > 0


class VoiceLockStatus:
    """
    Represents voice lockout state.
    Supports boolean check `if is_voice_locked(user_id):`,
    unpacking `locked, mins = is_voice_locked(user_id)`,
    and direct attribute access `status.remaining_minutes`.
    """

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
    """
    Represents result of incrementing voice failure count.
    Supports unpacking, boolean check, integer conversion, and attributes.
    """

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
    """Safely parse a timestamp value from SQLite into a UTC datetime."""
    if val is None:
        return None
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc)
        return val.astimezone(timezone.utc)
    if isinstance(val, str):
        for fmt in (
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
        ):
            try:
                dt = datetime.strptime(val, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except ValueError:
                pass
        try:
            dt = datetime.fromisoformat(val)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            pass
    return None


def is_voice_locked(user_id: int) -> VoiceLockStatus:
    """
    Check if a user is currently locked out from voice authentication.
    Returns VoiceLockStatus object indicating lockout and remaining minutes.
    If the lockout period has expired, automatically resets the failure count.
    """
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.connect() as conn:
            row = conn.execute(
                text("SELECT voice_locked_until FROM users WHERE id = :id"),
                {"id": user_id},
            ).mappings().fetchone()
    else:
        db = get_db()
        cursor = db.cursor()
        cursor.execute("SELECT voice_locked_until FROM users WHERE id = ?", (user_id,))
        row = cursor.fetchone()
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

    # Lock period has expired -> auto-reset
    reset_voice_fail(user_id)
    return VoiceLockStatus(locked=False, remaining_minutes=0)


def increment_voice_fail(user_id: int) -> VoiceFailResult:
    """
    Increment the voice failure counter for a user.
    After 5 consecutive failures, lock voice authentication for 15 minutes.
    Returns VoiceFailResult with (count, locked, remaining_minutes).
    """
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.connect() as conn:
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
        with _PG_ENGINE.begin() as conn:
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

    db = get_db()
    cursor = db.cursor()
    cursor.execute(
        "SELECT voice_fail_count, voice_locked_until FROM users WHERE id = ?",
        (user_id,),
    )
    row = cursor.fetchone()
    if not row:
        return VoiceFailResult(count=0, locked=False, remaining_minutes=0)

    # Check if already locked
    current_lock = is_voice_locked(user_id)
    if current_lock:
        return VoiceFailResult(
            count=row["voice_fail_count"] or 5,
            locked=True,
            remaining_minutes=current_lock.remaining_minutes,
        )

    current_count = row["voice_fail_count"] or 0
    new_count = current_count + 1

    if new_count >= 5:
        # Lock for 15 minutes
        lock_until = datetime.now(timezone.utc) + timedelta(minutes=15)
        lock_str = lock_until.strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            """
            UPDATE users
            SET voice_fail_count = ?, voice_locked_until = ?
            WHERE id = ?
            """,
            (new_count, lock_str, user_id),
        )
        db.commit()
        return VoiceFailResult(count=new_count, locked=True, remaining_minutes=15)

    cursor.execute(
        "UPDATE users SET voice_fail_count = ? WHERE id = ?",
        (new_count, user_id),
    )
    db.commit()
    return VoiceFailResult(count=new_count, locked=False, remaining_minutes=0)


def reset_voice_fail(user_id: int) -> bool:
    """
    Reset the failed voice attempts count and clear voice lockout for a user.
    """
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.begin() as conn:
            res = conn.execute(
                text("UPDATE users SET voice_fail_count = 0, voice_locked_until = NULL WHERE id = :id"),
                {"id": user_id},
            )
        return res.rowcount > 0

    db = get_db()
    cursor = db.cursor()
    cursor.execute(
        """
        UPDATE users
        SET voice_fail_count = 0, voice_locked_until = NULL
        WHERE id = ?
        """,
        (user_id,),
    )
    db.commit()
    return cursor.rowcount > 0


def record_auth_event(
    user_id: int | None,
    username: str | None,
    event_type: str,
    success: bool,
    score: float | None = None,
    details: str | None = None,
) -> None:
    """Persist an authentication, enrollment, or verification event to auth_logs."""
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.begin() as conn:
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
        return

    db = get_db()
    db.execute(
        """
        INSERT INTO auth_logs (user_id, username, event_type, success, score, details)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, username, event_type, 1 if success else 0, score, details),
    )
    db.commit()


def get_user_auth_history(user_id: int, limit: int = 15) -> list[dict]:
    """Retrieve recent authentication and voice verification events for a user."""
    if _use_postgres():
        from sqlalchemy import text

        with _PG_ENGINE.connect() as conn:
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
    else:
        db = get_db()
        rows = db.execute(
            """
            SELECT event_type, success, score, details, created_at
            FROM auth_logs
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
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

