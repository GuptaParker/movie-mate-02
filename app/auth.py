import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import tempfile
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_db_path() -> Path:
    if os.environ.get("VERCEL"):
        return Path(tempfile.gettempdir()) / "moviemate_users.db"
    local_dir = BASE_DIR / "data"
    try:
        local_dir.mkdir(parents=True, exist_ok=True)
        probe = local_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return local_dir / "users.db"
    except Exception:
        return Path(tempfile.gettempdir()) / "moviemate_users.db"


DB_PATH = _resolve_db_path()
_INITIALIZED = False


def _get_conn() -> sqlite3.Connection:
    global _INITIALIZED
    if not _INITIALIZED:
        init_db()
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def _hash_password(password: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return dk.hex()


def init_db():
    global _INITIALIZED
    if _INITIALIZED:
        return
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(DB_PATH), timeout=10) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL COLLATE NOCASE,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                avatar_color TEXT NOT NULL DEFAULT '#f59e0b',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id INTEGER PRIMARY KEY,
                ratings_json TEXT NOT NULL DEFAULT '{}',
                liked_ids_json TEXT NOT NULL DEFAULT '[]',
                genres_json TEXT NOT NULL DEFAULT '[]',
                keywords TEXT NOT NULL DEFAULT '',
                saved_movies_json TEXT NOT NULL DEFAULT '{}',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )
        row = conn.execute("SELECT id FROM users WHERE username = ?", ("demo",)).fetchone()
        if row is None:
            salt = secrets.token_hex(16)
            pw_hash = _hash_password("demo123", salt)
            cur = conn.execute(
                "INSERT INTO users (username, display_name, password_hash, salt, avatar_color) VALUES (?, ?, ?, ?, ?)",
                ("demo", "Demo Viewer", pw_hash, salt, "#38bdf8"),
            )
            uid = cur.lastrowid
            conn.execute(
                "INSERT INTO user_profiles (user_id, genres_json, keywords) VALUES (?, ?, ?)",
                (uid, json.dumps(["Science Fiction", "Thriller"]), "mind-bending, Christopher Nolan"),
            )
    _INITIALIZED = True


def _serialize_user(conn: sqlite3.Connection, user_row: sqlite3.Row) -> dict:
    prof = conn.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user_row["id"],)).fetchone()
    profile_data = {
        "ratings": json.loads(prof["ratings_json"]) if prof else {},
        "likedIds": json.loads(prof["liked_ids_json"]) if prof else [],
        "genres": json.loads(prof["genres_json"]) if prof else [],
        "keywords": prof["keywords"] if prof else "",
        "savedMovies": json.loads(prof["saved_movies_json"]) if prof else {},
    }
    return {
        "id": int(user_row["id"]),
        "username": user_row["username"],
        "display_name": user_row["display_name"],
        "avatar_color": user_row["avatar_color"],
        "profile": profile_data,
    }


def register_user(username: str, display_name: str, password: str) -> dict:
    uname = username.strip().lower()
    dname = display_name.strip() or uname
    if len(uname) < 2 or len(uname) > 32:
        raise ValueError("Username must be between 2 and 32 characters.")
    if not all(c.isalnum() or c in "._-" for c in uname):
        raise ValueError("Username may only contain letters, numbers, '.', '_', or '-'.")
    if len(password) < 4:
        raise ValueError("Password must be at least 4 characters.")

    colors = ["#f59e0b", "#38bdf8", "#c084fc", "#34d399", "#fb7185"]
    color = colors[sum(ord(c) for c in uname) % len(colors)]
    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)

    with _get_conn() as conn:
        existing = conn.execute("SELECT id FROM users WHERE username = ?", (uname,)).fetchone()
        if existing is not None:
            raise ValueError("Username already exists. Please sign in instead.")
        cur = conn.execute(
            "INSERT INTO users (username, display_name, password_hash, salt, avatar_color) VALUES (?, ?, ?, ?, ?)",
            (uname, dname, pw_hash, salt, color),
        )
        uid = cur.lastrowid
        conn.execute("INSERT INTO user_profiles (user_id) VALUES (?)", (uid,))
        token = secrets.token_urlsafe(32)
        conn.execute("INSERT INTO sessions (token, user_id) VALUES (?, ?)", (token, uid))
        user_row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
        return {"token": token, "user": _serialize_user(conn, user_row)}


def login_user(username: str, password: str) -> dict:
    uname = username.strip().lower()
    with _get_conn() as conn:
        user_row = conn.execute("SELECT * FROM users WHERE username = ?", (uname,)).fetchone()
        if user_row is None:
            raise ValueError("Invalid username or password.")
        expected = _hash_password(password, user_row["salt"])
        if not hmac.compare_digest(expected, user_row["password_hash"]):
            raise ValueError("Invalid username or password.")
        token = secrets.token_urlsafe(32)
        conn.execute("INSERT INTO sessions (token, user_id) VALUES (?, ?)", (token, user_row["id"]))
        return {"token": token, "user": _serialize_user(conn, user_row)}


def get_user_by_token(token: Optional[str]) -> Optional[dict]:
    if not token:
        return None
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT u.* FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()
        if row is None:
            return None
        return _serialize_user(conn, row)


def save_user_profile(token: str, ratings: dict, liked_ids: list, genres: list, keywords: str, saved_movies: dict) -> Optional[dict]:
    with _get_conn() as conn:
        row = conn.execute("SELECT user_id FROM sessions WHERE token = ?", (token,)).fetchone()
        if row is None:
            return None
        uid = row["user_id"]
        conn.execute(
            """
            INSERT INTO user_profiles (user_id, ratings_json, liked_ids_json, genres_json, keywords, saved_movies_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id) DO UPDATE SET
                ratings_json = excluded.ratings_json,
                liked_ids_json = excluded.liked_ids_json,
                genres_json = excluded.genres_json,
                keywords = excluded.keywords,
                saved_movies_json = excluded.saved_movies_json,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                uid,
                json.dumps(ratings or {}),
                json.dumps(liked_ids or []),
                json.dumps(genres or []),
                str(keywords or ""),
                json.dumps(saved_movies or {}),
            ),
        )
        user_row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
        return _serialize_user(conn, user_row)


def logout_token(token: Optional[str]):
    if not token:
        return
    with _get_conn() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
