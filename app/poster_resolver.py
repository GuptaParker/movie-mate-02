import json
import os
import re
import sqlite3
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_poster_db_path() -> Path:
    if os.environ.get("VERCEL"):
        return Path(tempfile.gettempdir()) / "moviemate_posters.db"
    local_dir = BASE_DIR / "data"
    try:
        local_dir.mkdir(parents=True, exist_ok=True)
        probe = local_dir / ".poster_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return local_dir / "posters.db"
    except Exception:
        return Path(tempfile.gettempdir()) / "moviemate_posters.db"


DB_PATH = _resolve_poster_db_path()
_INITIALIZED = False


def init_poster_db():
    global _INITIALIZED
    if _INITIALIZED:
        return
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(DB_PATH), timeout=10) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS poster_cache (
                catalog_id INTEGER PRIMARY KEY,
                poster_url TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
    _INITIALIZED = True


def _get_cached(catalog_id: int) -> Optional[str]:
    if not _INITIALIZED:
        init_poster_db()
    try:
        with sqlite3.connect(str(DB_PATH), timeout=10) as conn:
            row = conn.execute("SELECT poster_url FROM poster_cache WHERE catalog_id = ?", (catalog_id,)).fetchone()
            return row[0] if row else None
    except Exception:
        return None


def _set_cached(catalog_id: int, poster_url: str):
    if not _INITIALIZED:
        init_poster_db()
    try:
        with sqlite3.connect(str(DB_PATH), timeout=10) as conn:
            conn.execute(
                """
                INSERT INTO poster_cache (catalog_id, poster_url, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(catalog_id) DO UPDATE SET
                    poster_url = excluded.poster_url,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (catalog_id, poster_url),
            )
    except Exception:
        pass


def _resize_imdb_url(raw_url: str) -> str:
    if not raw_url:
        return ""
    if "._V1_" in raw_url:
        return re.sub(r"\._V1_.*\.(jpg|jpeg|png)$", r"._V1_UX500_.\1", raw_url, flags=re.IGNORECASE)
    return raw_url


def _fetch_json(url: str) -> Optional[dict]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _head_ok(url: str) -> bool:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def resolve_poster_url(catalog_id: int, title: str, year: Optional[int], imdb_id: str, tmdb_poster_path: str) -> str:
    cached = _get_cached(catalog_id)
    if cached is not None:
        return "" if cached == "NONE" else cached

    resolved = ""

    # 1. Exact IMDb ID lookup via IMDb public suggestion CDN
    if imdb_id and imdb_id.startswith("tt"):
        data = _fetch_json(f"https://v3.sg.media-imdb.com/suggestion/t/{urllib.parse.quote(imdb_id)}.json")
        if data and data.get("d"):
            img = (data["d"][0].get("i") or {}).get("imageUrl")
            if img:
                resolved = _resize_imdb_url(img)

    # 2. Title + year lookup via IMDb public suggestion CDN
    if not resolved and title:
        clean = re.sub(r"[^a-zA-Z0-9\s]", " ", title).strip()
        first_ch = next((c.lower() for c in clean if c.isalnum()), "a")
        query = urllib.parse.quote(title.strip()[:60])
        data = _fetch_json(f"https://v3.sg.media-imdb.com/suggestion/{first_ch}/{query}.json")
        if data and data.get("d"):
            target_norm = _norm(title)
            for item in data["d"]:
                item_id = str(item.get("id", ""))
                if not item_id.startswith("tt"):
                    continue
                img = (item.get("i") or {}).get("imageUrl")
                if not img:
                    continue
                cand_year = item.get("y")
                cand_title = _norm(item.get("l", ""))
                year_ok = (year is None) or (cand_year is None) or (abs(int(cand_year) - int(year)) <= 2)
                if year_ok and (cand_title == target_norm or target_norm in cand_title or cand_title in target_norm):
                    resolved = _resize_imdb_url(img)
                    break
            if not resolved:
                for item in data["d"]:
                    if str(item.get("id", "")).startswith("tt") and (item.get("i") or {}).get("imageUrl"):
                        resolved = _resize_imdb_url(item["i"]["imageUrl"])
                        break

    # 3. Fallback to TMDB w500 if valid
    if not resolved and tmdb_poster_path:
        tmdb_url = f"https://image.tmdb.org/t/p/w500{tmdb_poster_path}"
        if _head_ok(tmdb_url):
            resolved = tmdb_url

    _set_cached(catalog_id, resolved if resolved else "NONE")
    return resolved
