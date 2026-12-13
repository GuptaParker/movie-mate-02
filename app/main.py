from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qsl, urlencode

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field

from app import auth, poster_resolver
from app.recommender import HybridRecommender


class VercelPathMiddleware:
    """Restores original request path when Vercel rewrites requests to /api/index."""

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            qs = scope.get("query_string", b"").decode("latin-1")
            params = parse_qsl(qs, keep_blank_values=True)
            vpath = None
            kept = []
            for k, v in params:
                if k == "__vpath" and vpath is None:
                    vpath = v
                else:
                    kept.append((k, v))

            cur_path = scope.get("path", "/")
            new_path = None
            if vpath is not None and vpath not in ("/$1", "/:path*", "$1", ":path*"):
                new_path = "/" + vpath.lstrip("/")
            elif cur_path.rstrip("/") == "/api/index" or cur_path in ("/$1", "/:path*"):
                new_path = "/"
            elif cur_path.startswith("/api/index/"):
                new_path = "/" + cur_path[len("/api/index/"):].lstrip("/")

            if new_path is not None or vpath is not None:
                scope = dict(scope)
                if new_path is not None:
                    scope["path"] = new_path
                    scope["raw_path"] = new_path.encode("utf-8")
                scope["query_string"] = urlencode(kept).encode("latin-1")

        await self.asgi_app(scope, receive, send)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
if not FRONTEND_DIR.exists():
    FRONTEND_DIR = Path.cwd() / "frontend"

app = FastAPI(
    title="Movie Mate — Hybrid Movie Recommendation System",
    description="Dual-Engine Hybrid Recommender: System Basis (TF-IDF + Bayesian Quality) & Personal Interest Prediction (SVD Collaborative Filtering)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(VercelPathMiddleware)

recommender: Optional[HybridRecommender] = None


def get_rec() -> HybridRecommender:
    global recommender
    if recommender is None:
        recommender = HybridRecommender()
    return recommender


class HybridRequest(BaseModel):
    dataset_user_id: Optional[int] = None
    user_ratings: Dict[int, float] = Field(default_factory=dict)
    preferred_genres: List[str] = Field(default_factory=list)
    preferred_keywords: List[str] = Field(default_factory=list)
    liked_ids: List[int] = Field(default_factory=list)
    w_cf: float = 0.40
    w_cb: float = 0.40
    w_sys: float = 0.20
    genre_filter: Optional[str] = None
    netflix_only: bool = False
    platform_filter: Optional[str] = None
    year_min: Optional[int] = None
    limit: int = 24


class RegisterRequest(BaseModel):
    username: str
    display_name: str = ""
    password: str


class LoginRequest(BaseModel):
    username: str
    password: str


class SaveProfileRequest(BaseModel):
    ratings: Dict[str, float] = Field(default_factory=dict)
    likedIds: List[int] = Field(default_factory=list)
    genres: List[str] = Field(default_factory=list)
    keywords: str = ""
    savedMovies: Dict[str, dict] = Field(default_factory=dict)


def _extract_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return authorization.strip()


@app.on_event("startup")
def startup_event():
    auth.init_db()
    poster_resolver.init_poster_db()
    get_rec()


@app.post("/api/auth/register")
def auth_register(req: RegisterRequest):
    try:
        return auth.register_user(req.username, req.display_name, req.password)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/auth/login")
def auth_login(req: LoginRequest):
    try:
        return auth.login_user(req.username, req.password)
    except ValueError as e:
        raise HTTPException(status_code=401, detail=str(e))


@app.get("/api/auth/me")
def auth_me(authorization: Optional[str] = Header(default=None)):
    token = _extract_token(authorization)
    user = auth.get_user_by_token(token)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {"user": user}


@app.put("/api/auth/profile")
def auth_save_profile(req: SaveProfileRequest, authorization: Optional[str] = Header(default=None)):
    token = _extract_token(authorization)
    if not token:
        raise HTTPException(status_code=401, detail="Missing token")
    updated = auth.save_user_profile(
        token=token,
        ratings=req.ratings,
        liked_ids=req.likedIds,
        genres=req.genres,
        keywords=req.keywords,
        saved_movies=req.savedMovies,
    )
    if updated is None:
        raise HTTPException(status_code=401, detail="Invalid session")
    return {"user": updated}


@app.post("/api/auth/logout")
def auth_logout(authorization: Optional[str] = Header(default=None)):
    token = _extract_token(authorization)
    auth.logout_token(token)
    return {"ok": True}


@app.get("/api/health")
def health():
    rec = get_rec()
    return {"status": "ok", "catalog_size": len(rec.catalog)}


@app.get("/api/meta")
def get_meta():
    rec = get_rec()
    top_genres = list(rec.dataset_stats.get("top_genres", {}).keys())
    other_genres = [g for g in rec.all_genres if g not in top_genres]
    sample_users = []
    for uid in [0, 1, 7, 13, 50, 196, 276, 405]:
        if uid in rec.user_to_row:
            hist = rec.user_histories.get(uid, [])
            sample_users.append({"user_id": uid, "ratings_count": len(hist)})
    return {
        "stats": rec.dataset_stats,
        "genres": ["All"] + top_genres + other_genres[:18],
        "platforms": rec.all_platforms,
        "sample_users": sample_users,
        "min_user_id": int(rec.users.min()),
        "max_user_id": int(rec.users.max()),
    }


@app.get("/api/system/browse")
def browse_system(
    mode: str = Query("trending"),
    genre: Optional[str] = Query(None),
    query: Optional[str] = Query(None),
    year_min: Optional[int] = Query(None),
    year_max: Optional[int] = Query(None),
    netflix_only: bool = Query(False),
    platform: Optional[str] = Query(None),
    limit: int = Query(24, ge=1, le=60),
    offset: int = Query(0, ge=0),
):
    rec = get_rec()
    return rec.search_and_browse_system(
        mode=mode,
        genre=genre,
        query=query,
        year_min=year_min,
        year_max=year_max,
        netflix_only=netflix_only,
        platform=platform,
        limit=limit,
        offset=offset,
    )


@app.get("/api/poster/{catalog_id}")
def get_poster(catalog_id: int):
    rec = get_rec()
    if catalog_id < 0 or catalog_id >= len(rec.catalog):
        raise HTTPException(status_code=404, detail="Movie not found")
    row = rec.catalog[catalog_id]
    year_val = row.get("year")
    imdb_val = str(row.get("imdb_id") or "")
    tmdb_poster = str(row.get("poster_path") or "")
    url = poster_resolver.resolve_poster_url(
        catalog_id=catalog_id,
        title=str(row["title"]),
        year=year_val,
        imdb_id=imdb_val,
        tmdb_poster_path=tmdb_poster,
    )
    if not url:
        raise HTTPException(status_code=404, detail="Poster not available")
    return RedirectResponse(url=url, status_code=302, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/movies/{catalog_id}")
def movie_detail(catalog_id: int):
    rec = get_rec()
    detail = rec.get_movie_detail(catalog_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Movie not found")
    return detail


@app.get("/api/users/{user_id}")
def user_profile(user_id: int):
    rec = get_rec()
    profile = rec.get_dataset_user_profile(user_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Dataset user not found")
    return profile


@app.post("/api/recommend/hybrid")
def recommend_hybrid(req: HybridRequest):
    rec = get_rec()
    return rec.recommend_hybrid(
        dataset_user_id=req.dataset_user_id,
        user_ratings=req.user_ratings,
        preferred_genres=req.preferred_genres,
        preferred_keywords=req.preferred_keywords,
        liked_ids=req.liked_ids,
        w_cf=req.w_cf,
        w_cb=req.w_cb,
        w_sys=req.w_sys,
        genre_filter=req.genre_filter,
        netflix_only=req.netflix_only,
        platform_filter=req.platform_filter,
        year_min=req.year_min,
        limit=req.limit,
    )


@app.get("/static/{file_path:path}")
def serve_static(file_path: str):
    base = FRONTEND_DIR.resolve()
    target = (base / file_path).resolve()
    if not str(target).startswith(str(base)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Static file not found")
    return FileResponse(str(target))


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(str(index_path))
