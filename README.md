# Movie Mate — Hybrid Movie Recommendation System

A full-stack **Hybrid Movie Recommendation System** combining **System-Basis Intelligence** (TF-IDF content similarity + Bayesian Weighted Quality) with **Personal Interest Prediction** (SVD Collaborative Filtering + real-time ridge fold-in + interactive user accounts), wrapped in a frosted-glass Spatial UI.

## Features
- **Hybrid Recommendation Engine**: Blends `Collaborative Filtering (CF)`, `Content-Based Taste (CB)`, and `System Quality (SYS)` with real-time weight sliders and per-card explainability.
- **28,410 Unified Movies & 6 Streaming Platforms**: Integrates TMDB metadata, credits, MovieLens ratings (`98,502` ratings across `944` users), and Netflix catalog data with filtering across **Netflix**, **Prime Video**, **Disney+**, **HBO Max**, **Apple TV+**, and **Hulu**.
- **User Accounts & Persistent Profiles**: SQLite-backed registration/login (`app/auth.py`) that saves personal ratings, watchlists, preferred genres, and keywords across sessions (includes demo account `demo` / `demo123`).
- **Live Poster Resolution**: Resolves crisp `500px` posters via IMDb suggestion CDN + TMDB fallback and caches URLs locally in SQLite (`app/poster_resolver.py`).
- **System Discovery & Taste Studio**: Semantic TF-IDF search by title, plot, director, or actor, plus quick mood/vibe presets and interactive 1–5★ calibration.

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the web server (pre-processed artifacts in data/processed/ are included)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

### Optional: Rebuild Models from Raw CSVs
Place `movies_metadata.csv`, `credits.csv`, `movies.csv`, `Dataset.csv`, and `netflix_titles.csv` inside `data/raw/` and run:
```powershell
python ml/build_artifacts.py
python ml/enrich_platforms.py
```
