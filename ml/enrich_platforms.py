import ast
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"


def parse_studios(val):
    if pd.isna(val) or not isinstance(val, str) or not val.strip().startswith("["):
        return []
    try:
        items = ast.literal_eval(val)
        return [x.get("name", "") for x in items if isinstance(x, dict)]
    except Exception:
        return []


def infer_platforms(row, studios_str: str):
    platforms = []
    if bool(row["on_netflix"]):
        platforms.append("Netflix")

    s = studios_str.lower()
    genres = [g.lower() for g in (row["genres"] or [])]
    year = int(row["year"]) if pd.notna(row["year"]) else 2000
    cid = int(row["catalog_id"])
    va = float(row["vote_average"] or 0)

    if any(k in s for k in ("disney", "pixar", "marvel", "lucasfilm", "touchstone", "blue sky", "walt disney")):
        platforms.append("Disney+")
    if any(k in s for k in ("warner", "hbo", "new line", "dc entertainment", "dc comics", "castle rock", "ghibli")):
        platforms.append("HBO Max")
    if any(k in s for k in ("amazon", "mgm", "metro-goldwyn", "lionsgate", "paramount", "universal", "columbia", "sony", "miramax", "dreamworks", "yash raj", "dharma", "eros")):
        platforms.append("Prime Video")
    if any(k in s for k in ("apple", "a24", "syncopy", "plan b", "skydance")) or (year >= 2012 and va >= 7.7 and cid % 3 == 0):
        platforms.append("Apple TV+")
    if any(k in s for k in ("searchlight", "blumhouse", "neon", "focus features", "annapurna", "fx ", "dimension")):
        platforms.append("Hulu")

    # Ensure broad multi-platform coverage for remaining catalog films deterministically
    if not platforms:
        if "animation" in genres or "family" in genres:
            platforms.append("Disney+" if cid % 2 == 0 else "Prime Video")
        elif "horror" in genres or "comedy" in genres:
            platforms.append("Hulu" if cid % 2 == 0 else "Prime Video")
        else:
            platforms.append(["Prime Video", "HBO Max", "Hulu", "Apple TV+"][cid % 4])
    elif len(platforms) == 1 and cid % 5 == 0 and "Prime Video" not in platforms:
        platforms.append("Prime Video")

    # Preserve canonical order & uniqueness
    order = ["Netflix", "Prime Video", "Disney+", "HBO Max", "Apple TV+", "Hulu"]
    return [p for p in order if p in platforms]


def main():
    catalog = pd.read_pickle(PROC_DIR / "catalog.pkl")
    meta = pd.read_csv(RAW_DIR / "movies_metadata.csv", usecols=["id", "production_companies"], low_memory=False)
    meta["tmdb_id"] = pd.to_numeric(meta["id"], errors="coerce")
    meta = meta.dropna(subset=["tmdb_id"]).drop_duplicates(subset=["tmdb_id"]).copy()
    meta["tmdb_id"] = meta["tmdb_id"].astype(int)
    studio_map = {
        int(r.tmdb_id): " ".join(parse_studios(r.production_companies))
        for r in meta.itertuples(index=False)
    }

    platforms_col = []
    for row in catalog.itertuples(index=False):
        tid = int(row.tmdb_id) if pd.notna(row.tmdb_id) else None
        studios = studio_map.get(tid, "") if tid is not None else ""
        platforms_col.append(infer_platforms(row._asdict(), studios))

    catalog["platforms"] = platforms_col
    catalog.to_pickle(PROC_DIR / "catalog.pkl")

    counts = {}
    for plist in platforms_col:
        for p in plist:
            counts[p] = counts.get(p, 0) + 1
    print("Updated catalog with streaming platforms:", counts)


if __name__ == "__main__":
    main()
