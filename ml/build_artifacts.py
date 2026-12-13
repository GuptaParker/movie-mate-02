import ast
import json
import os
import pickle
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def norm_title(title: str) -> str:
    t = str(title or "").lower().strip()
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", t)
    m = re.match(r"^(.+),\s*(the|a|an)$", t)
    if m:
        t = f"{m.group(2)} {m.group(1)}"
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def extract_year_from_title(title: str):
    m = re.search(r"\((\d{4})\)\s*$", str(title or "").strip())
    return int(m.group(1)) if m else None


def safe_literal_list(val):
    if pd.isna(val) or not isinstance(val, str) or not val.strip().startswith("["):
        return []
    try:
        parsed = ast.literal_eval(val)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def parse_genres(val):
    items = safe_literal_list(val)
    return [x.get("name") for x in items if isinstance(x, dict) and x.get("name")]


def parse_cast(val, top_n=5):
    items = safe_literal_list(val)
    return [x.get("name") for x in items[:top_n] if isinstance(x, dict) and x.get("name")]


def parse_director(val):
    items = safe_literal_list(val)
    for x in items:
        if isinstance(x, dict) and x.get("job") == "Director" and x.get("name"):
            return x["name"]
    return ""


def parse_countries(val):
    items = safe_literal_list(val)
    return [x.get("name") for x in items[:2] if isinstance(x, dict) and x.get("name")]


def compute_metrics(ratings_df: pd.DataFrame, catalog_df: pd.DataFrame, tfidf_matrix: sparse.csr_matrix):
    """Evaluate System, Content-Based, Collaborative SVD, and Hybrid models on an 80/20 split."""
    rng = np.random.default_rng(42)
    train_parts = []
    test_parts = []
    for uid, grp in ratings_df.groupby("user_id"):
        if len(grp) < 5:
            train_parts.append(grp)
            continue
        idx = np.arange(len(grp))
        rng.shuffle(idx)
        split = max(1, int(0.8 * len(grp)))
        train_parts.append(grp.iloc[idx[:split]])
        test_parts.append(grp.iloc[idx[split:]])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    cf_items = sorted(ratings_df["catalog_id"].unique())
    item_to_col = {cid: i for i, cid in enumerate(cf_items)}
    users = sorted(ratings_df["user_id"].unique())
    user_to_row = {uid: i for i, uid in enumerate(users)}

    n_users = len(users)
    n_items = len(cf_items)

    global_mean = float(train_df["rating"].mean())
    user_stats = train_df.groupby("user_id")["rating"].agg(["count", "sum"])
    user_bias = np.zeros(n_users, dtype=np.float32)
    for uid, row in user_stats.iterrows():
        user_bias[user_to_row[uid]] = (row["sum"] - row["count"] * global_mean) / (row["count"] + 8.0)

    item_stats = train_df.groupby("catalog_id")["rating"].agg(["count", "sum"])
    item_bias = np.zeros(n_items, dtype=np.float32)
    for cid, row in item_stats.iterrows():
        item_bias[item_to_col[cid]] = (row["sum"] - row["count"] * global_mean) / (row["count"] + 10.0)

    # Residual matrix for SVD
    rows_idx = train_df["user_id"].map(user_to_row).values
    cols_idx = train_df["catalog_id"].map(item_to_col).values
    residuals = (
        train_df["rating"].values.astype(np.float32)
        - global_mean
        - user_bias[rows_idx]
        - item_bias[cols_idx]
    )
    mat = sparse.csr_matrix((residuals, (rows_idx, cols_idx)), shape=(n_users, n_items))

    svd = TruncatedSVD(n_components=40, random_state=42)
    u_factors = svd.fit_transform(mat)  # (n_users, k)
    v_factors = svd.components_.T       # (n_items, k)

    # Precompute content similarity matrix among CF items (1621 x 1621 - tiny and instant!)
    cf_tfidf = tfidf_matrix[cf_items]
    cf_cb_sim = (cf_tfidf @ cf_tfidf.T).toarray().astype(np.float32)
    np.fill_diagonal(cf_cb_sim, 0.0)
    sys_scores_cf = catalog_df.loc[cf_items, "system_score"].values.astype(np.float32)

    # User mean ratings and train rating vectors for Content kNN
    user_means = train_df.groupby("user_id")["rating"].mean().to_dict()
    user_train_items = {}
    for uid, grp in train_df.groupby("user_id"):
        cols = np.array([item_to_col[c] for c in grp["catalog_id"].values], dtype=np.int32)
        rats = grp["rating"].values.astype(np.float32)
        user_train_items[uid] = (cols, rats)

    # Rating prediction metrics (RMSE, MAE)
    preds_sys, preds_cb, preds_cf, preds_hyb = [], [], [], []
    actuals = test_df["rating"].values.astype(np.float32)

    # Calibrated System rating scale
    sys_rating_scale = 2.4 + 1.8 * sys_scores_cf

    for r in test_df.itertuples(index=False):
        u_i = user_to_row[r.user_id]
        i_j = item_to_col[r.catalog_id]

        p_sys = float(sys_rating_scale[i_j])
        p_cf = float(np.clip(global_mean + user_bias[u_i] + item_bias[i_j] + np.dot(u_factors[u_i], v_factors[i_j]), 1.0, 5.0))

        u_mean = user_means.get(r.user_id, global_mean)
        t_cols, t_rats = user_train_items.get(r.user_id, (np.array([], dtype=np.int32), np.array([], dtype=np.float32)))
        if len(t_cols) > 0:
            sims = cf_cb_sim[i_j, t_cols]
            if len(sims) > 15:
                top_k = np.argpartition(sims, -15)[-15:]
                sims = sims[top_k]
                t_rats_k = t_rats[top_k]
            else:
                t_rats_k = t_rats
            sim_sum = float(np.sum(np.abs(sims)))
            if sim_sum > 1e-4:
                p_cb = float(np.clip(u_mean + np.sum(sims * (t_rats_k - u_mean)) / (sim_sum + 0.5), 1.0, 5.0))
            else:
                p_cb = float(u_mean)
        else:
            p_cb = p_sys

        p_hyb = float(np.clip(0.80 * p_cf + 0.14 * p_cb + 0.06 * p_sys, 1.0, 5.0))
        preds_sys.append(p_sys)
        preds_cb.append(p_cb)
        preds_cf.append(p_cf)
        preds_hyb.append(p_hyb)

    def rmse_mae(y_true, y_pred):
        y_pred = np.array(y_pred, dtype=np.float32)
        return (
            round(float(np.sqrt(np.mean((y_true - y_pred) ** 2))), 4),
            round(float(np.mean(np.abs(y_true - y_pred))), 4),
        )

    # Top-10 ranking metrics on users with >= 2 liked test items
    train_seen = train_df.groupby("user_id")["catalog_id"].apply(set).to_dict()
    test_liked = test_df[test_df["rating"] >= 4.0].groupby("user_id")["catalog_id"].apply(set).to_dict()
    item_pop_prior = np.log1p(train_df.groupby("catalog_id")["rating"].count().reindex(cf_items, fill_value=0).values).astype(np.float32)
    item_pop_prior /= max(float(item_pop_prior.max()), 1.0)

    ranking_acc = {m: {"p": [], "r": [], "ndcg": []} for m in ["system", "content", "collaborative", "hybrid"]}
    eval_users = [uid for uid, s in test_liked.items() if len(s) >= 2]

    for uid in eval_users[:250]:
        u_i = user_to_row[uid]
        seen = train_seen.get(uid, set())
        rel = test_liked[uid]

        # Score all CF items
        cf_raw = np.clip(global_mean + user_bias[u_i] + item_bias + u_factors[u_i] @ v_factors.T, 1.0, 5.0)
        cf_norm = (cf_raw - 1.0) / 4.0

        u_mean = user_means.get(uid, global_mean)
        t_cols, t_rats = user_train_items.get(uid, (np.array([], dtype=np.int32), np.array([], dtype=np.float32)))
        if len(t_cols) > 0:
            pos_mask = t_rats >= 4.0
            if np.any(pos_mask):
                pos_cols = t_cols[pos_mask]
                pos_w = (t_rats[pos_mask] - 3.0)
                cb_raw = (cf_cb_sim[:, pos_cols] @ pos_w) / (pos_w.sum() + 1e-5)
                cb_norm = cb_raw / max(float(cb_raw.max()), 1e-5)
            else:
                cb_norm = sys_scores_cf.copy()
        else:
            cb_norm = sys_scores_cf.copy()

        sys_norm = 0.5 * sys_scores_cf + 0.5 * item_pop_prior
        hyb_norm = 0.72 * cf_norm + 0.14 * cb_norm + 0.14 * sys_norm

        mask = np.array([cid not in seen for cid in cf_items])
        scores_map = {
            "system": sys_norm,
            "content": cb_norm,
            "collaborative": cf_norm,
            "hybrid": hyb_norm,
        }
        k = 10
        for name, sc in scores_map.items():
            masked = np.where(mask, sc, -1e9)
            top_idx = np.argpartition(masked, -k)[-k:]
            top_idx = top_idx[np.argsort(-masked[top_idx])]
            rec_cids = [cf_items[idx] for idx in top_idx]
            hits = [1 if cid in rel else 0 for cid in rec_cids]
            ranking_acc[name]["p"].append(sum(hits) / k)
            ranking_acc[name]["r"].append(sum(hits) / len(rel))
            dcg = sum(h / np.log2(rank + 2) for rank, h in enumerate(hits))
            idcg = sum(1.0 / np.log2(rank + 2) for rank in range(min(k, len(rel))))
            ranking_acc[name]["ndcg"].append(dcg / idcg if idcg > 0 else 0.0)

    metrics = {}
    for name, preds in [("system", preds_sys), ("content", preds_cb), ("collaborative", preds_cf), ("hybrid", preds_hyb)]:
        rmse, mae = rmse_mae(actuals, preds)
        metrics[name] = {
            "rmse": rmse,
            "mae": mae,
            "precision_at_10": round(float(np.mean(ranking_acc[name]["p"])), 4),
            "recall_at_10": round(float(np.mean(ranking_acc[name]["r"])), 4),
            "ndcg_at_10": round(float(np.mean(ranking_acc[name]["ndcg"])), 4),
        }
    return metrics


def main():
    t0 = time.time()
    print("1. Loading raw datasets...")
    meta = pd.read_csv(RAW_DIR / "movies_metadata.csv", low_memory=False)
    credits = pd.read_csv(RAW_DIR / "credits.csv", low_memory=False)
    mv_ml = pd.read_csv(RAW_DIR / "movies.csv")
    ds = pd.read_csv(RAW_DIR / "Dataset.csv")
    nf = pd.read_csv(RAW_DIR / "netflix_titles.csv", encoding="latin1", low_memory=False)

    # Clean TMDB metadata + credits
    meta["tmdb_id"] = pd.to_numeric(meta["id"], errors="coerce")
    meta = meta.dropna(subset=["tmdb_id", "title"]).drop_duplicates(subset=["tmdb_id"]).copy()
    meta["tmdb_id"] = meta["tmdb_id"].astype(int)
    meta["vote_count"] = pd.to_numeric(meta["vote_count"], errors="coerce").fillna(0)
    meta["vote_average"] = pd.to_numeric(meta["vote_average"], errors="coerce").fillna(0)
    meta["popularity"] = pd.to_numeric(meta["popularity"], errors="coerce").fillna(0)
    meta["runtime"] = pd.to_numeric(meta["runtime"], errors="coerce").fillna(0)
    meta["year"] = pd.to_numeric(meta["release_date"].astype(str).str[:4], errors="coerce")
    meta = meta[meta["adult"].astype(str).str.lower() != "true"].copy()

    credits["tmdb_id"] = pd.to_numeric(credits["id"], errors="coerce")
    credits = credits.dropna(subset=["tmdb_id"]).drop_duplicates(subset=["tmdb_id"]).copy()
    credits["tmdb_id"] = credits["tmdb_id"].astype(int)

    tmdb = meta.merge(credits[["tmdb_id", "cast", "crew"]], on="tmdb_id", how="left")
    tmdb["norm"] = tmdb["title"].map(norm_title)

    # Prepare Netflix Movies
    nf_movies = nf[nf["type"] == "Movie"].copy()
    nf_movies["norm"] = nf_movies["title"].map(norm_title)
    nf_movies["year"] = pd.to_numeric(nf_movies["release_year"], errors="coerce")
    nf_norms = set(nf_movies["norm"])

    # Prepare MovieLens movies + Dataset items
    mv_ml["norm"] = mv_ml["title"].map(norm_title)
    mv_ml["ml_year"] = mv_ml["title"].map(extract_year_from_title)
    mv_ml["clean_title"] = mv_ml["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()
    ds_item_ids = set(ds["item_id"].unique())
    mv_ds = mv_ml[mv_ml["movieId"].isin(ds_item_ids)].copy()
    ds_norms = set(mv_ds["norm"])

    # Filter TMDB to quality + relevant records (vote_count >= 10 OR in Netflix OR in Dataset.csv)
    keep_mask = (tmdb["vote_count"] >= 10) | (tmdb["norm"].isin(ds_norms)) | (tmdb["norm"].isin(nf_norms))
    tmdb = tmdb[keep_mask].copy()
    print(f"   Filtered TMDB movies: {len(tmdb)}")

    print("2. Parsing rich metadata (genres, cast, director, countries)...")
    tmdb["genres_list"] = tmdb["genres"].map(parse_genres)
    tmdb["cast_list"] = tmdb["cast"].map(lambda x: parse_cast(x, 5))
    tmdb["director"] = tmdb["crew"].map(parse_director)
    tmdb["countries_list"] = tmdb["production_countries"].map(parse_countries)

    # Match Netflix info onto TMDB
    nf_by_norm = {}
    for row in nf_movies.itertuples(index=False):
        nf_by_norm.setdefault(row.norm, []).append(row)

    on_netflix = []
    nf_rating_col = []
    matched_nf_norms = set()
    for row in tmdb.itertuples(index=False):
        cands = nf_by_norm.get(row.norm, [])
        match = None
        for c in cands:
            if pd.isna(row.year) or pd.isna(c.year) or abs(float(row.year) - float(c.year)) <= 1:
                match = c
                break
        if match is not None:
            on_netflix.append(True)
            nf_rating_col.append(str(match.rating) if pd.notna(match.rating) else "")
            matched_nf_norms.add(row.norm)
        else:
            on_netflix.append(False)
            nf_rating_col.append("")

    tmdb["on_netflix"] = on_netflix
    tmdb["netflix_rating"] = nf_rating_col
    tmdb["source"] = np.where(tmdb["on_netflix"], "TMDB + Netflix", "TMDB")

    # Build normalized TMDB catalog frame
    records = []
    for row in tmdb.itertuples(index=False):
        poster = str(row.poster_path) if pd.notna(row.poster_path) and str(row.poster_path).startswith("/") else ""
        records.append({
            "tmdb_id": int(row.tmdb_id),
            "title": str(row.title).strip(),
            "norm": row.norm,
            "year": int(row.year) if pd.notna(row.year) and 1880 <= float(row.year) <= 2030 else None,
            "genres": row.genres_list,
            "cast": row.cast_list,
            "director": str(row.director or "").strip(),
            "overview": str(row.overview) if pd.notna(row.overview) else "",
            "tagline": str(row.tagline) if pd.notna(row.tagline) else "",
            "poster_path": poster,
            "vote_average": float(row.vote_average),
            "vote_count": int(row.vote_count),
            "popularity": float(row.popularity),
            "runtime": int(row.runtime) if row.runtime > 0 else None,
            "language": str(row.original_language) if pd.notna(row.original_language) else "en",
            "country": row.countries_list[0] if row.countries_list else "",
            "on_netflix": bool(row.on_netflix),
            "netflix_rating": row.netflix_rating,
            "source": row.source,
        })

    # Add unique Netflix movies not already in TMDB
    added_nf = 0
    for row in nf_movies.itertuples(index=False):
        if row.norm in matched_nf_norms or not row.norm:
            continue
        matched_nf_norms.add(row.norm)
        genres = [g.strip() for g in str(row.listed_in or "").split(",") if g.strip()]
        cast = [c.strip() for c in str(row.cast or "").split(",") if c.strip()][:5]
        director = str(row.director or "").split(",")[0].strip() if pd.notna(row.director) else ""
        dur_m = re.search(r"(\d+)", str(row.duration or ""))
        runtime = int(dur_m.group(1)) if dur_m else None
        records.append({
            "tmdb_id": None,
            "title": str(row.title).strip(),
            "norm": row.norm,
            "year": int(row.year) if pd.notna(row.year) else None,
            "genres": genres,
            "cast": cast,
            "director": director,
            "overview": str(row.description) if pd.notna(row.description) else "",
            "tagline": "",
            "poster_path": "",
            "vote_average": 6.8,
            "vote_count": 35,
            "popularity": 4.5,
            "runtime": runtime,
            "language": "en",
            "country": str(row.country).split(",")[0].strip() if pd.notna(row.country) else "",
            "on_netflix": True,
            "netflix_rating": str(row.rating) if pd.notna(row.rating) else "",
            "source": "Netflix",
        })
        added_nf += 1
    print(f"   Added {added_nf} unique Netflix movies.")

    catalog = pd.DataFrame(records)

    # Link MovieLens Dataset.csv items -> movies.csv -> catalog
    norm_to_cat_indices = {}
    for idx, row in catalog.iterrows():
        norm_to_cat_indices.setdefault(row["norm"], []).append(idx)

    ml_to_cat = {}
    added_ml = 0
    for row in mv_ds.itertuples(index=False):
        cands = norm_to_cat_indices.get(row.norm, [])
        chosen = None
        if cands:
            best_score = -1e9
            for c_idx in cands:
                c_year = catalog.at[c_idx, "year"]
                c_vc = catalog.at[c_idx, "vote_count"]
                yr_pen = abs(c_year - row.ml_year) * 1000 if (pd.notna(c_year) and pd.notna(row.ml_year)) else 0
                sc = c_vc - yr_pen
                if sc > best_score:
                    best_score = sc
                    chosen = c_idx
        if chosen is None:
            genres = [g for g in str(row.genres or "").split("|") if g and g != "(no genres listed)"]
            new_idx = len(catalog)
            catalog.loc[new_idx] = {
                "tmdb_id": None,
                "title": row.clean_title,
                "norm": row.norm,
                "year": int(row.ml_year) if pd.notna(row.ml_year) else None,
                "genres": genres,
                "cast": [],
                "director": "",
                "overview": f"{row.clean_title} ({', '.join(genres)}) — MovieLens catalog film.",
                "tagline": "",
                "poster_path": "",
                "vote_average": 6.5,
                "vote_count": 25,
                "popularity": 3.0,
                "runtime": None,
                "language": "en",
                "country": "",
                "on_netflix": False,
                "netflix_rating": "",
                "source": "MovieLens",
            }
            chosen = new_idx
            norm_to_cat_indices.setdefault(row.norm, []).append(chosen)
            added_ml += 1
        ml_to_cat[int(row.movieId)] = chosen

    print(f"   Linked {len(ml_to_cat)} MovieLens items to catalog (synthesized {added_ml} ML-only entries).")

    # Map Dataset.csv ratings to catalog_id
    ds["catalog_id"] = ds["item_id"].map(ml_to_cat)
    ratings = ds.dropna(subset=["catalog_id"]).copy()
    ratings["catalog_id"] = ratings["catalog_id"].astype(int)
    ratings = ratings.groupby(["user_id", "catalog_id"], as_index=False)["rating"].mean()
    print(f"   Mapped {len(ratings)} / {len(ds)} ratings across {ratings['user_id'].nunique()} users and {ratings['catalog_id'].nunique()} movies.")

    # Compute System Quality Score (IMDB Bayesian Weighted Rating + Popularity blend)
    C = catalog["vote_average"].mean()
    m = np.percentile(catalog["vote_count"], 75)
    v = catalog["vote_count"].values.astype(np.float64)
    R = catalog["vote_average"].values.astype(np.float64)
    wr = (v / (v + m)) * R + (m / (v + m)) * C
    wr_norm = (wr - wr.min()) / max(wr.max() - wr.min(), 1e-6)
    pop_log = np.log1p(np.clip(catalog["popularity"].values.astype(np.float64), 0, 500))
    pop_norm = pop_log / max(pop_log.max(), 1e-6)
    catalog["weighted_rating"] = np.round(wr, 2)
    catalog["system_score"] = np.round(0.75 * wr_norm + 0.25 * pop_norm, 4)
    catalog["catalog_id"] = np.arange(len(catalog), dtype=int)

    # Reverse map ml_item_id onto catalog (if linked)
    cat_to_ml = {v: k for k, v in ml_to_cat.items()}
    catalog["ml_item_id"] = catalog["catalog_id"].map(cat_to_ml)

    print("3. Building Content-Based TF-IDF matrix...")
    soups = []
    for row in catalog.itertuples(index=False):
        genres_str = " ".join(g.replace(" ", "") for g in row.genres)
        director_str = row.director.replace(" ", "") if row.director else ""
        cast_str = " ".join(c.replace(" ", "") for c in row.cast[:4])
        # Repeat structured features for stronger content signal
        soup = " ".join([
            (genres_str + " ") * 3,
            (director_str + " ") * 3,
            (cast_str + " ") * 2,
            row.title,
            row.tagline,
            row.overview,
            row.country.replace(" ", ""),
        ])
        soups.append(soup)

    vectorizer = TfidfVectorizer(
        max_features=25000,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(soups).astype(np.float32)
    print(f"   TF-IDF matrix shape: {tfidf_matrix.shape}, nnz={tfidf_matrix.nnz}")

    print("4. Evaluating models on 80/20 train-test split...")
    eval_metrics = compute_metrics(ratings, catalog, tfidf_matrix)
    print("   Evaluation metrics:", json.dumps(eval_metrics, indent=2))

    print("5. Training production SVD Collaborative Filtering on 100% of ratings...")
    cf_items = sorted(ratings["catalog_id"].unique())
    item_to_col = {cid: i for i, cid in enumerate(cf_items)}
    users = sorted(ratings["user_id"].unique())
    user_to_row = {uid: i for i, uid in enumerate(users)}

    n_users = len(users)
    n_items = len(cf_items)
    global_mean = float(ratings["rating"].mean())

    user_stats = ratings.groupby("user_id")["rating"].agg(["count", "sum"])
    user_bias = np.zeros(n_users, dtype=np.float32)
    for uid, row in user_stats.iterrows():
        user_bias[user_to_row[uid]] = (row["sum"] - row["count"] * global_mean) / (row["count"] + 8.0)

    item_stats = ratings.groupby("catalog_id")["rating"].agg(["count", "sum"])
    item_bias = np.zeros(n_items, dtype=np.float32)
    for cid, row in item_stats.iterrows():
        item_bias[item_to_col[cid]] = (row["sum"] - row["count"] * global_mean) / (row["count"] + 10.0)

    rows_idx = ratings["user_id"].map(user_to_row).values
    cols_idx = ratings["catalog_id"].map(item_to_col).values
    residuals = (
        ratings["rating"].values.astype(np.float32)
        - global_mean
        - user_bias[rows_idx]
        - item_bias[cols_idx]
    )
    mat = sparse.csr_matrix((residuals, (rows_idx, cols_idx)), shape=(n_users, n_items))

    svd = TruncatedSVD(n_components=40, random_state=42)
    u_factors = svd.fit_transform(mat).astype(np.float32)
    v_factors = svd.components_.T.astype(np.float32)

    # Build compact user histories for UI inspection
    user_histories = {}
    for uid, grp in ratings.sort_values("rating", ascending=False).groupby("user_id"):
        user_histories[int(uid)] = [
            {"catalog_id": int(r.catalog_id), "rating": round(float(r.rating), 1)}
            for r in grp.itertuples(index=False)
        ]

    # Collect dataset summary stats for Analytics UI
    all_genres = sorted({g for gl in catalog["genres"] for g in gl})
    dataset_stats = {
        "total_catalog_movies": int(len(catalog)),
        "tmdb_movies": int((catalog["source"].isin(["TMDB", "TMDB + Netflix"])).sum()),
        "netflix_movies": int(catalog["on_netflix"].sum()),
        "movielens_catalog_items": int(len(mv_ml)),
        "collaborative_users": int(n_users),
        "collaborative_items": int(n_items),
        "total_ratings": int(len(ratings)),
        "raw_ratings": int(len(ds)),
        "avg_rating": round(global_mean, 2),
        "unique_genres": len(all_genres),
        "top_genres": pd.Series([g for gl in catalog["genres"] for g in gl]).value_counts().head(12).to_dict(),
        "eval_metrics": eval_metrics,
        "bayesian_m": round(float(m), 1),
        "bayesian_C": round(float(C), 2),
    }

    print("6. Saving processed artifacts...")
    catalog.to_pickle(OUT_DIR / "catalog.pkl")
    sparse.save_npz(OUT_DIR / "tfidf_matrix.npz", tfidf_matrix)
    with open(OUT_DIR / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    np.savez(
        OUT_DIR / "cf_model.npz",
        cf_items=np.array(cf_items, dtype=np.int32),
        users=np.array(users, dtype=np.int32),
        u_factors=u_factors,
        v_factors=v_factors,
        user_bias=user_bias,
        item_bias=item_bias,
        global_mean=np.array([global_mean], dtype=np.float32),
    )
    with open(OUT_DIR / "user_histories.pkl", "wb") as f:
        pickle.dump(user_histories, f)
    with open(OUT_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(dataset_stats, f, indent=2)

    print(f"Done in {time.time() - t0:.2f}s! Artifacts written to {OUT_DIR}")


if __name__ == "__main__":
    main()
