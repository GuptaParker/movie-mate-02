import json
import pickle
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import sparse

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


class HybridRecommender:
    """Hybrid Movie Recommendation Engine combining System Basis (Content + Bayesian Quality)
    and Personal Interest Prediction (SVD Collaborative Filtering + Live Profile Fold-In).
    """

    def __init__(self):
        self.catalog: pd.DataFrame = pd.read_pickle(PROCESSED_DIR / "catalog.pkl")
        self.tfidf_matrix: sparse.csr_matrix = sparse.load_npz(PROCESSED_DIR / "tfidf_matrix.npz")
        with open(PROCESSED_DIR / "tfidf_vectorizer.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)

        cf_data = np.load(PROCESSED_DIR / "cf_model.npz")
        self.cf_items: np.ndarray = cf_data["cf_items"]
        self.users: np.ndarray = cf_data["users"]
        self.u_factors: np.ndarray = cf_data["u_factors"]
        self.v_factors: np.ndarray = cf_data["v_factors"]
        self.user_bias: np.ndarray = cf_data["user_bias"]
        self.item_bias: np.ndarray = cf_data["item_bias"]
        self.global_mean: float = float(cf_data["global_mean"][0])

        with open(PROCESSED_DIR / "user_histories.pkl", "rb") as f:
            self.user_histories: Dict[int, List[dict]] = pickle.load(f)
        with open(PROCESSED_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
            self.dataset_stats: dict = json.load(f)

        self.cf_item_to_col: Dict[int, int] = {int(cid): idx for idx, cid in enumerate(self.cf_items)}
        self.user_to_row: Dict[int, int] = {int(uid): idx for idx, uid in enumerate(self.users)}

        # Precompute normalized v_factors for item-item CF similarity
        v_norms = np.linalg.norm(self.v_factors, axis=1, keepdims=True)
        v_norms[v_norms == 0] = 1.0
        self.v_factors_norm = self.v_factors / v_norms

        # Precompute TF-IDF submatrix of CF items for fast rating bridging
        self.cf_tfidf = self.tfidf_matrix[self.cf_items]
        self.sys_scores = self.catalog["system_score"].values.astype(np.float32)
        self.titles_lower = self.catalog["title"].astype(str).str.lower().tolist()
        self.directors_lower = self.catalog["director"].astype(str).str.lower().tolist()
        self.genres_list = self.catalog["genres"].tolist()
        self.platforms_list = (
            self.catalog["platforms"].tolist()
            if "platforms" in self.catalog.columns
            else [["Netflix"] if x else [] for x in self.catalog["on_netflix"].tolist()]
        )
        self.cast_lower = [", ".join(c).lower() for c in self.catalog["cast"].tolist()]

        self.all_genres = sorted({g for gl in self.genres_list for g in gl})
        self.all_platforms = ["All", "Netflix", "Prime Video", "Disney+", "HBO Max", "Apple TV+", "Hulu"]

    def _serialize_movie(self, cid: int, extra: Optional[dict] = None) -> dict:
        row = self.catalog.iloc[cid]
        year_val = int(row["year"]) if pd.notna(row["year"]) else None
        runtime_val = int(row["runtime"]) if pd.notna(row["runtime"]) else None
        item = {
            "catalog_id": int(row["catalog_id"]),
            "tmdb_id": int(row["tmdb_id"]) if pd.notna(row["tmdb_id"]) else None,
            "ml_item_id": int(row["ml_item_id"]) if pd.notna(row["ml_item_id"]) else None,
            "title": str(row["title"]),
            "year": year_val,
            "genres": list(row["genres"]),
            "cast": list(row["cast"]),
            "director": str(row["director"] or ""),
            "overview": str(row["overview"] or ""),
            "tagline": str(row["tagline"] or ""),
            "poster_url": f"/api/poster/{int(row['catalog_id'])}",
            "vote_average": round(float(row["vote_average"]), 1),
            "vote_count": int(row["vote_count"]),
            "weighted_rating": round(float(row["weighted_rating"]), 2),
            "popularity": round(float(row["popularity"]), 1),
            "runtime": runtime_val,
            "language": str(row["language"] or "en"),
            "country": str(row["country"] or ""),
            "on_netflix": bool(row["on_netflix"]),
            "platforms": list(self.platforms_list[cid]),
            "netflix_rating": str(row["netflix_rating"] or ""),
            "source": str(row["source"]),
            "system_score": round(float(row["system_score"]) * 100, 1),
            "in_cf": int(row["catalog_id"]) in self.cf_item_to_col,
        }
        if extra:
            item.update(extra)
        return item

    def get_movie_detail(self, catalog_id: int) -> Optional[dict]:
        if catalog_id < 0 or catalog_id >= len(self.catalog):
            return None
        movie = self._serialize_movie(catalog_id)
        movie["similar"] = self.get_similar_movies(catalog_id, limit=8)
        return movie

    def get_similar_movies(self, catalog_id: int, limit: int = 12) -> List[dict]:
        if catalog_id < 0 or catalog_id >= len(self.catalog):
            return []
        seed_vec = self.tfidf_matrix[catalog_id]
        cb_sims = np.asarray(self.tfidf_matrix.dot(seed_vec.T).toarray()).ravel()

        cf_sims = np.zeros(len(self.catalog), dtype=np.float32)
        if catalog_id in self.cf_item_to_col:
            col = self.cf_item_to_col[catalog_id]
            sim_cf_only = self.v_factors_norm @ self.v_factors_norm[col]
            cf_sims[self.cf_items] = np.clip((sim_cf_only + 1.0) / 2.0, 0.0, 1.0)
            combined = 0.60 * cb_sims + 0.25 * cf_sims + 0.15 * self.sys_scores
        else:
            combined = 0.80 * cb_sims + 0.20 * self.sys_scores

        combined[catalog_id] = -1e9
        top_idx = np.argpartition(combined, -limit)[-limit:]
        top_idx = top_idx[np.argsort(-combined[top_idx])]

        results = []
        for idx in top_idx:
            idx = int(idx)
            results.append(
                self._serialize_movie(
                    idx,
                    {
                        "match_score": round(float(np.clip(combined[idx], 0, 1)) * 100, 1),
                        "cb_score": round(float(np.clip(cb_sims[idx], 0, 1)) * 100, 1),
                        "cf_score": round(float(cf_sims[idx]) * 100, 1),
                    },
                )
            )
        return results

    def search_and_browse_system(
        self,
        mode: str = "trending",
        genre: Optional[str] = None,
        query: Optional[str] = None,
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
        netflix_only: bool = False,
        platform: Optional[str] = None,
        limit: int = 24,
        offset: int = 0,
    ) -> dict:
        df = self.catalog
        mask = np.ones(len(df), dtype=bool)

        if genre and genre != "All":
            g_low = genre.lower()
            mask &= np.array([any(g_low == x.lower() for x in gl) for gl in self.genres_list])
        if platform and platform != "All":
            p_low = platform.lower()
            mask &= np.array([any(p_low == p.lower() for p in pl) for pl in self.platforms_list])
        elif netflix_only or mode == "netflix":
            mask &= df["on_netflix"].values
        if year_min is not None:
            yrs = df["year"].fillna(0).values
            mask &= yrs >= year_min
        if year_max is not None:
            yrs = df["year"].fillna(9999).values
            mask &= yrs <= year_max

        if query and query.strip():
            q = query.strip()
            q_low = q.lower()
            q_vec = self.vectorizer.transform([q])
            sem_sim = np.asarray(self.tfidf_matrix.dot(q_vec.T).toarray()).ravel()

            exact_title = np.array([1.0 if q_low in t else 0.0 for t in self.titles_lower], dtype=np.float32)
            starts_title = np.array([0.6 if t.startswith(q_low) else 0.0 for t in self.titles_lower], dtype=np.float32)
            people_hit = np.array(
                [0.7 if (q_low in d or q_low in c) else 0.0 for d, c in zip(self.directors_lower, self.cast_lower)],
                dtype=np.float32,
            )
            score = exact_title + starts_title + people_hit + 1.5 * sem_sim + 0.25 * self.sys_scores
            mask &= (exact_title > 0) | (people_hit > 0) | (sem_sim > 0.06)
        else:
            if mode == "top_rated":
                mask &= df["vote_count"].values >= 100
                score = df["weighted_rating"].values.astype(np.float32)
            elif mode == "hidden_gems":
                vc = df["vote_count"].values
                va = df["vote_average"].values
                mask &= (vc >= 25) & (vc <= 450) & (va >= 7.1)
                score = df["weighted_rating"].values.astype(np.float32) + 0.1 * self.sys_scores
            elif mode == "classic":
                yrs = df["year"].fillna(2025).values
                mask &= (yrs > 0) & (yrs <= 1995) & (df["vote_count"].values >= 50)
                score = df["weighted_rating"].values.astype(np.float32)
            else:  # trending / netflix
                pop = np.log1p(np.clip(df["popularity"].values.astype(np.float32), 0, 500))
                score = 0.55 * self.sys_scores + 0.45 * (pop / max(float(pop.max()), 1.0))

        candidate_idx = np.where(mask)[0]
        if len(candidate_idx) == 0:
            return {"total": 0, "items": []}

        cand_scores = score[candidate_idx]
        order = candidate_idx[np.argsort(-cand_scores)]
        total = int(len(order))
        page_idx = order[offset : offset + limit]

        items = [self._serialize_movie(int(cid)) for cid in page_idx]
        return {"total": total, "items": items}

    def _build_live_cf_scores(self, user_ratings: Dict[int, float]) -> tuple:
        """Compute collaborative filtering scores across catalog via SVD fold-in.
        Bridges ratings on non-CF movies onto top TF-IDF CF neighbors so modern movies still inform CF!
        """
        cf_scores = np.zeros(len(self.catalog), dtype=np.float32)
        if not user_ratings:
            return cf_scores, False

        observed_cols = {}
        for cid, rating in user_ratings.items():
            if cid in self.cf_item_to_col:
                observed_cols[self.cf_item_to_col[cid]] = float(rating)
            elif 0 <= cid < len(self.catalog):
                # Content-bridge non-CF movie to top-4 CF movies so user ratings always personalize CF
                sims = np.asarray(self.cf_tfidf.dot(self.tfidf_matrix[cid].T).toarray()).ravel()
                top_c = np.argpartition(sims, -4)[-4:]
                for col in top_c:
                    if sims[col] > 0.12 and int(col) not in observed_cols:
                        observed_cols[int(col)] = float(rating)

        if not observed_cols:
            return cf_scores, False

        cols = np.array(list(observed_cols.keys()), dtype=np.int32)
        vals = np.array(list(observed_cols.values()), dtype=np.float32)

        residuals = vals - self.global_mean - self.item_bias[cols]
        u_bias_est = float(residuals.sum() / (len(cols) + 6.0))
        y = residuals - u_bias_est

        V_r = self.v_factors[cols]  # (m, k)
        k = V_r.shape[1]
        reg = 1.5 if len(cols) <= 6 else 3.5
        A = V_r.T @ V_r + reg * np.eye(k, dtype=np.float32)
        b = V_r.T @ y
        p_u = np.linalg.solve(A, b).astype(np.float32)

        # Combine latent SVD prediction with direct item-item CF factor similarity to liked items
        svd_pred = np.clip(self.global_mean + u_bias_est + self.item_bias + (self.v_factors @ p_u), 1.0, 5.0)
        svd_norm = (svd_pred - 1.0) / 4.0

        liked_cols = cols[vals >= 4.0]
        if len(liked_cols) > 0:
            sim_mat = self.v_factors_norm @ self.v_factors_norm[liked_cols].T
            item_sim = np.clip(sim_mat.mean(axis=1), 0.0, 1.0)
            cf_norm_only = np.clip(0.65 * svd_norm + 0.35 * item_sim, 0.0, 1.0)
        else:
            cf_norm_only = svd_norm

        cf_scores[self.cf_items] = cf_norm_only

        # Smoothly extend CF affinity to non-CF movies via top-20 CF-predicted movies' content space
        top_cf_cols = np.argpartition(cf_norm_only, -20)[-20:]
        weights = np.clip(cf_norm_only[top_cf_cols] - 0.35, 0.0, 1.0)
        if weights.sum() > 0:
            cf_centroid = np.asarray(self.cf_tfidf[top_cf_cols].multiply(weights[:, None]).sum(axis=0)).ravel()
            norm = np.linalg.norm(cf_centroid)
            if norm > 0:
                cf_centroid /= norm
                bridge_sim = np.asarray(self.tfidf_matrix.dot(cf_centroid)).ravel()
                bridge_max = float(np.percentile(bridge_sim, 99.9))
                bridge_norm = np.clip(bridge_sim / max(bridge_max, 1e-5) * 0.90, 0.0, 0.95)
                non_cf_mask = np.ones(len(self.catalog), dtype=bool)
                non_cf_mask[self.cf_items] = False
                cf_scores[non_cf_mask] = bridge_norm[non_cf_mask]

        return cf_scores, True

    def _build_content_interest_scores(
        self,
        user_ratings: Dict[int, float],
        preferred_genres: List[str],
        preferred_keywords: List[str],
        liked_ids: List[int],
        exclude_ids: Optional[set] = None,
    ) -> tuple:
        vec = np.zeros(self.tfidf_matrix.shape[1], dtype=np.float32)
        has_signal = False

        for cid, rating in user_ratings.items():
            if 0 <= cid < len(self.catalog):
                w = float(rating) - 3.0
                if abs(w) < 0.1:
                    w = 0.25
                vec += np.asarray(self.tfidf_matrix[cid].toarray()).ravel() * w
                has_signal = True

        for cid in liked_ids:
            if 0 <= cid < len(self.catalog) and cid not in user_ratings:
                vec += np.asarray(self.tfidf_matrix[cid].toarray()).ravel() * 1.5
                has_signal = True

        if preferred_genres or preferred_keywords:
            tokens = []
            for g in preferred_genres:
                tokens.extend([g.replace(" ", "")] * 3)
            for kw in preferred_keywords:
                tokens.extend([kw.replace(" ", ""), kw] * 2)
            pref_str = " ".join(tokens)
            pref_vec = np.asarray(self.vectorizer.transform([pref_str]).toarray()).ravel()
            vec += pref_vec * 2.5
            has_signal = True

        if not has_signal:
            return np.zeros(len(self.catalog), dtype=np.float32), False

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm

        raw_cb = np.asarray(self.tfidf_matrix.dot(vec)).ravel()
        raw_cb = np.clip(raw_cb, 0.0, None)
        if exclude_ids:
            valid_mask = np.ones(len(raw_cb), dtype=bool)
            for cid in exclude_ids:
                if 0 <= cid < len(valid_mask):
                    valid_mask[cid] = False
            max_cb = float(raw_cb[valid_mask].max()) if np.any(valid_mask) else float(raw_cb.max())
        else:
            max_cb = float(raw_cb.max())

        if max_cb > 0:
            cb_norm = np.power(np.clip(raw_cb / max_cb, 0.0, 1.0), 0.72)
        else:
            cb_norm = raw_cb
        return cb_norm, True

    def recommend_hybrid(
        self,
        dataset_user_id: Optional[int] = None,
        user_ratings: Optional[Dict[int, float]] = None,
        preferred_genres: Optional[List[str]] = None,
        preferred_keywords: Optional[List[str]] = None,
        liked_ids: Optional[List[int]] = None,
        w_cf: float = 0.40,
        w_cb: float = 0.40,
        w_sys: float = 0.20,
        genre_filter: Optional[str] = None,
        netflix_only: bool = False,
        platform_filter: Optional[str] = None,
        year_min: Optional[int] = None,
        limit: int = 24,
    ) -> dict:
        user_ratings = user_ratings or {}
        preferred_genres = preferred_genres or []
        preferred_keywords = preferred_keywords or []
        liked_ids = liked_ids or []

        exclude_ids = set(user_ratings.keys()) | set(liked_ids)

        if dataset_user_id is not None and dataset_user_id in self.user_to_row:
            u_row = self.user_to_row[dataset_user_id]
            hist = self.user_histories.get(dataset_user_id, [])
            hist_ratings = {h["catalog_id"]: h["rating"] for h in hist}
            exclude_ids |= set(hist_ratings.keys())

            # Exact SVD CF score for dataset user
            pred_cf_only = np.clip(
                self.global_mean + self.user_bias[u_row] + self.item_bias + (self.v_factors @ self.u_factors[u_row]),
                1.0,
                5.0,
            )
            cf_norm_only = (pred_cf_only - 1.0) / 4.0
            cf_scores = np.zeros(len(self.catalog), dtype=np.float32)
            cf_scores[self.cf_items] = cf_norm_only

            # Extend CF taste to non-CF catalog items
            top_cf_cols = np.argpartition(cf_norm_only, -20)[-20:]
            weights = np.clip(cf_norm_only[top_cf_cols] - 0.45, 0.0, 1.0)
            if weights.sum() > 0:
                cf_centroid = np.asarray(self.cf_tfidf[top_cf_cols].multiply(weights[:, None]).sum(axis=0)).ravel()
                nrm = np.linalg.norm(cf_centroid)
                if nrm > 0:
                    cf_centroid /= nrm
                    bridge = np.asarray(self.tfidf_matrix.dot(cf_centroid)).ravel()
                    bridge_norm = np.clip(bridge / max(float(bridge.max()), 1e-5) * 0.85, 0.0, 0.92)
                    non_cf = np.ones(len(self.catalog), dtype=bool)
                    non_cf[self.cf_items] = False
                    cf_scores[non_cf] = bridge_norm[non_cf]

            has_cf = True
            cb_scores, has_cb = self._build_content_interest_scores(
                hist_ratings, preferred_genres, preferred_keywords, liked_ids, exclude_ids=exclude_ids
            )
        else:
            cf_scores, has_cf = self._build_live_cf_scores(user_ratings)
            cb_scores, has_cb = self._build_content_interest_scores(
                user_ratings, preferred_genres, preferred_keywords, liked_ids, exclude_ids=exclude_ids
            )

        # Normalize hybrid weights intelligently when cold-start signals are missing
        eff_cf = w_cf if has_cf else 0.0
        eff_cb = w_cb if has_cb else 0.0
        eff_sys = w_sys
        total_w = eff_cf + eff_cb + eff_sys
        if total_w <= 1e-6:
            eff_cf, eff_cb, eff_sys = 0.0, 0.0, 1.0
        else:
            eff_cf, eff_cb, eff_sys = eff_cf / total_w, eff_cb / total_w, eff_sys / total_w

        hybrid_scores = eff_cf * cf_scores + eff_cb * cb_scores + eff_sys * self.sys_scores

        mask = np.ones(len(self.catalog), dtype=bool)
        for cid in exclude_ids:
            if 0 <= cid < len(mask):
                mask[cid] = False

        if genre_filter and genre_filter != "All":
            g_low = genre_filter.lower()
            mask &= np.array([any(g_low == x.lower() for x in gl) for gl in self.genres_list])
        if platform_filter and platform_filter != "All":
            p_low = platform_filter.lower()
            mask &= np.array([any(p_low == p.lower() for p in pl) for pl in self.platforms_list])
        elif netflix_only:
            mask &= self.catalog["on_netflix"].values
        if year_min is not None:
            mask &= self.catalog["year"].fillna(0).values >= year_min

        # Keep reasonable quality floor so obscure 0-vote noise doesn't dominate cold-start
        if not has_cf and not has_cb:
            mask &= self.catalog["vote_count"].values >= 50

        cand_idx = np.where(mask)[0]
        if len(cand_idx) == 0:
            return {"items": [], "effective_weights": {"cf": eff_cf, "cb": eff_cb, "sys": eff_sys}, "mode": "cold_start"}

        cand_scores = hybrid_scores[cand_idx]
        k = min(limit, len(cand_idx))
        top_local = np.argpartition(cand_scores, -k)[-k:]
        top_idx = cand_idx[top_local[np.argsort(-cand_scores[top_local])]]

        items = []
        for cid in top_idx:
            cid = int(cid)
            cf_pct = round(float(cf_scores[cid]) * 100, 1)
            cb_pct = round(float(cb_scores[cid]) * 100, 1)
            sys_pct = round(float(self.sys_scores[cid]) * 100, 1)
            hyb_pct = round(float(np.clip(hybrid_scores[cid], 0.0, 0.99)) * 100, 1)
            pred_stars = round(1.0 + 4.0 * float(np.clip(hybrid_scores[cid], 0.0, 1.0)), 2)

            reasons = []
            if has_cf and cf_pct >= 62:
                reasons.append(f"Collaborative taste match ({cf_pct:.0f}%)")
            if has_cb and cb_pct >= 40:
                reasons.append(f"Matches your personal genre/plot interests ({cb_pct:.0f}%)")
            if sys_pct >= 65:
                reasons.append(f"High system quality ({self.catalog.at[cid, 'weighted_rating']:.1f}★ weighted)")
            if not reasons:
                reasons.append("Balanced hybrid score across system quality & user profile")

            items.append(
                self._serialize_movie(
                    cid,
                    {
                        "hybrid_score": hyb_pct,
                        "predicted_rating": pred_stars,
                        "cf_score": cf_pct,
                        "cb_score": cb_pct,
                        "sys_score": sys_pct,
                        "reason": " • ".join(reasons),
                    },
                )
            )

        mode_label = (
            f"Dataset User #{dataset_user_id} Hybrid"
            if dataset_user_id is not None and dataset_user_id in self.user_to_row
            else ("Personalized Hybrid" if (has_cf or has_cb) else "System Cold-Start")
        )
        return {
            "mode": mode_label,
            "has_cf": has_cf,
            "has_cb": has_cb,
            "effective_weights": {
                "cf": round(eff_cf, 3),
                "cb": round(eff_cb, 3),
                "sys": round(eff_sys, 3),
            },
            "items": items,
        }

    def get_dataset_user_profile(self, user_id: int) -> Optional[dict]:
        if user_id not in self.user_to_row:
            return None
        hist = self.user_histories.get(user_id, [])
        top_rated = []
        genre_counts: Dict[str, int] = {}
        for h in hist:
            cid = h["catalog_id"]
            if h["rating"] >= 4.0:
                for g in self.genres_list[cid]:
                    genre_counts[g] = genre_counts.get(g, 0) + 1
            if len(top_rated) < 12:
                top_rated.append(self._serialize_movie(cid, {"user_rating": h["rating"]}))
        top_genres = sorted(genre_counts.items(), key=lambda x: -x[1])[:6]
        avg_r = round(float(np.mean([h["rating"] for h in hist])), 2) if hist else 0.0
        return {
            "user_id": user_id,
            "total_ratings": len(hist),
            "avg_rating": avg_r,
            "top_genres": [{"genre": g, "count": c} for g, c in top_genres],
            "rated_movies": top_rated,
        }
