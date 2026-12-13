import gzip
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were", "will", "with",
})


class HybridRecommender:
    """Hybrid Movie Recommendation Engine combining System Basis (Content + Bayesian Quality)
    and Personal Interest Prediction (SVD Collaborative Filtering + Live Profile Fold-In).
    Pure NumPy + stdlib runtime for fast cold starts and lightweight serverless deployment.
    """

    def __init__(self):
        with gzip.open(PROCESSED_DIR / "catalog.json.gz", "rt", encoding="utf-8") as f:
            self.catalog: List[dict] = json.load(f)
        self.n_movies: int = len(self.catalog)

        tfidf = np.load(PROCESSED_DIR / "tfidf_csr.npz")
        self.tfidf_data: np.ndarray = tfidf["data"].astype(np.float32)
        self.tfidf_indices: np.ndarray = tfidf["indices"].astype(np.int32)
        self.tfidf_indptr: np.ndarray = tfidf["indptr"].astype(np.int32)
        self.tfidf_row_idx: np.ndarray = tfidf["row_idx"].astype(np.int32)
        self.n_features: int = int(tfidf["shape"][1])
        self.idf: np.ndarray = tfidf["idf"].astype(np.float32)

        with gzip.open(PROCESSED_DIR / "tfidf_vocab.json.gz", "rt", encoding="utf-8") as f:
            self.vocab: Dict[str, int] = json.load(f)

        cf_data = np.load(PROCESSED_DIR / "cf_model.npz")
        self.cf_items: np.ndarray = cf_data["cf_items"].astype(np.int32)
        self.users: np.ndarray = cf_data["users"].astype(np.int32)
        self.u_factors: np.ndarray = cf_data["u_factors"].astype(np.float32)
        self.v_factors: np.ndarray = cf_data["v_factors"].astype(np.float32)
        self.user_bias: np.ndarray = cf_data["user_bias"].astype(np.float32)
        self.item_bias: np.ndarray = cf_data["item_bias"].astype(np.float32)
        self.global_mean: float = float(cf_data["global_mean"][0])

        with gzip.open(PROCESSED_DIR / "user_histories.json.gz", "rt", encoding="utf-8") as f:
            raw_uh = json.load(f)
        self.user_histories: Dict[int, List[dict]] = {int(k): v for k, v in raw_uh.items()}

        with open(PROCESSED_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
            self.dataset_stats: dict = json.load(f)

        self.cf_item_to_col: Dict[int, int] = {int(cid): idx for idx, cid in enumerate(self.cf_items)}
        self.user_to_row: Dict[int, int] = {int(uid): idx for idx, uid in enumerate(self.users)}

        v_norms = np.linalg.norm(self.v_factors, axis=1, keepdims=True)
        v_norms[v_norms == 0] = 1.0
        self.v_factors_norm: np.ndarray = self.v_factors / v_norms

        # Precompute fast vectorized metadata arrays
        self.sys_scores = np.array([m["system_score"] for m in self.catalog], dtype=np.float32)
        self.vote_counts = np.array([m["vote_count"] for m in self.catalog], dtype=np.int32)
        self.vote_averages = np.array([m["vote_average"] for m in self.catalog], dtype=np.float32)
        self.weighted_ratings = np.array([m["weighted_rating"] for m in self.catalog], dtype=np.float32)
        self.popularities = np.array([m["popularity"] for m in self.catalog], dtype=np.float32)
        self.years = np.array([m["year"] if m["year"] is not None else -1 for m in self.catalog], dtype=np.int32)
        self.on_netflix_arr = np.array([bool(m["on_netflix"]) for m in self.catalog], dtype=bool)

        self.titles_lower = [m["title"].lower() for m in self.catalog]
        self.directors_lower = [m["director"].lower() for m in self.catalog]
        self.genres_list = [m["genres"] for m in self.catalog]
        self.platforms_list = [m.get("platforms") or (["Netflix"] if m["on_netflix"] else []) for m in self.catalog]
        self.cast_lower = [", ".join(m["cast"]).lower() for m in self.catalog]

        self.all_genres = sorted({g for gl in self.genres_list for g in gl})
        self.all_platforms = ["All", "Netflix", "Prime Video", "Disney+", "HBO Max", "Apple TV+", "Hulu"]

    def _csr_dot_dense(self, vec: np.ndarray) -> np.ndarray:
        prods = self.tfidf_data * vec[self.tfidf_indices]
        return np.bincount(self.tfidf_row_idx, weights=prods, minlength=self.n_movies).astype(np.float32)

    def _add_row_weighted(self, out: np.ndarray, cid: int, weight: float):
        s = int(self.tfidf_indptr[cid])
        e = int(self.tfidf_indptr[cid + 1])
        if e > s:
            out[self.tfidf_indices[s:e]] += self.tfidf_data[s:e] * weight

    def _csr_dot_row(self, cid: int) -> np.ndarray:
        vec = np.zeros(self.n_features, dtype=np.float32)
        self._add_row_weighted(vec, cid, 1.0)
        return self._csr_dot_dense(vec)

    def _vectorize_text(self, text: str) -> np.ndarray:
        tokens = [t for t in re.findall(r"(?u)\b\w\w+\b", str(text or "").lower()) if t not in _STOP_WORDS]
        counts: Dict[int, int] = {}
        for i, tok in enumerate(tokens):
            col = self.vocab.get(tok)
            if col is not None:
                counts[col] = counts.get(col, 0) + 1
            if i + 1 < len(tokens):
                bg_col = self.vocab.get(f"{tok} {tokens[i + 1]}")
                if bg_col is not None:
                    counts[bg_col] = counts.get(bg_col, 0) + 1
        vec = np.zeros(self.n_features, dtype=np.float32)
        for col, cnt in counts.items():
            vec[col] = (1.0 + math.log(cnt)) * self.idf[col]
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def _serialize_movie(self, cid: int, extra: Optional[dict] = None) -> dict:
        m = self.catalog[cid]
        item = {
            "catalog_id": m["catalog_id"],
            "tmdb_id": m["tmdb_id"],
            "ml_item_id": m["ml_item_id"],
            "title": m["title"],
            "year": m["year"],
            "genres": m["genres"],
            "cast": m["cast"],
            "director": m["director"],
            "overview": m["overview"],
            "tagline": m["tagline"],
            "poster_url": f"/api/poster/{m['catalog_id']}",
            "vote_average": m["vote_average"],
            "vote_count": m["vote_count"],
            "weighted_rating": m["weighted_rating"],
            "popularity": m["popularity"],
            "runtime": m["runtime"],
            "language": m["language"],
            "country": m["country"],
            "on_netflix": m["on_netflix"],
            "platforms": self.platforms_list[cid],
            "netflix_rating": m["netflix_rating"],
            "source": m["source"],
            "system_score": round(float(m["system_score"]) * 100, 1),
            "in_cf": m["catalog_id"] in self.cf_item_to_col,
        }
        if extra:
            item.update(extra)
        return item

    def get_movie_detail(self, catalog_id: int) -> Optional[dict]:
        if catalog_id < 0 or catalog_id >= self.n_movies:
            return None
        movie = self._serialize_movie(catalog_id)
        movie["similar"] = self.get_similar_movies(catalog_id, limit=8)
        return movie

    def get_similar_movies(self, catalog_id: int, limit: int = 12) -> List[dict]:
        if catalog_id < 0 or catalog_id >= self.n_movies:
            return []
        cb_sims = self._csr_dot_row(catalog_id)

        cf_sims = np.zeros(self.n_movies, dtype=np.float32)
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

        return [
            self._serialize_movie(
                int(idx),
                {
                    "match_score": round(float(np.clip(combined[int(idx)], 0, 1)) * 100, 1),
                    "cb_score": round(float(np.clip(cb_sims[int(idx)], 0, 1)) * 100, 1),
                    "cf_score": round(float(cf_sims[int(idx)]) * 100, 1),
                },
            )
            for idx in top_idx
        ]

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
        mask = np.ones(self.n_movies, dtype=bool)

        if genre and genre != "All":
            g_low = genre.lower()
            mask &= np.array([any(g_low == x.lower() for x in gl) for gl in self.genres_list], dtype=bool)
        if platform and platform != "All":
            p_low = platform.lower()
            mask &= np.array([any(p_low == p.lower() for p in pl) for pl in self.platforms_list], dtype=bool)
        elif netflix_only or mode == "netflix":
            mask &= self.on_netflix_arr
        if year_min is not None:
            mask &= self.years >= year_min
        if year_max is not None:
            mask &= (self.years > 0) & (self.years <= year_max)

        if query and query.strip():
            q = query.strip()
            q_low = q.lower()
            q_vec = self._vectorize_text(q)
            sem_sim = self._csr_dot_dense(q_vec)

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
                mask &= self.vote_counts >= 100
                score = self.weighted_ratings
            elif mode == "hidden_gems":
                mask &= (self.vote_counts >= 25) & (self.vote_counts <= 450) & (self.vote_averages >= 7.1)
                score = self.weighted_ratings + 0.1 * self.sys_scores
            elif mode == "classic":
                mask &= (self.years > 0) & (self.years <= 1995) & (self.vote_counts >= 50)
                score = self.weighted_ratings
            else:
                pop = np.log1p(np.clip(self.popularities, 0, 500))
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

    def _extend_cf_via_content(self, cf_scores: np.ndarray, cf_norm_only: np.ndarray):
        top_cf_cols = np.argpartition(cf_norm_only, -20)[-20:]
        weights = np.clip(cf_norm_only[top_cf_cols] - 0.35, 0.0, 1.0)
        if weights.sum() <= 0:
            return
        cf_centroid = np.zeros(self.n_features, dtype=np.float32)
        for col, w in zip(top_cf_cols, weights):
            if w > 0:
                self._add_row_weighted(cf_centroid, int(self.cf_items[col]), float(w))
        norm = float(np.linalg.norm(cf_centroid))
        if norm > 0:
            cf_centroid /= norm
            bridge_sim = self._csr_dot_dense(cf_centroid)
            bridge_max = float(np.percentile(bridge_sim, 99.9))
            bridge_norm = np.clip(bridge_sim / max(bridge_max, 1e-5) * 0.90, 0.0, 0.95)
            non_cf_mask = np.ones(self.n_movies, dtype=bool)
            non_cf_mask[self.cf_items] = False
            cf_scores[non_cf_mask] = bridge_norm[non_cf_mask]

    def _build_live_cf_scores(self, user_ratings: Dict[int, float]) -> tuple:
        cf_scores = np.zeros(self.n_movies, dtype=np.float32)
        if not user_ratings:
            return cf_scores, False

        observed_cols: Dict[int, float] = {}
        for cid, rating in user_ratings.items():
            if cid in self.cf_item_to_col:
                observed_cols[self.cf_item_to_col[cid]] = float(rating)
            elif 0 <= cid < self.n_movies:
                sims = self._csr_dot_row(cid)[self.cf_items]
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

        V_r = self.v_factors[cols]
        k = V_r.shape[1]
        reg = 1.5 if len(cols) <= 6 else 3.5
        A = V_r.T @ V_r + reg * np.eye(k, dtype=np.float32)
        b = V_r.T @ y
        p_u = np.linalg.solve(A, b).astype(np.float32)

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
        self._extend_cf_via_content(cf_scores, cf_norm_only)
        return cf_scores, True

    def _build_content_interest_scores(
        self,
        user_ratings: Dict[int, float],
        preferred_genres: List[str],
        preferred_keywords: List[str],
        liked_ids: List[int],
        exclude_ids: Optional[set] = None,
    ) -> tuple:
        vec = np.zeros(self.n_features, dtype=np.float32)
        has_signal = False

        for cid, rating in user_ratings.items():
            if 0 <= cid < self.n_movies:
                w = float(rating) - 3.0
                if abs(w) < 0.1:
                    w = 0.25
                self._add_row_weighted(vec, cid, w)
                has_signal = True

        for cid in liked_ids:
            if 0 <= cid < self.n_movies and cid not in user_ratings:
                self._add_row_weighted(vec, cid, 1.5)
                has_signal = True

        if preferred_genres or preferred_keywords:
            tokens = []
            for g in preferred_genres:
                tokens.extend([g.replace(" ", "")] * 3)
            for kw in preferred_keywords:
                tokens.extend([kw.replace(" ", ""), kw] * 2)
            pref_vec = self._vectorize_text(" ".join(tokens))
            vec += pref_vec * 2.5
            has_signal = True

        if not has_signal:
            return np.zeros(self.n_movies, dtype=np.float32), False

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm

        raw_cb = np.clip(self._csr_dot_dense(vec), 0.0, None)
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

            pred_cf_only = np.clip(
                self.global_mean + self.user_bias[u_row] + self.item_bias + (self.v_factors @ self.u_factors[u_row]),
                1.0,
                5.0,
            )
            cf_norm_only = (pred_cf_only - 1.0) / 4.0
            cf_scores = np.zeros(self.n_movies, dtype=np.float32)
            cf_scores[self.cf_items] = cf_norm_only
            self._extend_cf_via_content(cf_scores, cf_norm_only)

            has_cf = True
            cb_scores, has_cb = self._build_content_interest_scores(
                hist_ratings, preferred_genres, preferred_keywords, liked_ids, exclude_ids=exclude_ids
            )
        else:
            cf_scores, has_cf = self._build_live_cf_scores(user_ratings)
            cb_scores, has_cb = self._build_content_interest_scores(
                user_ratings, preferred_genres, preferred_keywords, liked_ids, exclude_ids=exclude_ids
            )

        eff_cf = w_cf if has_cf else 0.0
        eff_cb = w_cb if has_cb else 0.0
        eff_sys = w_sys
        total_w = eff_cf + eff_cb + eff_sys
        if total_w <= 1e-6:
            eff_cf, eff_cb, eff_sys = 0.0, 0.0, 1.0
        else:
            eff_cf, eff_cb, eff_sys = eff_cf / total_w, eff_cb / total_w, eff_sys / total_w

        hybrid_scores = eff_cf * cf_scores + eff_cb * cb_scores + eff_sys * self.sys_scores

        mask = np.ones(self.n_movies, dtype=bool)
        for cid in exclude_ids:
            if 0 <= cid < len(mask):
                mask[cid] = False

        if genre_filter and genre_filter != "All":
            g_low = genre_filter.lower()
            mask &= np.array([any(g_low == x.lower() for x in gl) for gl in self.genres_list], dtype=bool)
        if platform_filter and platform_filter != "All":
            p_low = platform_filter.lower()
            mask &= np.array([any(p_low == p.lower() for p in pl) for pl in self.platforms_list], dtype=bool)
        elif netflix_only:
            mask &= self.on_netflix_arr
        if year_min is not None:
            mask &= self.years >= year_min

        if not has_cf and not has_cb:
            mask &= self.vote_counts >= 50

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
                reasons.append(f"High system quality ({self.catalog[cid]['weighted_rating']:.1f}★ weighted)")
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
