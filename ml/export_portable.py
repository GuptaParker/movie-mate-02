import gzip
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"


def main():
    print("Loading existing processed artifacts...")
    catalog: pd.DataFrame = pd.read_pickle(PROC_DIR / "catalog.pkl")
    tfidf_csr: sparse.csr_matrix = sparse.load_npz(PROC_DIR / "tfidf_matrix.npz").tocsr()
    with open(PROC_DIR / "tfidf_vectorizer.pkl", "rb") as f:
        vec = pickle.load(f)
    with open(PROC_DIR / "user_histories.pkl", "rb") as f:
        user_histories = pickle.load(f)

    # 1. Export catalog as compact gzipped JSON records
    records = []
    for row in catalog.itertuples(index=False):
        records.append({
            "catalog_id": int(row.catalog_id),
            "tmdb_id": int(row.tmdb_id) if pd.notna(row.tmdb_id) else None,
            "ml_item_id": int(row.ml_item_id) if pd.notna(row.ml_item_id) else None,
            "imdb_id": str(getattr(row, "imdb_id", "") or ""),
            "title": str(row.title),
            "year": int(row.year) if pd.notna(row.year) else None,
            "genres": list(row.genres),
            "cast": list(row.cast),
            "director": str(row.director or ""),
            "overview": str(row.overview or ""),
            "tagline": str(row.tagline or ""),
            "poster_path": str(row.poster_path or "") if isinstance(row.poster_path, str) else "",
            "vote_average": round(float(row.vote_average), 1),
            "vote_count": int(row.vote_count),
            "weighted_rating": round(float(row.weighted_rating), 2),
            "popularity": round(float(row.popularity), 1),
            "runtime": int(row.runtime) if pd.notna(row.runtime) else None,
            "language": str(row.language or "en"),
            "country": str(row.country or ""),
            "on_netflix": bool(row.on_netflix),
            "platforms": list(getattr(row, "platforms", []) or (["Netflix"] if bool(row.on_netflix) else [])),
            "netflix_rating": str(row.netflix_rating or ""),
            "source": str(row.source),
            "system_score": float(row.system_score),
        })

    with gzip.open(PROC_DIR / "catalog.json.gz", "wt", encoding="utf-8") as f:
        json.dump(records, f, separators=(",", ":"))

    # 2. Export CSR sparse TF-IDF matrix + IDF weights as pure NumPy npz
    row_idx = np.repeat(np.arange(tfidf_csr.shape[0], dtype=np.int32), np.diff(tfidf_csr.indptr))
    np.savez_compressed(
        PROC_DIR / "tfidf_csr.npz",
        data=tfidf_csr.data.astype(np.float32),
        indices=tfidf_csr.indices.astype(np.int32),
        indptr=tfidf_csr.indptr.astype(np.int32),
        row_idx=row_idx,
        shape=np.array(tfidf_csr.shape, dtype=np.int32),
        idf=vec.idf_.astype(np.float32),
    )

    # 3. Export TF-IDF vocabulary as gzipped JSON
    vocab = {k: int(v) for k, v in vec.vocabulary_.items()}
    with gzip.open(PROC_DIR / "tfidf_vocab.json.gz", "wt", encoding="utf-8") as f:
        json.dump(vocab, f, separators=(",", ":"))

    # 4. Export user_histories as gzipped JSON
    uh_json = {str(k): v for k, v in user_histories.items()}
    with gzip.open(PROC_DIR / "user_histories.json.gz", "wt", encoding="utf-8") as f:
        json.dump(uh_json, f, separators=(",", ":"))

    for fn in ["catalog.json.gz", "tfidf_csr.npz", "tfidf_vocab.json.gz", "user_histories.json.gz", "cf_model.npz"]:
        p = PROC_DIR / fn
        print(f"  {fn}: {p.stat().st_size / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
