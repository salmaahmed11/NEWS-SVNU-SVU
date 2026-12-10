"""Search engine for SVU / SVNU news (no FastAPI needed) - used by streamlit_app.py.

Same logic as api.py: chunking + multilingual embeddings + Arabic BM25 + hybrid (RRF).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent
NEWS_FILE = BASE_DIR / "all_full_news.json"
EMB_FILE = BASE_DIR / "chunk_embeddings.npy"

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE, CHUNK_OVERLAP = 100, 20
MIN_VECTOR_SCORE = 0.3
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")


def tok(text):
    text = re.sub(r"[ً-ْـ]", "", str(text))
    text = re.sub(r"[إأآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    out = []
    for w in re.findall(r"\w+", text.lower()):
        for p in _PREFIXES:
            if w.startswith(p) and len(w) - len(p) >= 3:
                w = w[len(p):]
                break
        out.append(w)
    return out


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    if not words:
        return []
    out, start = [], 0
    while True:
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start = start + size - overlap
    return out


class NewsSearchEngine:
    def __init__(self):
        import torch
        from sentence_transformers import SentenceTransformer

        df = pd.read_json(NEWS_FILE, convert_dates=False)
        cols = ["Title", "Summary", "Full_Text", "Date"]
        df[cols] = df[cols].fillna("").astype(str)
        df["Date"] = df["Date"].str[:10]
        self.news = df

        rows = []
        for _, r in df.iterrows():
            for i, piece in enumerate(chunk_text(r["Title"] + ". " + r["Full_Text"])):
                rows.append({
                    "Chunk_ID": f"{r['ID']}_c{i}", "ID": r["ID"], "University": r["University"],
                    "University_Type": r["University_Type"], "Chunk_Text": piece,
                    "Title": r["Title"], "Date": r["Date"], "Link": r["Link"],
                })
        self.chunks = pd.DataFrame(rows)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(MODEL_NAME, device=device)
        self.model.max_seq_length = 128

        emb = np.load(EMB_FILE) if EMB_FILE.exists() else None
        if emb is None or len(emb) != len(self.chunks):
            emb = self.model.encode(self.chunks["Chunk_Text"].tolist(), batch_size=64,
                                    normalize_embeddings=True)
            try:
                np.save(EMB_FILE, emb)      # the cloud disk may be read-only: ignore failures
            except OSError:
                pass
        self.embeddings = emb
        self.bm25 = BM25Okapi([tok(t) for t in self.chunks["Chunk_Text"]])
        self.news_by_id = df.drop_duplicates("ID").set_index("ID")

    # ---------- helpers ----------
    def _top_news(self, ranked, score_of, top_k, university_type=None, min_score=None):
        results, seen = [], set()
        for i in ranked:
            score = float(score_of[i])
            if min_score is not None and score < min_score:
                break
            row = self.chunks.iloc[i]
            if row["ID"] in seen:
                continue
            if university_type and row["University_Type"] != university_type:
                continue
            seen.add(row["ID"])
            results.append({
                "id": row["ID"], "title": row["Title"], "university": row["University"],
                "university_type": row["University_Type"], "date": row["Date"],
                "link": row["Link"], "score": round(score, 4), "snippet": row["Chunk_Text"][:300],
            })
            if len(results) == top_k:
                break
        return results

    def search(self, query, mode="hybrid", top_k=5, university_type=None, pool=100, k_rrf=60):
        if mode == "keyword":
            s = self.bm25.get_scores(tok(query))
            return self._top_news(np.argsort(-s), s, top_k, university_type, 1e-9)

        q = self.model.encode([query], normalize_embeddings=True)
        vec = (self.embeddings @ q.T).ravel()
        if mode == "vector":
            return self._top_news(np.argsort(-vec), vec, top_k, university_type, MIN_VECTOR_SCORE)

        kw = self.bm25.get_scores(tok(query))
        if vec.max() < MIN_VECTOR_SCORE and kw.max() <= 0:
            return []
        fused = np.zeros(len(self.chunks))
        for r, i in enumerate(np.argsort(-vec)[:pool]):
            fused[i] += 1 / (k_rrf + r + 1)
        for r, i in enumerate(np.argsort(-kw)[:pool]):
            if kw[i] > 0:
                fused[i] += 1 / (k_rrf + r + 1)
        return self._top_news(np.argsort(-fused), fused, top_k, university_type, 1e-9)

    def lead(self, news_id, title, limit=350):
        body = " ".join(str(self.news_by_id.loc[news_id, "Full_Text"]).split())
        if body.startswith(title):
            body = body[len(title):].lstrip(" .")
        return body if len(body) <= limit else body[:limit].rsplit(" ", 1)[0] + "…"
