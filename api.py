"""SVU / SVNU news search API (FastAPI).

Run from the News_Team folder:
    uvicorn api:app --host 0.0.0.0 --port 8001
Docs:  http://localhost:8001/docs
"""
import os
import re
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# ---------------- settings ----------------
BASE_DIR = Path(__file__).resolve().parent
_default_data = BASE_DIR / "data"
DATA_DIR = Path(os.environ.get("DATA_DIR", _default_data if (_default_data / "all_full_news.json").exists() else BASE_DIR))
OUT_DIR = Path(os.environ.get("OUT_DIR", BASE_DIR))          # where embeddings are cached
EMB_FILE = OUT_DIR / "chunk_embeddings.npy"

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE, CHUNK_OVERLAP = 100, 20
MIN_VECTOR_SCORE = 0.3


# ---------------- load news + build chunks ----------------
def load_news():
    df = pd.read_json(DATA_DIR / "all_full_news.json", convert_dates=False)
    text_cols = ["Title", "Summary", "Full_Text", "Date"]
    df[text_cols] = df[text_cols].fillna("").astype(str)
    df["Date"] = df["Date"].str[:10]
    return df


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


def build_chunks(df):
    rows = []
    for _, r in df.iterrows():
        for i, piece in enumerate(chunk_text(r["Title"] + ". " + r["Full_Text"])):
            rows.append({
                "Chunk_ID": f"{r['ID']}_c{i}", "ID": r["ID"], "University": r["University"],
                "University_Type": r["University_Type"], "Chunk_Text": piece,
                "Title": r["Title"], "Date": r["Date"], "Link": r["Link"],
            })
    return pd.DataFrame(rows)


news = load_news()
chunks = build_chunks(news)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(MODEL_NAME, device=device)
model.max_seq_length = 128

if EMB_FILE.exists() and len(np.load(EMB_FILE)) == len(chunks):
    embeddings = np.load(EMB_FILE)
else:                                   # delete chunk_embeddings.npy if you change the data
    embeddings = model.encode(chunks["Chunk_Text"].tolist(), batch_size=64,
                              normalize_embeddings=True, show_progress_bar=True)
    np.save(EMB_FILE, embeddings)

# ---------------- Arabic keyword index (BM25) ----------------
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")


def tok(text):
    text = re.sub(r"[\u064B-\u0652\u0640]", "", str(text))          # diacritics + tatweel
    text = re.sub(r"[إأآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    out = []
    for w in re.findall(r"\w+", text.lower()):
        for p in _PREFIXES:                                         # light stemming
            if w.startswith(p) and len(w) - len(p) >= 3:
                w = w[len(p):]
                break
        out.append(w)
    return out


bm25 = BM25Okapi([tok(t) for t in chunks["Chunk_Text"]])


# ---------------- search logic ----------------
def _top_news(ranked, score_of, top_k, university_type=None, min_score=None):
    results, seen = [], set()
    for i in ranked:
        score = float(score_of[i])
        if min_score is not None and score < min_score:
            break
        row = chunks.iloc[i]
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


def run_search(query, mode, top_k, university_type, pool=100, k_rrf=60, require_match=False):
    if mode == "keyword":
        s = bm25.get_scores(tok(query))
        return _top_news(np.argsort(-s), s, top_k, university_type, 1e-9)

    q = model.encode([query], normalize_embeddings=True)
    vec = (embeddings @ q.T).ravel()
    if mode == "vector":
        return _top_news(np.argsort(-vec), vec, top_k, university_type, MIN_VECTOR_SCORE)

    kw = bm25.get_scores(tok(query))                                # hybrid = vector + keyword (RRF)
    if require_match and vec.max() < MIN_VECTOR_SCORE and kw.max() <= 0:
        return []                                                   # nothing relevant at all
    fused = np.zeros(len(chunks))
    for r, i in enumerate(np.argsort(-vec)[:pool]):
        fused[i] += 1 / (k_rrf + r + 1)
    for r, i in enumerate(np.argsort(-kw)[:pool]):
        if kw[i] > 0:
            fused[i] += 1 / (k_rrf + r + 1)
    return _top_news(np.argsort(-fused), fused, top_k, university_type, 1e-9)


# ---------------- API ----------------
app = FastAPI(
    title="SVU & SVNU News Search",
    description="Answers questions about South Valley University news (public SVU and private SVNU): "
                "student activities, exams, initiatives, events and announcements. "
                "Returns the most relevant news items with title, date and link.",
    version="1.0",
)

Mode = Literal["hybrid", "vector", "keyword"]
UniType = Literal["أهلية", "حكومية"]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["مبادرة التبرع بالدم"])
    top_k: int = Field(5, ge=1, le=20)
    mode: Mode = "hybrid"
    university_type: Optional[UniType] = None


def _respond(query, mode, top_k, university_type):
    query = query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query is empty")
    results = run_search(query, mode, top_k, university_type)
    return {"query": query, "mode": mode, "count": len(results), "results": results}


NO_ANSWER = "مفيش خبر في أخبار الجامعة بيجاوب على السؤال ده."


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["مبادرة التبرع بالدم"])


news_by_id = news.drop_duplicates("ID").set_index("ID")


def _lead(text, limit=350):
    """First ~350 characters of the news text, cut at a word boundary."""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def _answer_text(top):
    """Answer = the closest news item: title, date and its opening paragraph. Not AI-generated."""
    body = news_by_id.loc[top["id"], "Full_Text"]
    if body.startswith(top["title"]):
        body = body[len(top["title"]):].lstrip(" .")
    return f"{top['title']} ({top['date']}). {_lead(body)}"


@app.post("/ask")
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is empty")
    results = run_search(question, "hybrid", 3, None, require_match=True)
    if not results:
        return {"question": question, "answer": NO_ANSWER, "found": False, "sources": []}
    sources = [{k: r[k] for k in ("id", "title", "university", "university_type", "date", "link", "score")}
               for r in results]
    return {"question": question, "answer": _answer_text(results[0]), "found": True, "sources": sources}


@app.get("/health")
def health():
    return {"status": "ok", "news": int(chunks["ID"].nunique()), "chunks": len(chunks), "device": device}


@app.post("/search")
def search_post(req: SearchRequest):
    return _respond(req.query, req.mode, req.top_k, req.university_type)


@app.get("/search")
def search_get(q: str = Query(..., min_length=1), top_k: int = Query(5, ge=1, le=20),
               mode: Mode = "hybrid", university_type: Optional[UniType] = None):
    return _respond(q, mode, top_k, university_type)
