import json, os, re
from pathlib import Path

import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

DATA = Path(__file__).resolve().parent.parent / "data"
HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_URL = ("https://router.huggingface.co/hf-inference/models/"
          "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/pipeline/feature-extraction")
MIN_VECTOR_SCORE = 0.3
NO_ANSWER = "مفيش خبر في أخبار الجامعة بيجاوب على السؤال ده."

with open(DATA / "all_full_news.json", encoding="utf-8") as f:
    news = json.load(f)
for r in news:
    for k in ("Title", "Summary", "Full_Text", "Date"):
        r[k] = str(r.get(k) or "")
    r["Date"] = r["Date"][:10]


def chunk_text(text, size=100, overlap=20):
    words = text.split()
    if not words:
        return []
    out, start = [], 0
    while True:
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return out


chunks = []
for r in news:
    for i, piece in enumerate(chunk_text(r["Title"] + ". " + r["Full_Text"])):
        chunks.append({"ID": r["ID"], "University": r["University"],
                       "University_Type": r["University_Type"], "Title": r["Title"],
                       "Date": r["Date"], "Link": r["Link"], "Text": piece})

embeddings = np.load(DATA / "chunk_embeddings.npy")
assert len(embeddings) == len(chunks), "embeddings do not match data"
news_by_id = {r["ID"]: r for r in news}

_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")


def tok(text):
    text = re.sub(r"[\u064B-\u0652\u0640]", "", str(text))
    text = re.sub(r"[إأآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    out = []
    for w in re.findall(r"\w+", text.lower()):
        for p in _PREFIXES:
            if w.startswith(p) and len(w) - len(p) >= 3:
                w = w[len(p):]
                break
        out.append(w)
    return out


bm25 = BM25Okapi([tok(c["Text"]) for c in chunks])


def embed(query):
    try:
        r = requests.post(HF_URL, headers={"Authorization": f"Bearer {HF_TOKEN}"},
                          json={"inputs": [query]}, timeout=20)
        r.raise_for_status()
        v = np.array(r.json()[0], dtype="float32")
        if v.ndim == 2:
            v = v.mean(axis=0)
        return v / np.linalg.norm(v)
    except Exception:
        return None


def hybrid(query, top_k=3, pool=100, k_rrf=60):
    q = embed(query)
    kw = bm25.get_scores(tok(query))
    fused = np.zeros(len(chunks))
    vec_max = 0.0
    if q is not None:
        vec = embeddings @ q
        vec_max = float(vec.max())
        for r, i in enumerate(np.argsort(-vec)[:pool]):
            fused[i] += 1 / (k_rrf + r + 1)
    for r, i in enumerate(np.argsort(-kw)[:pool]):
        if kw[i] > 0:
            fused[i] += 1 / (k_rrf + r + 1)
    if vec_max < MIN_VECTOR_SCORE and kw.max() <= 0:
        return []
    results, seen = [], set()
    for i in np.argsort(-fused):
        if fused[i] <= 0:
            break
        c = chunks[i]
        if c["ID"] in seen:
            continue
        seen.add(c["ID"])
        results.append({"id": c["ID"], "title": c["Title"], "university": c["University"],
                        "university_type": c["University_Type"], "date": c["Date"],
                        "link": c["Link"], "score": round(float(fused[i]), 4)})
        if len(results) == top_k:
            break
    return results


def lead(text, limit=350):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


app = FastAPI(title="SVU & SVNU News Search")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)


@app.get("/")
def root():
    return {"status": "ok", "endpoint": "POST /ask"}


@app.post("/ask")
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is empty")
    results = hybrid(question)
    if not results:
        return {"question": question, "answer": NO_ANSWER, "found": False, "sources": []}
    top = results[0]
    body = news_by_id[top["id"]]["Full_Text"]
    if body.startswith(top["title"]):
        body = body[len(top["title"]):].lstrip(" .")
    return {"question": question,
            "answer": f"{top['title']} ({top['date']}). {lead(body)}",
            "found": True, "sources": results}
