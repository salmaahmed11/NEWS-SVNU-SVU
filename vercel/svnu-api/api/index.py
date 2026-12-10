import json, re
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

DATA = Path(__file__).resolve().parent.parent / "data"
NO_ANSWER = "مفيش خبر في أخبار الجامعة بيجاوب على السؤال ده."

# ---------- load news + chunks ----------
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
    for piece in chunk_text(r["Title"] + ". " + r["Full_Text"]):
        chunks.append({"ID": r["ID"], "University": r["University"],
                       "University_Type": r["University_Type"], "Title": r["Title"],
                       "Date": r["Date"], "Link": r["Link"], "Text": piece})
news_by_id = {r["ID"]: r for r in news}

# ---------- Arabic keyword search (BM25) ----------
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
_SUFFIXES = ("ات", "ون", "ين", "ه")
STOP = set("في من على الى عن مع هل ما ماذا متى كيف اين هو هي هذا هذه ذلك التي الذي ان او كان يوم اليوم".split())


def tok(text):
    text = re.sub(r"[\u064B-\u0652\u0640]", "", str(text))
    text = re.sub(r"[إأآ]", "ا", text).replace("ى", "ي").replace("ة", "ه").lower()
    out = []
    for w in re.findall(r"\w+", text):
        if w in STOP:
            continue
        for p in _PREFIXES:
            if w.startswith(p) and len(w) - len(p) >= 2:
                w = w[len(p):]
                break
        for s in _SUFFIXES:
            if w.endswith(s) and len(w) - len(s) >= 3:
                w = w[:-len(s)]
                break
        out.append(w)
    return out


# title counted twice so title matches rank higher
doc_tokens = [tok(c["Text"]) + tok(c["Title"]) * 2 for c in chunks]
doc_sets = [set(t) for t in doc_tokens]
bm25 = BM25Okapi(doc_tokens)


def search(query, top_k=3):
    q_terms = list(dict.fromkeys(tok(query)))
    if not q_terms:
        return []
    scores = bm25.get_scores(q_terms)
    results, seen = [], set()
    for i in np.argsort(-scores):
        if scores[i] <= 0:
            break
        c = chunks[i]
        if c["ID"] in seen:
            continue
        # the news must contain at least half of the question's words
        if len(set(q_terms) & doc_sets[i]) / len(q_terms) < 0.5:
            continue
        seen.add(c["ID"])
        results.append({"id": c["ID"], "title": c["Title"], "university": c["University"],
                        "university_type": c["University_Type"], "date": c["Date"],
                        "link": c["Link"], "score": round(float(scores[i]), 4)})
        if len(results) == top_k:
            break
    return results


def lead(text, limit=350):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


# ---------- API ----------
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
    results = search(question)
    if not results:
        return {"question": question, "answer": NO_ANSWER, "found": False, "sources": []}
    top = results[0]
    body = news_by_id[top["id"]]["Full_Text"]
    if body.startswith(top["title"]):
        body = body[len(top["title"]):].lstrip(" .")
    return {"question": question,
            "answer": f"{top['title']} ({top['date']}). {lead(body)}",
            "found": True, "sources": results}
