import json, re
from pathlib import Path
from typing import Literal, Optional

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


UNI_CODE = {"gov": "حكومية", "ahli": "أهلية"}
UNI_NAME = {"حكومية": "جامعة جنوب الوادي (حكومية)", "أهلية": "جامعة جنوب الوادي الأهلية"}


def clean_date(d):
    d = (d or "").strip()
    return d if re.match(r"\d{4}-\d{2}-\d{2}", d) else None


def clean_summary(r):
    text = r["Summary"] or r["Full_Text"]
    text = re.sub(r"^\s*عنوان الخبر:.*?\n", "", text)
    text = re.sub(r"^\s*ملخص الخبر:\s*", "", text)
    return " ".join(text.split())


def search(query, top_k=3, university=None):
    q_terms = list(dict.fromkeys(tok(query)))
    if not q_terms:
        return []
    scores = bm25.get_scores(q_terms)
    wanted = UNI_CODE.get(university)
    results, seen = [], set()
    for i in np.argsort(-scores):
        if scores[i] <= 0:
            break
        c = chunks[i]
        if c["ID"] in seen or (wanted and c["University_Type"] != wanted):
            continue
        # the news must contain at least half of the question's words
        if len(set(q_terms) & doc_sets[i]) / len(q_terms) < 0.5:
            continue
        seen.add(c["ID"])
        r = news_by_id[c["ID"]]
        results.append({
            "rank": len(results) + 1,
            "id": c["ID"],
            "title": c["Title"],
            "university": "gov" if c["University_Type"] == "حكومية" else "ahli",
            "university_name": UNI_NAME[c["University_Type"]],
            "university_type": c["University_Type"],
            "date": clean_date(c["Date"]),
            "summary": clean_summary(r),
            "link": c["Link"],
            "score": round(float(scores[i]), 4),
        })
        if len(results) == top_k:
            break
    return results


def format_answer(r):
    lines = [r["title"], f"الجامعة: {r['university_name']}"]
    if r["date"]:
        lines.append(f"التاريخ: {r['date']}")
    lines += ["", r["summary"], "", f"الرابط: {r['link']}"]
    return "\n".join(lines)


def format_context(results):
    blocks = []
    for r in results:
        head = f"[{r['rank']}] {r['title']} - {r['university_name']}"
        if r["date"]:
            head += f" - {r['date']}"
        blocks.append(f"{head}\n{r['summary']}\nالرابط: {r['link']}")
    return "\n\n".join(blocks)


# ---------- API ----------
app = FastAPI(title="SVU & SVNU News Search")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    university: Optional[Literal["gov", "ahli"]] = None   # optional filter
    top_k: int = Field(3, ge=1, le=10)


@app.get("/")
def root():
    return {
        "status": "ok",
        "what": "News search for South Valley University, Qena (public SVU and private SVNU). "
                "POST a question, get the closest news items.",
        "use": {"method": "POST", "path": "/ask",
                "body": {"question": "مبادرة التبرع بالدم",
                         "university": "gov or ahli (optional)", "top_k": "1-10 (optional, default 3)"},
                "returns": {"found": "true/false", "answer": "the best news item, formatted",
                            "results": "list of news items (title, university, date, summary, link, score)",
                            "context": "the same results as plain text, for a caller that writes its own answer"}},
        "health": "GET /health",
    }


@app.get("/health")
def health():
    return {"status": "ok", "news": len(news), "chunks": len(chunks)}


@app.post("/ask")
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is empty")
    results = search(question, req.top_k, req.university)
    if not results:
        return {"question": question, "found": False, "count": 0, "answer": NO_ANSWER,
                "results": [], "context": "", "sources": []}
    return {
        "question": question,
        "found": True,
        "count": len(results),
        "answer": format_answer(results[0]),
        "results": results,
        "context": format_context(results),
        # kept for older callers
        "sources": [{k: r[k] for k in ("id", "title", "university_type", "date", "link", "score")}
                    for r in results],
    }
