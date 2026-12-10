# News Team: SVU & SVNU News Search

Search engine and API for **South Valley University** news, covering both the public university (SVU, حكومية) and the private university (SVNU, أهلية).

The endpoint answers questions about university news, such as student activities, exams, initiatives, events and announcements, and returns the most relevant news items with their title, date and link.

## Project structure

```
News_Team/
├── News_Project.ipynb        # full pipeline: (scraping) → chunking → embeddings → search
├── data/
│   ├── government_news.csv   # SVU news
│   └── private_news.csv      # SVNU news
├── api.py                    # FastAPI endpoint
├── requirements.txt
└── README.md
```

## Data

Both CSV files have the same columns:

| Column | Meaning |
|---|---|
| `ID` | news id (`news_0001`, `svnu_0001`, ...) |
| `University` | `SVU` or `SVNU` |
| `University_Type` | `حكومية` or `أهلية` |
| `Title`, `Summary`, `Full_Text` | news content |
| `Date` | `YYYY-MM-DD` |
| `Link` | URL of the news item |
| `Text_Source` | `full` (scraped page) or `summary` (page text was too short) |

> **Note:** the CSV files currently hold a small sample (20 news items per university). To build the full dataset, set `RUN_SCRAPING = True` in the notebook (and `TEST_MODE = False`), which rewrites both files. A full scrape takes a long time (SVU has about 7,300 news items).

## How it works

1. **Chunking:** each news item (title + full text) is split into chunks of 100 words, with 20 words shared between neighbouring chunks.
2. **Embeddings:** chunks are encoded with `paraphrase-multilingual-MiniLM-L12-v2`, which supports Arabic. They are saved to `chunk_embeddings.npy` and reused on the next run.
3. **Search modes:**
   - `vector`: semantic search by meaning (cosine similarity, minimum score 0.3)
   - `keyword`: BM25 on exact words, with Arabic normalisation (diacritics, أ/إ/آ → ا, prefix "ال" removed)
   - `hybrid` (default): vector and keyword rankings combined with Reciprocal Rank Fusion
4. Results are deduplicated so each news item appears once (its best chunk).

## Setup

```bash
pip install -r requirements.txt
```

## Run the notebook

Open `News_Project.ipynb` and run all cells. It loads the CSVs, builds the chunks and embeddings, and tests the three search modes.

On Kaggle, upload this folder as a dataset. The notebook finds `government_news.csv` under `/kaggle/input` automatically and saves the embeddings in `/kaggle/working`.

## Run the API

From inside the `News_Team` folder:

```bash
pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8001
```

Interactive docs: <http://localhost:8001/docs>

No API key or `.env` file is needed. The first start downloads the embedding model (about 470 MB) from Hugging Face, so it needs internet and takes a while. After that the embeddings are cached in `chunk_embeddings.npy` (delete it if you change the data).

### Main endpoint: `POST /ask`

Request body (JSON):

```json
{"question": "مبادرة التبرع بالدم"}
```

Response (JSON): `answer` is the closest news item (title, date and its opening paragraph, not AI-generated). `sources` lists up to 3 matching news items.

```json
{
  "question": "مبادرة التبرع بالدم",
  "answer": "308 أكياس دم حصيلة مبادرة ( اصدقاء بنك الدم ) ... (2026-04-30). أكد الدكتور أحمد عكاوي ...",
  "found": true,
  "sources": [
    {"id": "svnu_0001", "title": "...", "university": "SVNU", "university_type": "أهلية",
     "date": "2026-04-30", "link": "https://svnu.edu.eg/news/535-30042026.html", "score": 0.0328}
  ]
}
```

When nothing matches, it still returns HTTP 200:

```json
{"question": "...", "answer": "مفيش خبر في أخبار الجامعة بيجاوب على السؤال ده.", "found": false, "sources": []}
```

Errors: empty `question` returns 400, a missing or wrongly named field returns 422.

```bash
curl -X POST http://localhost:8001/ask -H "Content-Type: application/json" \
     -d '{"question": "مبادرة التبرع بالدم"}'
```

### Other endpoints

`GET /health` shows how many news items and chunks are loaded.

`POST /search` (or `GET /search?q=...`) returns a ranked list of news items instead of a single answer:

```json
{"query": "مبادرة التبرع بالدم", "top_k": 5, "mode": "hybrid", "university_type": "أهلية"}
```

| Parameter | Default | Values |
|---|---|---|
| `query` / `q` | required | any text |
| `top_k` | 5 | 1 to 20 |
| `mode` | `hybrid` | `hybrid`, `vector`, `keyword` |
| `university_type` | none (both) | `أهلية`, `حكومية` |

Scores are not comparable between modes: `vector` is a cosine similarity (about 0.3 to 0.7), `keyword` is a BM25 score, and `hybrid` is a fusion score (about 0.03).

To call the API from the internet while running on Kaggle, expose the port with a tunnel such as ngrok. The URL stops working when the session ends.
# NEWS-SVNU-SVU
