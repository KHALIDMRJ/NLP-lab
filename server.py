"""
NLP Lab — Automatic Text Summarization
SIIA S6 | Pr. H. El Hamdaoui | 2024-2025

FastAPI backend exposing:
  POST /collect    — fetch + scrape articles from NewsAPI
  POST /preprocess — full NLP cleaning pipeline
  POST /summarize  — TF-IDF / spaCy / BART + ROUGE evaluation
  GET  /health     — liveness probe

Run:
  uvicorn server:app --reload --port 8000
"""

from __future__ import annotations

import os
import re
import time
import logging
from collections import Counter
from typing import List, Optional

import numpy as np
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# File extraction
import io
import pdfplumber
from docx import Document as DocxDocument

# ── NLP libs ────────────────────────────────────────────────
import nltk
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from rouge_score import rouge_scorer

# ────────────────────────────────────────────────────────────
# Setup
# ────────────────────────────────────────────────────────────
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("nlp-lab")

NEWSAPI_KEY = os.getenv("3b6211060a3045a98173ba278fbc6e21", "").strip()
if NEWSAPI_KEY in ("", "3b6211060a3045a98173ba278fbc6e21"):
    NEWSAPI_KEY = None
    log.warning("NEWSAPI_KEY not set — falling back to mock data on /collect.")

# Ensure NLTK data is available (one-time download)
for pkg in ("punkt", "punkt_tab", "stopwords"):
    try:
        nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
    except LookupError:
        try:
            nltk.download(pkg, quiet=True)
        except Exception as e:
            log.warning(f"NLTK download {pkg} failed: {e}")

from nltk.tokenize import word_tokenize       # noqa: E402
from nltk.corpus import stopwords             # noqa: E402

try:
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = set()

# spaCy model — load once
try:
    NLP = spacy.load("en_core_web_sm")
except OSError:
    log.warning("spaCy model en_core_web_sm not found — using blank pipeline.")
    NLP = spacy.blank("en")
    if "sentencizer" not in NLP.pipe_names:
        NLP.add_pipe("sentencizer")

# ROUGE scorer
ROUGE = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

# Lazy BART pipeline (loaded on first /summarize call)
_BART = None
def get_bart():
    global _BART
    if _BART is None:
        try:
            from transformers import pipeline
            log.info("Loading BART model facebook/bart-large-cnn …")
            _BART = pipeline(
                "summarization",
                model="sshleifer/distilbart-cnn-12-6",  # smaller for CPU
                device=-1,
            )
            log.info("BART model ready.")
        except Exception as e:
            log.error(f"BART load failed: {e} — using fallback summarizer.")
            _BART = "FALLBACK"
    return _BART

# ────────────────────────────────────────────────────────────
# FastAPI app
# ────────────────────────────────────────────────────────────
app = FastAPI(title="NLP Lab API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ────────────────────────────────────────────────────────────
# Request models
# ────────────────────────────────────────────────────────────
class CollectReq(BaseModel):
    topic: str
    count: int = 10

class PreprocessReq(BaseModel):
    texts: List[str]

class SummarizeReq(BaseModel):
    texts: List[str]
    titles: Optional[List[str]] = None
    n: int = 3

# ────────────────────────────────────────────────────────────
# Step 1 — Data Collection
# ────────────────────────────────────────────────────────────
def scrape_full_text(url: str) -> str:
    """Extract paragraphs from a URL using BeautifulSoup."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(r.text, "html.parser")
        return " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))
    except Exception as e:
        log.warning(f"scrape failed for {url}: {e}")
        return ""

def collect_articles(topic: str, count: int) -> list:
    """Use NewsAPI to find articles, scrape full text with BeautifulSoup."""
    if not NEWSAPI_KEY:
        return mock_articles(topic, min(count, 5))
    try:
        from newsapi import NewsApiClient
        api = NewsApiClient(api_key=NEWSAPI_KEY)
        response = api.get_everything(
            q=topic, language="en", sort_by="relevancy", page_size=min(count, 30)
        )
    except Exception as e:
        log.error(f"NewsAPI call failed: {e}")
        return mock_articles(topic, min(count, 5))

    articles = []
    for item in response.get("articles", []):
        url = item.get("url", "")
        text = scrape_full_text(url) if url else ""
        # fallback to description+content if scrape too short
        if len(text.split()) < 100:
            text = " ".join(filter(None, [item.get("description", ""), item.get("content", "")]))
        if len(text.split()) >= 50:
            articles.append({
                "title": item.get("title", "Untitled"),
                "text": text,
                "source": (item.get("source") or {}).get("name", "Unknown"),
                "word_count": len(text.split()),
                "url": url,
            })
        time.sleep(0.2)
        if len(articles) >= count:
            break

    if not articles:
        log.warning("NewsAPI returned no usable articles — using mock data.")
        return mock_articles(topic, min(count, 5))
    return articles

def mock_articles(topic: str, n: int = 5) -> list:
    """Realistic placeholder articles when NEWSAPI_KEY is missing."""
    pool = [
        {
            "source": "Reuters",
            "title": f"Major Breakthrough Reshapes {topic} Industry Worldwide",
            "text": (
                f"A significant development in {topic.lower()} was announced today, marking a pivotal moment for the sector. "
                f"Industry leaders confirmed that the new approach could redefine how organizations work with {topic.lower()} data. "
                "Analysts said the change comes after years of research and collaboration between universities and the private sector. "
                f"Early adopters of the technology have reported gains of up to thirty percent in efficiency. "
                "The chief executive of one of the largest companies said it represents a generational shift in the field. "
                "Governments are now reviewing regulations to keep up with the pace of innovation. "
                "Smaller firms are exploring partnerships to access the new tools. "
                f"Researchers expect the impact on {topic.lower()} to extend well into the next decade. "
                "Several pilot programs have already shown promising early results. "
                "Universities are updating their curricula to prepare students for the new landscape."
            ),
        },
        {
            "source": "BBC News",
            "title": f"How {topic} Is Changing the Way We Live and Work",
            "text": (
                f"From classrooms to boardrooms, {topic.lower()} has become a daily presence in modern life. "
                f"Experts describe how {topic.lower()} tools are being integrated into routine workflows across continents. "
                "Surveys show that public awareness has grown sharply over the past two years. "
                "However, concerns about transparency and ethics remain at the forefront of debate. "
                f"Regulators in Europe and Asia have issued new guidance on responsible {topic.lower()} use. "
                "Several large employers have launched training initiatives for their staff. "
                "Critics argue that the pace of change may outstrip society's ability to adapt. "
                "Supporters counter that the benefits far outweigh the risks if managed correctly. "
                "Surveys reveal a generational divide in how people perceive the technology. "
                "Researchers will continue tracking long-term outcomes for the next several years."
            ),
        },
        {
            "source": "The Guardian",
            "title": f"Top Researchers Publish Landmark Study on {topic}",
            "text": (
                f"A landmark study published this week shines new light on {topic.lower()}. "
                "The research, conducted over five years, draws on data from more than fifty countries. "
                f"Findings suggest that {topic.lower()} outcomes are improving in regions that invested early in education. "
                "However, inequalities remain stark between developed and developing economies. "
                "The authors call on policymakers to prioritize long-term investment over short-term wins. "
                "The peer-reviewed paper has already been cited by major international organizations. "
                "Independent experts described the methodology as both rigorous and transparent. "
                f"Future work will explore how {topic.lower()} interacts with climate and demographic shifts. "
                "Universities have praised the collaborative nature of the project. "
                "The dataset will be made publicly available for further analysis."
            ),
        },
        {
            "source": "Bloomberg",
            "title": f"Markets React to Latest {topic} Sector Announcement",
            "text": (
                f"Global markets responded sharply to the latest {topic.lower()} sector announcement. "
                "Shares of leading companies rose by an average of four percent in early trading. "
                "Analysts cited renewed investor confidence and strong forward guidance from major firms. "
                "Bond markets also showed unusual movement, with yields adjusting in response. "
                f"Hedge funds have been quietly accumulating positions in {topic.lower()} related assets for months. "
                "Retail investors are now joining the trend at an accelerating pace. "
                "Central banks are reportedly monitoring the situation closely. "
                "Currency markets remained relatively stable despite the equity surge. "
                "Some commentators warned that valuations may be running ahead of fundamentals. "
                "Earnings season next quarter will provide further clarity on the outlook."
            ),
        },
        {
            "source": "Associated Press",
            "title": f"Community Programs Highlight Local Impact of {topic}",
            "text": (
                f"Community-led programs around the country are showcasing the local impact of {topic.lower()}. "
                "Volunteers have organized workshops, fairs, and informational sessions in dozens of cities. "
                f"Organizers say the goal is to make {topic.lower()} accessible to everyone regardless of background. "
                "Local schools have partnered with non-profits to bring the message to younger audiences. "
                "Participants describe the events as both educational and inspiring. "
                "Several municipalities have committed funds to expand these grassroots initiatives. "
                "Mentorship is at the heart of the effort, pairing experienced practitioners with newcomers. "
                "Long-term studies will measure how these programs influence career choices. "
                "Successful pilots are now being replicated in other regions. "
                "The federal government has signaled interest in supporting the model nationally."
            ),
        },
    ]
    chosen = pool[: max(1, min(n, len(pool)))]
    return [
        {
            **c,
            "title": c["title"],
            "word_count": len(c["text"].split()),
            "url": f"https://example.com/mock/{topic.lower()}-{i+1}",
        }
        for i, c in enumerate(chosen)
    ]

@app.post("/collect")
def collect(req: CollectReq):
    try:
        articles = collect_articles(req.topic, req.count)
        return {"topic": req.topic, "total": len(articles), "articles": articles}
    except Exception as e:
        log.exception("collect failed")
        return {"error": str(e), "topic": req.topic, "total": 0, "articles": []}

# ────────────────────────────────────────────────────────────
# Step 1b — File Upload (PDF / DOCX / TXT)
# ────────────────────────────────────────────────────────────
def _extract_pdf(data: bytes) -> tuple[str, int]:
    text_chunks: list[str] = []
    pages_count = 0
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        pages_count = len(pdf.pages)
        for page in pdf.pages:
            try:
                t = page.extract_text() or ""
            except Exception as e:
                log.warning(f"pdf page extract failed: {e}")
                t = ""
            if t:
                text_chunks.append(t)
    return ("\n".join(text_chunks).strip(), pages_count)


def _extract_docx(data: bytes) -> tuple[str, int]:
    doc = DocxDocument(io.BytesIO(data))
    paragraphs = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
    full = "\n".join(paragraphs).strip()
    # rough page estimate: ~400 words per page
    word_count = len(full.split())
    pages = max(1, round(word_count / 400))
    return (full, pages)


def _extract_txt(data: bytes) -> tuple[str, int]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="ignore")
    text = text.strip()
    word_count = len(text.split())
    pages = max(1, round(word_count / 400))
    return (text, pages)


@app.post("/upload-file")
async def upload_file(file: UploadFile = File(...)):
    """
    Accept a PDF, DOCX, or TXT file and extract its text.
    Returns the same shape as /collect so the rest of the pipeline
    works identically downstream.
    """
    try:
        filename = file.filename or "document"
        # detect type from extension
        lower = filename.lower()
        if lower.endswith(".pdf"):
            ftype = "PDF"
        elif lower.endswith(".docx"):
            ftype = "DOCX"
        elif lower.endswith(".txt"):
            ftype = "TXT"
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Please upload PDF, DOCX, or TXT.",
            )

        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Empty file.")

        if ftype == "PDF":
            text, pages = _extract_pdf(data)
        elif ftype == "DOCX":
            text, pages = _extract_docx(data)
        else:
            text, pages = _extract_txt(data)

        text = (text or "").strip()
        if not text:
            raise HTTPException(
                status_code=422,
                detail="Could not extract any text from the file.",
            )

        # title = filename without extension
        title = re.sub(r"\.(pdf|docx|txt)$", "", filename, flags=re.IGNORECASE) or "Document"
        word_count = len(text.split())

        article = {
            "title": title,
            "text": text,
            "source": ftype,
            "word_count": word_count,
            "pages": pages,
            "url": "",
        }

        # Mirror /collect response so the frontend pipeline works unchanged
        return {
            "topic": title,
            "total": 1,
            "title": title,
            "text": text,
            "source": ftype,
            "word_count": word_count,
            "pages": pages,
            "articles": [article],
        }
    except HTTPException:
        raise
    except Exception as e:
        log.exception("upload-file failed")
        return {"error": str(e), "total": 0, "articles": []}

# ────────────────────────────────────────────────────────────
# Step 2 — Preprocessing
# ────────────────────────────────────────────────────────────
def preprocess(text: str) -> list:
    """Full NLP preprocessing → list of lemma tokens."""
    text = (text or "").lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    try:
        doc = NLP(" ".join(tokens))
        tokens = [tok.lemma_ for tok in doc if not tok.is_punct and tok.lemma_.strip()]
    except Exception:
        pass
    return tokens

@app.post("/preprocess")
def preprocess_route(req: PreprocessReq):
    try:
        texts = req.texts or []
        if not texts:
            return {"error": "No texts provided"}

        tokens_per_doc = [preprocess(t) for t in texts]

        orig_lengths = [max(1, len(t.split())) for t in texts]
        proc_lengths = [len(tk) for tk in tokens_per_doc]

        reductions = [
            100.0 * (1 - p / o) for o, p in zip(orig_lengths, proc_lengths)
        ]
        avg_reduction = float(np.mean(reductions)) if reductions else 0.0
        avg_tokens = float(np.mean(proc_lengths)) if proc_lengths else 0.0

        # vocabulary
        flat = [w for doc in tokens_per_doc for w in doc]
        vocab_size = len(set(flat))

        counter = Counter(flat)
        top_words = counter.most_common(20)

        sample_original = (texts[0] or "")[:300]
        sample_preprocessed = " ".join((tokens_per_doc[0] or [])[:50])

        return {
            "tokens_per_doc": [len(t) for t in tokens_per_doc],
            "top_words": top_words,
            "avg_tokens": avg_tokens,
            "avg_reduction_pct": avg_reduction,
            "vocab_size": vocab_size,
            "sample_original": sample_original,
            "sample_preprocessed": sample_preprocessed,
        }
    except Exception as e:
        log.exception("preprocess failed")
        return {"error": str(e)}

# ────────────────────────────────────────────────────────────
# Summarization algorithms
# ────────────────────────────────────────────────────────────
def split_sentences(text: str) -> list:
    """Use spaCy if available; otherwise naive split."""
    text = text or ""
    try:
        doc = NLP(text)
        sents = [s.text.strip() for s in doc.sents if s.text.strip()]
        if sents:
            return sents
    except Exception:
        pass
    return [s.strip() for s in re.split(r"(?<=[\.\?!])\s+", text) if s.strip()]

def summarize_tfidf(text: str, n: int = 3) -> str:
    sentences = [s.strip() for s in text.split(".") if len(s.strip().split()) > 10]
    if len(sentences) < 2:
        return text.strip()
    try:
        tfidf = TfidfVectorizer()
        matrix = tfidf.fit_transform(sentences)
        scores = matrix.sum(axis=1).A1
        top_n = scores.argsort()[::-1][:n]
        selected = sorted(top_n)
        return ". ".join(sentences[i] for i in selected) + "."
    except Exception:
        return ". ".join(sentences[:n]) + "."

def score_sentence(sentence: str) -> int:
    doc = NLP(sentence)
    score = 0
    if any(t.dep_ in ("nsubj", "nsubjpass") for t in doc):
        score += 2
    if any(t.dep_ in ("obj", "dobj") for t in doc):
        score += 2
    if any(t.dep_ == "ROOT" for t in doc):
        score += 1
    score += sum(1 for t in doc if t.pos_ == "NOUN")
    return score

def summarize_spacy(text: str, n: int = 3) -> str:
    try:
        doc = NLP(text)
        sentences = [
            (str(s), score_sentence(str(s)))
            for s in doc.sents
            if len(str(s).split()) > 10
        ]
        if not sentences:
            return text.strip()
        ranked = sorted(sentences, key=lambda x: x[1], reverse=True)[:n]
        selected = {s for s, _ in ranked}
        in_order = [s for s, _ in sentences if s in selected]
        return ". ".join(s.strip() for s in in_order[:n]) + "."
    except Exception:
        sents = split_sentences(text)
        return ". ".join(sents[:n]) + "."

def summarize_bart(text: str, max_length: int = 130, min_length: int = 30) -> str:
    bart = get_bart()
    if bart == "FALLBACK" or bart is None:
        # graceful fallback: first n sentences trimmed
        sents = split_sentences(text)
        return " ".join(sents[:3])
    try:
        chunk = (text or "")[:3000]
        if len(chunk.split()) < min_length:
            return chunk
        result = bart(
            chunk,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True,
        )
        return result[0]["summary_text"]
    except Exception as e:
        log.warning(f"BART summary failed: {e}")
        sents = split_sentences(text)
        return " ".join(sents[:3])

# ────────────────────────────────────────────────────────────
# Step 5 — Evaluation
# ────────────────────────────────────────────────────────────
def rouge_dict(reference: str, hypothesis: str) -> dict:
    if not reference.strip() or not hypothesis.strip():
        return {"r1": 0.0, "r2": 0.0, "rL": 0.0}
    s = ROUGE.score(reference, hypothesis)
    return {
        "r1": float(s["rouge1"].fmeasure),
        "r2": float(s["rouge2"].fmeasure),
        "rL": float(s["rougeL"].fmeasure),
    }

@app.post("/summarize")
def summarize_route(req: SummarizeReq):
    try:
        texts = req.texts or []
        titles = req.titles or [f"Article {i+1}" for i in range(len(texts))]
        if not texts:
            return {"error": "No texts provided"}
        n = max(1, min(int(req.n or 3), 8))

        results = []
        accum = {
            "tfidf": {"r1": [], "r2": [], "rL": [], "comp": []},
            "spacy": {"r1": [], "r2": [], "rL": [], "comp": []},
            "bart":  {"r1": [], "r2": [], "rL": [], "comp": []},
        }

        for text, title in zip(texts, titles):
            text = text or ""
            orig_words = max(1, len(text.split()))

            sum_t = summarize_tfidf(text, n=n)
            sum_s = summarize_spacy(text, n=n)
            sum_b = summarize_bart(text)

            w_t = len(sum_t.split())
            w_s = len(sum_s.split())
            w_b = len(sum_b.split())

            comp_t = round(100.0 * w_t / orig_words, 1)
            comp_s = round(100.0 * w_s / orig_words, 1)
            comp_b = round(100.0 * w_b / orig_words, 1)

            reference = ". ".join(text.split(".")[:3])

            r_t = rouge_dict(reference, sum_t)
            r_s = rouge_dict(reference, sum_s)
            r_b = rouge_dict(reference, sum_b)

            results.append({
                "title": title,
                "original_words": orig_words,
                "summary_tfidf": sum_t,
                "words_tfidf": w_t,
                "comp_tfidf": comp_t,
                "summary_spacy": sum_s,
                "words_spacy": w_s,
                "comp_spacy": comp_s,
                "summary_bart": sum_b,
                "words_bart": w_b,
                "comp_bart": comp_b,
                "rouge_tfidf": r_t,
                "rouge_spacy": r_s,
                "rouge_bart": r_b,
            })

            for metric in ("r1", "r2", "rL"):
                accum["tfidf"][metric].append(r_t[metric])
                accum["spacy"][metric].append(r_s[metric])
                accum["bart"][metric].append(r_b[metric])
            accum["tfidf"]["comp"].append(comp_t)
            accum["spacy"]["comp"].append(comp_s)
            accum["bart"]["comp"].append(comp_b)

        def avg(xs): return float(np.mean(xs)) if xs else 0.0

        averages = {
            algo: {
                "r1": avg(accum[algo]["r1"]),
                "r2": avg(accum[algo]["r2"]),
                "rL": avg(accum[algo]["rL"]),
                "compression": avg(accum[algo]["comp"]),
            }
            for algo in ("tfidf", "spacy", "bart")
        }

        winner = max(("tfidf", "spacy", "bart"), key=lambda k: averages[k]["r1"])

        return {
            "results": results,
            "averages": averages,
            "winner": winner,
            "total_articles": len(results),
        }
    except Exception as e:
        log.exception("summarize failed")
        return {"error": str(e)}

# ────────────────────────────────────────────────────────────
# Health
# ────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "message": "NLP Lab API running"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
@app.get("/")
def home():
    return {
        "status": "running",
        "message": "Final Project Summarizer AI API",
        "docs": "http://127.0.0.1:8000/docs"
    }