"""Shared settings. Everything can be overridden from .env or the environment."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PDF_DIR = Path(os.getenv("PDF_DIR", ROOT / "pdfs"))
DB_DIR = Path(os.getenv("DB_DIR", ROOT / "chroma_db"))
COLLECTION = "pdf_chunks"

# Small (33M params, 384-dim), CPU-friendly retrieval model. Noticeably better than
# all-MiniLM-L6-v2 on acronyms like "SBERT". Changing it requires re-running ingest.py.
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
# The exact version of the default model, so that an update on Hugging Face can't change the
# results. Another model uses its latest version unless EMBED_REVISION / RERANK_REVISION is set.
EMBED_REVISION = os.getenv("EMBED_REVISION") or (
    "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a" if EMBED_MODEL == "BAAI/bge-small-en-v1.5" else None
)
# bge models expect this instruction in front of queries (not in front of passages).
QUERY_PREFIX = os.getenv("QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")

# Limits for PDFs added in the web UI (ingest.py has none). The size is also set in
# .streamlit/config.toml, where it stops the browser from sending more.
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", 20))
MAX_UPLOAD_PAGES = int(os.getenv("MAX_UPLOAD_PAGES", 300))
MAX_UPLOAD_CHUNKS = int(os.getenv("MAX_UPLOAD_CHUNKS", 3000))
READ_TIMEOUT = int(os.getenv("READ_TIMEOUT", 120))  # seconds for reading one PDF
DRAW_TIMEOUT = int(os.getenv("DRAW_TIMEOUT", 20))  # seconds for drawing the page behind a citation

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))  # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))  # characters

# The models use at most this many processor cores. torch would take all of them: with 20 cores, 8 fast
# and 12 slow, a search then took longer than with 8 and over a quarter more processor time.
MODEL_THREADS = int(os.getenv("MODEL_THREADS", 8))

TOP_K = int(os.getenv("TOP_K", 5))
# How excerpts are found (compare them with `python evaluate.py --mode ...`):
#   vector  semantic search with embeddings only
#   hybrid  semantic + keyword (BM25) search, merged with reciprocal rank fusion
#   rerank  hybrid candidates re-ordered by a cross-encoder that reads the question
#           and each passage together (most accurate, ~0.3 s per question on CPU)
SEARCH_MODE = os.getenv("SEARCH_MODE", "rerank")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_REVISION = os.getenv("RERANK_REVISION") or (
    "233902d25c440f23af6f7d6e94d2946bac0bee0a" if RERANK_MODEL == "cross-encoder/ms-marco-MiniLM-L-6-v2" else None
)
# When even the best excerpt looks like nonsense, the question is held back: the answer is "I don't
# know" without asking the LLM, and the user can ask it anyway (rag.answer.ask). English questions
# in rerank mode need this reranker score. It is a point below the lowest one an answerable question
# had when it was chosen (docs/plans/2026-12-22-refuse-and-upload.md) and belongs to the default
# reranker; another one doesn't get a limit unless you set MIN_RERANK_SCORE.
_rerank_limit = os.getenv("MIN_RERANK_SCORE") or ("-9.3" if RERANK_MODEL == "cross-encoder/ms-marco-MiniLM-L-6-v2" else "")
MIN_RERANK_SCORE = float(_rerank_limit) if _rerank_limit else None
# All other questions need this cosine similarity, a much weaker sign.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", 0.5))

NOT_FOUND = "I don't know based on the provided documents."
