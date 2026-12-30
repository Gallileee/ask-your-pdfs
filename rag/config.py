"""Shared settings. Everything can be overridden from .env or the environment."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# The models, and what belongs to them: exact versions, so that an update on Hugging Face can't change
# the results, what has to stand in front of the texts, and the limits for holding back a question
# (see MIN_RERANK_SCORE below).
#   english       small and fast (33M + 23M params, 220 MB), for English documents and questions
#   multilingual  questions and documents in other languages too, but slower (118M + 118M params, 940 MB)
#                 and unable to tell that a question has no answer; measured only in Czech and English
_MODEL_SETS = {
    "english": {
        "EMBED_MODEL": "BAAI/bge-small-en-v1.5",
        "EMBED_REVISION": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "QUERY_PREFIX": "Represent this sentence for searching relevant passages: ",
        "PASSAGE_PREFIX": "",
        "RERANK_MODEL": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "RERANK_REVISION": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        "MIN_RERANK_SCORE": -9.3,
        "MIN_SIMILARITY": 0.5,
        "DB_DIR": "chroma_db",
    },
    "multilingual": {
        "EMBED_MODEL": "intfloat/multilingual-e5-small",
        "EMBED_REVISION": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "QUERY_PREFIX": "query: ",
        "PASSAGE_PREFIX": "passage: ",
        "RERANK_MODEL": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "RERANK_REVISION": "1427fd652930e4ba29e8149678df786c240d8825",
        # No limits: good and useless excerpts get the same scores from these models, so every question
        # goes to the LLM (docs/plans/2026-12-30-questions-in-czech.md).
        "MIN_RERANK_SCORE": None,
        "MIN_SIMILARITY": 0,
        # A folder of its own: the vectors of the two sets have the same size, so mixing them up
        # wouldn't fail, only find nonsense.
        "DB_DIR": "chroma_db_multilingual",
    },
}
MODELS = os.getenv("MODELS") or "english"
if MODELS not in _MODEL_SETS:
    raise SystemExit(f"Unknown MODELS={MODELS!r}; use {' or '.join(_MODEL_SETS)}.")
_set = _MODEL_SETS[MODELS]

PDF_DIR = Path(os.getenv("PDF_DIR", ROOT / "pdfs"))
DB_DIR = Path(os.getenv("DB_DIR", ROOT / _set["DB_DIR"]))
COLLECTION = "pdf_chunks"

# Each model can also be replaced by another one. Changing the embedding model requires re-running ingest.py.
EMBED_MODEL = os.getenv("EMBED_MODEL", _set["EMBED_MODEL"])
# Another model uses its latest version unless EMBED_REVISION / RERANK_REVISION is set.
EMBED_REVISION = os.getenv("EMBED_REVISION") or (_set["EMBED_REVISION"] if EMBED_MODEL == _set["EMBED_MODEL"] else None)
# bge models expect an instruction in front of queries, not in front of passages; e5 models a word in front of both.
QUERY_PREFIX = os.getenv("QUERY_PREFIX", _set["QUERY_PREFIX"])
PASSAGE_PREFIX = os.getenv("PASSAGE_PREFIX", _set["PASSAGE_PREFIX"])

# Limits for PDFs added in the web UI (ingest.py has none). The size is also set in
# .streamlit/config.toml, where it stops the browser from sending more.
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", 20))
MAX_UPLOAD_PAGES = int(os.getenv("MAX_UPLOAD_PAGES", 300))
MAX_UPLOAD_CHUNKS = int(os.getenv("MAX_UPLOAD_CHUNKS", 3000))
READ_TIMEOUT = int(os.getenv("READ_TIMEOUT", 120))  # seconds for reading one PDF
DRAW_TIMEOUT = int(os.getenv("DRAW_TIMEOUT", 20))  # seconds for drawing the page behind a citation

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))  # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))  # characters

TOP_K = int(os.getenv("TOP_K", 5))
# How excerpts are found (compare them with `python evaluate.py --mode ...`):
#   vector  semantic search with embeddings only
#   hybrid  semantic + keyword (BM25) search, merged with reciprocal rank fusion
#   rerank  hybrid candidates re-ordered by a cross-encoder that reads the question
#           and each passage together (most accurate, ~0.3 s per question on CPU)
SEARCH_MODE = os.getenv("SEARCH_MODE", "rerank")
RERANK_MODEL = os.getenv("RERANK_MODEL", _set["RERANK_MODEL"])
_own_reranker = RERANK_MODEL == _set["RERANK_MODEL"]
RERANK_REVISION = os.getenv("RERANK_REVISION") or (_set["RERANK_REVISION"] if _own_reranker else None)
# When even the best excerpt looks like nonsense, the question is held back: the answer is "I don't
# know" without asking the LLM, and the user can ask it anyway (rag.answer.ask). English questions
# in rerank mode need this reranker score. It is a point below the lowest one an answerable question
# had when it was chosen (docs/plans/2026-12-22-refuse-and-upload.md) and belongs to the default
# reranker; another one doesn't get a limit unless you set MIN_RERANK_SCORE.
_rerank_limit = os.getenv("MIN_RERANK_SCORE") or (_set["MIN_RERANK_SCORE"] if _own_reranker else None)
MIN_RERANK_SCORE = None if _rerank_limit is None else float(_rerank_limit)
# All other questions need this cosine similarity, a much weaker sign.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", _set["MIN_SIMILARITY"]))

NOT_FOUND = "I don't know based on the provided documents."
