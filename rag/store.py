"""Embedding model + Chroma vector store, and top-k search over them.

Three search modes (config.SEARCH_MODE): semantic search with embeddings ("vector"),
semantic + keyword (BM25) rankings merged with reciprocal rank fusion ("hybrid"), and
the candidates of both re-ordered by a cross-encoder ("rerank", the default).
"""

import json
import math
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.errors import ChromaError
from filelock import FileLock, Timeout

from . import config


@dataclass
class Hit:
    text: str
    source: str
    page: int
    similarity: float  # cosine similarity to the question, 1.0 = identical
    relevance: float | None = None  # the reranker's score (about -11 to 11); None in the other search modes

    @property
    def citation(self) -> str:
        return f"[{self.source}, p. {self.page}]"


# ---------- the models ----------

# These run on rag.bert, which starts several times faster than sentence-transformers and gives the same results.
DIRECT = {
    ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    ("cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
}
_loading = threading.Lock()  # a question can come while warm_up is still loading


@lru_cache(maxsize=1)
def _load_embedder() -> Callable[[list[str]], list[list[float]]]:
    # Imported lazily: loading torch takes a few seconds.
    if (config.EMBED_MODEL, config.EMBED_REVISION) in DIRECT:
        from .bert import Bert

        return Bert(config.EMBED_MODEL, config.EMBED_REVISION).embed
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.EMBED_MODEL, revision=config.EMBED_REVISION)
    return _on_all_cores(lambda texts: model.encode(texts, normalize_embeddings=True, batch_size=32).tolist())


@lru_cache(maxsize=1)
def _load_reranker() -> Callable[[list[tuple[str, str]]], list[float]]:
    if (config.RERANK_MODEL, config.RERANK_REVISION) in DIRECT:
        from .bert import Bert

        return Bert(config.RERANK_MODEL, config.RERANK_REVISION).relevance
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(config.RERANK_MODEL, revision=config.RERANK_REVISION)
    return _on_all_cores(lambda pairs: model.predict(pairs).tolist())


def _on_all_cores(run: Callable) -> Callable:
    from .bert import use_all_cores

    def on_all_cores(texts: list) -> list:
        use_all_cores()
        return run(texts)

    return on_all_cores


def embed(texts: list[str]) -> list[list[float]]:
    # Normalized vectors make cosine distance well-behaved (range 0..2).
    with _loading:
        model = _load_embedder()
    return model(texts)


def relevance(question: str, texts: list[str]) -> list[float]:
    with _loading:
        model = _load_reranker()
    return model([(question, text) for text in texts])


@lru_cache(maxsize=1)  # once per process
def warm_up() -> None:
    """Get what a search needs ready in the background, so that the first question doesn't wait for it."""

    def load() -> None:
        try:
            embed(["warm up"])
            if config.SEARCH_MODE == "rerank":
                relevance("warm up", ["warm up"])
            if config.SEARCH_MODE != "vector":
                keyword_ranking("warm up", 1)
        except Exception:  # no connection for the download, for example; the question will say so
            pass

    threading.Thread(target=load, name="warm-up", daemon=True).start()


_PROCESS = uuid.uuid4().hex  # marks the changes made by this process
_open_lock = threading.Lock()
_opened: tuple | None = None  # the client, and the version of the index when it was opened


def _client():
    """Chroma keeps parts of the index in memory and doesn't notice when another process changes
    it: searches then fail or miss documents. So the index is opened again after such a change."""
    global _opened
    version = index_version()
    with _open_lock:
        if _opened is None or not (version == _opened[1] or version.startswith(_PROCESS)):
            SharedSystemClient.clear_system_cache()  # searches still running keep the old one
            _opened = chromadb.PersistentClient(path=str(config.DB_DIR)), version
        return _opened[0]


def forget() -> None:
    """After config.DB_DIR has changed: open the index again at the next use."""
    global _opened
    _opened = None
    _keyword_index.cache_clear()


def get_collection():
    return _client().get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})


def reset_collection() -> None:
    try:
        _client().delete_collection(config.COLLECTION)
    except Exception:  # collection doesn't exist yet
        pass


BATCH = 2000  # Chroma refuses more than about 5000 chunks at once


def add_chunks(chunks: list, embeddings: list[list[float]]) -> None:
    """Add all the chunks of one document. Each knows how many there are ("of"), so that a document
    whose writing was interrupted between two batches can be recognised, what it was made from, and
    the embedding model (other_model)."""
    model = _model_set()
    for i in range(0, len(chunks), BATCH):
        part = chunks[i : i + BATCH]
        get_collection().add(
            ids=[c.id for c in part],
            documents=[c.text for c in part],
            embeddings=embeddings[i : i + BATCH],
            metadatas=[
                {"source": c.source, "page": c.page, "of": len(chunks), "made_from": c.made_from, "model": model} for c in part
            ],
        )


# ---------- which model made the index ----------


def _model_set() -> str:
    """What the vectors in the index depend on, as it is recorded in every chunk."""
    return json.dumps([config.EMBED_MODEL, config.EMBED_REVISION, config.PASSAGE_PREFIX])


def _describe(recorded: str) -> str:
    model, revision, prefix = json.loads(recorded)
    details = [f"revision {revision[:7]}"] if revision else []
    details += [f"passage prefix {prefix!r}"] if prefix else []
    return f"{model} ({', '.join(details)})" if details else model


def other_model() -> str | None:
    """Why the index can't be used with the embedding model that is set, or None if it can. Vectors of
    another model often have the same size: comparing them doesn't fail, it only finds nonsense."""
    version = index_version()
    check = _made_with.__wrapped__ if version.endswith(CHANGING) else _made_with
    made_with = check(version, config.DB_DIR, _model_set())
    if made_with is None:
        return None
    return (f"The index was made with {made_with}, but the embedding model that is set is {_describe(_model_set())}. "
            "Run `python ingest.py` to index the documents again.")


@lru_cache(maxsize=1)
def _made_with(version: str, db_dir: Path, model_set: str) -> str | None:
    """The models that made the index, or None if it was only the one that is set."""
    collection = get_collection()
    chunks = collection.get(include=["metadatas"])
    recorded: set[str] = set()
    unknown: dict[str, str] = {}  # document -> one of its chunks
    for chunk_id, meta in zip(chunks["ids"], chunks["metadatas"]):
        if "model" in meta:
            recorded.add(meta["model"])
        else:
            unknown[meta["source"]] = chunk_id
    names = [_describe(r) for r in sorted(recorded)]
    # Documents indexed before the model was recorded: embed one chunk of each again and compare.
    # The same model gives the same vector (apart from rounding), another one doesn't come close.
    if unknown:
        data = collection.get(ids=list(unknown.values()), include=["documents", "embeddings"])
        vectors = embed([config.PASSAGE_PREFIX + text for text in data["documents"]])
        if any(len(old) != len(new) or sum(a * b for a, b in zip(old, new)) < 0.99
               for old, new in zip(data["embeddings"], vectors)):
            names.append("another model (an older index doesn't say which)")
    return " and ".join(names) if recorded - {model_set} or len(names) > len(recorded) else None


def index_lock(timeout: float = -1) -> FileLock:
    """Held while the index changes, so that two uploads, or an upload and ingest.py, take turns.
    The system releases it when a process dies. Raises filelock.Timeout after `timeout` seconds."""
    config.DB_DIR.mkdir(parents=True, exist_ok=True)
    return FileLock(config.DB_DIR / "index.lock", timeout=timeout)


CHANGING = "changing"


@contextmanager
def index_change():
    """Around every change of the index, with index_lock held. Other processes that use the index
    (web UI, MCP server) learn from the version that what they have in memory is out of date, and
    from the mark that a change is going on. If it stays, because the process was killed or the
    change failed, whoever uses the index next tidies up (settle)."""
    version = config.DB_DIR / "version"
    _client()  # notice a change by another process now: the version below would hide it from us
    # If this fails, for example because the disk is full, nothing has been changed yet.
    version.write_text(f"{_PROCESS} {uuid.uuid4().hex} {CHANGING}", encoding="ascii")
    yield
    try:
        version.write_text(f"{_PROCESS} {uuid.uuid4().hex}", encoding="ascii")
    except OSError:  # the change itself is done, so don't report a failure
        pass


def settle(timeout: float = 30) -> None:
    """Before reading: wait for a change that is going on, and tidy up after one that was interrupted."""
    deadline = time.monotonic() + timeout
    while index_version().endswith(CHANGING) and time.monotonic() < deadline:
        try:
            with index_lock(timeout=0.2):
                tidy_up()
                return
        except Timeout:
            pass


def tidy_up() -> None:
    """After an interrupted change: take documents that are only partly in the index out of it.
    Their files stay. The caller holds index_lock, so no change can be going on."""
    if not index_version().endswith(CHANGING):
        return
    with index_change():
        metadatas = get_collection().get(include=["metadatas"])["metadatas"]
        found = Counter(m["source"] for m in metadatas)
        expected = {m["source"]: m["of"] for m in metadatas if "of" in m}  # not in older indexes
        for source, n in expected.items():
            if found[source] != n:
                get_collection().delete(where={"source": source})


def index_version() -> str:
    try:
        return (config.DB_DIR / "version").read_text(encoding="ascii")
    except OSError:  # an index made before this file existed
        return ""


# ---------- keyword search (BM25) ----------

STOPWORDS = set(
    "a an and are as at be by does do for from has have how in is it its of on or that the this to "
    "was were what when where which who why with use uses used according".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 over a fixed list of documents (k1=1.5, b=0.75)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lengths) / max(len(docs), 1)
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(docs)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for tf, length in zip(self.tfs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
            out.append(sum(self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in terms if t in tf))
        return out


@lru_cache(maxsize=1)
def _keyword_index(version: str) -> tuple[list[str], BM25]:
    # Built from the chunks already in Chroma (a few hundred ms for thousands of chunks),
    # again only when the documents have changed.
    data = get_collection().get(include=["documents"])
    return data["ids"], BM25(data["documents"])


def keyword_ranking(question: str, n: int) -> list[str]:
    ids, bm25 = _keyword_index(index_version())
    scored = sorted(zip(bm25.scores(question), ids), reverse=True)
    return [chunk_id for score, chunk_id in scored[:n] if score > 0]


# ---------- search ----------


def _hits(ids: list[str], query_vec: list[float]) -> list[Hit]:
    """Load chunks by id, with their cosine similarity to the query, in the given order."""
    data = get_collection().get(ids=ids, include=["documents", "metadatas", "embeddings"])
    by_id = {
        i: Hit(text=doc, source=meta["source"], page=int(meta["page"]),
               similarity=float(sum(a * b for a, b in zip(vec, query_vec))))
        for i, doc, meta, vec in zip(data["ids"], data["documents"], data["metadatas"], data["embeddings"])
    }
    return [by_id[i] for i in ids if i in by_id]  # a document can be removed during a search


class EmptyIndex(SystemExit):
    pass


class OtherModel(SystemExit):
    pass


def search(question: str, k: int = config.TOP_K, mode: str | None = None) -> list[Hit]:
    if not question.strip():
        return []  # an empty query has no meaning, but it would still have "nearest" chunks
    # A change during the search can make it fail or miss documents: look again when that is done.
    for _ in range(4):
        settle()
        version = index_version()
        try:
            hits, error = _search(question, k, mode), None
        except (EmptyIndex, OtherModel, ChromaError) as e:
            hits, error = [], e
        if index_version() == version and not version.endswith(CHANGING):
            break
    if error:
        raise error
    return hits


def _search(question: str, k: int, mode: str | None) -> list[Hit]:
    collection = get_collection()
    if collection.count() == 0:
        raise EmptyIndex("The vector store is empty. Run `python ingest.py` first.")
    if problem := other_model():
        raise OtherModel(problem)
    mode = mode or config.SEARCH_MODE

    if mode not in ("vector", "hybrid", "rerank"):
        raise SystemExit(f"Unknown SEARCH_MODE={mode!r}; use vector, hybrid or rerank.")
    query_vec = embed([config.QUERY_PREFIX + question])[0]

    pool = max(k * 4, 20)  # candidates each method contributes
    res = collection.query(query_embeddings=[query_vec], n_results=min(pool, collection.count()))
    vector_ids = res["ids"][0]
    if mode == "vector":
        return _hits(vector_ids[:k], query_vec)

    keyword_ids = keyword_ranking(question, pool)
    if mode == "rerank":
        candidates = _hits(list(dict.fromkeys(vector_ids + keyword_ids)), query_vec)
        for hit, score in zip(candidates, relevance(question, [h.text for h in candidates])):
            hit.relevance = score
        return sorted(candidates, key=lambda h: h.relevance, reverse=True)[:k]

    # Reciprocal rank fusion: a chunk ranked high by either method rises to the top;
    # 60 is the usual damping constant, so no single rank dominates.
    fused: Counter[str] = Counter()
    for ranking in (vector_ids, keyword_ids):
        for rank, chunk_id in enumerate(ranking, start=1):
            fused[chunk_id] += 1 / (60 + rank)
    return _hits([chunk_id for chunk_id, _ in fused.most_common(k)], query_vec)
