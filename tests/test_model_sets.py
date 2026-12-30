"""MODELS: the settings that belong together change together. No model needed."""

import contextlib
import importlib
import json

import pytest
from conftest import fake_embed, make_pdf

import evaluate
import rag.ingest
import rag.library
import rag.store
from rag import config
from rag.answer import reason_to_hold_back
from rag.pdf import fingerprint
from rag.store import Hit

SETTINGS = ("MODELS", "DB_DIR", "EMBED_MODEL", "EMBED_REVISION", "QUERY_PREFIX", "PASSAGE_PREFIX",
            "RERANK_MODEL", "RERANK_REVISION", "MIN_RERANK_SCORE", "MIN_SIMILARITY")


@pytest.fixture
def settings(monkeypatch):
    """The settings for an environment in which only the given variables are set."""

    def load(**env):
        for name in SETTINGS:
            monkeypatch.setenv(name, env[name]) if name in env else monkeypatch.delenv(name, raising=False)
        return importlib.reload(config)

    yield load
    monkeypatch.undo()
    importlib.reload(config)


def test_nothing_changes_for_those_who_set_nothing(settings):
    for env in ({}, {"MODELS": ""}, {"MODELS": "english"}):
        c = settings(**env)
        assert (c.EMBED_MODEL, c.RERANK_MODEL) == ("BAAI/bge-small-en-v1.5", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        assert (c.EMBED_MODEL, c.EMBED_REVISION) in rag.store.DIRECT and (c.RERANK_MODEL, c.RERANK_REVISION) in rag.store.DIRECT
        assert (c.PASSAGE_PREFIX, c.MIN_RERANK_SCORE, c.MIN_SIMILARITY, c.DB_DIR.name) == ("", -9.3, 0.5, "chroma_db")


def test_the_multilingual_set_is_pinned_and_has_its_own_index(settings):
    default = settings().DB_DIR
    c = settings(MODELS="multilingual")
    assert "multilingual" in c.EMBED_MODEL and len(c.EMBED_REVISION) == len(c.RERANK_REVISION) == 40
    assert (c.QUERY_PREFIX, c.PASSAGE_PREFIX) == ("query: ", "passage: ")
    # Vectors of both sets have 384 numbers: in one index they would be compared without an error.
    assert c.DB_DIR != default
    assert settings(MODELS="multilingual", DB_DIR="elsewhere").DB_DIR.name == "elsewhere"


def test_an_unknown_set_is_an_error(settings):
    with pytest.raises(SystemExit, match="Unknown MODELS='czech'; use english or multilingual"):
        settings(MODELS="czech")


def test_a_model_of_ones_own_gets_neither_the_revision_nor_the_limit_of_the_set(settings):
    c = settings(EMBED_MODEL="own/embedder", RERANK_MODEL="own/reranker")
    assert (c.EMBED_REVISION, c.RERANK_REVISION, c.MIN_RERANK_SCORE) == (None, None, None)


def test_multilingual_models_hold_no_question_back_unless_a_limit_is_set(settings):
    useless = [Hit("text", "a.pdf", 1, similarity=0.7, relevance=-8.4)]
    settings(MODELS="multilingual")
    assert reason_to_hold_back("What is residual risk?", useless) is None
    assert reason_to_hold_back("Co je zbytkové riziko?", useless) is None
    settings(MODELS="multilingual", MIN_SIMILARITY="0.76")
    assert "similarity" in reason_to_hold_back("Co je zbytkové riziko?", useless)


def test_passages_get_their_prefix_on_both_ways_into_the_index(library, monkeypatch):
    embedded = []
    for module in (rag.library, rag.ingest):
        monkeypatch.setattr(module, "embed", lambda texts: embedded.extend(texts) or fake_embed(texts))
    monkeypatch.setattr(config, "PASSAGE_PREFIX", "passage: ")
    pdf = make_pdf("The club was founded in 1987 by nine people who liked cycling.")
    library.add_pdf("a.pdf", pdf)
    (config.PDF_DIR / "b.pdf").write_bytes(pdf)
    rag.ingest.ingest(config.PDF_DIR)
    assert embedded == ["passage: The club was founded in 1987 by nine people who liked cycling."] * 2
    # It is not part of the excerpt.
    assert all(text.startswith("The club") for text in rag.store.get_collection().get()["documents"])


def test_another_prefix_means_that_documents_are_indexed_again(monkeypatch):
    before = fingerprint(b"pdf")
    monkeypatch.setattr(config, "PASSAGE_PREFIX", "passage: ")
    assert fingerprint(b"pdf") != before


@pytest.mark.parametrize("models, finds, code, says", [
    ("multilingual", True, 0, "Language gate passed"),
    ("multilingual", False, 1, "- cs-cs: hit@k is 0.000, needs at least"),
    ("english", False, 0, "Not compared with thresholds"),
])
def test_the_language_gate(monkeypatch, capsys, models, finds, code, says):
    data = json.loads(evaluate.LANGUAGES.read_text(encoding="utf-8"))
    pages = {q[lang]: q["answers"][0] for q in data["answerable"] for lang in ("en", "cs")}

    def search(question, k, mode):
        a = pages.get(question) if finds else None
        return [Hit(a["evidence"], a["file"], a["page"], 0.9) if a else Hit("text", "other.pdf", 1, 0.9)]

    monkeypatch.setattr(config, "MODELS", models)
    monkeypatch.setattr(rag.store, "search", search)
    monkeypatch.setattr(evaluate, "with_documents", lambda *pdfs: contextlib.nullcontext())
    assert evaluate.main(["--languages", "--mode", "rerank"]) == code
    out = capsys.readouterr().out
    assert says in out and f"| `rerank` | Czech | Czech | {'24/24' if finds else '0/24'}" in out
