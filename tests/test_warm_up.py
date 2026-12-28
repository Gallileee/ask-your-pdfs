"""Loading the models in the background."""

import threading
import time

import pytest

import rag.store
from rag import config


@pytest.fixture
def loads(monkeypatch):
    """How often each model was loaded. Loading takes a moment, so that two threads can meet."""
    loads = []

    def loader(name, model):
        def load():
            loads.append(name)
            time.sleep(0.2)
            return model

        return rag.store.lru_cache(maxsize=1)(load)

    monkeypatch.setattr(rag.store, "_load_embedder", loader("embedder", lambda texts: [[0.0]] * len(texts)))
    monkeypatch.setattr(rag.store, "_load_reranker", loader("reranker", lambda pairs: [0.0] * len(pairs)))
    monkeypatch.setattr(rag.store, "keyword_ranking", lambda question, n: [])
    monkeypatch.setattr(config, "SEARCH_MODE", "rerank")
    rag.store.warm_up.cache_clear()
    yield loads
    rag.store.warm_up.cache_clear()


def wait_for_warm_up():
    for thread in threading.enumerate():
        if thread.name == "warm-up":
            thread.join(10)


def test_a_question_during_the_warm_up_does_not_load_the_models_again(loads):
    rag.store.warm_up()
    rag.store.warm_up()  # the page is run again at every click
    assert rag.store.embed(["a question"]) == [[0.0]]
    assert rag.store.relevance("a question", ["a", "b"]) == [0.0, 0.0]
    wait_for_warm_up()
    assert sorted(loads) == ["embedder", "reranker"]


def test_a_failed_warm_up_is_left_to_the_question(loads, monkeypatch, capfd):
    def offline():
        raise OSError("no connection")

    monkeypatch.setattr(rag.store, "_load_embedder", offline)
    rag.store.warm_up()
    wait_for_warm_up()
    assert "Traceback" not in capfd.readouterr().err
    with pytest.raises(OSError, match="no connection"):
        rag.store.embed(["a question"])


def test_other_models_are_left_to_sentence_transformers():
    """rag.bert only knows the two default models, at the versions it was compared with."""
    assert (config.EMBED_MODEL, None) not in rag.store.DIRECT
    assert len(rag.store.DIRECT) == 2
