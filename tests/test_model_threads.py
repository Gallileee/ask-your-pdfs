"""How many processor cores the models use. With stand-ins for torch and the models: CI has neither here."""

import sys
from types import SimpleNamespace

import pytest

from rag import config, store


@pytest.mark.parametrize("load, class_name", [(store._model, "SentenceTransformer"), (store._reranker, "CrossEncoder")])
@pytest.mark.parametrize("cores, used", [(20, 8), (4, 4)])  # a small computer doesn't get more threads than cores
def test_models_use_a_limited_number_of_cores(monkeypatch, load, class_name, cores, used):
    threads = [cores]
    torch = SimpleNamespace(get_num_threads=lambda: threads[-1], set_num_threads=threads.append)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(**{class_name: lambda *a, **k: "model"}))
    monkeypatch.setattr(config, "MODEL_THREADS", 8)
    load.cache_clear()
    try:
        assert load() == "model"
    finally:
        load.cache_clear()  # the stand-in mustn't stay for other tests
    assert threads[-1] == used
