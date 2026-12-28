"""The models run by rag.bert against the same models in sentence-transformers. Needs both, and the models: skipped otherwise."""

import pytest

from rag import config

pytest.importorskip("sentence_transformers")
from rag.bert import Bert  # noqa: E402

TEXTS = [
    "What are the four functions of the AI RMF Core?",
    "",
    "x",
    "Příliš žluťoučký kůň úpěl ďábelské ódy. 你好 مرحبا 👩‍🔬 \u200b [SEP] [MASK]",
    "The NIST AI RMF Core is composed of four functions: GOVERN, MAP, MEASURE, and MANAGE. " * 8,
    "a much longer passage than the 512 tokens that the models can read " * 60,
]


def closest(ours, theirs):
    assert len(ours) == len(theirs)
    assert ours == [pytest.approx(row, abs=2e-5) for row in theirs]


def test_embeddings_are_those_of_sentence_transformers():
    from sentence_transformers import SentenceTransformer

    theirs = SentenceTransformer(config.EMBED_MODEL, revision=config.EMBED_REVISION).encode(TEXTS, normalize_embeddings=True)
    ours = Bert(config.EMBED_MODEL, config.EMBED_REVISION)
    closest(ours.embed(TEXTS), theirs.tolist())
    closest(ours.embed(TEXTS[:1]), theirs[:1].tolist())  # one text takes another way
    assert ours.embed([]) == []


def test_relevance_is_that_of_sentence_transformers():
    from sentence_transformers import CrossEncoder

    pairs = [(question, text) for question in TEXTS for text in TEXTS]  # also a question that is too long
    theirs = CrossEncoder(config.RERANK_MODEL, revision=config.RERANK_REVISION).predict(pairs)
    closest(Bert(config.RERANK_MODEL, config.RERANK_REVISION).relevance(pairs), theirs.tolist())
