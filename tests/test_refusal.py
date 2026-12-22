"""When a question is refused without asking the LLM, and how the limit is chosen. No model needed."""

import importlib
import json
from pathlib import Path

import pytest

import evaluate
import rag.answer
from rag import config
from rag.answer import is_covered, looks_english
from rag.store import Hit

ENGLISH, CZECH = "What is residual risk?", "Co je zbytkové riziko?"


def hit(similarity: float, relevance: float | None = None) -> Hit:
    return Hit(text="text", source="a.pdf", page=1, similarity=similarity, relevance=relevance)


@pytest.fixture(autouse=True)
def limits(monkeypatch):
    monkeypatch.setattr(config, "MIN_RERANK_SCORE", -2.0)
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.5)


@pytest.mark.parametrize(
    "question, hits, covered",
    [
        (ENGLISH, [hit(0.9, -3), hit(0.9, -5)], False),  # similar words, but the reranker says no
        (ENGLISH, [hit(0.1, -2.0)], True),  # exactly on the limit
        (ENGLISH, [hit(0.1, -9), hit(0.1, 4)], True),  # the best excerpt decides, whatever its place
        (CZECH, [hit(0.6, -11)], True),  # the reranker can't read Czech: its score is ignored
        (CZECH, [hit(0.4, 5)], False),
        (ENGLISH, [hit(0.6)], True),  # vector and hybrid search have no reranker score
        (ENGLISH, [hit(0.4)], False),
        (ENGLISH, [], False),
    ],
)
def test_is_covered(question, hits, covered):
    assert is_covered(question, hits) is covered


def test_without_a_limit_for_the_reranker_the_similarity_decides(monkeypatch):
    monkeypatch.setattr(config, "MIN_RERANK_SCORE", None)
    assert is_covered(ENGLISH, [hit(0.6, -11)])
    assert not is_covered(ENGLISH, [hit(0.4, 11)])


def test_a_refused_question_never_reaches_the_llm(monkeypatch):
    monkeypatch.setattr(rag.answer, "search", lambda question, k: [hit(0.9, -8)])
    monkeypatch.setattr(rag.answer, "complete", lambda *a: pytest.fail("the LLM was called"))
    answer = rag.answer.ask(ENGLISH)
    assert (answer.text, answer.used_llm, len(answer.hits)) == (config.NOT_FOUND, False, 1)


def test_only_questions_surely_in_english_are_recognised():
    assert looks_english("WHY is the sky blue?")
    for other in (CZECH, "Kolik parametru ma GPT-4?", "Was ist ein Risiko?", "what is naïve Bayes", "sbert speed", "什么是风险?", "42", ""):
        assert not looks_english(other), other


def test_no_czech_question_of_the_sets_is_taken_for_english():
    sets = {name: json.loads((Path(evaluate.QUESTIONS).parent / f"{name}.json").read_text(encoding="utf-8"))
            for name in ("questions", "calibration", "confirmation")}
    czech = [q["question"] for q in sets["questions"]["czech"]]
    for name in ("calibration", "confirmation"):
        czech += [q["question"] for q in sets[name]["czech_answerable"]] + sets[name]["unanswerable"]["czech"]
    assert len(czech) == 26
    assert [q for q in czech if looks_english(q)] == []


def test_the_default_limit_belongs_to_the_default_reranker(monkeypatch):
    try:
        monkeypatch.delenv("MIN_RERANK_SCORE", raising=False)
        monkeypatch.setenv("RERANK_MODEL", "some/other-model")
        assert importlib.reload(config).MIN_RERANK_SCORE is None
        monkeypatch.setenv("MIN_RERANK_SCORE", "0")  # zero is a limit, not "unset"
        assert importlib.reload(config).MIN_RERANK_SCORE == 0
    finally:
        monkeypatch.undo()
        importlib.reload(config)


# ---------- choosing the limit ----------


def test_the_limit_is_halfway_between_the_groups_when_they_are_apart():
    assert evaluate.choose_limit([4.0, 6.0], [-10.0, 2.0]) == 3.0


def test_an_answerable_question_outweighs_ten_others():
    ten, eleven = [float(i) / 100 for i in range(10)], [float(i) / 100 for i in range(11)]
    assert evaluate.choose_limit([-1.0, 5.0], ten) < -1.0  # as expensive: the lower limit
    assert evaluate.choose_limit([-1.0, 5.0], eleven) == pytest.approx(2.55)  # cheaper to lose the one
