"""When a question is held back without asking the LLM, and how to ask it anyway. No model needed."""

import importlib
import json
from pathlib import Path

import pytest

import ask
import evaluate
import rag.answer
from rag import config
from rag.answer import looks_english, reason_to_hold_back
from rag.store import Hit

ENGLISH, CZECH = "What is residual risk?", "Co je zbytkové riziko?"


def hit(similarity: float, relevance: float | None = None) -> Hit:
    return Hit(text="text", source="a.pdf", page=1, similarity=similarity, relevance=relevance)


@pytest.fixture(autouse=True)
def limits(monkeypatch):
    monkeypatch.setattr(config, "MIN_RERANK_SCORE", -2.0)
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.5)


@pytest.mark.parametrize(
    "question, hits, asked",
    [
        (ENGLISH, [hit(0.9, -3), hit(0.9, -5)], False),  # similar words, but the reranker says no
        (ENGLISH, [hit(0.1, -2.0)], True),  # exactly on the limit
        (ENGLISH, [hit(0.1, -9), hit(0.1, 4)], True),  # the best excerpt decides, whatever its place
        (CZECH, [hit(0.6, -11)], True),  # the reranker can't read Czech: its score is ignored
        (CZECH, [hit(0.4, 5)], False),
        (ENGLISH, [hit(0.6)], True),  # vector and hybrid search have no reranker score
        (ENGLISH, [hit(0.4)], False),
    ],
)
def test_which_questions_reach_the_llm(question, hits, asked):
    assert (reason_to_hold_back(question, hits) is None) is asked


def test_without_a_limit_for_the_reranker_the_similarity_decides(monkeypatch):
    monkeypatch.setattr(config, "MIN_RERANK_SCORE", None)
    assert reason_to_hold_back(ENGLISH, [hit(0.6, -11)]) is None
    assert reason_to_hold_back(ENGLISH, [hit(0.4, 11)])


def test_a_question_held_back_says_why_and_can_be_asked_anyway(monkeypatch):
    calls = []
    monkeypatch.setattr(rag.answer, "search", lambda question, k: [hit(0.9, -8)])
    monkeypatch.setattr(rag.answer, "complete", lambda *a: calls.append(a) or "It is what remains [a.pdf, p. 1].")
    answer = rag.answer.ask(ENGLISH)
    assert (answer.text, answer.used_llm, len(answer.hits), calls) == (config.NOT_FOUND, False, 1, [])
    assert "the best relevance is -8.00, the limit -2" in answer.held_back

    answer = rag.answer.ask(ENGLISH, ask_anyway=True)
    assert (answer.text, answer.used_llm, answer.held_back) == ("It is what remains [a.pdf, p. 1].", True, None)


def test_without_any_excerpt_there_is_nothing_to_ask_anyway(monkeypatch):
    monkeypatch.setattr(rag.answer, "search", lambda question, k: [])
    monkeypatch.setattr(rag.answer, "complete", lambda *a: pytest.fail("the LLM was called"))
    answer = rag.answer.ask(ENGLISH, ask_anyway=True)
    assert (answer.text, answer.held_back) == (config.NOT_FOUND, None)


@pytest.mark.parametrize("reply, asked", [("y", [False, True]), ("", [False]), ("n", [False])])
def test_the_command_line_offers_to_ask_anyway(monkeypatch, capsys, reply, asked):
    seen, replies = [], iter(["What is resdual risk?", reply, ""])

    def fake_ask(question, k, ask_anyway, earlier):
        seen.append(ask_anyway)
        return rag.answer.Answer("answer", [], ask_anyway, None if ask_anyway else "too far away")

    monkeypatch.setattr(ask, "ask", fake_ask)
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    monkeypatch.setattr("sys.argv", ["ask.py"])
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **k: None, raising=False)
    ask.main()
    assert seen == asked
    assert "The LLM wasn't asked: too far away." in capsys.readouterr().out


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
