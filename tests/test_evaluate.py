"""The quality gate: metrics, thresholds and exit code, with a fake search. No model needed."""

import json

import pytest
from conftest import make_pdf

import evaluate
from rag import config, store
from rag.store import Hit

ANSWERS = [{"file": "a.pdf", "page": 3, "evidence": "the answer is 42"}]


def hit(page: int, text: str = "something else", source: str = "a.pdf", similarity: float = 0.8) -> Hit:
    return Hit(text=text, source=source, page=page, similarity=similarity)


def test_rank_counts_the_first_excerpt_from_an_expected_page():
    assert evaluate.page_rank([hit(1), hit(3), hit(3)], ANSWERS) == 2


def test_same_page_number_of_another_document_does_not_count():
    assert evaluate.page_rank([hit(3, source="b.pdf")], ANSWERS) is None


def test_passage_needs_the_evidence_and_not_just_the_page():
    hits = [hit(3), hit(3, "So THE ANSWER is 42.")]
    assert evaluate.page_rank(hits, ANSWERS) == 1
    assert evaluate.passage_rank(hits, ANSWERS) == 2


def test_evidence_on_another_page_does_not_count_as_the_passage():
    assert evaluate.passage_rank([hit(9, "the answer is 42")], ANSWERS) is None


def test_scores():
    scores = evaluate.score(page_ranks=[1, 2, None, 5], passage_ranks=[1, None, None, 5])
    assert scores == {"hit@1": 0.25, "hit@k": 0.75, "mrr": pytest.approx((1 + 0.5 + 0.2) / 4), "passage@k": 0.5}


def test_a_score_on_the_threshold_passes_and_one_below_fails():
    scores = {"hit@k": 0.9, "mrr": 0.7}
    assert evaluate.below(scores, {"hit@k": 0.9, "mrr": 0.7}) == []
    assert evaluate.below(scores, {"hit@k": 0.91, "mrr": 0.7}) == ["hit@k is 0.900, needs at least 0.910"]


def test_a_threshold_for_an_unknown_metric_is_an_error():
    # A typo in thresholds.json must not switch the check off.
    with pytest.raises(KeyError):
        evaluate.below({"mrr": 0.7}, {"mmr": 0.5})


# ---------- the whole script ----------

QUESTIONS = {
    "answerable": [{"question": "q1", "answers": ANSWERS}, {"question": "q2", "answers": ANSWERS}],
    "unanswerable": {"off_topic": ["u1"], "near_topic": ["u2"]},
    "czech": [{"question": "cs1", "translates": "q1"}],
}
GOOD = [hit(3, "the answer is 42")]
SIMILARITY = {"u1": 0.3, "u2": 0.7}
NEEDS_ALL = {"hit@k": 1.0, "mrr": 1.0, "passage@k": 1.0}


@pytest.fixture
def run(tmp_path, monkeypatch):
    def _run(*argv, broken_mode=None, similarity=0.8, modes=None):
        (tmp_path / "questions.json").write_text(json.dumps(QUESTIONS), encoding="utf-8")
        thresholds = {
            "k": 5,
            "modes": modes or {m: NEEDS_ALL for m in evaluate.MODES},
            "refused": {m: {"answerable": {"max": 0}, "off_topic": {"min": 1}} for m in evaluate.MODES},
        }
        (tmp_path / "thresholds.json").write_text(json.dumps(thresholds), encoding="utf-8")
        monkeypatch.setattr(evaluate, "QUESTIONS", tmp_path / "questions.json")
        monkeypatch.setattr(evaluate, "THRESHOLDS", tmp_path / "thresholds.json")

        def search(question, k, mode):
            if question in SIMILARITY:
                return [hit(1, similarity=SIMILARITY[question])]
            if mode == broken_mode:
                return [hit(1)]
            return [hit(h.page, h.text, similarity=similarity) for h in GOOD]

        monkeypatch.setattr("rag.store.search", search)
        monkeypatch.setattr(evaluate, "robustness", lambda k: {"misspelt": [("q", GOOD)], "no answer: long": [("u1", GOOD)]})
        return evaluate.main(list(argv))

    return _run


def test_good_search_passes(run, capsys):
    assert run() == 0
    assert "Quality gate passed" in capsys.readouterr().out


@pytest.mark.parametrize("mode", evaluate.MODES)
def test_one_broken_mode_fails_the_build(run, capsys, mode):
    assert run(broken_mode=mode) == 1
    assert f"{mode}: hit@k is 0.000, needs at least 1.000" in capsys.readouterr().out


def test_refusing_an_answerable_question_fails_the_build(run, capsys):
    assert run(similarity=0.4) == 1
    assert "rerank: holds back 2 answerable questions, at most 0 allowed" in capsys.readouterr().out


def test_refusing_too_little_fails_the_build(run, capsys, monkeypatch):
    monkeypatch.setitem(SIMILARITY, "u1", 0.7)
    assert run() == 1
    assert "rerank: holds back 0 off_topic questions, needs at least 1" in capsys.readouterr().out


def test_a_mode_without_thresholds_is_an_error(run):
    with pytest.raises(SystemExit, match="no thresholds for rerank"):
        run(modes={"vector": NEEDS_ALL, "hybrid": NEEDS_ALL})


def test_another_k_is_reported_but_not_compared_with_the_thresholds(run, capsys):
    assert run("-k", "3", broken_mode="rerank") == 0
    assert "not checked" in capsys.readouterr().out


def test_markdown_table_is_appended(run, tmp_path):
    summary = tmp_path / "summary.md"
    summary.write_text("before\n", encoding="utf-8")
    run("--markdown", str(summary))
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("before\n")
    assert "| `rerank` | 2/2 | 2/2 | 1.00 | 2/2 |" in text


def test_the_other_question_files_are_reported_without_the_gate(library, monkeypatch, capsys):
    library.add_pdf("old.pdf", make_pdf("An older document about something else entirely."))
    before = library.list_documents()
    monkeypatch.setattr(config, "SEARCH_MODE", "hybrid")
    monkeypatch.setattr("rag.store.search", lambda q, k, mode, real=store.search: real(q, k, "hybrid"))
    assert evaluate.main(["--refusals"]) == 0
    out = capsys.readouterr().out
    assert "| new document |" in out and "Quality gate" not in out
    assert library.list_documents() == before  # the document was added to a copy


def test_llm_answers_are_checked_with_a_fake_llm(run, monkeypatch, capsys):
    from rag.answer import Answer

    QUESTIONS_WITH_FACTS = json.loads(json.dumps(QUESTIONS))
    QUESTIONS_WITH_FACTS["answerable"][0]["must_mention"] = ["42"]
    monkeypatch.setitem(globals(), "QUESTIONS", QUESTIONS_WITH_FACTS)

    def ask(answer):
        def _ask(question, k):
            text = answer if question == "q1" else config.NOT_FOUND
            return Answer(text, hits=GOOD, used_llm=True)

        return _ask

    monkeypatch.setattr("rag.answer.ask", ask("It is 42 [a.pdf, p. 3]."))
    assert run("--llm") == 0
    monkeypatch.setattr("rag.answer.ask", ask("It is 41 [a.pdf, p. 3]."))
    assert run("--llm") == 1
    assert "key facts: NO" in capsys.readouterr().out
