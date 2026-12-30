"""The evaluation set itself, checked against the text of the PDFs. No model needed.

A wrong expected page makes the measured quality wrong, so every expected page has to
quote the words that answer the question, and the quote has to be on that page.
"""

import json
from collections import Counter
from functools import cache
from pathlib import Path

import pytest

from rag.pdf import chunk_pdf

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
# The questions the refusal limit is chosen on, and those it is confirmed on.
LIMIT_SETS = [json.loads((ROOT / "eval" / f"{name}.json").read_text(encoding="utf-8")) for name in ("calibration", "confirmation")]
ROBUSTNESS = json.loads((ROOT / "eval" / "robustness.json").read_text(encoding="utf-8"))
ANSWERABLE = DATA["answerable"] + [q for s in LIMIT_SETS for q in s["answerable"] + s["czech_answerable"]]
ANSWERABLE += [q for group in ROBUSTNESS["answerable"].values() for q in group]
# Every question in two languages.
LANGUAGES = json.loads((ROOT / "eval" / "languages.json").read_text(encoding="utf-8"))
ANSWERABLE += [{"question": q["en"], "answers": q["answers"]} for q in LANGUAGES["answerable"]]
ANSWERS = [(item["question"], a["file"], a["page"], a["evidence"]) for item in ANSWERABLE for a in item["answers"]]


@cache
def chunks(file: str):
    folder = "pdfs" if (ROOT / "pdfs" / file).exists() else "eval/documents"
    return chunk_pdf(ROOT / folder / file)


@pytest.mark.parametrize("question, file, page, evidence", ANSWERS)
def test_evidence_is_in_one_chunk_of_the_expected_page(question, file, page, evidence):
    # In one chunk, not just on the page: a quote cut by a chunk border could never be retrieved.
    assert any(evidence.lower() in c.text.lower() for c in chunks(file) if c.page == page)


@pytest.mark.parametrize("question, file, page, evidence", ANSWERS)
def test_no_other_page_with_the_same_evidence_is_missing(question, file, page, evidence):
    listed = {a["page"] for item in ANSWERABLE if item["question"] == question for a in item["answers"]}
    found = {c.page for c in chunks(file) if evidence.lower() in c.text.lower()}
    assert found <= listed


def test_every_question_is_asked_once():
    # Across all the sets: a question in two of them would make the final check easier than it looks.
    questions = [i["question"] for i in ANSWERABLE + DATA["czech"]]
    questions += [q for data in (DATA, *LIMIT_SETS, ROBUSTNESS) for group in data["unanswerable"].values() for q in group]
    questions += [q["cs"] for q in LANGUAGES["answerable"]]
    questions += [q[language] for group in LANGUAGES["unanswerable"].values() for q in group for language in ("en", "cs")]
    assert [q for q, n in Counter(questions).items() if n > 1] == []


def test_every_document_is_covered():
    files = Counter(item["answers"][0]["file"] for item in DATA["answerable"])
    assert set(files) == {p.name for p in (ROOT / "pdfs").glob("*.pdf")}
    assert min(files.values()) >= 10


def test_czech_questions_translate_a_question_of_the_set():
    english = {item["question"] for item in DATA["answerable"]}
    assert all(item["translates"] in english for item in DATA["czech"])
