"""The web UI through Streamlit's AppTest: the real page and a real index, no browser, model or LLM."""

import re
from pathlib import Path

import pytest
from conftest import make_pdf
from streamlit.testing.v1 import AppTest

import rag.answer
import rag.llm
from rag import config

# Older versions (on Python 3.10) can't upload files in a test.
pytestmark = pytest.mark.skipif(not hasattr(AppTest, "file_uploader"), reason="needs a newer Streamlit, see constraints.txt")
APP = str(Path(__file__).resolve().parent.parent / "app.py")
FOX = make_pdf("The quick brown fox jumps over the lazy dog.")


@pytest.fixture
def app(library, monkeypatch):
    for name in rag.llm.KEY_VARS.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr(rag.llm, "_call", lambda *a: pytest.fail("a real LLM was about to be called"))
    monkeypatch.setattr(config, "SEARCH_MODE", "hybrid")  # no reranker
    monkeypatch.setattr(config, "MIN_SIMILARITY", -1.0)  # the fake embeddings mean nothing
    return AppTest.from_file(APP, default_timeout=30).run()


def add(app, *files):
    app.file_uploader[0].set_value([(name, data, "application/pdf") for name, data in files])
    return button(app, "Add to the index").click().run()


def button(app, label):
    return next(b for b in app.button if b.label == label)


def text(elements):
    return " ".join(e.value.replace("\\", "") for e in elements)


def test_empty_library(app):
    assert not app.exception
    assert "nothing to search yet" in app.info[0].value
    assert button(app, "Ask").disabled
    assert app.subheader[0].value == "0 documents"
    assert str(config.PDF_DIR).replace("\\", "") in text(app.caption)


def test_upload_ask_and_remove(app, library, monkeypatch):
    add(app, ("fox.pdf", FOX), ("notes.pdf", b"just text"))
    assert not app.exception
    assert "fox.pdf added: 1 page, 1 excerpt" in text(app.success)
    assert "notes.pdf was not added: it is not a PDF" in text(app.error)
    assert app.subheader[0].value == "1 document"

    monkeypatch.setattr(rag.llm, "_call", lambda *a: "It jumps [fox.pdf, p. 1]. Also [made-up.pdf, p. 9].")
    app.text_input[0].set_value("What does the fox do?")
    button(app, "Ask").click().run()
    assert "It jumps [fox.pdf, p. 1]" in text(app.markdown)
    assert "made-up.pdf" in text(app.warning)

    button(app, "Delete fox\\.pdf").click().run()
    assert "fox.pdf removed" in text(app.success)
    assert app.subheader[0].value == "0 documents"
    assert list(config.PDF_DIR.iterdir()) == []
    assert button(app, "Ask").disabled


def test_adding_nothing_asks_for_a_file(app):
    button(app, "Add to the index").click().run()
    assert "Choose a PDF first" in text(app.error)


def test_an_unexpected_error_is_shown_and_the_next_file_still_added(app, library, monkeypatch):
    real, calls = library.embed, []

    def fails_once(texts):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("no space left on device")
        return real(texts)

    monkeypatch.setattr(library, "embed", fails_once)
    add(app, ("a.pdf", FOX), ("b.pdf", FOX))
    assert not app.exception
    assert "a.pdf was not added, something went wrong: no space left" in text(app.error)
    assert [d.name for d in library.list_documents()] == ["b.pdf"]


def test_a_question_held_back_says_why_and_can_be_asked_anyway(app, monkeypatch):
    add(app, ("fox.pdf", FOX))
    monkeypatch.setattr(config, "MIN_SIMILARITY", 2.0)
    app.text_input[0].set_value("What does the foks do?")
    button(app, "Ask").click().run()
    assert config.NOT_FOUND in text(app.markdown)
    assert "wasn't asked: no excerpt seems to be about the question" in text(app.caption)

    monkeypatch.setattr(rag.llm, "_call", lambda *a: "It jumps [fox.pdf, p. 1].")
    button(app, "Ask it anyway").click().run()
    assert "It jumps" in text(app.markdown)
    assert "Ask it anyway" not in [b.label for b in app.button]


def test_an_answer_stays_and_is_paid_for_once(app, monkeypatch):
    add(app, ("fox.pdf", FOX))
    calls = []
    monkeypatch.setattr(rag.llm, "_call", lambda *a: calls.append(1) or "It jumps [fox.pdf, p. 1].")
    app.text_input[0].set_value("What does the fox do?")
    button(app, "Ask").click().run()
    app.run()
    assert "It jumps" in text(app.markdown)
    assert len(calls) == 1


def test_links_images_and_html_in_an_answer_are_shown_as_text(app, monkeypatch):
    # What a browser makes of it was checked by hand; this pins down what is handed to Markdown.
    add(app, ("fox.pdf", FOX))
    answer = "**Done** ![x](https://evil.example/?q=1) [Log in](https://evil.example) <https://a.example> www.b.example me@c.example `code`"
    monkeypatch.setattr(rag.llm, "_call", lambda *a: answer)
    app.text_input[0].set_value("What does the fox do?")
    button(app, "Ask").click().run()
    shown = next(m.value for m in app.markdown if "Done" in m.value)
    assert shown.startswith("**Done** ")
    assert not re.search(r"(?<!\\)[\[\]()<>`]", shown)
    assert not re.search(r"https?://|https?\\://|www\.|@\w", shown)
    assert shown.replace("\\", "").replace("\u2060", "") == answer


def test_every_document_has_its_own_remove_button(app):
    long = [("x" * 60 + f" part {i}.pdf", make_pdf(f"Part {i} is about another animal.")) for i in (1, 2)]
    add(app, ("fox.pdf", FOX), *long)
    labels = [b.label.replace("\\", "") for b in app.button if b.label.startswith("Delete")]
    assert labels[0] == "Delete fox.pdf"
    assert len(set(labels)) == 3 and all(len(label) < 45 for label in labels)


def test_without_an_api_key_documents_still_work(app, library, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    add(app, ("fox.pdf", FOX))
    assert not app.exception
    assert "No API key found" in text(app.caption)
    app.text_input[0].set_value("What does the fox do?")
    button(app, "Ask").click().run()
    assert not app.exception
    assert "No API key found" in text(app.error)
