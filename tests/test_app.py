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
    assert "quick brown fox" in app.expander[0].text[0].value


CATS = make_pdf("Cats sleep for most of the day and night.")


def ask(app, question):
    app.text_input[0].set_value(question)
    return button(app, "Ask").click().run()


def fox_excerpt(app):
    """The button next to the excerpt about the fox; the order of the excerpts means nothing with fake embeddings."""
    first = next(t.value for t in app.expander[0].text)
    return [b for b in app.expander[0].button if b.label == "Show on the page"][0 if "fox" in first else 1]


def test_a_citation_opens_its_page_and_a_made_up_one_has_no_button(app, monkeypatch):
    add(app, ("fox.pdf", FOX))
    add(app, ("cats.pdf", CATS))
    monkeypatch.setattr(rag.llm, "_call", lambda *a: "It jumps [fox.pdf, p. 1]. Also [fox.pdf, p. 7].")
    ask(app, "What does the fox do?")
    assert "Retrieved excerpts (2)" in [e.label for e in app.expander]
    assert [b.label.replace("\\", "") for b in app.button if ", p." in b.label] == ["fox.pdf, p. 1"]
    button(app, "fox\\.pdf, p. 1").click().run()
    assert not app.exception
    assert "Marked: the excerpt" in text(app.caption)
    assert len(app.get("image")) == 1

    fox_excerpt(app).click().run()
    assert len(app.get("image")) == 1

    (config.PDF_DIR / "fox.pdf").write_bytes(CATS)
    fox_excerpt(app).click().run()
    assert "wasn't found on this page" in text(app.warning)

    (config.PDF_DIR / "fox.pdf").unlink()
    fox_excerpt(app).click().run()
    assert not app.exception
    assert "no longer in the folder" in text(app.error)


def test_a_follow_up_continues_and_a_new_question_starts_again(app, monkeypatch):
    add(app, ("fox.pdf", FOX))
    replies = iter(["It jumps [fox.pdf, p. 1].", "What does the dog do?", "It is lazy [fox.pdf, p. 1].", "Brown [fox.pdf, p. 1]."])
    monkeypatch.setattr(rag.llm, "_call", lambda *a: next(replies))
    ask(app, "What does the fox do?")
    app.text_input[1].set_value("And the dog?")
    button(app, "Ask follow-up").click().run()
    assert not app.exception
    shown = text(app.markdown)
    assert shown.index("It jumps") < shown.index("And the dog?") < shown.index("It is lazy")
    assert "Searched for: What does the dog do?" in text(app.caption)
    assert app.text_input[1].value == ""

    ask(app, "What colour is the fox?")
    assert "Brown" in text(app.markdown) and "It is lazy" not in text(app.markdown)


def test_a_follow_up_that_fails_keeps_the_conversation_and_the_question(app, monkeypatch):
    add(app, ("fox.pdf", FOX))
    monkeypatch.setattr(rag.llm, "_call", lambda *a: "It jumps [fox.pdf, p. 1].")
    ask(app, "What does the fox do?")
    monkeypatch.setattr(rag.answer, "complete", lambda *a: 1 / 0)
    app.text_input[1].set_value("And the dog?")
    button(app, "Ask follow-up").click().run()
    assert not app.exception
    assert "something went wrong: division by zero" in text(app.error)
    assert "It jumps" in text(app.markdown)
    assert app.text_input[1].value == "And the dog?"


def overloaded(*a):
    raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")


def test_without_a_reply_the_excerpts_stay_and_trying_again_does_not_search_again(app, monkeypatch):
    add(app, ("fox.pdf", FOX))
    monkeypatch.setattr(rag.answer, "complete", overloaded)
    ask(app, "What does the fox do?")
    assert not app.exception
    assert "gave no answer" in text(app.error) and "503 UNAVAILABLE" in text(app.error)
    assert "quick brown fox" in app.expander[0].text[0].value
    assert app.expander[0].proto.expanded
    button(app, "Show on the page").click().run()
    assert len(app.get("image")) == 1

    monkeypatch.setattr(rag.answer, "search", lambda *a: pytest.fail("searched again"))
    button(app, "Try again").click().run()  # still down
    assert "503 UNAVAILABLE" in text(app.error)
    monkeypatch.setattr(rag.answer, "complete", lambda *a: "It jumps [fox.pdf, p. 1].")
    button(app, "Try again").click().run()
    assert "It jumps" in text(app.markdown)
    assert not app.error and "Try again" not in [b.label for b in app.button]


def test_the_excerpts_are_there_before_the_language_model_replies(app, monkeypatch):
    add(app, ("fox.pdf", FOX))
    kept = []

    def reply(*a):
        import streamlit as st

        kept.extend(st.session_state.conversation)
        return "It jumps [fox.pdf, p. 1]."

    monkeypatch.setattr(rag.answer, "complete", reply)
    ask(app, "What does the fox do?")
    assert len(kept) == 1 and "quick brown fox" in kept[0].answer.hits[0].text
    assert text(app.markdown).count("What does the fox do?") == 1
    assert "is writing the answer" not in text(app.caption)


def test_a_follow_up_without_a_reply_keeps_its_excerpts_too(app, monkeypatch):
    add(app, ("fox.pdf", FOX))
    monkeypatch.setattr(rag.answer, "complete", lambda *a: "It jumps [fox.pdf, p. 1].")
    ask(app, "What does the fox do?")
    monkeypatch.setattr(rag.answer, "complete", lambda system, user: "And the dog?" if "Rewrite" in system else overloaded())
    app.text_input[1].set_value("And the dog?")
    button(app, "Ask follow-up").click().run()
    assert not app.exception
    assert "It jumps" in text(app.markdown) and "And the dog?" in text(app.markdown)
    assert "503 UNAVAILABLE" in text(app.error)
    assert [b.label for b in app.button].count("Try again") == 1
