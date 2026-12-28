"""The LLM is down, silent or has no key: what was found is returned anyway. No model, no LLM."""

import http.server
import threading
import time

import pytest

import ask as command_line
import evaluate
import rag.answer
import rag.llm
from rag import config
from rag.answer import ask
from rag.store import Hit

HIT = Hit("SBERT needs 5 seconds.", "sbert.pdf", 1, similarity=0.9, relevance=5.0)
QUESTION = "How long does SBERT take?"


@pytest.fixture(autouse=True)
def found(monkeypatch):
    monkeypatch.setattr(rag.answer, "search", lambda q, k: [HIT])
    monkeypatch.setattr(rag.llm.time, "sleep", lambda s: None)
    for name in rag.llm.KEY_VARS.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake")


def overloaded(*a):
    raise RuntimeError("503 UNAVAILABLE")


def test_the_excerpts_come_first_and_stay_when_the_llm_fails(monkeypatch):
    order = []
    monkeypatch.setattr(rag.llm, "_call", lambda *a: order.append("asked") or overloaded())
    answer = ask(QUESTION, on_found=lambda a: order.append(a.hits))
    assert order == [[HIT], "asked", "asked", "asked"]  # three attempts
    assert (answer.text, answer.hits, answer.failed, answer.used_llm) == ("", [HIT], "503 UNAVAILABLE", False)


def test_a_missing_key_and_an_empty_reply_are_reasons_too(monkeypatch):
    monkeypatch.setattr(rag.llm, "_call", lambda *a: "  ")
    assert "empty" in ask(QUESTION).failed
    monkeypatch.delenv("GEMINI_API_KEY")
    assert "No API key found" in ask(QUESTION).failed


def test_the_reason_is_the_message_of_the_provider(monkeypatch):
    errors = pytest.importorskip("google.genai.errors")

    def busy(*a):
        raise errors.ServerError(503, {"error": {"code": 503, "message": "High demand.", "status": "UNAVAILABLE"}})

    monkeypatch.setattr(rag.llm, "_call", busy)
    assert ask(QUESTION).failed == "High demand."


def test_an_error_of_the_search_is_still_an_error(monkeypatch):
    def broken(q, k):
        raise SystemExit("The index is empty.")

    monkeypatch.setattr(rag.answer, "search", broken)
    with pytest.raises(SystemExit, match="index is empty"):
        ask(QUESTION)


def test_a_question_held_back_or_answered_has_not_failed(monkeypatch):
    monkeypatch.setattr(rag.llm, "_call", lambda *a: "5 seconds [sbert.pdf, p. 1].")
    assert ask(QUESTION).failed is None
    monkeypatch.setattr(config, "MIN_RERANK_SCORE", 9.0)
    seen = []
    answer = ask(QUESTION, on_found=seen.append)
    assert answer.held_back and answer.failed is None and seen == []


def test_a_gemini_server_that_stays_silent_is_given_up(monkeypatch):
    pytest.importorskip("google.genai")
    release = threading.Event()

    class Silent(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            release.wait(60)

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Silent)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(rag.llm, "TIMEOUT", 1)
    start = time.monotonic()
    try:
        with pytest.raises(Exception, match="(?i)time"):
            rag.llm._call("gemini", "any", "system", "user")
    finally:
        release.set()
        server.shutdown()
        server.server_close()
    assert time.monotonic() - start < 30  # it would have been 60


def test_the_command_line_prints_the_excerpts_and_exits_with_1(monkeypatch, capsys):
    monkeypatch.setattr(rag.llm, "_call", overloaded)
    monkeypatch.setattr("sys.argv", ["ask.py", QUESTION])
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **k: None, raising=False)
    with pytest.raises(SystemExit) as stopped:
        command_line.main()
    assert stopped.value.code == 1
    out = capsys.readouterr().out
    assert "gave no answer: 503 UNAVAILABLE" in out and "[sbert.pdf, p. 1]\nSBERT needs 5 seconds." in out


def test_the_interactive_command_line_goes_on(monkeypatch, capsys):
    typed = iter([QUESTION, QUESTION, ""])
    replies = iter([overloaded] * 3 + [lambda: "5 seconds [sbert.pdf, p. 1]."])
    monkeypatch.setattr(rag.llm, "_call", lambda *a: next(replies)())
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    monkeypatch.setattr("sys.argv", ["ask.py"])
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **k: None, raising=False)
    command_line.main()
    out = capsys.readouterr().out
    assert out.index("503 UNAVAILABLE") < out.index("5 seconds [sbert.pdf")


def test_an_agent_gets_the_excerpts(monkeypatch):
    mcp_server = pytest.importorskip("mcp_server")
    monkeypatch.setattr(rag.llm, "_call", overloaded)
    result = mcp_server.ask_documents(QUESTION)
    assert result["failed"] == "503 UNAVAILABLE" and result["answered_from_documents"] is False
    assert result["excerpts"][0]["text"] == HIT.text


def test_the_evaluation_stops_instead_of_counting_an_outage_as_a_wrong_answer(monkeypatch):
    monkeypatch.setattr(rag.llm, "_call", overloaded)
    data = {"answerable": [], "unanswerable": {"off_topic": ["Who wrote Hamlet?"]}}
    with pytest.raises(SystemExit, match="503 UNAVAILABLE"):
        evaluate.check_answers(data, 5)
