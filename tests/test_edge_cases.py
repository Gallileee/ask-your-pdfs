"""Input the pipeline can't use: blank questions and PDFs without readable text."""

import pytest
from pypdf import PdfWriter

import rag.answer
import rag.ingest
from rag import config
from rag.ingest import ingest
from rag.pdf import Chunk, chunk_pdf
from rag.store import search


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_blank_question_finds_nothing_and_never_reaches_the_llm(question, monkeypatch):
    monkeypatch.setattr(rag.answer, "complete", lambda *a: pytest.fail("the LLM was called"))
    assert search(question) == []
    answer = rag.answer.ask(question)
    assert answer.text == config.NOT_FOUND
    assert not answer.used_llm


def write_pdf(path, password=None):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    if password:
        writer.encrypt(password)
    writer.write(path)


@pytest.fixture
def index(tmp_path_factory, monkeypatch):
    """The index as a list of chunk ids; it already holds one chunk from an earlier run."""
    ids = ["old"]
    monkeypatch.setattr(config, "DB_DIR", tmp_path_factory.mktemp("db"))
    monkeypatch.setattr(rag.ingest, "add_chunks", lambda chunks, embeddings: ids.extend(c.id for c in chunks))
    monkeypatch.setattr(rag.ingest, "reset_collection", ids.clear)
    monkeypatch.setattr(rag.ingest, "embed", lambda texts: [[0.0]] * len(texts))
    return ids


def test_scanned_pdf_has_no_chunks(tmp_path):
    write_pdf(tmp_path / "scan.pdf")
    assert chunk_pdf(tmp_path / "scan.pdf") == []


def test_unreadable_pdfs_are_skipped_and_the_rest_is_indexed(tmp_path, index, monkeypatch, capsys):
    (tmp_path / "empty.pdf").write_bytes(b"")
    (tmp_path / "broken.pdf").write_bytes(b"this is not a PDF")
    write_pdf(tmp_path / "locked.pdf", password="secret")
    write_pdf(tmp_path / "scan.pdf")
    write_pdf(tmp_path / "zz-good.pdf")
    real = chunk_pdf
    good = [Chunk("good:p1:c0", "text", "zz-good.pdf", 1)]
    monkeypatch.setattr(rag.ingest, "chunk_pdf", lambda p: good if p.name == "zz-good.pdf" else real(p))

    ingest(tmp_path)

    assert index == ["good:p1:c0"]
    out = capsys.readouterr().out
    for name in ("empty.pdf", "broken.pdf", "locked.pdf"):
        assert f"{name}: can't be read" in out
    assert "scan.pdf: no extractable text" in out
    assert "Indexed 1 chunks from 1 of 5 PDFs" in out


def test_existing_index_is_kept_when_there_is_nothing_to_index(tmp_path, index):
    write_pdf(tmp_path / "scan.pdf")
    with pytest.raises(SystemExit, match="none of the PDFs"):
        ingest(tmp_path)
    assert index == ["old"]


def test_existing_index_is_kept_when_embedding_fails(tmp_path, index, monkeypatch):
    (tmp_path / "good.pdf").write_bytes(b"")
    monkeypatch.setattr(rag.ingest, "chunk_pdf", lambda p: [Chunk("good:p1:c0", "text", "good.pdf", 1)])

    def no_model(texts):
        raise OSError("can't download the model")

    monkeypatch.setattr(rag.ingest, "embed", no_model)
    with pytest.raises(OSError):
        ingest(tmp_path)
    assert index == ["old"]
