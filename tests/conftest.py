"""Shared fixtures: small PDFs with text, and an empty library with a real Chroma and a fake embedding model."""

import io
import zlib

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import rag.library
import rag.store
from rag import config


def make_pdf(*pages: str, password: str | None = None) -> bytes:
    writer = PdfWriter()
    names = {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": "/Helvetica"}
    font = DictionaryObject({NameObject(k): NameObject(v) for k, v in names.items()})
    for text in pages:
        page = writer.add_blank_page(width=600, height=800)
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 50 700 Td (" + text.encode("latin-1") + b") Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    if password is not None:
        writer.encrypt(password)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def fake_embed(texts: list[str]) -> list[list[float]]:
    # One of 16 directions per text, always the same for the same text.
    return [[1.0 if i == zlib.crc32(t.encode()) % 16 else 0.0 for i in range(16)] for t in texts]


@pytest.fixture
def library(tmp_path, monkeypatch):
    """rag.library with its own empty folder and index."""
    monkeypatch.setattr(config, "PDF_DIR", tmp_path / "pdfs")
    monkeypatch.setattr(config, "DB_DIR", tmp_path / "db")
    monkeypatch.setattr(rag.library, "embed", fake_embed)
    monkeypatch.setattr(rag.store, "embed", fake_embed)
    monkeypatch.setattr(rag.store, "_opened", None)
    rag.store._keyword_index.cache_clear()
    yield rag.library
    rag.store._keyword_index.cache_clear()
