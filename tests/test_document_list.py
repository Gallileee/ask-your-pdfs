"""The list of documents is read from the index only when it has changed. Counted, never timed."""

import pytest
from conftest import make_pdf

import rag.store
from rag import config

FOX = make_pdf("The quick brown fox jumps over the lazy dog.")
CAT = make_pdf("A cat sleeps on the warm windowsill all day.")


@pytest.fixture
def reads(library, monkeypatch):
    """What was read from the index, one entry for each time."""
    reads, real = [], library.get_collection

    class Counting:
        def __getattr__(self, name):
            return getattr(real(), name)

        def get(self, *args, **kwargs):
            reads.append(kwargs)
            return real().get(*args, **kwargs)

    monkeypatch.setattr(library, "get_collection", Counting)
    return reads


def test_the_list_of_documents_is_read_again_only_after_a_change(library, reads):
    library.add_pdf("fox.pdf", FOX)
    first = library.list_documents()
    reads.clear()
    assert [library.list_documents() for _ in range(5)] == [first] * 5
    assert reads == []

    library.add_pdf("cat.pdf", CAT)
    assert [(d.name, d.pages, d.chunks) for d in library.list_documents()] == [("cat.pdf", 1, 1), ("fox.pdf", 1, 1)]
    library.remove_pdf("fox.pdf")
    assert [d.name for d in library.list_documents()] == ["cat.pdf"]


def test_the_list_notices_files_and_changes_by_another_process(library, reads):
    library.add_pdf("fox.pdf", FOX)
    library.list_documents()
    (config.PDF_DIR / "fox.pdf").unlink()
    assert library.list_documents()[0].size is None  # the files are looked at every time

    reads.clear()
    (config.DB_DIR / "version").write_text("another process", encoding="ascii")
    library.list_documents()
    assert len(reads) == 1


def test_nothing_is_remembered_during_a_change(library, reads, monkeypatch):
    monkeypatch.setattr(library, "settle", lambda: None)  # as if waiting for the change took too long
    library.add_pdf("fox.pdf", FOX)
    with rag.store.index_change():
        reads.clear()
        library.list_documents()
        library.list_documents()
        assert len(reads) == 2
