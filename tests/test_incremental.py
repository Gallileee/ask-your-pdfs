"""ingest.py indexes only what changed. A real Chroma, a fake embedding model."""

import pytest
from conftest import fake_embed, make_pdf
from test_library import KILLED_AFTER_ONE_BATCH, elsewhere, pdf

import rag.ingest
from rag import config, store


@pytest.fixture
def embedded(library, monkeypatch):
    """The texts that were embedded, the slow part."""
    texts: list[str] = []
    monkeypatch.setattr(rag.ingest, "embed", lambda t: texts.extend(t) or fake_embed(t))
    config.PDF_DIR.mkdir()
    return texts


def write(name: str, data: bytes) -> None:
    (config.PDF_DIR / name).write_bytes(data)


def ingest(**options) -> dict:
    """Run it, and return the whole index."""
    rag.ingest.ingest(config.PDF_DIR, **options)
    data = store.get_collection().get(include=["documents", "metadatas", "embeddings"])
    rows = zip(data["ids"], data["documents"], data["metadatas"], (list(v) for v in data["embeddings"]))
    return {chunk_id: row for chunk_id, *row in rows}


def test_only_new_changed_and_removed_documents_are_touched(embedded, capsys):
    for name, page in (("same.pdf", 1), ("changes.pdf", 2), ("goes.pdf", 3)):
        write(name, pdf(page))
    ingest()
    assert len(embedded) == 3

    embedded.clear()
    write("changes.pdf", pdf(4, 5))
    write("new.pdf", pdf(6))
    (config.PDF_DIR / "goes.pdf").unlink()
    capsys.readouterr()
    index = ingest()
    assert [t.split("page ")[1] for t in embedded] == ["4.", "5.", "6."]
    out = capsys.readouterr().out
    assert "same.pdf: unchanged, 1 chunks" in out and "goes.pdf: taken out of the index" in out
    assert "Indexed 4 chunks from 3 of 3 PDFs" in out
    assert index == ingest(rebuild=True)  # the same as from scratch
    assert store.keyword_ranking("fox", 9) and "goes.pdf:p1:c0" not in store.keyword_ranking("fox", 9)


def test_when_nothing_changed_the_index_is_not_written(embedded):
    write("a.pdf", pdf(1))
    ingest()
    before = (config.DB_DIR / "version").read_text()
    ingest()
    assert (config.DB_DIR / "version").read_text() == before
    assert len(embedded) == 1


def test_an_uploaded_document_is_not_indexed_again(embedded, library):
    library.add_pdf("a.pdf", pdf(1, 2))
    index = ingest()
    assert embedded == []
    assert index == ingest(rebuild=True)


@pytest.mark.parametrize(
    "setting, value", [("EMBED_MODEL", "other"), ("EMBED_REVISION", "other"), ("CHUNK_SIZE", 400), ("CHUNK_OVERLAP", 9)]
)
def test_a_changed_setting_indexes_everything_again(embedded, monkeypatch, setting, value):
    write("a.pdf", pdf(1))
    ingest()
    monkeypatch.setattr(config, setting, value)
    # Another model can have vectors of another size, which the old collection would refuse.
    monkeypatch.setattr(rag.ingest, "embed", lambda t: embedded.extend(t) or [[1.0, 0.0]] * len(t))
    ingest()
    assert len(embedded) == 2


def test_a_document_that_became_unreadable_leaves_the_index(embedded, capsys):
    write("a.pdf", pdf(1))
    write("b.pdf", pdf(2))
    ingest()
    write("b.pdf", b"damaged")
    assert {row[1]["source"] for row in ingest().values()} == {"a.pdf"}
    assert "b.pdf: can't be read" in capsys.readouterr().out


def test_an_index_from_before_this_was_recorded_is_built_again(embedded, monkeypatch):
    write("a.pdf", pdf(1))
    with monkeypatch.context() as m:
        m.setattr(rag.ingest, "fingerprint", lambda data: "")
        ingest()
    ingest()
    assert len(embedded) == 2


def test_after_a_killed_run_the_next_one_repairs_the_index(embedded):
    write("good.pdf", make_pdf("Cats sleep for most of the day."))
    ingest()
    write("new.pdf", pdf(1, 2, 3))
    assert elsewhere(KILLED_AFTER_ONE_BATCH + "rag.ingest.ingest(config.PDF_DIR)") == 9
    embedded.clear()
    index = ingest()
    assert len(embedded) == 3  # not good.pdf
    assert index == ingest(rebuild=True)


def test_removing_every_pdf_empties_the_index(embedded, capsys):
    write("a.pdf", pdf(1))
    ingest()
    (config.PDF_DIR / "a.pdf").unlink()
    assert ingest() == {}
    assert "a.pdf: taken out of the index" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="No PDFs found"):
        ingest()


def test_removed_pdfs_are_forgotten_even_if_the_rest_is_unreadable(embedded):
    write("a.pdf", pdf(1))
    write("b.pdf", pdf(2))
    ingest()
    (config.PDF_DIR / "a.pdf").unlink()
    write("b.pdf", b"damaged")
    with pytest.raises(SystemExit, match="none of the PDFs"):
        ingest()
    assert {m["source"] for m in store.get_collection().get()["metadatas"]} == {"b.pdf"}


def test_a_folder_that_does_not_exist_changes_nothing(embedded, tmp_path):
    write("a.pdf", pdf(1))
    index = ingest()
    with pytest.raises(SystemExit, match="No PDFs found"):
        rag.ingest.ingest(tmp_path / "mistyped")
    assert ingest() == index
