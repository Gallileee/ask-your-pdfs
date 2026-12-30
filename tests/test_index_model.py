"""An index only works with the embedding model that made it. A real Chroma, fake embedding models."""

import pytest
from conftest import fake_embed, make_pdf
from mcp.server.mcpserver.exceptions import ToolError

import mcp_server
import rag.ingest
from rag import config, store

TOPICS = {"a": "bees", "b": "ships", "c": "clocks"}
TEXTS = {f"{n}.pdf": f"Document {n} is about {topic} and nothing else at all." for n, topic in TOPICS.items()}


def other_embed(texts):  # vectors of the same size, but with another meaning
    return [v[5:] + v[:5] for v in fake_embed(texts)]


@pytest.fixture
def use(library, monkeypatch):
    """Switch the embedding model, as MODELS or EMBED_MODEL does."""

    def switch(name: str) -> None:
        monkeypatch.setattr(config, "EMBED_MODEL", name)
        monkeypatch.setattr(config, "EMBED_REVISION", "1234567890" * 4)
        for module in (library, store, rag.ingest):
            monkeypatch.setattr(module, "embed", other_embed if name == "other/model" else fake_embed)

    monkeypatch.setattr(config, "SEARCH_MODE", "vector")
    monkeypatch.setattr(config, "QUERY_PREFIX", "")  # so that a question can be the same as a text
    config.PDF_DIR.mkdir()
    switch("first/model")
    return switch


def write(*names: str) -> None:
    for name in names:
        (config.PDF_DIR / name).write_bytes(make_pdf(TEXTS[name]))


def forget_models(*names: str) -> None:
    """Make these documents look as if they had been indexed before the model was recorded."""
    collection = store.get_collection()
    for name in names:
        data = collection.get(where={"source": name}, include=["documents", "metadatas", "embeddings"])
        collection.delete(ids=data["ids"])
        metadatas = [{k: v for k, v in m.items() if k != "model"} for m in data["metadatas"]]
        collection.add(ids=data["ids"], documents=data["documents"], embeddings=data["embeddings"], metadatas=metadatas)


def found(name: str) -> bool:
    best = store.search(TEXTS[name], k=1)[0]
    return best.source == name and best.similarity > 0.99


def test_a_search_with_another_model_is_refused_until_ingest_has_run(use):
    write("a.pdf", "b.pdf")
    rag.ingest.ingest(config.PDF_DIR)
    assert found("a.pdf")
    use("other/model")
    with pytest.raises(SystemExit) as e:
        store.search("bees")
    assert all(part in str(e.value) for part in ("first/model", "other/model", "`python ingest.py`"))
    rag.ingest.ingest(config.PDF_DIR)
    assert found("a.pdf") and found("b.pdf")


@pytest.mark.parametrize("setting, value", [("EMBED_REVISION", "f" * 40), ("PASSAGE_PREFIX", "passage: ")])
def test_the_revision_and_the_prefix_count_too(use, monkeypatch, setting, value):
    write("a.pdf")
    rag.ingest.ingest(config.PDF_DIR)
    monkeypatch.setattr(config, setting, value)
    with pytest.raises(SystemExit, match=value[:7]):
        store.search("bees")


@pytest.mark.parametrize("recorded", [True, False])
def test_an_upload_with_another_model_is_rejected_and_changes_nothing(use, library, recorded):
    library.add_pdf("a.pdf", make_pdf(TEXTS["a.pdf"]))
    if not recorded:
        forget_models("a.pdf")
    use("other/model")
    with pytest.raises(library.Rejected, match="other/model.*python ingest.py"):
        library.add_pdf("b.pdf", make_pdf(TEXTS["b.pdf"]))
    assert [d.name for d in library.list_documents()] == ["a.pdf"]
    assert [p.name for p in config.PDF_DIR.iterdir()] == ["a.pdf"]
    library.remove_pdf("a.pdf")  # needs no model, and an empty index fits every model
    library.add_pdf("b.pdf", make_pdf(TEXTS["b.pdf"]))
    assert found("b.pdf")


def test_an_older_index_goes_on_working_with_its_model(use, library, monkeypatch):
    write("a.pdf", "b.pdf")
    rag.ingest.ingest(config.PDF_DIR)
    forget_models("a.pdf", "b.pdf")
    (config.PDF_DIR / "b.pdf").unlink()  # it doesn't take the files
    monkeypatch.setattr(config, "CHUNK_SIZE", 700)  # nor the same settings
    assert found("a.pdf") and found("b.pdf")
    library.add_pdf("c.pdf", make_pdf(TEXTS["c.pdf"]))
    assert found("a.pdf") and found("c.pdf")


def test_an_older_index_of_another_model_is_refused(use):
    write("a.pdf")
    rag.ingest.ingest(config.PDF_DIR)
    forget_models("a.pdf")
    use("other/model")
    with pytest.raises(SystemExit, match="other/model.*python ingest.py"):
        store.search("bees")
    rag.ingest.ingest(config.PDF_DIR)
    assert found("a.pdf")


@pytest.mark.parametrize("now", ["first/model", "other/model"])
def test_ingest_repairs_an_index_that_is_mixed_already(use, now):
    write("a.pdf")
    rag.ingest.ingest(config.PDF_DIR)
    forget_models("a.pdf")
    use("other/model")
    write("b.pdf")
    chunks = rag.ingest.chunk_pdf(config.PDF_DIR / "b.pdf")
    store.add_chunks(chunks, other_embed([c.text for c in chunks]))
    forget_models("b.pdf")
    use(now)
    with pytest.raises(SystemExit, match="python ingest.py"):
        store.search("bees")
    rag.ingest.ingest(config.PDF_DIR)
    assert found("a.pdf") and found("b.pdf")
    assert store.get_collection().count() == 2


@pytest.mark.parametrize("tool", [mcp_server.search_documents, mcp_server.ask_documents])
def test_the_mcp_server_reports_an_index_it_cannot_use(use, tool):
    with pytest.raises(ToolError, match="The vector store is empty"):  # SystemExit would end the server
        tool("bees")
    write("a.pdf")
    rag.ingest.ingest(config.PDF_DIR)
    use("other/model")
    with pytest.raises(ToolError, match="first/model.*other/model.*python ingest.py"):
        tool("bees")
