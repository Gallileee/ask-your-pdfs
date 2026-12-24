"""Bring the index in line with a folder of PDFs: chunks -> embeddings -> Chroma.

Documents that haven't changed since they were indexed are kept as they are.
"""

from collections import defaultdict
from pathlib import Path

from pypdf.errors import PyPdfError

from . import config
from .pdf import Chunk, chunk_pdf, fingerprint
from .store import add_chunks, embed, get_collection, index_change, index_lock, reset_collection, tidy_up


def ingest(pdf_dir: Path = config.PDF_DIR, rebuild: bool = False) -> None:
    with index_lock():  # from the first look at the folder, or an upload finished meanwhile would be lost
        _ingest(pdf_dir, rebuild)


def _indexed() -> tuple[set[str], dict[str, tuple[str, int]]]:
    """The names of all documents in the index, and what each complete one was made from and its number of chunks."""
    tidy_up()  # after a run that was killed
    found: dict[str, list[dict]] = defaultdict(list)
    for meta in get_collection().get(include=["metadatas"])["metadatas"]:
        found[meta["source"]].append(meta)
    complete = {}
    for name, metas in found.items():
        made_from = {m.get("made_from") for m in metas}  # None: indexed before this was recorded
        if len(made_from) == 1 and all(m.get("of") == len(metas) for m in metas):
            complete[name] = (made_from.pop(), len(metas))
    return set(found), complete


def _ingest(pdf_dir: Path, rebuild: bool) -> None:
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {pdf_dir}")

    # A rebuild doesn't even look at the index, so it also helps when the index is damaged.
    before, complete = (set(), {}) if rebuild else _indexed()

    # Read everything before touching the index: a PDF that can't be read must not
    # leave the user with an empty or half-built one.
    kept: dict[str, int] = {}
    readable: list[tuple[str, list[Chunk]]] = []
    for pdf in pdfs:
        made_from = fingerprint(pdf.read_bytes())  # first: if the file changes now, the next run notices
        if pdf.name in complete and complete[pdf.name][0] == made_from:
            kept[pdf.name] = complete[pdf.name][1]
            print(f"  {pdf.name}: unchanged, {kept[pdf.name]} chunks")
            continue
        try:
            chunks = chunk_pdf(pdf)
        except PyPdfError as e:  # empty, damaged or password-protected
            print(f"  {pdf.name}: can't be read ({e}), skipped")
            continue
        if not chunks:
            print(f"  {pdf.name}: no extractable text (scanned PDF?), skipped")
            continue
        for chunk in chunks:
            chunk.made_from = made_from
        readable.append((pdf.name, chunks))
    if not readable and not kept:
        raise SystemExit(f"Nothing to index: none of the PDFs in {pdf_dir} has readable text. The index was not changed.")

    # The slow part, and the one that can fail (a model to download), also comes first.
    vectors = [embed([c.text for c in chunks]) for _, chunks in readable]

    gone = before - kept.keys()  # removed from the folder, or about to be added again
    if gone or readable or rebuild:
        _change(readable, vectors, gone if kept else None)

    for name in sorted(gone - {name for name, _ in readable}):
        print(f"  {name}: taken out of the index")
    for name, chunks in readable:
        print(f"  {name}: {len({c.page for c in chunks})} pages -> {len(chunks)} chunks")
    total = sum(kept.values()) + sum(len(chunks) for _, chunks in readable)
    print(f"Indexed {total} chunks from {len(kept) + len(readable)} of {len(pdfs)} PDFs into {config.DB_DIR}")


def _change(readable: list[tuple[str, list[Chunk]]], vectors: list[list[list[float]]], gone: set[str] | None) -> None:
    """Replace the documents in `gone`, or everything if it is None: a new model can have vectors of another size."""
    with index_change():
        if gone is None:
            reset_collection()
        for name in gone or ():
            get_collection().delete(where={"source": name})
        for (_, chunks), embeddings in zip(readable, vectors):
            add_chunks(chunks, embeddings)
