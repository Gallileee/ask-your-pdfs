"""Bring the index in line with a folder of PDFs: chunks -> embeddings -> Chroma.

Documents that haven't changed since they were indexed are kept as they are.
"""

from collections import defaultdict
from pathlib import Path

from pypdf.errors import PyPdfError

from . import config
from .pdf import Chunk, chunk_pdf, fingerprint
from .store import add_chunks, embed, get_collection, index_change, index_lock, other_model, reset_collection, tidy_up


def ingest(pdf_dir: Path = config.PDF_DIR, rebuild: bool = False) -> None:
    with index_lock():  # from the first look at the folder, or an upload finished meanwhile would be lost
        _ingest(pdf_dir, rebuild)


def _indexed() -> dict[str, list[str | None]]:
    """What the documents in the index were made from, once per chunk. None: indexed before that was recorded."""
    tidy_up()  # after a run that was killed: what is left is complete
    found = defaultdict(list)
    for meta in get_collection().get(include=["metadatas"])["metadatas"]:
        found[meta["source"]].append(meta.get("made_from"))
    return dict(found)


def _ingest(pdf_dir: Path, rebuild: bool) -> None:
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        # A folder that doesn't exist is rather a mistyped PDF_DIR than a wish to forget everything.
        if not pdf_dir.is_dir() or not _forget_removed(_indexed(), set()):
            raise SystemExit(f"No PDFs found in {pdf_dir}")
        return

    # A rebuild doesn't even look at the index, so it also helps when the index is damaged.
    before = {} if rebuild else _indexed()
    if before and (problem := other_model()):
        print(f"  {problem.partition(' Run ')[0]} Every document is indexed again.")
        before = {name: [] for name in before}  # keeps none, so that _change starts from an empty index

    # Read everything before touching the index: a PDF that can't be read must not
    # leave the user with an empty or half-built one.
    kept: dict[str, int] = {}
    readable: list[tuple[str, list[Chunk]]] = []
    for pdf in pdfs:
        made_from = fingerprint(pdf.read_bytes())  # first: if the file changes now, the next run notices
        if made_from in before.get(pdf.name, []):
            kept[pdf.name] = len(before[pdf.name])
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
        rest = "Nothing else" if _forget_removed(before, {p.name for p in pdfs}) else "Nothing"
        raise SystemExit(f"Nothing to index: none of the PDFs in {pdf_dir} has readable text. {rest} was changed in the index.")

    # The slow part, and the one that can fail (a model to download), also comes first.
    vectors = [embed([config.PASSAGE_PREFIX + c.text for c in chunks]) for _, chunks in readable]

    gone = before.keys() - kept.keys()  # removed from the folder, or about to be added again
    if gone or readable or rebuild:
        _change(readable, vectors, gone if kept else None)

    for name in sorted(gone - {name for name, _ in readable}):
        print(f"  {name}: taken out of the index")
    for name, chunks in readable:
        print(f"  {name}: {len({c.page for c in chunks})} pages -> {len(chunks)} chunks")
    total = sum(kept.values()) + sum(len(chunks) for _, chunks in readable)
    print(f"Indexed {total} chunks from {len(kept) + len(readable)} of {len(pdfs)} PDFs into {config.DB_DIR}")


def _forget_removed(before: dict[str, list[str | None]], in_folder: set[str]) -> bool:
    """When there is nothing to index: take out the documents whose files are gone. Returns whether there were any."""
    removed = before.keys() - in_folder
    if removed:
        _change([], [], removed if before.keys() - removed else None)
    for name in sorted(removed):
        print(f"  {name}: taken out of the index")
    return bool(removed)


def _change(readable: list[tuple[str, list[Chunk]]], vectors: list[list[list[float]]], gone: set[str] | None) -> None:
    """Replace the documents in `gone`, or everything if it is None: a new model can have vectors of another size."""
    with index_change():
        if gone is None:
            reset_collection()
        for name in gone or ():
            get_collection().delete(where={"source": name})
        for (_, chunks), embeddings in zip(readable, vectors):
            add_chunks(chunks, embeddings)
