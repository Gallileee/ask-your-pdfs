"""Build the index from a folder of PDFs: chunks -> embeddings -> Chroma."""

from pathlib import Path

from pypdf.errors import PyPdfError

from . import config
from .pdf import Chunk, chunk_pdf
from .store import add_chunks, embed, index_change, index_lock, reset_collection


def ingest(pdf_dir: Path = config.PDF_DIR) -> None:
    with index_lock():  # from the first look at the folder, or an upload finished meanwhile would be lost
        _ingest(pdf_dir)


def _ingest(pdf_dir: Path) -> None:
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {pdf_dir}")

    # Read everything before touching the index: a PDF that can't be read must not
    # leave the user with an empty or half-built one.
    readable: list[tuple[str, list[Chunk]]] = []
    for pdf in pdfs:
        try:
            chunks = chunk_pdf(pdf)
        except PyPdfError as e:  # empty, damaged or password-protected
            print(f"  {pdf.name}: can't be read ({e}), skipped")
            continue
        if not chunks:
            print(f"  {pdf.name}: no extractable text (scanned PDF?), skipped")
            continue
        readable.append((pdf.name, chunks))
    if not readable:
        raise SystemExit(f"Nothing to index: none of the PDFs in {pdf_dir} has readable text. The index was not changed.")

    # The slow part, and the one that can fail (a model to download), also comes first.
    vectors = [embed([c.text for c in chunks]) for _, chunks in readable]

    # Rebuilding from scratch keeps the index in sync when PDFs are removed or changed.
    with index_change():
        reset_collection()
        for (_, chunks), embeddings in zip(readable, vectors):
            add_chunks(chunks, embeddings)

    total = 0
    for name, chunks in readable:
        pages = len({c.page for c in chunks})
        print(f"  {name}: {pages} pages -> {len(chunks)} chunks")
        total += len(chunks)

    print(f"Indexed {total} chunks from {len(readable)} of {len(pdfs)} PDFs into {config.DB_DIR}")
