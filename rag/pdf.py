"""PDF -> text (per page) -> overlapping chunks.

Also a small program, `python -m rag.pdf file.pdf`, which prints the chunks as JSON. PDFs uploaded
in the web UI are read that way: a file made to hang or crash the reader only takes that process
down, and the caller can stop it after a while (see rag/library.py).
"""

import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf import __version__ as pypdf_version
from pypdf.errors import FileNotDecryptedError, WrongPasswordError

from . import config


@dataclass
class Chunk:
    id: str
    text: str
    source: str  # PDF filename
    page: int  # 1-based, as printed in a PDF viewer
    made_from: str = ""  # fingerprint() of the file


def fingerprint(data: bytes) -> str:
    """Stands for everything a document's chunks and embeddings depend on: the file, the settings and the
    code in this module. While it is the same, ingest.py doesn't have to index the document again."""
    settings = [config.EMBED_MODEL, config.EMBED_REVISION, config.PASSAGE_PREFIX, config.CHUNK_SIZE, config.CHUNK_OVERLAP, pypdf_version]
    code = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(json.dumps(settings).encode() + hashlib.sha256(code).digest() + data).hexdigest()


def clean(text: str) -> str:
    # NFKC turns ligatures like "ﬁ" into "fi"; then re-join words hyphenated at line ends
    # and collapse all whitespace so chunk sizes are meaningful.
    text = unicodedata.normalize("NFKC", text)
    # Damaged fonts can produce half a surrogate pair, which can't be stored as UTF-8, and null characters.
    text = text.encode("utf-8", "ignore").decode("utf-8").replace("\0", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def split_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Pack sentences into chunks of ~`size` chars; each chunk starts with the last
    ~`overlap` chars of whole sentences from the previous one."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    # A "sentence" longer than a chunk (tables, references) is cut on word boundaries.
    pieces: list[str] = []
    for s in sentences:
        while len(s) > size:
            cut = s.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            pieces.append(s[:cut])
            s = s[cut:].lstrip()
        if s:
            pieces.append(s)

    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and len(" ".join(current + [piece])) > size:
            chunks.append(" ".join(current))
            tail: list[str] = []
            for prev in reversed(current):
                if len(" ".join([prev] + tail)) > overlap:
                    break
                tail.insert(0, prev)
            if not tail:  # last sentence alone is longer than the overlap: take its last words
                last = current[-1]
                tail = [last[last.find(" ", len(last) - overlap) + 1 :]]
            # Overlap is a nice-to-have, the size limit is not: if the overlap plus a
            # long piece (e.g. a cut-up table row) would overflow, start without it.
            if len(" ".join(tail + [piece])) > size:
                tail = []
            current = tail
        current.append(piece)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pdf(path: Path) -> list[Chunk]:
    reader = PdfReader(path)
    chunks: list[Chunk] = []
    # Chunks never cross a page boundary, so every chunk has exactly one page to cite.
    for page_no, page in enumerate(reader.pages, start=1):
        text = clean(page.extract_text() or "")
        if len(text) < 30:  # blank or image-only page
            continue
        for i, part in enumerate(split_text(text)):
            chunks.append(Chunk(f"{path.name}:p{page_no}:c{i}", part, path.name, page_no))
    return chunks


def read_untrusted(path: Path) -> dict:
    """The chunks of an uploaded PDF as {"chunks": [[text, page], ...]}, or {"error": why it can't be used}."""
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            return {"error": "it is protected by a password"}
        pages = len(reader.pages)
        if pages > config.MAX_UPLOAD_PAGES:
            return {"error": f"it has {pages} pages, the limit is {config.MAX_UPLOAD_PAGES}"}
        chunks = chunk_pdf(path)
    except (FileNotDecryptedError, WrongPasswordError):
        return {"error": "it is protected by a password"}
    except Exception as e:  # pypdf raises all kinds of errors on a damaged file
        return {"error": f"it is damaged or made in a way that can't be read ({type(e).__name__})"}
    if not chunks:
        return {"error": "it has no text; scanned documents need OCR first"}
    if len(chunks) > config.MAX_UPLOAD_CHUNKS:
        return {"error": f"it has too much text ({len(chunks)} excerpts, the limit is {config.MAX_UPLOAD_CHUNKS})"}
    return {"chunks": [[c.text, c.page] for c in chunks]}


if __name__ == "__main__":
    result = json.dumps(read_untrusted(Path(sys.argv[1])))  # plain ASCII, whatever the console's encoding
    print(result)
