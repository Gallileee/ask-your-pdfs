"""Add, list and remove single PDFs while the app runs (ingest.py rebuilds the whole index).

An upload is treated as hostile. It is checked, read in a separate process and embedded before
anything changes; only then do the file and its chunks go in, both or neither.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from filelock import Timeout

from . import config
from .pdf import Chunk, fingerprint
from .store import (
    CHANGING,
    add_chunks,
    embed,
    get_collection,
    index_change,
    index_lock,
    index_version,
    other_model,
    settle,
    tidy_up,
)

Progress = Callable[[float, str], None]  # share done (0 to 1), what is happening
PART = ".part"  # suffix of files that aren't documents (yet, or any more)


class Rejected(Exception):
    """The request can't be done; the message is for the user."""


@dataclass
class Document:
    name: str
    pages: int  # pages with text
    chunks: int  # 0: in the folder, but not in the index
    size: int | None  # bytes; None: in the index, but the file is gone


def safe_name(name: str) -> str:
    """A file name from the browser, made harmless: no folders, control or special characters."""
    name = unicodedata.normalize("NFC", name).replace("\\", "/").rsplit("/", 1)[-1]
    stem, dot, extension = name.rpartition(".")
    if not dot or extension.strip().lower() != "pdf":
        raise Rejected("only .pdf files can be added")
    # Square brackets and commas would break citations like [file.pdf, p. 3]. Everything in Unicode's
    # category C (control characters, right-to-left overrides) could make the name look like another one.
    stem = "".join(" " if c in '[],<>:"|?*' or unicodedata.category(c)[0] == "C" else c for c in stem)
    stem = re.sub(r"\s+", " ", stem).strip(" .")
    while len(stem.encode("utf-8")) > 150:  # file systems allow 255 bytes
        stem = stem[:-1].rstrip(" .")
    if not stem:
        raise Rejected("the file needs a name")
    if re.fullmatch(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", stem, re.IGNORECASE):  # devices on Windows
        stem = "_" + stem
    return f"{stem}.pdf"


def list_documents() -> list[Document]:
    settle()
    return _documents()


def _documents() -> list[Document]:
    # For callers that hold the lock themselves, where settle would wait for it in vain.
    version = index_version()
    count = _indexed.__wrapped__ if version.endswith(CHANGING) else _indexed  # half a change isn't worth remembering
    indexed = count(version, config.DB_DIR)
    sizes = {p.name: p.stat().st_size for p in config.PDF_DIR.glob("*.pdf")}
    names = sorted({*indexed, *sizes}, key=str.casefold)
    return [Document(n, *indexed.get(n, (0, 0)), sizes.get(n)) for n in names]


@lru_cache(maxsize=1)
def _indexed(version: str, db_dir: Path) -> dict[str, tuple[int, int]]:
    """The pages and chunks of each document. The web UI asks at every click, and it means reading
    every chunk's metadata, so it is done again only when the index has changed."""
    chunks: dict[str, int] = defaultdict(int)
    pages: dict[str, set[int]] = defaultdict(set)
    for meta in get_collection().get(include=["metadatas"])["metadatas"]:
        chunks[meta["source"]] += 1
        pages[meta["source"]].add(meta["page"])
    return {name: (len(pages[name]), n) for name, n in chunks.items()}


def add_pdf(name: str, data: bytes, progress: Progress = lambda share, text: None) -> Document:
    """Add one PDF. Raises Rejected, or whatever went wrong, with the folder and the index as they were.
    `progress` may raise too: Streamlit stops a script that way when the user leaves the page."""
    name = safe_name(name)
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise Rejected(f"it is larger than {config.MAX_UPLOAD_MB} MB")
    if b"%PDF-" not in data[:1024]:  # where PDF readers look for it too
        raise Rejected("it is not a PDF")

    with _turn(progress):
        if problem := other_model():
            raise Rejected(problem[0].lower() + problem[1:].rstrip("."))
        known = _find_in_folder(name, data)
        name = known.name if known else name
        progress(0.0, "Reading the PDF")
        with _part_file(data) as part:
            made_from = fingerprint(data)
            chunks, on_page = [], Counter()  # numbered on each page, as ingest.py does
            for text, page in _read(part):
                chunks.append(Chunk(f"{name}:p{page}:c{on_page[page]}", text, name, page, made_from))
                on_page[page] += 1
            vectors: list[list[float]] = []
            for i in range(0, len(chunks), 32):
                progress(i / len(chunks), f"Indexing: {i} of {len(chunks)} excerpts")
                vectors += embed([config.PASSAGE_PREFIX + c.text for c in chunks[i : i + 32]])
            _commit(name, None if known else part, chunks, vectors)
    return Document(name, len({c.page for c in chunks}), len(chunks), len(data))


def remove_pdf(name: str) -> None:
    """Delete a document from the index and its file from the folder."""
    try:
        with index_lock(timeout=5):
            tidy_up()
            if name not in {d.name for d in _documents()}:  # also stops names like ../../x
                raise Rejected("it has already been removed")
            file, aside = config.PDF_DIR / name, config.PDF_DIR / f".removed-{os.getpid()}{PART}"
            with index_change():
                if file.exists():
                    file.replace(aside)  # fails before anything has changed if the file is open in Windows
                try:
                    get_collection().delete(where={"source": name})
                except BaseException:
                    if aside.exists():
                        aside.replace(file)
                    raise
            aside.unlink(missing_ok=True)
    except Timeout:
        raise Rejected("a document is being added right now; try again when it is done") from None
    except PermissionError:
        raise Rejected("the file is open in another program") from None


@contextmanager
def _turn(progress: Progress):
    """Wait until no other upload is running, in this process or another one."""
    lock = index_lock(timeout=1)
    while True:
        try:
            lock.acquire()
            break
        except Timeout:
            progress(0.0, "Waiting for another upload to finish")
    try:
        tidy_up()
        yield
    finally:
        lock.release()


def _find_in_folder(name: str, data: bytes) -> Path | None:
    """The same file, if it is in the folder but not in the index: copied by hand, or an upload was
    interrupted. Rejects a file that is indexed already, and a name that belongs to another one."""
    indexed = {d.name for d in _documents() if d.chunks}
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).digest()
    for file in config.PDF_DIR.iterdir():
        if file.suffix.lower() == ".pdf" and file.is_file() and file.stat().st_size == len(data):
            if hashlib.sha256(file.read_bytes()).digest() == digest:
                if file.name not in indexed:
                    return file
                raise Rejected(f"the same file is already there as {file.name}")
    taken = {f.name for f in config.PDF_DIR.iterdir()} | indexed
    if name.casefold() in {n.casefold() for n in taken}:
        raise Rejected(f"there is another document called {name}; remove it first or rename this one")
    return None


@contextmanager
def _part_file(data: bytes):
    """The upload as a temporary file in the PDF folder, so that moving it into place can't fail half way."""
    for old in config.PDF_DIR.glob(f".*{PART}"):  # left by a process that was killed; we hold the lock
        old.unlink(missing_ok=True)
    handle, path = tempfile.mkstemp(prefix=".upload-", suffix=PART, dir=config.PDF_DIR)
    try:
        with os.fdopen(handle, "wb") as f:
            f.write(data)
        yield Path(path)
    finally:
        Path(path).unlink(missing_ok=True)


def _read(path: Path) -> list[tuple[str, int]]:
    """The text chunks of the PDF with their pages, read in a process that can be stopped."""
    try:
        done = subprocess.run(
            [sys.executable, "-m", "rag.pdf", str(path.resolve())],
            cwd=config.ROOT, stdin=subprocess.DEVNULL, capture_output=True, timeout=config.READ_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise Rejected(f"reading it took more than {config.READ_TIMEOUT} seconds") from None
    try:
        result = json.loads(done.stdout)
    except ValueError:  # the process crashed, for example without memory
        raise Rejected("the PDF can't be read") from None
    if "error" in result:
        raise Rejected(result["error"])
    return [(text, page) for text, page in result["chunks"]]


def _commit(name: str, part: Path | None, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    """Move the file into the folder (unless it is there already: part is None) and index its chunks."""
    file = config.PDF_DIR / name
    if part and file.exists():  # someone copied it there while we were busy
        raise Rejected(f"there is another document called {name}")
    with index_change():
        try:
            if part:
                part.replace(file)
            add_chunks(chunks, vectors)
        except BaseException:
            try:
                get_collection().delete(where={"source": name})
            finally:
                if part:
                    file.unlink(missing_ok=True)
            raise
