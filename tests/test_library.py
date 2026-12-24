"""Adding and removing PDFs, with files made to break it. A real Chroma, a fake embedding model."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import fake_embed, make_pdf

from rag import config, store
from rag.library import Rejected, safe_name

TEXT = "The quick brown fox jumps over the lazy dog, page {}."


def pdf(*numbers: int, **kwargs) -> bytes:
    return make_pdf(*(TEXT.format(n) for n in numbers or (1,)), **kwargs)


def state(library):
    """Everything that must not change when something fails."""
    files = sorted(p.name for p in config.PDF_DIR.iterdir()) if config.PDF_DIR.exists() else []
    return files, sorted(store.get_collection().get()["ids"])


def test_add_list_search_and_remove(library):
    seen = []
    added = library.add_pdf("Fox.PDF", pdf(1, 2), lambda share, text: seen.append(share))
    assert (added.name, added.pages, added.chunks) == ("Fox.pdf", 2, 2)
    assert library.list_documents() == [added]
    assert (config.PDF_DIR / "Fox.pdf").read_bytes() == pdf(1, 2)
    assert seen == sorted(seen) and seen[0] == 0

    assert {h.citation for h in store.search("quick fox", mode="hybrid")} == {"[Fox.pdf, p. 1]", "[Fox.pdf, p. 2]"}
    library.add_pdf("cats.pdf", make_pdf("Cats sleep for most of the day and night."))
    assert store.keyword_ranking("cats", 5) == ["cats.pdf:p1:c0"]  # the keyword index has noticed the change

    library.remove_pdf("Fox.pdf")
    assert [d.name for d in library.list_documents()] == ["cats.pdf"]
    assert store.keyword_ranking("fox", 5) == []
    assert state(library) == (["cats.pdf"], ["cats.pdf:p1:c0"])


@pytest.mark.parametrize(
    "given, safe",
    [
        ("report.pdf", "report.pdf"),
        ("../../app.pdf", "app.pdf"),
        ("C:\\Windows\\evil.pdf", "evil.pdf"),
        ("/etc/passwd.PDF", "passwd.pdf"),
        ("..pdf.pdf", "pdf.pdf"),
        ("[a, b].pdf", "a b.pdf"),
        ("a\x00b\n\u202ec.pdf", "a b c.pdf"),
        ("CON.pdf", "_CON.pdf"),
        ("nul.tar.pdf", "_nul.tar.pdf"),
        ("výroční zpráva 2026.pdf", "výroční zpráva 2026.pdf"),
        ("x" * 500 + ".pdf", "x" * 150 + ".pdf"),
        ("ž" * 500 + ".pdf", "ž" * 75 + ".pdf"),
    ],
)
def test_file_names_are_made_safe(given, safe):
    assert safe_name(given) == safe


@pytest.mark.parametrize("name", ["", ".pdf", "...pdf", "notes.txt", "pdf", "a.pdf/", "a.pdf.exe", "[].pdf"])
def test_names_that_cannot_be_used(name):
    with pytest.raises(Rejected):
        safe_name(name)


@pytest.mark.parametrize(
    "data, reason",
    [
        (b"", "not a PDF"),
        (b"MZ\x90 a program called report.pdf", "not a PDF"),
        (b"%PDF-1.7\n" + b"\x00" * 500, "damaged"),
        (pdf(1, 2)[:300], "damaged"),
        (pdf(1, password="secret"), "password"),
        (make_pdf(""), "no text"),
        (pdf(1, 2, 3, 4), "4 pages, the limit is 3"),
        (pdf(1) + b" " * 1024 * 1024, "larger than 1 MB"),
    ],
    ids=["empty", "program", "only a header", "cut off", "encrypted", "scanned", "too long", "too large"],
)
def test_unusable_files_are_refused_and_change_nothing(library, monkeypatch, data, reason):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 1)
    monkeypatch.setenv("MAX_UPLOAD_PAGES", "3")  # for the process that reads the file
    library.add_pdf("good.pdf", pdf(9))
    before = state(library)
    with pytest.raises(Rejected, match=reason):
        library.add_pdf("bad.pdf", data)
    assert state(library) == before


def test_a_pdf_with_an_empty_password_is_readable(library):
    assert library.add_pdf("open.pdf", pdf(1, password="")).chunks == 1


def test_too_much_text_is_refused(library, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_CHUNKS", "1")
    with pytest.raises(Rejected, match="too much text"):
        library.add_pdf("long.pdf", pdf(1, 2))


def test_a_file_that_takes_too_long_is_given_up(library, monkeypatch):
    monkeypatch.setattr(config, "READ_TIMEOUT", 0.01)
    with pytest.raises(Rejected, match="took more than"):
        library.add_pdf("slow.pdf", pdf())
    assert state(library) == ([], [])


def test_duplicates_are_refused(library):
    library.add_pdf("a.pdf", pdf(1))
    with pytest.raises(Rejected, match="same file is already there as a.pdf"):
        library.add_pdf("b.pdf", pdf(1))
    with pytest.raises(Rejected, match="another document called A.pdf"):
        library.add_pdf("A.pdf", pdf(2))
    assert len(library.list_documents()) == 1


class Stopped(BaseException):
    """Like Streamlit's signal to stop the script: not an Exception."""


@pytest.mark.parametrize("error", [RuntimeError, Stopped])
@pytest.mark.parametrize("where", ["embed", "index", "progress"])
def test_a_failure_half_way_changes_nothing(library, monkeypatch, where, error):
    library.add_pdf("good.pdf", pdf(9))
    before = state(library)

    def fail(*_):
        raise error

    def add_and_fail(chunks, vectors):
        store.add_chunks(chunks[:1], vectors[:1])
        raise error

    if where == "embed":
        monkeypatch.setattr(library, "embed", fail)
    if where == "index":
        monkeypatch.setattr(library, "add_chunks", add_and_fail)
    with pytest.raises(error):
        library.add_pdf("new.pdf", pdf(1, 2), *([fail] if where == "progress" else []))

    assert state(library) == before
    with store.index_lock(timeout=0):  # and the next upload isn't blocked
        pass


def test_a_failed_removal_keeps_the_document(library, monkeypatch):
    library.add_pdf("a.pdf", pdf(1))
    before = state(library)

    class Broken:
        def get(self, **kwargs):
            return store.get_collection().get(**kwargs)

        def delete(self, **_):
            raise RuntimeError

    monkeypatch.setattr(library, "get_collection", Broken)
    with pytest.raises(RuntimeError):
        library.remove_pdf("a.pdf")
    assert state(library) == before


def test_only_listed_documents_can_be_removed(library, tmp_path):
    library.add_pdf("a.pdf", pdf(1))
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"keep me")
    for name in ("../outside.pdf", str(outside), "b.pdf"):
        with pytest.raises(Rejected, match="already been removed"):
            library.remove_pdf(name)
    assert outside.exists()


def test_two_uploads_at_once_take_turns(library, monkeypatch):
    running, most, waited, lock = 0, 0, [], threading.Event()

    def slow_embed(texts):
        nonlocal running, most
        running += 1
        most = max(most, running)
        lock.wait(1.5)
        running -= 1
        return fake_embed(texts)

    monkeypatch.setattr(library, "embed", slow_embed)
    results = []

    def upload(name, data):
        try:
            results.append(library.add_pdf(name, data, lambda share, text: waited.append(text)).name)
        except Rejected as e:
            results.append(str(e))

    # The last two are the same file: whoever comes second has to notice.
    uploads = [("a.pdf", pdf(1)), ("b.pdf", pdf(2)), ("c.pdf", pdf(2))]
    threads = [threading.Thread(target=upload, args=u) for u in uploads]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert most == 1
    assert "Waiting for another upload to finish" in waited
    assert "a.pdf" in results
    assert sum("same file is already there" in r for r in results) == 1
    assert len(library.list_documents()) == 2 and all(d.chunks == 1 for d in library.list_documents())


def test_removing_during_an_upload_is_refused(library, monkeypatch):
    library.add_pdf("a.pdf", pdf(1))
    real = library.index_lock
    monkeypatch.setattr(library, "index_lock", lambda timeout: real(timeout=0.1))
    with store.index_lock(), pytest.raises(Rejected, match="being added right now"):
        library.remove_pdf("a.pdf")
    assert len(library.list_documents()) == 1


def test_leftovers_of_a_killed_process_are_cleaned_up(library):
    config.PDF_DIR.mkdir()
    (config.PDF_DIR / ".upload-abc.part").write_bytes(b"half a file")
    library.add_pdf("a.pdf", pdf(1))
    assert [p.name for p in config.PDF_DIR.iterdir()] == ["a.pdf"]


def test_files_that_are_only_in_the_folder_or_only_in_the_index_are_listed(library):
    library.add_pdf("indexed.pdf", pdf(1))
    (config.PDF_DIR / "indexed.pdf").rename(config.PDF_DIR / "copied by hand.pdf")
    listed = {d.name: (d.chunks, d.size is None) for d in library.list_documents()}
    assert listed == {"copied by hand.pdf": (0, False), "indexed.pdf": (1, True)}
    library.remove_pdf("indexed.pdf")
    library.remove_pdf("copied by hand.pdf")
    assert state(library) == ([], [])


def elsewhere(code: str) -> int:
    """Run code in another process that uses the same folder and index. Returns its exit code."""
    setup = "import os; from conftest import *; import rag.ingest; rag.library.embed = rag.ingest.embed = fake_embed\n"
    env = {**os.environ, "PDF_DIR": str(config.PDF_DIR), "DB_DIR": str(config.DB_DIR)}
    env["PYTHONPATH"] = os.pathsep.join([str(config.ROOT), str(config.ROOT / "tests")])
    return subprocess.run([sys.executable, "-c", setup + code], env=env).returncode


def test_changes_made_by_another_process_are_noticed(library):
    # For example documents added in the web UI while the MCP server is running.
    def found() -> set[str]:
        by_mode = [{h.source for h in store.search("cats fox", mode=mode)} for mode in ("vector", "hybrid")]
        assert by_mode[0] == by_mode[1]
        return by_mode[0]

    library.add_pdf("fox.pdf", pdf(1))
    assert found() == {"fox.pdf"}
    elsewhere("rag.library.add_pdf('cats.pdf', make_pdf('Cats sleep for most of the day.'))")
    assert found() == {"fox.pdf", "cats.pdf"}
    elsewhere("rag.library.remove_pdf('fox.pdf')")
    assert found() == {"cats.pdf"}
    library.add_pdf("fox.pdf", pdf(1))
    assert found() == {"fox.pdf", "cats.pdf"}


# Ends the process like a crash or a power cut, after the first batch has been written.
KILLED_AFTER_ONE_BATCH = """
rag.store.BATCH = 1
real = rag.store.get_collection
class Dying:
    def __getattr__(self, name): return getattr(real(), name)
    def add(self, **chunks): real().add(**chunks); os._exit(9)
rag.store.get_collection = Dying
"""


def test_an_upload_killed_half_way_is_not_listed_as_complete_and_can_be_repeated(library, tmp_path):
    library.add_pdf("good.pdf", pdf(9))
    (tmp_path / "new.pdf").write_bytes(pdf(1, 2, 3))
    new = str(tmp_path / "new.pdf")
    assert elsewhere(KILLED_AFTER_ONE_BATCH + f"rag.library.add_pdf('new.pdf', open({new!r}, 'rb').read())") == 9
    assert len(store.get_collection().get()["ids"]) == 2  # one of its three chunks is there

    assert {d.name: d.chunks for d in library.list_documents()} == {"good.pdf": 1, "new.pdf": 0}
    assert {h.source for h in store.search("fox", mode="hybrid")} == {"good.pdf"}
    assert library.add_pdf("other name.pdf", pdf(1, 2, 3)).name == "new.pdf"  # the file is already there
    assert {d.name: d.chunks for d in library.list_documents()} == {"good.pdf": 1, "new.pdf": 3}


def test_an_upload_killed_at_the_very_end_is_found_by_a_process_that_was_already_running(library, tmp_path):
    library.add_pdf("good.pdf", pdf(9))
    assert len(store.search("fox", mode="vector")) == 1  # Chroma has the index in memory now
    (tmp_path / "new.pdf").write_bytes(pdf(1, 2, 3))
    new = str(tmp_path / "new.pdf")
    whole = KILLED_AFTER_ONE_BATCH.replace("BATCH = 1", "BATCH = 9")
    assert elsewhere(whole + f"rag.library.add_pdf('new.pdf', open({new!r}, 'rb').read())") == 9
    assert {d.name: d.chunks for d in library.list_documents()} == {"good.pdf": 1, "new.pdf": 3}
    assert len(store.search("fox", mode="vector")) == len(store.search("fox", mode="hybrid")) == 4


def test_the_next_upload_tidies_up_without_waiting(library, tmp_path):
    (tmp_path / "new.pdf").write_bytes(pdf(1, 2, 3))
    new = str(tmp_path / "new.pdf")
    assert elsewhere(KILLED_AFTER_ONE_BATCH + f"rag.library.add_pdf('new.pdf', open({new!r}, 'rb').read())") == 9
    start = time.monotonic()
    assert library.add_pdf("new.pdf", pdf(1, 2, 3)).chunks == 3
    assert time.monotonic() - start < 20
    assert len(store.get_collection().get()["ids"]) == 3


def test_ingest_killed_half_way_leaves_no_partial_document(library):
    library.add_pdf("new.pdf", pdf(1, 2, 3))
    assert elsewhere(KILLED_AFTER_ONE_BATCH + "rag.ingest.ingest(config.PDF_DIR, rebuild=True)") == 9
    assert [(d.name, d.chunks) for d in library.list_documents()] == [("new.pdf", 0)]
    assert (config.PDF_DIR / "new.pdf").exists()


def test_a_file_copied_by_hand_can_be_indexed_by_adding_it(library, monkeypatch):
    config.PDF_DIR.mkdir()
    (config.PDF_DIR / "by hand.pdf").write_bytes(pdf(1))
    monkeypatch.setattr(library, "add_chunks", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        library.add_pdf("x.pdf", pdf(1))
    assert (config.PDF_DIR / "by hand.pdf").exists()  # it wasn't ours to delete
    monkeypatch.setattr(library, "add_chunks", store.add_chunks)
    assert library.add_pdf("x.pdf", pdf(1)).name == "by hand.pdf"
    assert [(d.name, d.chunks) for d in library.list_documents()] == [("by hand.pdf", 1)]


@pytest.mark.parametrize("which, happens", [(1, False), (2, True)], ids=["before the change", "after it"])
def test_a_full_disk_when_writing_the_version_is_reported_truthfully(library, monkeypatch, which, happens):
    library.add_pdf("old.pdf", pdf(9))
    real, calls = Path.write_text, []

    def write_text(self, *args, **kwargs):
        calls.append(self.name)
        if self.name == "version" and calls.count("version") == which:
            raise OSError("no space left on device")
        return real(self, *args, **kwargs)

    for change in (lambda: library.add_pdf("new.pdf", pdf(1)), lambda: library.remove_pdf("old.pdf")):
        before = state(library)
        calls.clear()
        with monkeypatch.context() as m:
            m.setattr(Path, "write_text", write_text)
            if happens:
                change()
            else:
                with pytest.raises(OSError):
                    change()
        assert (state(library) != before) is happens
    names = [d.name for d in library.list_documents()]
    assert names == (["new.pdf"] if happens else ["old.pdf"])


def test_searching_while_the_index_is_rebuilt_never_fails(library):
    for i in range(3):
        library.add_pdf(f"{i}.pdf", pdf(i))
    done, problems, searches = threading.Event(), [], 0

    def rebuild():
        try:
            for _ in range(2):
                assert elsewhere("for _ in range(4): rag.ingest.ingest(config.PDF_DIR, rebuild=True)") == 0
        finally:
            done.set()

    thread = threading.Thread(target=rebuild)
    thread.start()
    while not done.is_set():
        try:
            searches += 1
            if (found := len(store.search("quick fox", mode="hybrid"))) != 3:
                problems.append(found)
        except BaseException as e:
            problems.append(repr(e))
    thread.join()
    assert searches > 10
    assert problems == []
