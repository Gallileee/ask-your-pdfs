"""The page behind a citation: finding excerpts on it, and drawing it from files made to break it."""

import io
import subprocess
import unicodedata

import pytest
from conftest import make_pdf
from PIL import Image
from pypdf import PdfReader, PdfWriter

from rag import config, view
from rag.pdf import chunk_pdf
from rag.view import Unavailable, locate, show_page

FOX = "The quick brown fox jumps over the lazy dog."


def marked(found: view.PageView) -> list[tuple[int, int]]:
    """The pixels in the colour of the mark."""
    picture = Image.open(io.BytesIO(found.png)).convert("RGB")
    return [(i % picture.width, i // picture.width) for i, p in enumerate(picture.get_flattened_data()) if p == view.MARK]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PDF_DIR", tmp_path)
    return tmp_path


def on_page(excerpt: str, page: str) -> list[str]:
    ranges, _ = locate(excerpt, page)
    return [page[start:end] for start, end in ranges]


def test_the_excerpt_is_found_despite_line_ends_hyphens_and_ligatures():
    page = "Before.\r\nThe con\ufb01dence of se-\r\nmantic   search is mea\u00adsured. After."
    assert on_page("The confidence of semantic search is measured.", page) == [page[9:-8]]


def test_columns_read_in_another_order_are_found_in_parts():
    left, right = "the left column has a sentence of its own", "and the right column has a different one"
    assert on_page(f"{left} {right}", f"{right}\n{left}") == [left, right]


def test_of_two_similar_places_the_one_that_agrees_longer_is_marked():
    header, passage = "Risk Management Framework, page 7", "Risk Management Framework users should map risks first"
    assert on_page(passage, f"{header}\n{passage}") == [passage]


@pytest.mark.parametrize("form", ["NFC", "NFD"])
@pytest.mark.parametrize("text", ["Příliš žluťoučký kůň úpěl ďábelské ódy", "Việt Nam có nhiều thành phố", "한국어 문서를 검색하는 방법"])
def test_accents_stored_as_separate_characters_are_found(text, form):
    page = unicodedata.normalize(form, f"{text}. Another sentence.")
    found = on_page(unicodedata.normalize("NFC", text), page)
    assert [unicodedata.normalize("NFC", part) for part in found] == [text]


def test_characters_that_pdfium_returns_in_two_halves_are_found():
    bold = "".join(chr(0x1D400 + ord(c) - ord("A")) for c in "THEOREMABOUTRETRIEVAL")
    halves = bold.encode("utf-16-le", "surrogatepass")
    page = "x " + "".join(chr(int.from_bytes(halves[i : i + 2], "little")) for i in range(0, len(halves), 2)) + " y"
    ranges, share = locate("THEOREMABOUTRETRIEVAL", page)  # as clean() stores it
    assert (ranges, share) == ([(2, len(page) - 2)], 1.0)


@pytest.mark.parametrize("excerpt, page", [("", "text"), ("...", "text"), ("Cats sleep all day long, every day.", FOX), (FOX, "")])
def test_text_that_is_not_there_is_not_found(excerpt, page):
    assert locate(excerpt, page) == ([], 0.0)


@pytest.mark.parametrize("name", ["chain-of-thought", "nist-ai-rmf", "self-rag", "sentence-bert"])
def test_every_excerpt_of_the_samples_is_found_on_its_page(name):
    import pypdfium2 as pdfium

    path = config.ROOT / "pdfs" / f"{name}.pdf"
    pdf, pages = pdfium.PdfDocument(path), {}
    for chunk in chunk_pdf(path):
        if chunk.page not in pages:
            pages[chunk.page] = view.page_text(pdf[chunk.page - 1].get_textpage())
        assert locate(chunk.text, pages[chunk.page])[1] > 0.95, chunk.id


def test_the_excerpt_is_marked_where_it_stands(folder):
    (folder / "fox.pdf").write_bytes(make_pdf("Another page.", FOX))
    found = show_page("fox.pdf", 2, [FOX])
    assert found.missing == 0
    # The page is 600 x 800 points and drawn 1400 pixels wide; the text starts at (50, 700) from the bottom left.
    scale, places = 1400 / 600, marked(found)
    assert 45 < min(x for x, _ in places) / scale < 52
    assert 85 < min(y for _, y in places) / scale < 100 and max(y for _, y in places) / scale < 106


def test_a_rotated_page_is_marked_where_the_text_is_drawn(folder):
    writer = PdfWriter()
    page = writer.add_page(PdfReader(io.BytesIO(make_pdf(FOX))).pages[0])
    page.rotate(90)
    writer.write(folder / "turned.pdf")
    places = marked(show_page("turned.pdf", 1, [FOX]))
    scale = 1400 / 800  # it is 800 points wide now, and the text runs down near the right edge
    assert min(x for x, _ in places) / scale > 690 and max(y for _, y in places) / scale > 200


def test_an_excerpt_that_is_no_longer_there_is_counted_and_not_marked(folder):
    (folder / "fox.pdf").write_bytes(make_pdf(FOX))
    found = show_page("fox.pdf", 1, ["Cats sleep for most of the day and night."])
    assert found.missing == 1 and marked(found) == []


def test_a_page_of_absurd_size_gives_a_small_picture(folder):
    writer = PdfWriter()
    writer.add_blank_page(width=3, height=2_000_000)
    writer.add_blank_page(width=2_000_000, height=2_000_000)
    writer.write(folder / "huge.pdf")
    for page in (1, 2):
        try:
            picture = Image.open(io.BytesIO(show_page("huge.pdf", page, []).png))
        except Unavailable:
            continue
        assert picture.width <= view.WIDTH + 1 and picture.height <= view.MAX_HEIGHT + 1


@pytest.mark.parametrize(
    "source, page, message",
    [
        ("gone.pdf", 1, "no longer in the folder"),
        ("../secret.pdf", 1, "no longer in the folder"),
        ("fox.pdf", 2, "has no page 2"),
        ("fox.pdf", 0, "has no page 0"),
        ("broken.pdf", 1, "can't be drawn"),
        ("locked.pdf", 1, "can't be drawn"),
    ],
)
def test_what_cannot_be_shown_says_why(folder, source, page, message):
    inside = folder / "pdfs"
    inside.mkdir()
    config.PDF_DIR = inside  # the fixture puts it back
    (folder / "secret.pdf").write_bytes(make_pdf(FOX))
    (inside / "fox.pdf").write_bytes(make_pdf(FOX))
    (inside / "broken.pdf").write_bytes(b"%PDF-1.7 nothing else")
    (inside / "locked.pdf").write_bytes(make_pdf(FOX, password="secret"))
    with pytest.raises(Unavailable, match=message):
        show_page(source, page, [FOX])


def test_a_page_that_takes_too_long_or_crashes_is_given_up(folder, monkeypatch):
    (folder / "fox.pdf").write_bytes(make_pdf(FOX))
    with monkeypatch.context() as m:
        m.setattr(config, "DRAW_TIMEOUT", 0.01)
        with pytest.raises(Unavailable, match="more than 0.01 seconds"):
            show_page("fox.pdf", 1, [FOX])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, -11, b"", b""))
    with pytest.raises(Unavailable, match="can't be drawn"):
        show_page("fox.pdf", 1, [FOX])
