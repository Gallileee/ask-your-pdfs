"""The page behind a citation: a picture of a PDF page with the retrieved excerpts marked.

Like reading an upload (rag/pdf.py), drawing happens in a separate process, `python -m rag.view`,
which a hostile PDF may hang or crash without taking the app down.
"""

import base64
import io
import json
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from . import config

WIDTH, MAX_HEIGHT = 1400, 2800  # pixels; a page can claim to be kilometres long
MARK = (255, 221, 51)  # yellow, multiplied with the page so that the text under it stays black
SEED = 20  # letters that have to agree before two places count as the same text
FOUND = 0.6  # share of an excerpt's letters that has to be on the page


class Unavailable(Exception):
    """The page can't be shown; the message is for the user."""


@dataclass
class PageView:
    png: bytes
    missing: int  # excerpts that weren't found on the page, and so aren't marked


def show_page(source: str, page: int, excerpts: list[str]) -> PageView:
    """Draw a page of an indexed document. `source` and `page` come from the index (Hit), never from the LLM."""
    path = config.PDF_DIR / source
    if path.name != source or not path.is_file():
        raise Unavailable(f"The file {source} is no longer in the folder.")
    try:
        done = subprocess.run(
            [sys.executable, "-m", "rag.view", str(path.resolve()), str(page)],
            input=json.dumps(excerpts).encode("ascii"), cwd=config.ROOT, capture_output=True, timeout=config.DRAW_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise Unavailable(f"Drawing the page took more than {config.DRAW_TIMEOUT} seconds.") from None
    try:
        result = json.loads(done.stdout)
    except ValueError:  # the process crashed
        raise Unavailable("The page can't be drawn.") from None
    if "error" in result:
        raise Unavailable(result["error"])
    return PageView(base64.b64decode(result["png"]), result["missing"])


# ---------- finding an excerpt on the page ----------


def letters(text: str) -> tuple[str, list[int]]:
    """Only the letters and digits, and where each was in `text`. The excerpt was read by pypdf and
    cleaned, the page is read by PDFium: spaces, hyphens, ligatures and line ends differ, letters don't.
    Accents are left out: "ř" can be one character in one text, and "r" with a separate accent in the other."""
    found, places = [], []
    for i, char in enumerate(text):
        if "\ud800" <= char <= "\udbff":  # PDFium returns characters like a mathematical bold A in two halves
            char = (char + text[i + 1 : i + 2]).encode("utf-16", "surrogatepass").decode("utf-16", "ignore")
        for c in unicodedata.normalize("NFKD", char).casefold():
            if c.isalnum():
                found.append(c)
                places.append(i)
    return "".join(found), places


def locate(excerpt: str, page: str) -> tuple[list[tuple[int, int]], float]:
    """Where the excerpt is in the text of the page, as (start, end) ranges, and the share of its letters
    that was found. In several parts if the two programs read columns or tables in a different order."""
    wanted, _ = letters(excerpt)
    text, places = letters(page)
    ranges: list[tuple[int, int]] = []
    matched = i = 0
    seed = min(SEED, len(wanted))
    while seed and i + seed <= len(wanted):
        best, best_length = -1, 0
        at = text.find(wanted[i : i + seed])
        while at >= 0:  # the same words can be on the page twice: take the place where most of it agrees
            length = seed
            while i + length < len(wanted) and at + length < len(text) and wanted[i + length] == text[at + length]:
                length += 1
            if length > best_length:
                best, best_length = at, length
            at = text.find(wanted[i : i + seed], at + 1)
        if best_length:
            end = places[best + best_length - 1] + 1
            while end < len(page) and (unicodedata.combining(page[end]) or "\udc00" <= page[end] <= "\udfff"):
                end += 1  # the accents of the last letter, or its second half
            ranges.append((places[best], end))
            matched += best_length
            i += best_length
        else:
            i += 1
    return ranges, matched / len(wanted) if wanted else 0.0


# ---------- drawing, in the separate process ----------


def page_text(words) -> str:
    """The text of a pdfium text page, one character per index: get_text_range() drops some."""
    from pypdfium2.raw import FPDFText_GetUnicode

    return "".join(chr(FPDFText_GetUnicode(words, i)) for i in range(words.count_chars()))


def draw(path: Path, number: int, excerpts: list[str]) -> dict:
    """{"png": base64, "missing": excerpts not found}, or {"error": why there is no picture}."""
    import pypdfium2 as pdfium
    from PIL import Image, ImageChops, ImageDraw

    try:
        pdf = pdfium.PdfDocument(path)
        if not 1 <= number <= len(pdf):
            return {"error": f"The file has changed since it was indexed: it has no page {number}."}
        page = pdf[number - 1]
        width, height = page.get_size()
        bitmap = page.render(scale=min(WIDTH / width, MAX_HEIGHT / height))
        picture = bitmap.to_pil().convert("RGB")
        position = bitmap.get_posconv(page)  # knows about rotated and cropped pages
        words = page.get_textpage()
        text = page_text(words)
    except (pdfium.PdfiumError, ArithmeticError, ValueError, MemoryError) as e:
        return {"error": f"The page can't be drawn ({type(e).__name__})."}

    marks = Image.new("RGB", picture.size, "white")
    pen = ImageDraw.Draw(marks)
    missing = 0
    for excerpt in excerpts:
        ranges, share = locate(excerpt, text)
        if share < FOUND:
            missing += 1
            continue
        for start, end in ranges:
            for i in range(words.count_rects(start, end - start)):
                left, bottom, right, top = words.get_rect(i)
                (x1, y1), (x2, y2) = position.to_bitmap(left, top), position.to_bitmap(right, bottom)
                pen.rectangle((min(x1, x2) - 2, min(y1, y2) - 2, max(x1, x2) + 2, max(y1, y2) + 2), fill=MARK)
    out = io.BytesIO()
    ImageChops.multiply(picture, marks).save(out, "PNG")
    return {"png": base64.b64encode(out.getvalue()).decode("ascii"), "missing": missing}


if __name__ == "__main__":
    print(json.dumps(draw(Path(sys.argv[1]), int(sys.argv[2]), json.load(sys.stdin))))
