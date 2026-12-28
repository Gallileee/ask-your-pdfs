"""The browser version (web/) has its own copy of the text handling. Both are tested on web/src/parity.json, which
holds what the Python code returns. After a change here on purpose, write it again and adapt web/src:

    python tests/test_web_parity.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.answer import looks_english  # noqa: E402
from rag.pdf import clean, split_text  # noqa: E402
from rag.store import BM25, tokenize  # noqa: E402
from rag.view import locate  # noqa: E402

PARITY = ROOT / "web" / "src" / "parity.json"

RAW = [
    "The \ufb01rst  step of the al-\ngorithm\n\nis   simple.",
    "state-of-the-art results",
    "P\u0159\u00edli\u0161 \u017elu\u0165ou\u010dk\u00fd k\u016f\u0148 \u00fap\u011bl \u010f\u00e1bel-\nsk\u00e9 \u00f3dy.\0 \u00bd \u2460",
    "  \t\n ",
]
LONG = " ".join(f"Sentence {i} talks about topic {i * 37 % 11}{'!' if i % 5 == 0 else '.'}" for i in range(60))
TEXTS = [
    ("One sentence. Another one.", 800, 150),
    (LONG, 300, 60),
    (LONG, 800, 150),
    (" ".join(f"word{i}" for i in range(300)), 100, 20),
    ("x" * 250 + " end. Short one. " + "y" * 90 + ". Last?", 100, 30),
    ("A sentence of some length that is longer than the overlap. " * 9, 130, 20),
    ("", 100, 20),
]
QUESTIONS = [
    "What pooling strategy does SBERT use by default?",
    "Jakou strategii poolingu používá SBERT?",
    "GPT-4 tokens in 2023",
    "How are Müller's results?",
    "the of and",
]
DOCS = [
    "SBERT is trained on NLI data.",
    "The default configuration is MEAN pooling for SBERT.",
    "BERT uses the CLS token.",
    "Tokens, tokens and GPT 4 tokens.",
    "",
]
PLACES = [
    ("The confidence of semantic search is measured.", "Before.\r\nThe con\ufb01dence of se-\r\nmantic   search is mea\u00adsured. After."),
    ("the left column has a sentence of its own and the right column has a different one",
     "and the right column has a different one\nthe left column has a sentence of its own"),
    ("Risk Management Framework users should map risks first",
     "Risk Management Framework, page 7\nRisk Management Framework users should map risks first"),
    (
        "Příliš žluťoučký kůň úpěl ďábelské ódy",
        "Pr\u030ci\u0301lis\u030c z\u030clut\u030couc\u030cky\u0301 ku\u030an\u030c"
        " u\u0301pe\u030cl d\u030ca\u0301belske\u0301 o\u0301dy. End",
    ),
    ("short", "a short text"),
    ("Cats sleep all day long, every day.", "The quick brown fox jumps over the lazy dog."),
    ("...", "text"),
]


def expected() -> dict:
    return {
        "clean": [{"text": t, "result": clean(t)} for t in RAW],
        "split": [{"text": t, "size": size, "overlap": overlap, "result": split_text(t, size, overlap)} for t, size, overlap in TEXTS],
        "tokenize": [{"text": q, "result": tokenize(q)} for q in QUESTIONS],
        "english": [{"text": q, "result": looks_english(q)} for q in QUESTIONS],
        "bm25": {"docs": DOCS, "scores": [{"question": q, "result": [round(s, 9) for s in BM25(DOCS).scores(q)]} for q in QUESTIONS]},
        "locate": [
            {"excerpt": e, "page": p, "ranges": [list(r) for r in locate(e, p)[0]], "share": round(locate(e, p)[1], 9)} for e, p in PLACES
        ],
    }


def test_the_browser_version_is_tested_on_what_this_code_returns():
    assert json.loads(PARITY.read_text(encoding="utf-8")) == json.loads(json.dumps(expected()))


if __name__ == "__main__":
    PARITY.write_text(json.dumps(expected(), indent=1) + "\n", encoding="utf-8", newline="\n")
