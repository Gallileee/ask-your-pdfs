"""Index every PDF in ./pdfs (or PDF_DIR) into the local Chroma store.

    python ingest.py             # index new and changed files, forget removed ones
    python ingest.py --rebuild   # index everything again
"""

import argparse
import sys

from rag.ingest import ingest

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Index the PDFs in the folder.")
    parser.add_argument("--rebuild", action="store_true", help="index everything again, also files that haven't changed")
    ingest(rebuild=parser.parse_args().rebuild)
