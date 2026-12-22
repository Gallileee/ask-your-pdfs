# Refusing by the reranker's score, and uploads in the web UI

## 1. "Not in the documents" decided by the reranker

Today `MIN_SIMILARITY` refuses 2 of 14 questions without an answer. The reranker reads the question
together with the excerpt, so its score should tell more.

The limit is chosen on new questions, `eval/calibration.json`. `eval/questions.json` is only for the
final check: a limit chosen and checked on the same questions looks better than it is. The new
questions, and the rule below, are committed before anything is measured on them.

**The rule.** Two mistakes are possible:

- *refused*: a question the documents answer gets "I don't know". Nothing can repair that.
- *let through*: a question without an answer goes to the LLM, which still can (and usually does)
  say "I don't know". It costs one LLM call.

So a refused question costs 10 and one let through costs 1, in English and in Czech alike. The limit
is the one with the lowest total cost, halfway between the two neighbouring scores; if two cost the
same, the lower one. An answerable question counts even when the search misses its page.

Acceptance: the app, the CLI and the MCP server refuse by this limit in `rerank` mode; the other
modes and other reranker models keep `MIN_SIMILARITY`; both mistakes are reported on both sets; the
gate fails when an answerable question is refused or too few of the others are.

## 2. Documents in the web UI

Acceptance: add, list and remove PDFs without the command line, with progress. Refused with a clear
message: too large, too many pages, not a PDF, encrypted, scanned, damaged, a duplicate. File names
from the browser can't leave the folder. A failure at any point leaves the index and the folder as
they were; two uploads at once don't mix. The UI says where the files are kept. Tested with
Streamlit's AppTest and in a browser.

## 3. A multilingual embedding model (if time remains)

Measured on the Czech and the English questions. Switch only if Czech gains clearly and English
doesn't lose; otherwise write down the numbers.
