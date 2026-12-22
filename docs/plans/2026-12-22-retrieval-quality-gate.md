# Retrieval quality gate

Goal: a pull request that makes the search worse fails CI, without an LLM or an API key.

## Acceptance criteria

1. A larger fixed question set (50+ answerable questions over all four PDFs). Every expected page
   quotes the words that answer the question, and a test finds that quote in the PDF text.
2. The set is committed before the first measurement and not changed to improve a score.
3. `python evaluate.py` compares `vector`, `hybrid` and `rerank` (hit@1, hit@5, MRR) and exits 1
   when a mode falls below the thresholds in `eval/thresholds.json`.
4. Questions without an answer in the PDFs are reported for what retrieval can tell: how many the
   similarity threshold refuses, and how many answerable questions it would refuse by mistake.
5. CI runs lint, unit tests and the gate on every pull request: actions pinned to SHAs, read-only
   token, no secrets, CPU-only torch, pinned package versions and model revisions, cached downloads.
6. A deliberately broken search is shown to fail the gate.
7. An empty question, an unreadable PDF and a scanned PDF are handled and tested.

Not in scope: changing how the search ranks. The measured numbers go into the README as they are.
