# Questions in Czech, and about Czech documents

Embeddings, keyword search and reranker are made for English. In an earlier test none of 12 English questions
about a Czech PDF found it. A multilingual embedding model alone wasn't worth it: the English reranker pushed the
right pages out again. This tries both models together.

## The measurement, fixed before the first run

- **Questions:** `eval/languages.json`, 36 answerable ones and 14 without an answer, each in English and in Czech. 24 are
  about two Czech documents (the Constitution and the Charter of Fundamental Rights, as published by the Constitutional
  Court; laws are not subject to copyright), 12 about the four English samples. All six documents are in one index.
  Every quote is checked by `tests/test_questions.py`. Not changed after the first run.
- **Models:** `intfloat/multilingual-e5-small` (MIT, 471 MB) and `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
  (Apache 2.0, 471 MB; trained on 14 languages, Czech isn't one of them), both safetensors, pinned to a revision.
- **Compared:** the default models and the multilingual ones, in all three search modes; keyword search as it is and with
  Czech letters kept (today `příliš` is split into `p`, `li`).
- **Reported:** hit@1, hit@5, MRR and passage@5 for each pair of languages, questions held back, time and memory.
- **The refusal limit** for the new reranker is chosen on the four older files (one point below the lowest score of a
  question with an answer) and only then checked on the new questions.

## Acceptance

- The defaults stay unless the multilingual models are better in Czech and not worse on the 58 English questions,
  at a comparable cost.
- If they help, they are one setting in `.env`. The scores of the default models don't change.
- A question in one language about a document in the other finds its page more often than not. Otherwise the README says
  that it doesn't work.

## Result

- hit@5 in rerank mode, default → multilingual: Czech about Czech 11 → 23 of 24, English about Czech 2 → 11 to 14 of 24, Czech about
  English 0 → 7 to 8 of 12, English about English 9 → 9 of 12. The 58 English questions: 52 → 53, MRR 0.81 → 0.80.
- 1.13 s instead of 0.27 s per question on 8 threads, peak memory 2.5 GB instead of 0.9 GB. **One setting, not the default.**
- **The ranges** are four runs. Chroma's search is approximate: it missed 17 of the 1440 candidates that an exact search
  finds, and which ones changes with every new index. The default models were measured once on these questions.
- **Across languages the goal is barely met:** 18 to 21 of 36, and for English questions about Czech documents 11 to 14 of 24. By embeddings
  alone, the right page is among the first 20 for 12 of these 24, among the first 50 for 17.
- **The refusal limit failed.** The rule gives -7.54. On the new questions it holds back 1 of 28 without an answer and 1 of 72 with
  one. A similarity limit chosen the same way (0.768) holds back 7 of 28 and 2 of 72. Neither was adopted.
- **Keyword search with Czech letters kept,** hit@5 over all 72 questions: default models 22 → 25 (rerank) and 30 → 28
  (hybrid), multilingual 50 → 51 and 41 → 41. Measured once, and no more than the variation. Not adopted: too little for a change that the browser version would need too.
