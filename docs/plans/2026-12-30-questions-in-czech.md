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
