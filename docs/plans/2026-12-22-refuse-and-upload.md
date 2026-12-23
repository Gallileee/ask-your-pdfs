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

**First result: the rule failed.** On the calibration questions it chose -10.04. The final check then
refused 0 of 58 answerable questions, 1 of 8 in Czech, 2 of 6 off topic and 0 of 8 near the topic:
no better than `MIN_SIMILARITY`. The cause was visible in the calibration scores already: the reranker
only reads English. English questions with an answer scored -2.05 or more, but Czech ones went down to
-11.19, like nonsense, and one limit for both has to go below them.

**Second rule**, written after seeing those results, so `questions.json` is no longer untouched:

- The reranker's limit applies only to questions recognised as English: letters from a to z only, and
  one of the words what, which, who, whose, when, where, why, how, the, are, does, did. All other
  questions keep `MIN_SIMILARITY`. A question recognised wrongly as "not English" is only let through.
- The limit is chosen as above (10 to 1, halfway) on the calibration questions recognised as English.
- It is confirmed on `eval/confirmation.json`: 48 more questions, committed together with this
  paragraph before anything is measured on them. Whatever comes out is reported, and nothing is changed
  afterwards.

**Second result.** The limit is -2.32. On the confirmation questions it refused 0 of 24 answerable ones,
0 of 4 in Czech, 8 of 8 off topic and 4 of 10 near the topic; on the final check 0 of 58, 2 of 8 (by
`MIN_SIMILARITY`, as before), 6 of 6 and 3 of 8.

**An independent test showed that -2.32 is wrong.** All questions above are correctly spelt, short and
about the four samples. In other forms, answerable questions are refused although the answer is among
the five excerpts: 2 of 20 fresh ones, most with a single typo ("What is resdual risk?", -4.89), long
ones (-8.11), and 2 of 12 about a newly added document. The lowest scored -8.27. The rule was applied
correctly to questions that were too tidy.

**Third rule**, committed with `eval/robustness.json` (40 answerable and 16 other questions: misspelt,
long, and about a new document) before anything is measured on them:

- A score is a reason to hold a question back only when it is as low as nonsense: more than one point
  below the lowest score any answerable English question has had so far. That is -8.27 - 1 = -9.3.
  Between -9.3 and -2.32 the LLM decides, as it did before this change; it reads the excerpts and may
  say "I don't know". The price is one LLM call.
- No refusal is final. The web UI, the command line and the MCP server say why a question was held back
  and can ask the LLM anyway. That also covers the questions held back by `MIN_SIMILARITY`.
- The limit isn't changed after the measurement, whatever comes out.

**Third result.** Of the 40 answerable questions, 2 are held back (1 misspelt, -11.17; 1 about the new
document, -9.33); with -2.32 it would have been 16. Of the 16 others, 5 are held back. On the final
check: 0 of 58, 2 of 8 in Czech, 4 of 6 off topic, 0 of 8 near the topic.

## 2. Documents in the web UI

Acceptance: add, list and remove PDFs without the command line, with progress. Refused with a clear
message: too large, too many pages, not a PDF, encrypted, scanned, damaged, a duplicate. File names
from the browser can't leave the folder. A failure at any point leaves the index and the folder as
they were; two uploads at once don't mix. The UI says where the files are kept. Tested with
Streamlit's AppTest and in a browser.

## 3. A multilingual embedding model (if time remains)

Measured on the Czech and the English questions. Switch only if Czech gains clearly and English
doesn't lose; otherwise write down the numbers.

Result: not switched. In the default mode `multilingual-e5-small` finds 11 of 20 Czech questions instead
of 9, and English stays at 52 of 58. The table is in the README.
