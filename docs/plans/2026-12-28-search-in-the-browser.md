# The search in the browser

Trying the app takes Python, torch and an API key. Somebody who only follows a link sees
nothing. The search itself needs neither a server nor a key, so it can run in the visitor's browser.

## Acceptance

- A static page: ask, and the page of the PDF opens with the passage marked. Own PDFs can be added and never
  leave the computer.
- The same pipeline as the Python app, measured on the same 58 questions. Goal: hit@5 of at least 51.
- First results within 2 seconds of opening the page, at most 1 second per question once the models are loaded.
- CI fails when the quality drops.
- It finds and shows the passage. It doesn't write an answer.

## Decisions

- **ONNX Runtime directly, not Transformers.js.** The runtime that Transformers.js loads is 28.7 MB, the plain
  one 14.8 MB (3.9 MB compressed). What was missing, the tokenizer, is a small package.
- **Workers instead of threads.** WebAssembly threads need two HTTP headers that GitHub Pages can't send. Each
  worker has its own copy of the models and takes one text at a time, so nothing is padded.
- **The models are served by the page itself,** pinned by revision and checksum at build time. This is what
  allows a policy without any other host, so "never uploaded" is enforced by the browser, not promised.
- **The samples are embedded at build time,** with the same code as an added PDF.
- **Keywords first.** They need no model and find a right page for 50 of 58 questions. What the visitor has
  opened stays open when the better order arrives.
- **20 candidates from each search, as in Python.** 25 would have reached the goal of 51 on the 58 questions. Over all
  142 measured from `eval/` it is 121 instead of 120, with one lost on `calibration.json`: that is
  choosing a setting for one question, not an improvement.

## Result

- hit@5 is **50/58, one below the goal**; hit@1 44, MRR 0.80, passage@5 48. Python has 52, 44, 0.81 and 49.
- First results after 0.15 s locally and 0.4 s at 20 Mbit/s; a question takes 0.64 s (median), 0.74 s (95 %).
- No question with an answer is called unanswered; 4 of 6 off topic are, as in Python.

The browser tests found three mistakes that reading the code hadn't: a file that finished loading erased a
question typed or asked in the meantime, and a document that opened slowly replaced the page asked for later.
A screenshot of a rotated page showed a fourth: the marks were in the wrong place. The tests now compare the marks
with the ink on the page, in all four rotations.
