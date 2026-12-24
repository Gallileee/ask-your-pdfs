# See the cited passage, ask follow-ups, and index only what changed

## 1. The page behind a citation

"Check the cited page" is the app's own advice, but checking means finding the file and scrolling to the
page. The web UI should show it.

Acceptance:

- Under an answer there is a button for each citation that was retrieved, and one next to each excerpt.
  It opens the page of the PDF with the excerpts marked. A made-up citation gets no button.
- The text in the index comes from pypdf and is cleaned; the page is drawn by PDFium, which reads the text
  in its own order. Finding the passage must survive different whitespace, ligatures, hyphens at line ends
  and two columns. If it isn't found, the page is shown and the app says so.
- Measured on every chunk of the four sample PDFs, not only on examples.
- An uploaded PDF is hostile: drawn in a separate process with a time limit and a bounded picture size.
  A missing, damaged or changed file gives a message.

## 2. Follow-up questions

"And how long does BERT take?" can't be searched for: it doesn't say what it is about.

Acceptance:

- A second box under an answer asks a follow-up. The LLM turns it into a question that stands alone, the app
  shows that question, and it goes through the same search, check and citations as any other. Earlier answers
  are never a source.
- The main box still starts from nothing and costs one LLM call; only a follow-up costs two.
- The command line has the same: a line that starts with `+`.
- A useless rewrite (empty, very long) falls back to the question as typed.

## 3. `ingest.py` indexes only what changed

Today one new PDF means embedding all of them again.

Acceptance: a document whose file and settings (models, chunk sizes, the code that reads PDFs) are the same
is kept. Changed, new and removed files are handled; a changed setting indexes everything again; so does
`--rebuild`. The result is the same index as a rebuild makes, also after a killed run or an upload.

## Not done

Hybrid search exists already, and a multilingual model was measured and rejected in the previous plan.
