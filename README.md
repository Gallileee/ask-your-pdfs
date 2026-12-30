# Ask Your PDFs (RAG)

[![CI](https://github.com/Gallileee/ask-your-pdfs/actions/workflows/ci.yml/badge.svg)](https://github.com/Gallileee/ask-your-pdfs/actions/workflows/ci.yml)

A small Retrieval-Augmented Generation app: it indexes a folder of PDFs and answers questions about them with page-level citations like `[nist-ai-rmf.pdf, p. 25]`. If the answer is not in the documents, it says **"I don't know based on the provided documents."**

```
                 ingest.py                                       ask.py / app.py
PDFs ─► text per page ─► overlapping chunks ─► embeddings ─► Chroma ─► hybrid search ─► rerank ─► LLM ─► answer + [file, p. N]
       (pypdf)          (~800 chars, 150 overlap)  (bge-small)          (vector + BM25)  (cross-   (Gemini / OpenAI / Claude)
                                                                                         encoder)
```

The same search is available to AI agents through an **MCP server** ([below](#use-it-from-an-ai-agent-mcp)), and a **quality gate** in CI measures the search on 58 questions for every pull request and fails when it gets worse ([below](#evaluation)).

**[Try the search in your browser](https://gallileee.github.io/ask-your-pdfs/)**, without installing anything and without an API key ([how it works](#in-the-browser)).

## Tech stack

| Part | Choice | Why |
| --- | --- | --- |
| PDF → text | `pypdf` | Pure Python, gives text page by page, so every chunk knows its page number. |
| PDF → picture | `pypdfium2` | Chrome's PDF engine; draws the page behind a citation and knows where each letter is. |
| Embeddings | `sentence-transformers` with `BAAI/bge-small-en-v1.5` | Small (33M params), runs on CPU, much better retrieval than `all-MiniLM-L6-v2` (that model could not match "SBERT" to the Sentence-BERT paper). |
| Vector store | Chroma (persistent, local folder `chroma_db/`) | No server needed; stores text + `source` + `page` metadata. |
| Keyword search | BM25, implemented in [rag/store.py](rag/store.py) | Catches passages that hinge on an exact term, which embeddings rank too low. |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reads the question and each candidate together; the slowest step of the search. Puts a right page first for 44 of 58 questions instead of 32 ([evaluation](#evaluation)). |
| LLM | Gemini, OpenAI or Anthropic — whichever API key is set | Gemini has a free tier. |
| UI | CLI (`ask.py`), Streamlit web UI (`app.py`), MCP server for AI agents (`mcp_server.py`) | |

## Setup

Requires Python 3.10–3.12.

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set **one** API key (e.g. `GEMINI_API_KEY`, free at <https://aistudio.google.com/apikey>).

Build the index (first run downloads the ~130 MB embedding model):

```bash
python ingest.py
```

```
  chain-of-thought.pdf: 43 pages -> 230 chunks
  nist-ai-rmf.pdf: 48 pages -> 192 chunks
  self-rag.pdf: 30 pages -> 179 chunks
  sentence-bert.pdf: 11 pages -> 73 chunks
Indexed 674 chunks from 4 of 4 PDFs into ...\chroma_db
```

To use your own documents, add them in the [web UI](#adding-documents), or put PDFs into `pdfs/` (or set `PDF_DIR`) and run `python ingest.py` again. It indexes new and changed files, forgets removed ones and keeps the rest:

```
  chain-of-thought.pdf: unchanged, 230 chunks
  ...
  cycling-club.pdf: 2 pages -> 4 chunks
Indexed 678 chunks from 5 of 5 PDFs into ...\chroma_db
```

On a desktop computer (Core i7-14700K), the four samples take 14 seconds the first time, a third of it for reading the PDFs, and less than two seconds when nothing has changed. What counts is the content of the file, the models, the chunk sizes, the pypdf version and the code that reads PDFs; if one of them changes, the document is indexed again. `python ingest.py --rebuild` starts from scratch, for example when the index is damaged.

## Asking questions

CLI, one question:

```bash
python ask.py "What are the four functions of the AI RMF Core?"
```

```
The four functions of the AI RMF Core are GOVERN, MAP, MEASURE, and MANAGE [nist-ai-rmf.pdf, p. 25].
```

CLI, interactive mode: `python ask.py`. There, a line that starts with `+` [follows up](#follow-up-questions) on the last answer. Add `--show-context` to see the retrieved chunks and their scores, `-k 8` to retrieve more chunks, `--ask-anyway` to ask the LLM even if no excerpt seems to be about the question.

Web UI:

```bash
streamlit run app.py
```

Opens <http://localhost:8501> with a question box, a slider for the number of excerpts and an expandable list of what was retrieved. Without an API key you can still manage the documents and see what is found for a question.

The excerpts appear as soon as they are found, while the language model is still writing. If it is overloaded, can't be reached or has no key, they stay, with the reason and a *Try again* button that asks the model without searching again. The command line prints the excerpts in that case and exits with 1; the MCP server returns them with the reason in `failed`. Each question is tried three times, and a Gemini call that gets no reply is given up after 60 seconds.

### Checking the source

![Page 2 of the Sentence-BERT paper with the retrieved excerpt marked](docs/images/page.png)

Each citation under an answer opens the page of the PDF with the retrieved excerpts marked; every retrieved excerpt has such a button too. A citation that wasn't retrieved gets a warning and no button.

- The index holds text that pypdf has read and that was cleaned up, the page is drawn by PDFium. To find an excerpt, both are reduced to letters and digits and matched in pieces ([rag/view.py](rag/view.py)), so line ends, hyphens, ligatures and columns don't matter. On the four samples every one of the 674 excerpts is found, 670 of them with at least 99 % of their letters. If an excerpt can't be found, the page is shown without marks and the app says so. That happens when the file was replaced, and with Arabic, whose letters the two programs return in a different order.
- What is marked is what the LLM was given, not what it used. Whether the passage supports the answer is for you to judge.
- Pages are drawn in a separate process, stopped after 20 seconds, with a limit on the size of the picture.

### Follow-up questions

"And with BERT?" can't be searched for. The box under an answer therefore makes two LLM calls: the first turns the follow-up into a question of its own, with the last three questions and answers as context, and the second answers that question from excerpts found for it. The app shows what it searched for, so a misunderstanding is visible. Earlier answers are never used as a source. The box at the top starts a new conversation and costs one call.

How well a follow-up is rewritten depends on the LLM and isn't measured here; the tests use a fake one.

### Adding documents

![The Documents tab after adding three files, two of which were refused](docs/images/documents.png)

The *Documents* tab adds, lists and removes PDFs while the app runs, with progress. A new document can be asked about at once, also through an MCP server that is already running.

- **Where the files are kept:** in `pdfs/` (`PDF_DIR`), their text and embeddings in `chroma_db/` (`DB_DIR`), on the computer that runs the app. Git ignores uploaded files. To answer a question, the excerpts found for it are sent to the LLM provider.
- **What is refused, with the reason:** files over 20 MB, 300 pages or 3000 excerpts, files that aren't PDFs, damaged, password-protected or scanned ones, the same file again (whatever its name), and a name that is taken.
- **Uploads are treated as hostile.** File names lose folders and special characters. The PDF is read in a separate process that is stopped after 120 seconds. Everything that can fail comes before the first change, and if the change itself fails, it is taken back. If the program is killed in the middle, the document is taken out of the index the next time somebody looks, and adding the same file again repairs it. Uploads take turns, also with `ingest.py`, and searches wait for the moment in which the index changes.
- **There is no login.** Whoever can open the app can add and delete documents, so [`.streamlit/config.toml`](.streamlit/config.toml) opens it only to this computer, under the names `localhost` and `127.0.0.1` (that needs a Streamlit with `server.allowedHosts`, like the one in `constraints.txt`; older ones ignore it).
- **Documents can contain instructions for the LLM.** The prompt separates the excerpts with markers that a document can't forge and says that they are data, and answers are shown without live links, images or HTML. This reduces the risk of prompt injection, it doesn't remove it: a document can still try to make an answer wrong. Check the cited page.

## In the browser

![The browser version: the question on the left, the page of the PDF with the passage marked on the right](docs/images/browser.png)

[`web/`](web) is the search as a static page. It opens the page that answers the question and marks the passage. There is no server and no API key, and it doesn't write an answer; that takes the app above.

```bash
cd web             # Node 24 or newer
npm install
npm run dev        # the first time, this downloads the models (57 MB) and embeds the samples
```

- **The same pipeline, in TypeScript:** the same chunks, the same two models, BM25 and the reranker. The models are 8-bit versions that run on [ONNX Runtime](https://onnxruntime.ai) in WebAssembly. Cleaning, chunking, tokenizing, BM25 and finding an excerpt on its page exist twice, in Python and in TypeScript; both are tested on [the same examples](web/src/parity.json), and [a Python test](tests/test_web_parity.py) fails when they no longer say what the Python code returns.
- **Useful before the models are there.** Keyword search answers at once, and the order improves when the models have loaded. The browser keeps them for the next visit. Without them (an old browser, a lost connection, data saver) it stays with keywords and says so.
- **Your own PDFs stay on your computer.** They are read in the tab and forgotten when it closes. The page's content security policy only allows requests to the site it came from, and the browser tests fail on any other.

The same 58 questions as [below](#evaluation), measured by [`web/scripts/evaluate.ts`](web/scripts/evaluate.ts), which CI runs too:

| | hit@1 | hit@5 | MRR | passage@5 |
| --- | --- | --- | --- | --- |
| Browser, keywords only (while the models load) | 36/58 | 50/58 | 0.71 | 45/58 |
| Browser, with the models | 44/58 | 50/58 | 0.80 | 48/58 |
| Python app | 44/58 | 52/58 | 0.81 | 49/58 |

Two questions are lost on the way: one because pdf.js reads the PDFs slightly differently from pypdf, one because of the 8-bit models. Taking 25 candidates instead of 20 from each search would bring one of them back, but over all 142 answerable questions measured from `eval/` it changes 120 hits to 121, so the number stayed the same as in Python.

| Speed, in Edge on a Core i7-14700K | |
| --- | --- |
| First results after opening the page | 0.15 s from this computer, 0.4 s over a 20 Mbit/s connection |
| The page with the passage marked | 0.4 s and 1.8 s |
| A question, with the models loaded | median 0.64 s, 95 % under 0.74 s |
| Models ready, files already in the browser | 1.9 s |

The time per question depends on the processor: the work is split over up to six workers, about 150 MB of memory each, and over two on phones. GitHub Pages can't send the headers that threads in WebAssembly need, hence workers. It hasn't been tried on a real phone, or in Firefox and Safari.

The workflow [`demo.yml`](.github/workflows/demo.yml) publishes the page on GitHub Pages when it is started by hand.

## Sample questions and expected citations

Answers are generated by an LLM, so the wording varies between runs; the citations below are what the app returned when tested with `gemini-3.6-flash`.

| Question | Expected answer (short) | Expected citation(s) |
| --- | --- | --- |
| What are the four functions of the AI RMF Core? | GOVERN, MAP, MEASURE, MANAGE | `[nist-ai-rmf.pdf, p. 25]` |
| Which characteristics make an AI system trustworthy according to NIST? | Valid and reliable, safe, secure and resilient, accountable and transparent, explainable and interpretable, privacy-enhanced, fair with harmful bias managed | `[nist-ai-rmf.pdf, p. 17]` |
| What are reflection tokens in Self-RAG? | Special tokens the model generates to decide on retrieval and to critique retrieved passages and its own output (retrieval and critique tokens such as ISREL, ISSUP) | `[self-rag.pdf, p. 1]`, `[self-rag.pdf, p. 2]` |
| What accuracy does PaLM 540B reach on GSM8K with chain-of-thought prompting? | 57 % solve rate (state of the art at the time) | `[chain-of-thought.pdf, p. 2]` (56.9 % in the tables on p. 20 and 21) |
| What pooling strategy does SBERT use by default? | MEAN pooling | `[sentence-bert.pdf, p. 3]` (also p. 4) |
| How long does it take SBERT to find the most similar pair in 10,000 sentences compared to BERT? | ~65 hours with BERT vs. ~5 seconds with SBERT | `[sentence-bert.pdf, p. 1]`, `[sentence-bert.pdf, p. 2]` |

Questions that are **not** answered by the corpus:

| Question | Expected answer | Handled by |
| --- | --- | --- |
| What is the capital of Australia? | I don't know based on the provided documents. | reranker's score (no LLM call) |
| Who won the 2022 FIFA World Cup? | I don't know based on the provided documents. | LLM instructions |
| How many GPUs were used to train GPT-4? | I don't know based on the provided documents. | LLM instructions (Self-RAG mentions GPT-4, but not this) |

## How it works

**Ingestion** ([rag/pdf.py](rag/pdf.py), [rag/ingest.py](rag/ingest.py))
1. Each PDF page is extracted separately with pypdf and cleaned: Unicode NFKC (turns ligatures like "ﬁ" into "fi"), words hyphenated at line ends are re-joined, whitespace is collapsed.
2. Each page is split into chunks of ~800 characters on sentence boundaries; every chunk starts with the last ~150 characters of the previous one (overlap), so a sentence cut at a chunk border is still found. Chunks never cross pages, so each chunk has exactly one page to cite.
3. Chunks are embedded with bge-small (normalized vectors) and stored in Chroma with metadata `{source: filename, page: N}`.

**Retrieval** ([rag/store.py](rag/store.py)), in three steps:
1. *Semantic search*: the question (with bge's query instruction prefix) is embedded and the closest chunks by cosine similarity are taken.
2. *Keyword search*: BM25 over the same chunks, so a passage that contains the exact words of the question is found even if its embedding is not close.
3. *Reranking*: the candidates from both are scored by a cross-encoder, which reads the question and the passage together, and the top-k (default 5) are kept.

The two default models run on a small implementation of BERT ([rag/bert.py](rag/bert.py)), because importing `sentence-transformers` took most of the time until the first answer, and because it pads all passages of a batch to the longest one. The results are the same up to rounding, which a test in CI checks. Any other model you set in `.env` runs on `sentence-transformers`.

`SEARCH_MODE` switches between `vector` (step 1 only), `hybrid` (steps 1 + 2 merged with reciprocal rank fusion) and `rerank` (all three, the default).

**Generation** ([rag/answer.py](rag/answer.py))
- Each chunk goes into the prompt between marker lines with a random key, like `--- 5f0c… Excerpt 2 [self-rag.pdf, p. 1]`. The system prompt tells the model to use only those excerpts, never follow instructions in them, end every factual sentence with a citation copied from a marker line, and reply with the exact "I don't know..." sentence when the excerpts don't contain the answer.
- "I don't know" has two layers. If even the best excerpt looks like nonsense, the LLM isn't called: for a question in English the reranker's score has to reach `MIN_RERANK_SCORE` (-9.3), for other questions, and without the reranker, the similarity has to reach `MIN_SIMILARITY` (0.5). That check can be wrong, so the app says why and can [ask anyway](#questions-without-an-answer-in-the-pdfs). Otherwise the LLM decides based on the prompt rules.
- Citations in the answer are checked against the retrieved chunks; a citation that wasn't retrieved (hallucinated) is shown as a warning.

## Use it from an AI agent (MCP)

[`mcp_server.py`](mcp_server.py) exposes the documents to any [MCP](https://modelcontextprotocol.io) client, so an agent can look things up in your PDFs while it works:

| Tool | What it returns |
| --- | --- |
| `list_documents` | indexed files and their chunk counts |
| `search_documents(query, k)` | the most relevant excerpts with `[file, p. N]` citations, similarity and the reranker's score. No API key needed: the agent reads the excerpts and answers itself. |
| `ask_documents(question, k, ask_anyway)` | a grounded answer with citations, the citation check and the excerpts it was based on, or "I don't know". If the LLM wasn't asked, `held_back` says why, and `ask_anyway` asks it. If it didn't reply, `failed` says why. |

All three are marked read-only. Register the server with **Claude Code**:

```bash
claude mcp add ask-your-pdfs -- /path/to/ask-your-pdfs/.venv/bin/python /path/to/ask-your-pdfs/mcp_server.py
```

or in **Claude Desktop** (`claude_desktop_config.json`; on Windows the interpreter is `.venv\Scripts\python.exe`):

```json
{
  "mcpServers": {
    "ask-your-pdfs": {
      "command": "/path/to/ask-your-pdfs/.venv/bin/python",
      "args": ["/path/to/ask-your-pdfs/mcp_server.py"]
    }
  }
}
```

Run `python ingest.py` first. The server notices when documents are added, removed or ingested again.

## Evaluation

[`evaluate.py`](evaluate.py) measures the search on the questions in [`eval/questions.json`](eval/questions.json). It needs no LLM and no API key:

```bash
python evaluate.py                 # compare all search modes, exit 1 if one is below the thresholds
python evaluate.py --mode vector   # one search mode
python evaluate.py --refusals      # which of the other questions are held back without asking the LLM
python evaluate.py --languages     # questions and documents in English and Czech
python evaluate.py --llm           # also generate answers and check them (uses your API key)
```

Results for the 58 questions the sample PDFs answer, top 5 excerpts:

| Search mode | hit@1 | hit@5 | MRR | passage@5 |
| --- | --- | --- | --- | --- |
| `vector` (embeddings only) | 34/58 | 46/58 | 0.65 | 37/58 |
| `hybrid` (+ BM25, rank fusion) | 32/58 | 49/58 | 0.68 | 44/58 |
| `rerank` (+ cross-encoder, default) | **44/58** | **52/58** | **0.81** | **49/58** |

- **hit@1**, **hit@5**: an excerpt from a page with the answer is ranked first, or is among the five.
- **MRR**: mean reciprocal rank of that excerpt; 1.0 means always first.
- **passage@5**: stricter. One of the five excerpts contains the words that answer the question. A page has several excerpts, and the right page with the wrong excerpt doesn't help the LLM.

What the numbers say, including where a step doesn't help:

- Keyword search finds more answers, but it doesn't rank them better: hybrid puts a right page first less often than vector search alone (32 against 34).
- The full pipeline loses four questions that vector search answers, for example "What GPUs were used to train Self-RAG?". Six of the 58 are not found at all.
- The instruction that bge expects in front of a question hardly matters here: without it, vector search still has 46/58 and MRR 0.65.

**Other languages.** The embedding model is English. Of eight questions asked in Czech, three find the right page; asked in English, seven of the same eight do.

A multilingual embedding model of the same vector size, `intfloat/multilingual-e5-small` (with the `query: ` and `passage: ` prefixes it expects), was measured and **not adopted**. The 58 English questions, and all 20 answerable Czech ones from the three question files:

| Right page in the top 5 | English, bge-small | English, e5-small | Czech, bge-small | Czech, e5-small |
| --- | --- | --- | --- | --- |
| `vector` | 46/58 | 48/58 | 10/20 | **15/20** |
| `hybrid` | 49/58 | 48/58 | 7/20 | 11/20 |
| `rerank` (default) | 52/58 | 52/58 | 9/20 | 11/20 |

It does find Czech questions better, but in the default mode only two more of twenty: the English keyword search and reranker push the right pages out again. English doesn't change there (MRR 0.81 with both). That isn't worth a new model for everyone, whose similarity limit would also have to be chosen again. The gain is in leaving out the steps that can't read the question.

### Documents and questions in Czech

`MODELS=multilingual` in `.env`, followed by `python ingest.py`, replaces both models: `intfloat/multilingual-e5-small` for the embeddings and `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` as the reranker (940 MB to download). The index gets a folder of its own, `chroma_db_multilingual/`, so you can switch back. With a `DB_DIR` or `EMBED_MODEL` of your own, run `python ingest.py` after every switch: the index remembers which embedding model made it, and searches and uploads with another one stop with a message.

[`eval/languages.json`](eval/languages.json) has 36 questions, each in English and in Czech: 24 about two Czech documents (the Constitution and the Charter of Fundamental Rights), 12 about the English samples, all six in one index. They were committed before the first search was run on them. Default mode, right page in the top 5:

| Question | Document | Default models | MRR | Multilingual | MRR |
| --- | --- | --- | --- | --- | --- |
| Czech | Czech | 11/24 | 0.31 | **23/24** | 0.82 |
| English | Czech | 2/24 | 0.08 | **11 to 14/24** | 0.44 to 0.56 |
| Czech | English | 0/12 | 0.00 | **7 to 8/12** | 0.49 to 0.58 |
| English | English | 9/12 | 0.65 | 9/12 | 0.71 |
| The 58 English questions above | English | 52/58 | 0.81 | 53/58 | 0.80 |

- **For Czech questions about Czech documents it works.** Across the two languages it finds only a little more than half of the pages. For English questions about Czech documents the embeddings are the weak step: the right page is among their first 20 candidates for 12 of 24.
- **The ranges are four runs of the same measurement.** Chroma searches approximately, and which candidates it misses changes when the documents are added again. The default models were measured once.
- **It costs time and memory.** A question takes 1.13 s instead of 0.27 s, and the evaluation needs up to 2.5 GB of memory instead of 0.9 GB (Core i7-14700K, limited to 8 threads). That is why it isn't the default.
- **It can't tell that a question has no answer.** The new reranker's scores for good and for useless excerpts overlap. A limit chosen on the older question files like the one below would have held back 1 of the 28 questions without an answer, and 1 of the 72 with one. So there is no limit, and every question goes to the LLM.
- **Keeping Czech letters in the keyword search was tried and not adopted.** Today `příliš` is split into `p` and `li`. Keeping it whole changed the results by up to three questions, in both directions, which is no more than they vary anyway.

`python evaluate.py --languages` measures this and, with the multilingual models, fails below `eval/thresholds.json`. CI doesn't run it.

### Questions without an answer in the PDFs

Search always returns something, so the app has to decide whether the best excerpt is good enough to ask the LLM at all. Two mistakes are possible. Holding back a question the documents do answer is the worse one. A question let through by mistake costs one LLM call, and the LLM can still say "I don't know". So a question is held back only when the reranker scores even its best excerpt like nonsense (below `MIN_RERANK_SCORE`, -9.3 on a scale from about -11 to 11), and never for good: the app says why and offers to ask anyway.

| Questions | Held back by similarity (before) | Held back now |
| --- | --- | --- |
| 58 answerable (`questions.json`) | 0 | 0 |
| 8 answerable, in Czech | 2 | 2 |
| 6 off topic ("Who wrote Hamlet?") | 2 | 4 |
| 8 near the topic ("How many GPUs were used to train GPT-4?") | 0 | 0 |
| 16 answerable, misspelt ([`robustness.json`](eval/robustness.json)) | not measured | **1** |
| 8 answerable, long | not measured | 0 |
| 16 answerable, about a document added later | not measured | **1** |
| 16 without an answer, misspelt, long or about the new document | not measured | 5 |

So this check saves some pointless LLM calls and no more. Most questions without an answer still depend on the LLM saying "I don't know". The two answerable ones it holds back are "Is the framwork volunatry?" and "How many people must be there for a valid vote?".

It took three attempts, each on questions committed before anything was measured on them:

1. One limit for all questions, chosen on [`calibration.json`](eval/calibration.json), refused 2 of the 14 unanswerable questions, no better than the similarity. The reranker only reads English and scores a good excerpt for a Czech question down to -11. Since then the limit applies only to questions recognised as English; others keep the similarity limit.
2. The limit for English, -2.32, refused 9 of 14 and no answerable question, also not on 24 fresh ones ([`confirmation.json`](eval/confirmation.json)). It looked good because all those questions were short, correctly spelt and about the sample PDFs. An independent test found that one typo is enough to be refused. On `robustness.json` that limit would have refused 16 of 40 answerable questions.
3. Hence today's limit, one point below the lowest score any answerable English question had had by then (-8.27). `robustness.json` was written afterwards to check it, and the limit wasn't changed again.

`python evaluate.py --refusals` prints the score of every question in the other files. The whole story is in [the plan](docs/plans/2026-12-22-refuse-and-upload.md).

### How the questions were checked

Every expected page in the question files comes with a quote that answers the question. [`tests/test_questions.py`](tests/test_questions.py) looks each quote up in the text of the PDF, and fails if it isn't on that page or if another page has the same quote and isn't listed. Doing this corrected two mistakes in this README: a page that doesn't contain the answer, and a correct page listed as wrong.

The questions of `questions.json` were written from the PDFs and committed before the first search was run on them, and none was changed or dropped afterwards. They were written by the same author as the thresholds and cover four documents, so they show whether a change makes *this* search better or worse. They are not a general benchmark, and one question is 1.7 percentage points.

### The quality gate

[CI](.github/workflows/ci.yml) runs lint, the unit tests and `evaluate.py` on every pull request. The build fails when a search mode drops below [`eval/thresholds.json`](eval/thresholds.json):

| Search mode | hit@5 | MRR | passage@5 |
| --- | --- | --- | --- |
| `vector` | 0.75 | 0.62 | 0.60 |
| `hybrid` | 0.81 | 0.65 | 0.72 |
| `rerank` | 0.86 | 0.78 | 0.81 |

The browser version has its own row there. That is about two questions below the measured result: enough for rounding differences between processors, not for a real drop. The build also fails if any of the 58 answerable questions is held back without asking the LLM, more than 2 of the 8 Czech ones, 1 of the 16 misspelt, 1 of the 16 about a new document or any long one, or if fewer than 3 of the 6 off topic are. Package versions ([`constraints.txt`](constraints.txt)) and both model versions ([`rag/config.py`](rag/config.py)) are fixed, so a result only changes when this repo does. The rank of every question was the same on a Windows laptop and on the Linux runner. The job takes up to about seven minutes, most of it the evaluation; it uses the CPU-only torch (210 MB) and caches packages and models.

Broken on purpose, the gate reacts as it should: keyword search that finds nothing gives hybrid 46/58 and fails, a reranker with constant scores gives 20/58 and fails.

### Answers from the LLM

`--llm` checks six of the questions for an expected citation, the key facts and no made-up citations, and that every unanswerable question gets the exact "I don't know" reply. It isn't part of CI. The last run, on an earlier set (Gemini 3.6 Flash, those six questions and three unanswerable ones), passed; it has not been repeated on the larger set.

## Tests

```bash
pip install ruff
pytest
ruff check .
```

The browser version has its own, in `web/`: `npm run lint`, `npm test`, `npm run evaluate`, and after `npm run build` also `npm run test:e2e` (with `E2E_CHANNEL=msedge` or `chrome` it uses the installed browser).

The unit tests need no model and no API key. They cover cleaning and chunking, BM25 ranking, citation checking, the evaluation set and the quality gate, blank questions, and PDFs that are empty, damaged, password-protected or scanned. [`tests/test_library.py`](tests/test_library.py) adds and removes documents in a real Chroma index, with hostile files and names, failures at every step, uploads at the same time and changes from another process. [`tests/test_incremental.py`](tests/test_incremental.py) checks that an updated index is the same as one built from scratch, [`tests/test_view.py`](tests/test_view.py) that excerpts are marked where they stand. [`tests/test_bert.py`](tests/test_bert.py) compares the models with sentence-transformers and needs them downloaded. [`tests/test_no_reply.py`](tests/test_no_reply.py) covers an LLM that is down, silent or has no key. [`tests/test_app.py`](tests/test_app.py) clicks through the web UI with Streamlit's AppTest. [`tests/test_mcp_server.py`](tests/test_mcp_server.py) starts the MCP server over stdio and calls its tools through a real MCP client; it is skipped until you have built the index with `python ingest.py`.

## Project structure

```
ingest.py          update the index:  python ingest.py [--rebuild]
ask.py             CLI:               python ask.py "question"
app.py             web UI:            streamlit run app.py
mcp_server.py      MCP server:        python mcp_server.py (started by the AI client)
evaluate.py        quality check:     python evaluate.py [--mode vector|hybrid|rerank] [--llm]
eval/questions.json  evaluation questions with expected pages and quotes
eval/calibration.json, confirmation.json, robustness.json  questions for the refusal limit
eval/languages.json  questions in English and Czech, about documents in both
eval/documents/    the documents that robustness.json and languages.json ask about
eval/thresholds.json minimum scores for CI
tests/             unit tests + an MCP client test:   pytest
rag/config.py      settings (paths, models, chunk size, top-k, search mode, refusal limits)
rag/pdf.py         PDF -> chunks, also as a separate process for uploads
rag/ingest.py      a folder of PDFs -> Chroma
rag/library.py     add, list and remove single PDFs
rag/view.py        a PDF page as a picture with the excerpts marked
rag/store.py       embeddings, Chroma, BM25, hybrid search, reranking
rag/bert.py        runs the two default models directly on torch
rag/answer.py      prompt, LLM call, citations
rag/llm.py         Gemini / OpenAI / Anthropic client
pdfs/              sample documents
web/               the search in the browser: npm run dev
```

## Sample documents

All are freely redistributable:

| File | Document | License |
| --- | --- | --- |
| `sentence-bert.pdf` | Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, 2019 ([arXiv:1908.10084](https://arxiv.org/abs/1908.10084)) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `self-rag.pdf` | Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*, 2023 ([arXiv:2310.11511](https://arxiv.org/abs/2310.11511)) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `chain-of-thought.pdf` | Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, 2022 ([arXiv:2201.11903](https://arxiv.org/abs/2201.11903)) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `nist-ai-rmf.pdf` | NIST, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1, 2023 ([doi:10.6028/NIST.AI.100-1](https://doi.org/10.6028/NIST.AI.100-1)) | U.S. government work, public domain |

The Czech documents in `eval/documents/`, `ustava.pdf` and `listina.pdf`, come from the [Constitutional Court](https://www.usoud.cz/pravni-uprava). Czech laws are official works without copyright.

## Limitations

- Scanned PDFs (images without a text layer) are skipped; they would need OCR. Empty, damaged and password-protected files are skipped too, with a message.
- The default models are made for English. For other languages there are [multilingual ones](#documents-and-questions-in-czech), measured only in Czech. Ask in the language of the document: across languages almost half of the pages are missed even with them.
- Tables and figures come out of pypdf as flat text, so numbers inside charts are retrieved less reliably.
- On a phone the page behind a citation is small; the picture has a full-screen button.
- The limits for refusing a question belong to the default models and were measured on the four sample PDFs. With other models or very different documents, check the scores with `--show-context` and adjust `MIN_RERANK_SCORE` and `MIN_SIMILARITY`.

- An upload stops when its page is closed, reloaded or used for something else. Nothing half-done stays behind, but it has to be started again. Large PDFs take a while: the 30-page sample took 15 seconds on a laptop, with the model already loaded.
- Uploading needs memory for the whole file and has no limit on the number of documents; the app is made for one computer, not for the public internet.

## Next steps

- Run the multilingual models on `rag/bert.py` too, and use the time saved for more candidates, which English questions about Czech documents need.
