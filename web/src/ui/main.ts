import "@fontsource-variable/atkinson-hyperlegible-next";
import "./style.css";

import { Pool } from "../pool.ts";
import { type SampleIndex, unpack } from "../samples.ts";
import { bestSentence, type Hit, Library, looksUnanswered, splitSentences } from "../search.ts";
import { looksEnglish, tokenize } from "../text.ts";
import { addFile, type Doc, Rejected, removeDoc, sample, understand } from "./documents.ts";
import { DOWNLOAD_MB, startModels } from "./models.ts";
import { Viewer } from "./viewer.ts";

const EXAMPLES = [
  "What pooling strategy does SBERT use by default?",
  "What are the four functions of the AI RMF Core?",
  "What does risk tolerance mean?",
  "How do I bake sourdough bread?",
];
const RESULTS = 5;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

function element<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  properties: Partial<HTMLElementTagNameMap[K]> = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

const input = $<HTMLInputElement>("question");
const library = new Library();
const pool = new Pool();
const viewer = new Viewer($("desk"), $("page"));
const smallScreen = matchMedia("(max-width: 899px)");

let documents: Doc[] = [];
let models: "loading" | "ready" | "off" | "failed" = "loading";
let downloaded = 0;

type Found = Hit & { sentence: string };
const keyOf = (hit: Hit) => JSON.stringify([hit.source, hit.page, hit.text]);

let asked = 0; // counts the searches, so that a late answer to an old one is dropped
let question = "";
let results: Found[] = [];
let summary = "";
let opening: Promise<void> = Promise.resolve();
let selected: string | null = null;
let chosen = false; // by the visitor, not by us
let shown: { doc: Doc; page: number } | null = null;

// ---------- asking ----------

const sources = () => new Set(documents.filter((d) => d.on).map((d) => d.name));

/** The sentence with the most words of the question, until the reranker can tell. */
function wordiest(asked: string, text: string): string {
  const words = new Set(tokenize(asked));
  const score = (s: string) => new Set(tokenize(s).filter((w) => words.has(w))).size;
  return splitSentences(text).reduce((a, b) => (score(b) > score(a) ? b : a), "") || text;
}

async function ask(text: string, isNew = true, scroll = false): Promise<void> {
  const search = ++asked;
  question = text.trim();
  if (!question) return;
  if (isNew) {
    chosen = false;
    selected = null;
    history.replaceState(null, "", `#q=${encodeURIComponent(question)}`);
    if (scroll && smallScreen.matches) $("results-title").scrollIntoView();
  }
  const k = RESULTS;
  if (models !== "ready") {
    const hits = library.keywordSearch(question, sources(), k);
    show(hits.map((h) => ({ ...h, sentence: wordiest(question, h.text) })), hits.length ? "Found by keywords." : "");
    return;
  }
  $("results").setAttribute("aria-busy", "true");
  try {
    const start = performance.now();
    const hits = await library.search(question, sources(), k, pool.embed, pool.relevance);
    if (search !== asked) return;
    // The passage that opens needs its sentence now, the others can follow.
    const opens = Math.max(chosen ? hits.findIndex((h) => keyOf(h) === selected) : 0, 0);
    const found = hits.map((h) => ({ ...h, sentence: wordiest(question, h.text) }));
    if (found.length) found[opens].sentence = await bestSentence(question, found[opens].text, pool.relevance);
    const seconds = ((performance.now() - start) / 1000).toFixed(1);
    if (search !== asked) return;
    const outcome = looksUnanswered(question, hits)
      ? "Nothing in these documents seems to answer this. The closest passages:"
      : `Found in ${seconds} s.`;
    const language = looksEnglish(question) || /^[\x20-\x7e]*$/.test(question) ? "" : " The models read English, so an English question works better.";
    show(found, hits.length ? outcome + language : "");
    await Promise.all(
      found.map(async (hit, i) => {
        if (i === opens) return;
        const sentence = await bestSentence(question, hit.text, pool.relevance);
        if (search !== asked || sentence === hit.sentence) return;
        hit.sentence = sentence;
        const line = $("results").children[i]?.querySelector(".sentence");
        if (line) line.textContent = sentence;
        if (keyOf(hit) === selected) await openPassage(hit); // opened in the meantime
      }),
    );
  } catch (error) {
    console.error(error);
    if (search !== asked) return;
    const hits = library.keywordSearch(question, sources(), k);
    show(hits.map((h) => ({ ...h, sentence: wordiest(question, h.text) })), "The models failed on this question. Found by keywords.");
  }
}

function show(hits: Found[], text: string): void {
  results = hits;
  summary = text || (sources().size ? "No passage has these words. Try others." : "Choose a document to search in.");
  // Better results replace the first ones; what the visitor has opened stays open.
  const kept = chosen && selected !== null;
  if (!kept) selected = hits.length ? keyOf(hits[0]) : null;
  $("results").removeAttribute("aria-busy");
  drawResults();
  drawStatus();
  const hit = hits.find((h) => keyOf(h) === selected);
  if (hit) opening = openPassage(hit);
  else if (!kept) viewer.mark(null, false);
}

const ordinal = (n: number) => n + (["th", "st", "nd", "rd"][n % 100 > 10 && n % 100 < 14 ? 0 : n % 10] ?? "th");

function reason(hit: Hit): string {
  const ranks = [hit.meaningRank && `${ordinal(hit.meaningRank)} by meaning`, hit.keywordRank && `${ordinal(hit.keywordRank)} by keywords`];
  return ranks.filter(Boolean).join(", ");
}

function drawResults(): void {
  const focused = document.activeElement?.closest("#results") ? selected : null;
  $("results").replaceChildren(
    ...results.map((hit) => {
      const key = keyOf(hit);
      const button = element(
        "button",
        { type: "button" },
        element("span", { className: "where" }, `${hit.source}, page ${hit.page}`),
        element("span", { className: "sentence" }, hit.sentence),
        element("span", { className: "reason" }, reason(hit)),
      );
      button.setAttribute("aria-current", String(key === selected));
      button.onclick = () => {
        chosen = true;
        selected = key;
        for (const other of $("results").querySelectorAll("button")) other.setAttribute("aria-current", String(other === button));
        void openPassage(hit);
        if (smallScreen.matches) $("viewer").scrollIntoView();
      };
      if (key === focused) queueMicrotask(() => button.focus());
      return element("li", {}, button);
    }),
  );
}

function drawStatus(): void {
  const status = $("status");
  const lines: Node[] = [];
  if (summary) lines.push(element("p", {}, summary));
  if (models === "loading") {
    const bar = element("progress", { max: 1, value: downloaded });
    bar.setAttribute("aria-label", "Loading the language models");
    const text = downloaded < 1 ? `Loading the language models, ${DOWNLOAD_MB} MB the first time.` : "Starting the language models.";
    lines.push(element("p", { className: "loading" }, `${text} Then the order gets better.`), bar);
  } else if (models === "off" || models === "failed") {
    const text = models === "off" ? "Your browser is set to save data, so only keywords are used." : "The language models didn't load, so only keywords are used.";
    const button = element("button", { type: "button", onclick: () => void loadModels() }, models === "off" ? `Load the models (${DOWNLOAD_MB} MB)` : "Try again");
    lines.push(element("p", {}, text), button);
  }
  status.replaceChildren(...lines);
}

// ---------- the page ----------

async function openPassage(hit: Found): Promise<void> {
  const doc = documents.find((d) => d.name === hit.source);
  if (!doc) return;
  const key = keyOf(hit);
  const same = shown?.doc === doc && shown.page === hit.page;
  if (same) turns++; // stay here, whatever is still opening
  else if (!(await turnTo(doc, hit.page))) return;
  if (selected !== key) return;
  const found = viewer.mark({ excerpt: hit.text, sentence: hit.sentence }, true);
  if (!found) $("page-title").textContent += " (the passage couldn't be marked)";
}

let turns = 0;

/** Resolves to false if the page can't be shown, or another one was asked for in the meantime. */
async function turnTo(doc: Doc, page: number): Promise<boolean> {
  const turn = ++turns;
  $("desk").setAttribute("aria-busy", "true");
  try {
    const pdf = await doc.pdf(); // a document that opens slowly must not replace a page asked for later
    if (turn !== turns || !(await viewer.draw(pdf, page)) || turn !== turns) return false;
  } catch (error) {
    if (turn !== turns) return false;
    console.error(error);
    $("page-title").textContent = `Page ${page} of ${doc.name} can't be shown.`;
    return false;
  } finally {
    if (turn === turns) $("desk").removeAttribute("aria-busy");
  }
  shown = { doc, page };
  $("page-title").textContent = `${doc.name}, page ${page} of ${doc.pages}`;
  $<HTMLButtonElement>("previous").disabled = page <= 1;
  $<HTMLButtonElement>("next").disabled = page >= doc.pages;
  $<HTMLAnchorElement>("open").href = `${doc.url}#page=${page}`;
  $("viewer").classList.add("open");
  return true;
}

/** To another page, or the same one in another size; marks what belongs there. */
async function turn(by: number): Promise<void> {
  if (!shown) return;
  const { doc, page } = shown;
  if (!(await turnTo(doc, page + by))) return;
  const hit = results.find((h) => keyOf(h) === selected);
  if (hit && hit.source === doc.name && hit.page === page + by) viewer.mark({ excerpt: hit.text, sentence: hit.sentence }, false);
  else $("desk").scrollTo({ top: 0 });
}

$("previous").onclick = () => void turn(-1);
$("next").onclick = () => void turn(1);

let width = innerWidth;
let resizing = 0;
addEventListener("resize", () => {
  if (innerWidth === width) return; // a phone's address bar going away
  width = innerWidth;
  clearTimeout(resizing);
  resizing = window.setTimeout(() => void turn(0), 200);
});

// ---------- documents ----------

function drawDocuments(): void {
  $("documents").replaceChildren(
    ...documents.map((doc) => {
      const box = element("input", { type: "checkbox", checked: doc.on });
      box.onchange = () => {
        doc.on = box.checked;
        void ask(question);
      };
      const state = doc.progress === null ? `${doc.pages} ${doc.pages === 1 ? "page" : "pages"}` : models === "ready" ? `reading, ${Math.floor(doc.progress * 100)}%` : "by keywords";
      const item = element("li", {}, element("label", {}, box, element("span", { className: "name" }, doc.name)), element("span", { className: "state" }, state));
      item.dataset.name = doc.name;
      if (!doc.sample) {
        const remove = element("button", { type: "button", onclick: () => void forget(doc) }, "Remove");
        remove.setAttribute("aria-label", `Remove ${doc.name}`);
        item.append(remove);
      }
      return item;
    }),
  );
}

function drawProgress(doc: Doc): void {
  const state = $("documents").querySelector(`[data-name="${CSS.escape(doc.name)}"] .state`);
  if (state) state.textContent = `reading, ${Math.floor((doc.progress ?? 1) * 100)}%`;
}

async function read(doc: Doc): Promise<void> {
  try {
    await understand(doc, library, pool, () => drawProgress(doc));
  } catch (error) {
    if (doc.stop.signal.aborted) return;
    console.error(error);
    doc.progress = null;
    report(`${doc.name} can only be searched by keywords: the models failed on it.`);
  }
  drawDocuments();
  if (doc.on && question) void ask(question, false);
}

function report(text: string): void {
  $("problems").append(element("p", {}, text));
}

async function add(files: Iterable<File>): Promise<void> {
  $("problems").replaceChildren();
  let before = asked;
  const typed = input.value;
  for (const file of files) {
    try {
      const doc = await addFile(file, documents, library);
      // Whoever adds a file wants to ask about it, not about the samples.
      if (documents.every((d) => d.sample)) for (const other of documents) other.on = false;
      documents.push(doc);
      drawDocuments();
      if (models === "ready") void read(doc);
      if (asked !== before) {
        void ask(question, false); // asked while the file was being read: keep the question, search the file too
        continue;
      }
      before = ++asked;
      results = [];
      selected = null;
      question = "";
      summary = `Ask something about ${doc.name}.`;
      drawResults();
      drawStatus();
      if (input.value === typed) input.value = ""; // not what was typed in the meantime
      input.focus();
      await turnTo(doc, 1);
    } catch (error) {
      if (!(error instanceof Rejected)) console.error(error);
      report(`${file.name} was not added: ${error instanceof Rejected ? error.message : "something went wrong"}.`);
    }
  }
}

async function forget(doc: Doc): Promise<void> {
  documents = documents.filter((d) => d !== doc);
  if (documents.every((d) => d.sample && !d.on)) for (const other of documents) other.on = true;
  drawDocuments();
  await removeDoc(doc, library);
  if (shown?.doc === doc) {
    shown = null;
    $("viewer").classList.remove("open");
    $("page").replaceChildren();
    $("page-title").textContent = "";
  }
  chosen = false;
  if (question) void ask(question, false);
  else {
    summary = "Ask a question.";
    drawStatus();
  }
}

const file = $<HTMLInputElement>("file");
file.onchange = () => {
  void add([...(file.files ?? [])]);
  file.value = "";
};

let over = 0; // dragenter and dragleave also come from every element inside
const hasFiles = (event: DragEvent) => event.dataTransfer?.types.includes("Files") ?? false;
addEventListener("dragenter", (event) => {
  if (hasFiles(event) && ++over) $("drop").hidden = false;
});
addEventListener("dragleave", (event) => {
  if (hasFiles(event) && --over <= 0) $("drop").hidden = true;
});
addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault();
  over = 0;
  $("drop").hidden = true;
  void add([...(event.dataTransfer?.files ?? [])]);
});

// ---------- start ----------

async function loadModels(): Promise<void> {
  models = "loading";
  downloaded = 0;
  drawStatus();
  try {
    await startModels(pool, (share) => {
      const bar = $("status").querySelector("progress");
      const done = share >= 1 && downloaded < 1;
      downloaded = share;
      if (done) drawStatus();
      else if (bar) bar.value = share;
    });
    models = "ready";
  } catch (error) {
    console.error(error);
    models = "failed";
  }
  drawDocuments();
  drawStatus();
  if (models !== "ready") return;
  for (const doc of documents) if (doc.progress !== null) void read(doc);
  if (question) void ask(question, false);
}

$("form").onsubmit = (event) => {
  event.preventDefault();
  void ask(input.value, true, true);
};
$("examples").append(
  ...EXAMPLES.map((text) =>
    element("button", {
      type: "button",
      textContent: text,
      onclick: () => {
        input.value = text;
        void ask(text, true, true);
      },
    }),
  ),
);

const fromAddress = () => new URLSearchParams(location.hash.slice(1)).get("q")?.slice(0, 400);
addEventListener("hashchange", () => {
  const text = fromAddress();
  if (!text || text === question) return;
  input.value = text;
  void ask(text);
});

try {
  const response = await fetch("samples/index.json", { cache: "no-cache" });
  if (!response.ok) throw new Error(`samples: ${response.status}`);
  const index = (await response.json()) as SampleIndex;
  library.add(index.chunks);
  documents = [...index.documents.map(sample), ...documents];
  drawDocuments();
  input.value = fromAddress() ?? EXAMPLES[0];
  void ask(input.value);
  const saveData = (navigator as Navigator & { connection?: { saveData?: boolean } }).connection?.saveData;
  if (saveData) {
    models = "off";
    drawStatus();
  } else {
    // The page to look at comes first; the models would take most of a slow connection.
    const enough = new Promise((resolve) => setTimeout(resolve, 3000));
    void Promise.race([opening, enough]).finally(() => void loadModels());
  }
  const vectors = await fetch(`samples/${index.vectors}`);
  if (!vectors.ok) throw new Error(`vectors: ${vectors.status}`);
  library.setVectors(index.chunks, unpack(await vectors.arrayBuffer()));
  if (pool && question && (models as string) === "ready") void ask(question, false);
} catch (error) {
  console.error(error);
  report("The sample documents didn't load. Reload the page, or add a PDF of your own.");
}
