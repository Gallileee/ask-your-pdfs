import { expect, test } from "vitest";

import { Pool, type Runner, answer, runnerFor } from "./pool.ts";
import { type Embed, type Hit, Library, type Relevance, bestSentence, looksUnanswered, splitSentences } from "./search.ts";

const chunk = (text: string, source = "a.pdf", page = 1) => ({ source, page, text });
const A = new Set(["a.pdf"]);

// Stand-ins for the models: a vector says whether the text is about cats or about cars.
const embed: Embed = async (texts) => texts.map((t) => Float32Array.of(+/cat|feline/i.test(t), +/car|vehicle/i.test(t)));
const relevance: Relevance = async (_, texts) => texts.map((t) => (t.includes("best") ? 5 : -t.length));

function library(...texts: string[]): Library {
  const lib = new Library();
  lib.add(texts.map((t) => chunk(t)));
  return lib;
}

test("finds by meaning what shares no word with the question, and says how", async () => {
  const lib = library("The feline is the best pet.", "A vehicle has wheels.", "Nothing to see here.");
  lib.setVectors(lib.chunks, await embed(lib.chunks.map((c) => c.text)));
  const [first] = await lib.search("cat", A, 5, embed, relevance);
  expect(first).toMatchObject({ text: "The feline is the best pet.", meaningRank: 1, keywordRank: null, relevance: 5 });
});

test("a document without vectors yet is found by its keywords", async () => {
  const lib = library("Membership costs 30 euros.", "Something else.");
  expect(lib.keywordSearch("membership", A, 5)).toMatchObject([{ keywordRank: 1, relevance: null }]);
  expect(await lib.search("membership", A, 5, embed, relevance)).toMatchObject([{ text: "Membership costs 30 euros." }]);
});

test("searches only in the chosen documents, and forgets removed ones", async () => {
  const lib = library("cats in a");
  lib.add([chunk("cats in b", "b.pdf")]);
  expect(lib.keywordSearch("cats", new Set(["b.pdf"]), 5).map((h) => h.source)).toEqual(["b.pdf"]);
  expect(lib.keywordSearch("cats", new Set(["a.pdf", "b.pdf"]), 5)).toHaveLength(2);
  lib.remove("b.pdf");
  expect(lib.keywordSearch("cats", new Set(["b.pdf"]), 5)).toEqual([]);
  expect(await lib.search("cats", new Set(), 5, embed, relevance)).toEqual([]);
});

test("a blank question finds nothing", async () => {
  expect(await library("cats").search("  ", A, 5, embed, relevance)).toEqual([]);
});

test("sentences keep short pieces and abbreviations together", () => {
  expect(splitSentences("See Fig. 3 for the full comparison of the models. It took 5.3 hours in total on a single GPU. Yes.")).toEqual([
    "See Fig. 3 for the full comparison of the models.",
    "It took 5.3 hours in total on a single GPU. Yes.",
  ]);
  expect(splitSentences("")).toEqual([]);
});

test("the best sentence is one of the excerpt's own", async () => {
  const text = "This one is about something else entirely, sorry. This is the best sentence of them all, really.";
  expect(await bestSentence("q", text, relevance)).toBe("This is the best sentence of them all, really.");
});

test("only an English question can look unanswered", () => {
  const hits = [{ relevance: -10 }] as Hit[];
  expect(looksUnanswered("Who wrote Hamlet?", hits)).toBe(true);
  expect(looksUnanswered("Kdo napsal Hamleta?", hits)).toBe(false);
  expect(looksUnanswered("Who wrote Hamlet?", [{ relevance: -9 }] as Hit[])).toBe(false);
  expect(looksUnanswered("Who wrote Hamlet?", [])).toBe(false);
});

// ---------- the pool ----------

const later = () => new Promise<void>((resolve) => setTimeout(resolve));

test("results come back in the order of the texts, whoever finishes first", async () => {
  const pool = new Pool();
  const runner: Runner = async (job) => (await later(), job.text.length);
  pool.addRunner(runner);
  pool.addRunner(runner);
  expect(await pool.relevance("q", ["a", "ccc", "bb"])).toEqual([1, 3, 2]);
});

test("a question goes before the rest of a document, and work waits for the first worker", async () => {
  const pool = new Pool();
  const seen: string[] = [];
  const document = pool.embedDocument(["d1", "d2", "d3"], () => {}, new AbortController().signal);
  const question = pool.embed(["question"]);
  pool.addRunner(async (job) => (seen.push(job.text), await later(), new Float32Array(1)));
  await Promise.all([document, question]);
  expect(seen[0]).toBe("question");
  expect(seen).toHaveLength(4);
});

test("a cancelled document leaves the queue, and the pool goes on", async () => {
  const pool = new Pool();
  const stop = new AbortController();
  const document = pool.embedDocument(["d1", "d2"], () => {}, stop.signal);
  stop.abort();
  await expect(document).rejects.toThrow();
  pool.addRunner(async (job) => job.text.length);
  expect(await pool.relevance("q", ["four"])).toEqual([4]);
});

test("a failed job is reported and its worker keeps working", async () => {
  const pool = new Pool();
  let receive: (m: never) => void;
  pool.addRunner(
    runnerFor(
      (m) => void answer(m, embed, async (_, [t]) => (t === "bad" ? Promise.reject(new Error("broken")) : [1])).then((r) => receive(r as never)),
      (r) => (receive = r as never),
    ),
  );
  await expect(pool.relevance("q", ["bad"])).rejects.toThrow("broken");
  expect(await pool.relevance("q", ["good"])).toEqual([1]);
});
