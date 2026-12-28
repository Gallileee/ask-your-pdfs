/** The questions of evaluate.py, asked to the browser version: its own text extraction, the smaller models and
 * the same runtime. Exits with 1 below eval/thresholds.json ("browser").
 *
 *     npm run evaluate [-- --markdown file]
 */

import { appendFile, readFile } from "node:fs/promises";

import { unpack, type SampleIndex } from "../src/samples.ts";
import { bestSentence, type Hit, Library, looksUnanswered } from "../src/search.ts";
import { nodePool } from "./node-pool.ts";

interface Question {
  question: string;
  answers: { file: string; page: number; evidence: string }[];
}

const json = async (path: string) => JSON.parse(await readFile(path, "utf8"));
/** pdf.js and pypdf put spaces in different places, so quotes are compared by their letters. */
const letters = (text: string) => text.normalize("NFKD").toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");

const K = 5;
const { answerable, unanswerable } = (await json("../eval/questions.json")) as {
  answerable: Question[];
  unanswerable: { off_topic: string[]; near_topic: string[] };
};
const minimums = (await json("../eval/thresholds.json")).browser as Record<string, number>;

const { chunks, vectors, documents } = (await json("public/samples/index.json")) as SampleIndex;
const file = await readFile(`public/samples/${vectors}`);
const library = new Library();
library.add(chunks);
library.setVectors(chunks, unpack(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength) as ArrayBuffer));
const sources = new Set(documents.map((d) => d.name));

const { pool, close } = await nodePool("public");
const ask = (question: string): Promise<Hit[]> => library.search(question, sources, K, pool.embed, pool.relevance);
await ask("warm up");

const n = answerable.length;
const empty = () => ({ "hit@1": 0, "hit@k": 0, mrr: 0, "passage@k": 0 });
const count = empty(); // with the models
const keywords = empty(); // before they are there
let sentences = 0;
let heldBack = 0;
const missed: string[] = [];
for (const { question, answers } of answerable) {
  const pageOf = (h: Hit) => answers.find((a) => a.file === h.source && a.page === h.page);
  const says = (h: Hit, text = h.text) => {
    const answer = pageOf(h);
    return answer !== undefined && letters(text).includes(letters(answer.evidence));
  };
  const add = (to: typeof count, hits: Hit[]) => {
    const rank = hits.findIndex(pageOf) + 1;
    if (rank === 1) to["hit@1"]++;
    if (rank) to["hit@k"]++;
    if (rank) to.mrr += 1 / rank;
    if (hits.some((h) => says(h))) to["passage@k"]++;
  };
  add(keywords, library.keywordSearch(question, sources, K));
  const hits = await ask(question);
  add(count, hits);
  if (!hits.some(pageOf)) missed.push(question);
  const passage = hits.find((h) => says(h));
  if (passage && says(passage, await bestSentence(question, passage.text, pool.relevance))) sentences++;
  if (looksUnanswered(question, hits)) heldBack++;
}
let offTopic = 0;
for (const question of unanswerable.off_topic) if (looksUnanswered(question, await ask(question))) offTopic++;
await close();

const scores = Object.fromEntries(Object.entries(count).map(([name, value]) => [name, value / n]));
const failures = Object.entries(minimums)
  .filter(([name, low]) => !(scores[name] >= low)) // a name that doesn't exist fails too
  .map(([name, low]) => `${name} is ${scores[name]?.toFixed(3)}, needs at least ${low}`);
if (heldBack) failures.push(`${heldBack} questions with an answer were called unanswered`);

const row = (name: string, c: typeof count) =>
  `| ${name} | ${c["hit@1"]}/${n} | ${c["hit@k"]}/${n} | ${(c.mrr / n).toFixed(2)} | ${c["passage@k"]}/${n} |`;
const report = `| In the browser | hit@1 | hit@5 | MRR | passage@5 |
| --- | --- | --- | --- | --- |
${row("keywords, while the models load", keywords)}
${row("with the models", count)}

The sentence marked in the right excerpt holds the whole answer for ${sentences} of ${count["passage@k"]} questions.
Said to be unanswered: ${heldBack} of ${n} questions with an answer, ${offTopic} of ${unanswerable.off_topic.length} off topic.

${failures.length ? `Quality gate FAILED:\n${failures.map((f) => `- ${f}`).join("\n")}` : "Quality gate passed."}
`;
console.log(`Not found:\n${missed.map((q) => `  ${q}`).join("\n")}\n\n${report}`);
const markdown = process.argv.indexOf("--markdown");
if (markdown > 0) await appendFile(process.argv[markdown + 1], report);
process.exitCode = failures.length ? 1 : 0;
