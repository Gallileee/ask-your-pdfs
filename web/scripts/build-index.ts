/** Reads the sample PDFs and embeds them, so that a visitor doesn't have to. Also copies what pdf.js needs at
 * run time. Everything here goes through the same code as a PDF that a visitor adds. */

import { createHash } from "node:crypto";
import { cp, mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";

import { getDocument } from "pdfjs-dist/legacy/build/pdf.mjs";

import { readChunks } from "../src/pages.ts";
import type { SampleIndex } from "../src/samples.ts";
import type { Chunk } from "../src/search.ts";
import { nodePool } from "./node-pool.ts";

const PDFS = "../pdfs";
// By name: the folder can also hold documents that somebody added to the Python app.
const SAMPLES = ["chain-of-thought.pdf", "nist-ai-rmf.pdf", "self-rag.pdf", "sentence-bert.pdf"];
const OUT = "public/samples";

for (const folder of ["cmaps", "standard_fonts", "wasm"])
  await cp(`node_modules/pdfjs-dist/${folder}`, `public/pdfjs/${folder}`, { recursive: true });
await mkdir(OUT, { recursive: true });

const documents: SampleIndex["documents"] = [];
const chunks: Chunk[] = [];
const inputs = createHash("sha256");
for (const name of SAMPLES) {
  const data = await readFile(join(PDFS, name));
  inputs.update(data);
  const pdf = await getDocument({ data: new Uint8Array(data), verbosity: 0 }).promise;
  documents.push({ name, pages: pdf.numPages, bytes: data.length });
  chunks.push(...(await readChunks(pdf, name)));
  await cp(join(PDFS, name), join(OUT, name));
}

// The vectors take a while. They depend on the text, the model and the code that runs it.
for (const file of ["src/model-files.ts", "src/bert.ts", "package-lock.json"]) inputs.update((await readFile(file, "utf8")).replaceAll("\r\n", "\n"));
const vectors = `vectors-${inputs.update(JSON.stringify(chunks)).digest("hex").slice(0, 12)}.bin`;
if (!(await readdir(OUT)).includes(vectors)) {
  const { pool, close } = await nodePool("public");
  const embedded = await pool.embed(chunks.map((c) => c.text));
  await close();
  for (const old of await readdir(OUT)) if (old.startsWith("vectors-")) await rm(join(OUT, old));
  await writeFile(join(OUT, vectors), Buffer.concat(embedded.map((v) => Buffer.from(v.buffer, v.byteOffset, v.byteLength))));
}
await writeFile(join(OUT, "index.json"), JSON.stringify({ documents, chunks, vectors } satisfies SampleIndex));
console.log(`${chunks.length} excerpts of ${documents.length} PDFs, ${vectors}`);
