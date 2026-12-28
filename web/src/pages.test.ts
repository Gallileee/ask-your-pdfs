import { readFile } from "node:fs/promises";

import { getDocument } from "pdfjs-dist/legacy/build/pdf.mjs";
import { expect, test } from "vitest";

import { locate } from "./locate.ts";
import { readChunks } from "./pages.ts";

test.each(["chain-of-thought", "nist-ai-rmf", "self-rag", "sentence-bert"])(
  "every excerpt of %s is found on its page",
  async (name) => {
    const pdf = await getDocument({ data: new Uint8Array(await readFile(`../pdfs/${name}.pdf`)), verbosity: 0 }).promise;
    const pages: string[] = [];
    for (let n = 1; n <= pdf.numPages; n++) {
      const { items } = await (await pdf.getPage(n)).getTextContent();
      pages.push(items.map((item) => ("str" in item ? item.str : "")).join("\n"));
    }
    const chunks = await readChunks(pdf, name);
    expect(chunks.length).toBeGreaterThan(30);
    const lost = chunks.filter((c) => locate(c.text, pages[c.page - 1]).share <= 0.95);
    expect(lost).toEqual([]);
  },
  30_000,
);
