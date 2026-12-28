/** The text of a PDF, page by page. Used in the browser and, for the samples, in Node at build time. */

import type { PDFDocumentProxy } from "pdfjs-dist";

import type { Chunk } from "./search.ts";
import { clean, splitText } from "./text.ts";

export async function readChunks(pdf: PDFDocumentProxy, source: string): Promise<Chunk[]> {
  const chunks: Chunk[] = [];
  for (let page = 1; page <= pdf.numPages; page++) {
    const { items } = await (await pdf.getPage(page)).getTextContent();
    const text = clean(items.map((item) => ("str" in item ? item.str + (item.hasEOL ? "\n" : "") : "")).join(""));
    if (text.length < 30) continue; // blank, or only a picture
    // A chunk never crosses a page, so it has exactly one page to cite.
    for (const part of splitText(text)) chunks.push({ source, page, text: part });
  }
  return chunks;
}
