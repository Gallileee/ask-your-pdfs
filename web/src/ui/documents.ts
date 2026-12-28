/** The documents to search in: the samples, and PDFs that the visitor adds. */

import type { PDFDocumentProxy } from "pdfjs-dist";

import { readChunks } from "../pages.ts";
import type { Pool } from "../pool.ts";
import type { SampleIndex } from "../samples.ts";
import type { Library } from "../search.ts";
import { openPdf } from "./pdf.ts";

// The limits of the full app (rag/config.py).
const MAX_MB = 20;
const MAX_PAGES = 300;
const MAX_CHUNKS = 3000;

export interface Doc {
  name: string;
  pages: number;
  /** Searched in. */
  on: boolean;
  sample: boolean;
  url: string;
  pdf: () => Promise<PDFDocumentProxy>;
  /** Share that the model has read, null when there is nothing to wait for. */
  progress: number | null;
  stop: AbortController;
}

/** The message is for the visitor. */
export class Rejected extends Error {}

export function sample({ name, pages }: SampleIndex["documents"][number]): Doc {
  const url = new URL(`samples/${name}`, document.baseURI).href;
  let opened: Promise<PDFDocumentProxy> | null = null;
  const pdf = () => (opened ??= openPdf({ url }).catch((error) => ((opened = null), Promise.reject(error))));
  return { name, pages, on: true, sample: true, url, pdf, progress: null, stop: new AbortController() };
}

export async function addFile(file: File, documents: Doc[], library: Library): Promise<Doc> {
  if (file.size > MAX_MB * 1024 * 1024) throw new Rejected(`it is larger than ${MAX_MB} MB`);
  let pdf: PDFDocumentProxy;
  try {
    pdf = await openPdf({ data: new Uint8Array(await file.arrayBuffer()) });
  } catch (error) {
    const locked = error instanceof Error && error.name === "PasswordException";
    throw new Rejected(locked ? "it is protected by a password" : "it isn't a PDF, or it is damaged");
  }
  try {
    if (pdf.numPages > MAX_PAGES) throw new Rejected(`it has ${pdf.numPages} pages, the limit is ${MAX_PAGES}`);
    let name = file.name;
    for (let n = 2; documents.some((d) => d.name === name); n++) name = file.name.replace(/(\.pdf)?$/i, ` (${n})$1`);
    const chunks = await readChunks(pdf, name).catch(() => {
      throw new Rejected("its text can't be read");
    });
    if (!chunks.length) throw new Rejected("it has no text; a scanned document needs OCR first");
    if (chunks.length > MAX_CHUNKS) throw new Rejected(`it has too much text (${chunks.length} passages, the limit is ${MAX_CHUNKS})`);
    library.add(chunks);
    return {
      name,
      pages: pdf.numPages,
      on: true,
      sample: false,
      url: URL.createObjectURL(file),
      pdf: async () => pdf,
      progress: 0,
      stop: new AbortController(),
    };
  } catch (error) {
    void pdf.loadingTask.destroy();
    throw error;
  }
}

/** Until this is done, the document is found by its words only. */
export async function understand(doc: Doc, library: Library, pool: Pool, onProgress: () => void): Promise<void> {
  const chunks = library.chunks.filter((c) => c.source === doc.name);
  const vectors = await pool.embedDocument(
    chunks.map((c) => c.text),
    (done) => {
      doc.progress = done / chunks.length;
      onProgress();
    },
    doc.stop.signal,
  );
  library.setVectors(chunks, vectors);
  doc.progress = null;
}

export async function removeDoc(doc: Doc, library: Library): Promise<void> {
  doc.stop.abort(new Rejected("it was removed"));
  library.remove(doc.name);
  URL.revokeObjectURL(doc.url);
  void (await doc.pdf()).loadingTask.destroy();
}
