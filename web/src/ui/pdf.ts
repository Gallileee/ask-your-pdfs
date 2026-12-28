import { getDocument, GlobalWorkerOptions, type PDFDocumentProxy } from "pdfjs-dist/legacy/build/pdf.mjs";
import workerUrl from "pdfjs-dist/legacy/build/pdf.worker.min.mjs?url";

GlobalWorkerOptions.workerSrc = workerUrl;
const asset = (name: string) => new URL(`pdfjs/${name}/`, document.baseURI).href;

export const openPdf = (source: { url: string } | { data: Uint8Array }): Promise<PDFDocumentProxy> =>
  getDocument({
    ...source,
    cMapUrl: asset("cmaps"),
    standardFontDataUrl: asset("standard_fonts"),
    wasmUrl: asset("wasm"),
    verbosity: 0,
  }).promise;
