/** The sample documents, prepared by the build (scripts/build-index.ts). */

import { type Chunk, DIMENSIONS } from "./search.ts";

export interface SampleIndex {
  documents: { name: string; pages: number; bytes: number }[];
  chunks: Chunk[];
  /** File with the vectors of the chunks, one after another. Its name changes with the content. */
  vectors: string;
}

export function unpack(data: ArrayBuffer): Float32Array[] {
  const all = new Float32Array(data);
  return Array.from({ length: all.length / DIMENSIONS }, (_, i) => all.subarray(i * DIMENSIONS, (i + 1) * DIMENSIONS));
}
