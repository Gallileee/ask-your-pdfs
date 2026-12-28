/** The search of rag/store.py in the "rerank" mode: candidates by meaning and by keywords, put in order by a
 * reranker. The models are passed in, so that this runs in a worker, in Node and in tests. */

import { looksEnglish, tokenize } from "./text.ts";

export interface Chunk {
  source: string;
  page: number;
  text: string;
}

export interface Hit extends Chunk {
  /** Position in each ranking, from 1; null if that search didn't propose it. */
  meaningRank: number | null;
  keywordRank: number | null;
  /** The reranker's score, about -11 to 11; null while the models are loading. */
  relevance: number | null;
}

export type Embed = (texts: string[]) => Promise<Float32Array[]>;
export type Relevance = (question: string, texts: string[]) => Promise<number[]>;

export const DIMENSIONS = 384;
export const QUERY_PREFIX = "Represent this sentence for searching relevant passages: "; // bge expects it
export const POOL = 20; // candidates from each search
/** Below this, even the best excerpt looks like nonsense (MIN_RERANK_SCORE in rag/config.py). */
export const MIN_RELEVANCE = -9.3;

const K1 = 1.5;
const B = 0.75;

/** Okapi BM25 over a fixed list of texts. */
export class BM25 {
  private readonly counts: Map<string, number>[];
  private readonly lengths: number[];
  private readonly average: number;
  readonly idf = new Map<string, number>();

  constructor(texts: string[]) {
    const found = new Map<string, number>();
    this.counts = [];
    this.lengths = [];
    for (const text of texts) {
      const words = tokenize(text);
      const count = new Map<string, number>();
      for (const word of words) count.set(word, (count.get(word) ?? 0) + 1);
      for (const word of count.keys()) found.set(word, (found.get(word) ?? 0) + 1);
      this.counts.push(count);
      this.lengths.push(words.length);
    }
    this.average = this.lengths.reduce((a, b) => a + b, 0) / Math.max(texts.length, 1);
    for (const [word, n] of found) this.idf.set(word, Math.log(1 + (texts.length - n + 0.5) / (n + 0.5)));
  }

  scores(question: string): number[] {
    const words = tokenize(question);
    return this.counts.map((count, i) => {
      const norm = K1 * (1 - B + (B * this.lengths[i]) / this.average);
      let score = 0;
      for (const word of words) {
        const n = count.get(word);
        if (n) score += (this.idf.get(word)! * n * (K1 + 1)) / (n + norm);
      }
      return score;
    });
  }
}

const best = (scores: ArrayLike<number>, n: number): number[] =>
  Array.from(scores, (_, i) => i)
    .sort((a, b) => scores[b] - scores[a] || b - a)
    .slice(0, n);

export class Library {
  readonly chunks: Chunk[] = [];
  /** A document that was just added has none until the model has read it; keywords find it already. */
  private readonly vectors = new Map<Chunk, Float32Array>();
  private view: { key: string; chunks: Chunk[]; bm25: BM25 } | null = null;

  add(chunks: Chunk[]): void {
    this.chunks.push(...chunks);
    this.view = null;
  }

  setVectors(chunks: Chunk[], vectors: Float32Array[]): void {
    if (chunks.length !== vectors.length) throw new Error("Every chunk needs a vector.");
    chunks.forEach((chunk, i) => this.vectors.set(chunk, vectors[i]));
  }

  remove(source: string): void {
    for (const chunk of this.chunks) if (chunk.source === source) this.vectors.delete(chunk);
    this.chunks.splice(0, Infinity, ...this.chunks.filter((c) => c.source !== source));
    this.view = null;
  }

  /** Only the documents to search in; word statistics come from them alone. */
  private in(sources: ReadonlySet<string>): { chunks: Chunk[]; bm25: BM25 } {
    const key = JSON.stringify([...sources].sort());
    if (this.view?.key !== key) {
      const chunks = this.chunks.filter((c) => sources.has(c.source));
      this.view = { key, chunks, bm25: new BM25(chunks.map((c) => c.text)) };
    }
    return this.view;
  }

  private byKeywords(question: string, sources: ReadonlySet<string>, n: number): Chunk[] {
    const { chunks, bm25 } = this.in(sources);
    const scores = bm25.scores(question);
    return best(scores, n)
      .filter((i) => scores[i] > 0)
      .map((i) => chunks[i]);
  }

  private byMeaning(vector: Float32Array, sources: ReadonlySet<string>, n: number): Chunk[] {
    const chunks = this.in(sources).chunks.filter((c) => this.vectors.has(c));
    const similarity = chunks.map((chunk) => {
      const other = this.vectors.get(chunk)!;
      let sum = 0;
      for (let i = 0; i < other.length; i++) sum += other[i] * vector[i];
      return sum;
    });
    return best(similarity, n).map((i) => chunks[i]);
  }

  /** What can be found before the models are there. */
  keywordSearch(question: string, sources: ReadonlySet<string>, k: number): Hit[] {
    return this.byKeywords(question, sources, k).map((chunk, i) => ({
      ...chunk,
      meaningRank: null,
      keywordRank: i + 1,
      relevance: null,
    }));
  }

  async search(question: string, sources: ReadonlySet<string>, k: number, embed: Embed, relevance: Relevance): Promise<Hit[]> {
    if (!question.trim() || !this.in(sources).chunks.length) return [];
    const pool = Math.max(k * 4, POOL);
    const [vector] = await embed([QUERY_PREFIX + question]);
    const keyword = this.byKeywords(question, sources, pool);
    const meaning = this.byMeaning(vector, sources, pool);
    const candidates = [...new Set([...meaning, ...keyword])];
    const scores = await relevance(question, candidates.map((c) => c.text));
    return candidates
      .map((chunk, i) => ({
        ...chunk,
        meaningRank: meaning.indexOf(chunk) + 1 || null,
        keywordRank: keyword.indexOf(chunk) + 1 || null,
        relevance: scores[i],
      }))
      .sort((a, b) => b.relevance - a.relevance)
      .slice(0, k);
  }
}

/** The sentence of an excerpt that the reranker likes best for the question. */
export async function bestSentence(question: string, text: string, relevance: Relevance): Promise<string> {
  const sentences = splitSentences(text);
  if (sentences.length < 2) return text;
  const scores = await relevance(question, sentences);
  return sentences[best(scores, 1)[0]];
}

/** Sentences; a piece too short to say anything, like "Fig." or "3.", stays with the one after it. */
export function splitSentences(text: string): string[] {
  const sentences: string[] = [];
  let start = "";
  for (const part of text.split(/(?<=[.!?])\s+(?=[^\p{Ll}])/u)) {
    start = start ? `${start} ${part}` : part;
    if (start.length < 40) continue;
    sentences.push(start);
    start = "";
  }
  if (start) {
    if (sentences.length) sentences[sentences.length - 1] += ` ${start}`;
    else sentences.push(start);
  }
  return sentences;
}

/** Whether even the best excerpt looks like nonsense for the question. The reranker reads only English. */
export function looksUnanswered(question: string, hits: Hit[]): boolean {
  return looksEnglish(question) && hits.length > 0 && hits.every((h) => h.relevance !== null && h.relevance < MIN_RELEVANCE);
}
