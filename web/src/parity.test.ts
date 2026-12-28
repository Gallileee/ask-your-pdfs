import { expect, test } from "vitest";

import { locate } from "./locate.ts";
import parity from "./parity.json";
import { BM25 } from "./search.ts";
import { clean, looksEnglish, splitText, tokenize } from "./text.ts";

// What the Python code returns for the same input: tests/test_web_parity.py writes the file.

test("clean", () => {
  for (const { text, result } of parity.clean) expect(clean(text)).toBe(result);
});

test("splitText", () => {
  for (const { text, size, overlap, result } of parity.split) expect(splitText(text, size, overlap)).toEqual(result);
});

test("tokenize and looksEnglish", () => {
  for (const { text, result } of parity.tokenize) expect(tokenize(text)).toEqual(result);
  for (const { text, result } of parity.english) expect(looksEnglish(text)).toBe(result);
});

test("BM25", () => {
  const bm25 = new BM25(parity.bm25.docs);
  for (const { question, result } of parity.bm25.scores)
    bm25.scores(question).forEach((score, i) => expect(score).toBeCloseTo(result[i], 8));
});

test("locate", () => {
  for (const { excerpt, page, ranges, share } of parity.locate) {
    const found = locate(excerpt, page);
    expect(found.ranges).toEqual(ranges);
    expect(found.share).toBeCloseTo(share, 8);
  }
});
