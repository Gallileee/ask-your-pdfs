/** Finding an excerpt in the text of its page. A port of locate() in rag/view.py. */

const SEED = 20; // letters that have to agree before two places count as the same text

/** Only the letters and digits, and where each was in `text`: spaces, hyphens, ligatures, line ends and accents
 * differ between the cleaned excerpt and the page, letters don't. */
function letters(text: string): { found: string; places: number[]; ends: number[] } {
  let found = "";
  const places: number[] = [];
  const ends: number[] = [];
  let at = 0;
  for (const char of text) {
    for (const c of char.normalize("NFKD").toLowerCase()) {
      if (!/[\p{L}\p{N}]/u.test(c)) continue;
      found += c;
      for (let i = 0; i < c.length; i++) {
        places.push(at);
        ends.push(at + char.length);
      }
    }
    at += char.length;
  }
  return { found, places, ends };
}

/** Where the excerpt is, as [start, end) ranges of `page`, and the share of its letters that was found. */
export function locate(excerpt: string, page: string): { ranges: [number, number][]; share: number } {
  const wanted = letters(excerpt).found;
  const { found: text, places, ends } = letters(page);
  const ranges: [number, number][] = [];
  const seed = Math.min(SEED, wanted.length);
  let matched = 0;
  let i = 0;
  while (seed && i + seed <= wanted.length) {
    let best = -1;
    let bestLength = 0;
    const start = wanted.slice(i, i + seed);
    // The same words can be on the page twice: take the place where most of it agrees.
    for (let at = text.indexOf(start); at >= 0; at = text.indexOf(start, at + 1)) {
      let length = seed;
      while (i + length < wanted.length && at + length < text.length && wanted[i + length] === text[at + length]) length++;
      if (length > bestLength) [best, bestLength] = [at, length];
    }
    if (!bestLength) {
      i++;
      continue;
    }
    let end = ends[best + bestLength - 1];
    while (end < page.length && /\p{M}/u.test(page[end])) end++; // the accents of the last letter
    ranges.push([places[best], end]);
    matched += bestLength;
    i += bestLength;
  }
  return { ranges, share: wanted.length ? matched / wanted.length : 0 };
}
