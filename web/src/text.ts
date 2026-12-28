/** Text of a PDF page -> overlapping chunks, and the words of a text. The same rules as rag/pdf.py and
 * rag/store.py; src/parity.json holds examples that both languages are tested on. */

export const CHUNK_SIZE = 800; // characters
export const CHUNK_OVERLAP = 150;

export function clean(text: string): string {
  return text
    .normalize("NFKC") // turns ligatures like "ﬁ" into "fi"
    .toWellFormed()
    .replace(/[\0\uFFFD]/g, " ")
    .replace(/([\p{L}\p{N}_])-\n([\p{L}\p{N}_])/gu, "$1$2") // words hyphenated at line ends
    .replace(/\s+/g, " ")
    .trim();
}

/** Pack sentences into chunks of about `size` characters; each starts with the last `overlap` or so
 * characters, whole sentences, of the one before it. */
export function splitText(text: string, size = CHUNK_SIZE, overlap = CHUNK_OVERLAP): string[] {
  const pieces: string[] = [];
  for (let sentence of text.split(/(?<=[.!?])\s+/)) {
    // A "sentence" longer than a chunk (tables, references) is cut on word boundaries.
    while (sentence.length > size) {
      const space = sentence.lastIndexOf(" ", size - 1);
      const cut = space > 0 ? space : size;
      pieces.push(sentence.slice(0, cut));
      sentence = sentence.slice(cut).trimStart();
    }
    if (sentence) pieces.push(sentence);
  }

  const chunks: string[] = [];
  let current: string[] = [];
  const length = (parts: string[]) => parts.reduce((n, p) => n + p.length + 1, -1);
  for (const piece of pieces) {
    if (current.length && length([...current, piece]) > size) {
      chunks.push(current.join(" "));
      let tail: string[] = [];
      for (const previous of current.toReversed()) {
        if (length([previous, ...tail]) > overlap) break;
        tail.unshift(previous);
      }
      if (!tail.length) {
        const last = current.at(-1)!;
        tail = [last.slice(last.indexOf(" ", last.length - overlap) + 1)];
      }
      if (length([...tail, piece]) > size) tail = []; // the size limit matters more than the overlap
      current = tail;
    }
    current.push(piece);
  }
  if (current.length) chunks.push(current.join(" "));
  return chunks;
}

const STOPWORDS = new Set(
  (
    "a an and are as at be by does do for from has have how in is it its of on or that the this to " +
    "was were what when where which who why with use uses used according"
  ).split(" "),
);

export function tokenize(text: string): string[] {
  return (text.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((word) => !STOPWORDS.has(word));
}

// Words that make a question recognisably English; none is a common word in Czech, German, French,
// Spanish or Dutch.
const ENGLISH = new Set("what which who whose when where why how the are does did".split(" "));

export function looksEnglish(question: string): boolean {
  const ascii = [...question].every((c) => !/\p{L}/u.test(c) || c < "\x80");
  return ascii && (question.toLowerCase().match(/[a-z]+/g) ?? []).some((word) => ENGLISH.has(word));
}
