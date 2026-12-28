/** Draws a page of a PDF and marks a passage on it. */

import { type PDFDocumentProxy, type RenderTask, TextLayer } from "pdfjs-dist/legacy/build/pdf.mjs";

import { locate } from "../locate.ts";

const MAX_PIXELS = 12_000_000; // a page can claim to be kilometres long
const FOUND = 0.6; // share of an excerpt's letters that has to be on the page

export interface Passage {
  excerpt: string;
  /** The part to mark more strongly. */
  sentence: string | null;
}

interface Box {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

function sameLine(a: Box, b: Box, sideways: boolean): boolean {
  const turn = ({ left, top, right, bottom }: Box): Box => ({ left: top, top: left, right: bottom, bottom: right });
  if (sideways) [a, b] = [turn(a), turn(b)];
  const height = b.bottom - b.top;
  return (
    Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 0.5 * Math.min(height, a.bottom - a.top) &&
    b.left - a.right < height &&
    a.left - b.right < height // the other column is further away
  );
}

export class Viewer {
  private readonly desk: HTMLElement;
  private readonly page: HTMLElement;
  private drawing = 0;
  private task: RenderTask | null = null;
  private sideways = false; // lines run down or up the page
  private text = { all: "", nodes: [] as { node: Text; start: number }[] };

  constructor(desk: HTMLElement, page: HTMLElement) {
    this.desk = desk;
    this.page = page;
  }

  /** Resolves to false if something else was asked for in the meantime. */
  async draw(pdf: PDFDocumentProxy, number: number): Promise<boolean> {
    const drawing = ++this.drawing;
    this.task?.cancel();
    const page = await pdf.getPage(number);
    const natural = page.getViewport({ scale: 1 });
    const style = getComputedStyle(this.desk);
    const room = this.desk.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    const scale = Math.min(room, 900) / natural.width;
    const viewport = page.getViewport({ scale });
    const sharp = Math.min(devicePixelRatio || 1, 2, Math.sqrt(MAX_PIXELS / (viewport.width * viewport.height)));

    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.floor(viewport.width * sharp));
    canvas.height = Math.max(1, Math.floor(viewport.height * sharp));
    const layer = document.createElement("div");
    layer.className = "text";
    const textLayer = new TextLayer({ textContentSource: await page.getTextContent(), container: layer, viewport });
    if (drawing !== this.drawing) return false;
    this.task = page.render({ canvas, viewport, transform: [sharp, 0, 0, sharp, 0, 0] });
    try {
      await Promise.all([this.task.promise, textLayer.render()]);
    } catch (error) {
      if (drawing !== this.drawing) return false;
      throw error;
    }
    if (drawing !== this.drawing) return false;

    const marks = document.createElement("div");
    marks.className = "marks";
    this.page.style.width = `${viewport.width}px`;
    this.page.style.height = `${viewport.height}px`;
    this.page.style.setProperty("--total-scale-factor", String(scale));
    this.page.replaceChildren(canvas, marks, layer);

    this.sideways = viewport.rotation % 180 !== 0;

    // One long text, and where each piece of it stands.
    const nodes = [];
    let all = "";
    const walker = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode() as Text | null; node; node = walker.nextNode() as Text | null) {
      nodes.push({ node, start: all.length });
      all += `${node.data}\n`;
    }
    this.text = { all, nodes };
    return true;
  }

  /** Returns whether the passage was found on the page that is shown. */
  mark(passage: Passage | null, animate: boolean): boolean {
    const marks = this.page.querySelector(".marks");
    if (!marks) return false;
    marks.replaceChildren();
    if (!passage) return true;
    const excerpt = locate(passage.excerpt, this.text.all);
    if (excerpt.share < FOUND) return false;
    const sentence = passage.sentence ? locate(passage.sentence, this.text.all) : null;
    const strong = sentence && sentence.share >= FOUND ? this.boxes(sentence.ranges) : [];
    const weak = this.boxes(excerpt.ranges);
    const add = (box: Box, kind: string, delay: number) => {
      const mark = document.createElement("i");
      mark.className = animate ? `${kind} drawn` : kind;
      mark.style.left = `${box.left}px`;
      mark.style.top = `${box.top}px`;
      mark.style.width = `${box.right - box.left}px`;
      mark.style.height = `${box.bottom - box.top}px`;
      mark.style.animationDelay = `${delay}ms`;
      marks.append(mark);
    };
    for (const box of weak) add(box, "excerpt", 0);
    strong.forEach((box, i) => add(box, "sentence", i * 120));

    const top = Math.min(...(strong.length ? strong : weak).map((b) => b.top));
    this.desk.scrollTo({ top: top - this.desk.clientHeight / 4 });
    return true;
  }

  /** One box per line of text, in the page's own coordinates. */
  private boxes(ranges: [number, number][]): Box[] {
    const origin = this.page.getBoundingClientRect();
    const lines: Box[] = [];
    for (const [from, to] of ranges) {
      for (const { node, start } of this.text.nodes) {
        const a = Math.max(from - start, 0);
        const b = Math.min(to - start, node.length);
        if (a >= b) continue;
        const range = document.createRange();
        range.setStart(node, a);
        range.setEnd(node, b);
        for (const r of range.getClientRects()) {
          const box = { left: r.left - origin.left, top: r.top - origin.top, right: r.right - origin.left, bottom: r.bottom - origin.top };
          if (box.right - box.left < 1) continue;
          const line = lines.find((l) => sameLine(l, box, this.sideways));
          if (!line) lines.push(box);
          else {
            line.left = Math.min(line.left, box.left);
            line.right = Math.max(line.right, box.right);
            line.top = Math.min(line.top, box.top);
            line.bottom = Math.max(line.bottom, box.bottom);
          }
        }
      }
    }
    return lines;
  }
}
