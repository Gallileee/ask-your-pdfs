/** Spreads the texts of a search over several workers, each with its own copy of the models. GitHub Pages can't
 * send the headers that threads inside ONNX Runtime need, so the work is split here instead. */

import type { Embed, Relevance } from "./search.ts";

export type Job = { kind: "embed"; text: string } | { kind: "relevance"; question: string; text: string };
export type Result = Float32Array | number;
/** Runs one job at a time. */
export type Runner = (job: Job) => Promise<Result>;

interface Waiting {
  job: Job;
  done: (result: Result) => void;
  failed: (error: unknown) => void;
}

export class Pool {
  private readonly urgent: Waiting[] = [];
  private readonly background: Waiting[] = [];
  private readonly idle: Runner[] = [];

  /** Workers can join while others are already at work. */
  addRunner(runner: Runner): void {
    this.idle.push(runner);
    this.next();
  }

  private next(): void {
    while (this.idle.length) {
      const waiting = this.urgent.shift() ?? this.background.shift();
      if (!waiting) return;
      const runner = this.idle.pop()!;
      runner(waiting.job)
        .then(waiting.done, waiting.failed)
        .finally(() => this.addRunner(runner));
    }
  }

  private run(jobs: Job[], queue: Waiting[], onDone?: () => void, signal?: AbortSignal): Promise<Result[]> {
    const order = jobs.map((_, i) => i).sort((a, b) => jobs[b].text.length - jobs[a].text.length);
    const promises: Promise<Result>[] = [];
    // The longest first, so that none is left for the end while the other workers have nothing to do.
    for (const i of order) {
      promises[i] = new Promise<Result>((resolve, reject) => {
        const waiting: Waiting = {
          job: jobs[i],
          done: (result) => {
            resolve(result);
            onDone?.();
          },
          failed: reject,
        };
        queue.push(waiting);
        signal?.addEventListener("abort", () => {
          const at = queue.indexOf(waiting);
          if (at >= 0) queue.splice(at, 1);
          reject(signal.reason);
        });
      });
    }
    this.next();
    return Promise.all(promises);
  }

  embed: Embed = async (texts) =>
    (await this.run(texts.map((text) => ({ kind: "embed", text })), this.urgent)) as Float32Array[];

  relevance: Relevance = async (question, texts) =>
    (await this.run(texts.map((text) => ({ kind: "relevance", question, text })), this.urgent)) as number[];

  /** Embeds a whole document. Questions asked meanwhile go first. */
  async embedDocument(texts: string[], onProgress: (done: number) => void, signal: AbortSignal): Promise<Float32Array[]> {
    signal.throwIfAborted();
    let done = 0;
    const jobs = texts.map((text): Job => ({ kind: "embed", text }));
    return (await this.run(jobs, this.background, () => onProgress(++done), signal)) as Float32Array[];
  }
}

// ---------- messages between the page and a worker ----------

export type ToWorker = { id: number; job: Job };
export type FromWorker = { id: number; result: Result } | { id: number; error: string };

/** The page's side of a worker. */
export function runnerFor(post: (message: ToWorker) => void, listen: (receive: (message: FromWorker) => void) => void): Runner {
  const open = new Map<number, { resolve: (r: Result) => void; reject: (e: Error) => void }>();
  let last = 0;
  listen((message) => {
    const call = open.get(message.id);
    open.delete(message.id);
    if ("error" in message) call?.reject(new Error(message.error));
    else call?.resolve(message.result);
  });
  return (job) =>
    new Promise((resolve, reject) => {
      open.set(++last, { resolve, reject });
      post({ id: last, job });
    });
}

/** The worker's side. */
export async function answer({ id, job }: ToWorker, embed: Embed, relevance: Relevance): Promise<FromWorker> {
  try {
    if (job.kind === "embed") return { id, result: (await embed([job.text]))[0] };
    return { id, result: (await relevance(job.question, [job.text]))[0] };
  } catch (error) {
    return { id, error: String(error) };
  }
}
