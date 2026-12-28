import { availableParallelism } from "node:os";
import { Worker } from "node:worker_threads";

import { type FromWorker, Pool, runnerFor } from "../src/pool.ts";

/** The pool of the page, on Node's worker threads: the same models, runtime and code. */
export async function nodePool(root: string, size = Math.min(8, availableParallelism())): Promise<{ pool: Pool; close: () => Promise<void> }> {
  const pool = new Pool();
  const workers = Array.from({ length: size }, () => new Worker(new URL("./node-worker.ts", import.meta.url), { workerData: root }));
  await Promise.all(
    workers.map(async (worker) => {
      await new Promise((resolve, reject) => worker.once("message", resolve).once("error", reject));
      pool.addRunner(runnerFor((m) => worker.postMessage(m), (receive) => worker.on("message", (m: FromWorker) => receive(m))));
    }),
  );
  return { pool, close: async () => void (await Promise.all(workers.map((w) => w.terminate()))) };
}
