/** Downloads the models once, keeps them in the browser's cache and starts the workers. */

import runtimeUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";

import { EMBEDDER, folder, type Model, RERANKER } from "../model-files.ts";
import type { Setup } from "../model.worker.ts";
import { type FromWorker, type Pool, runnerFor } from "../pool.ts";

const RUNTIME_BYTES = 14_848_852; // for the progress only
const sizes = [EMBEDDER, RERANKER].flatMap((m) => Object.values(m.files).map((f) => f.bytes));
const TOTAL = RUNTIME_BYTES + sizes.reduce((a, b) => a + b, 0);
/** What goes over the network: the runtime is compressed. */
export const DOWNLOAD_MB = Math.round((TOTAL - RUNTIME_BYTES + 3_800_000) / 1e6);

const CACHE = `models-${EMBEDDER.revision.slice(0, 8)}-${RERANKER.revision.slice(0, 8)}`;

/** Null where the browser has no cache for the page, for example in some private windows. */
async function openCache(): Promise<Cache | null> {
  try {
    for (const name of await caches.keys()) if (name.startsWith("models-") && name !== CACHE) await caches.delete(name);
    return await caches.open(CACHE);
  } catch {
    return null;
  }
}

export async function startModels(pool: Pool, onProgress: (share: number) => void): Promise<void> {
  const cache = await openCache();
  let received = 0;

  const get = async (path: string): Promise<Blob> => {
    const url = new URL(path, document.baseURI).href;
    const kept = await cache?.match(url).catch(() => undefined);
    const response = kept ?? (await fetch(url));
    if (!response.ok || !response.body) throw new Error(`${path}: ${response.status}`);
    const parts: BlobPart[] = [];
    const reader = response.body.getReader();
    for (let part = await reader.read(); !part.done; part = await reader.read()) {
      parts.push(part.value);
      received += part.value.length;
      onProgress(Math.min(received / TOTAL, 1));
    }
    const blob = new Blob(parts, { type: response.headers.get("Content-Type") ?? "" });
    // A full disk must not stop the search; the files are then downloaded again next time.
    if (!kept) await cache?.put(url, new Response(blob)).catch(() => {});
    return blob;
  };
  const getModel = async (model: Model) => {
    const [tokenizer, tokenizerConfig, weights] = await Promise.all(
      ["tokenizer.json", "tokenizer_config.json", "model_quantized.onnx"].map((name) => get(folder(model) + name)),
    );
    return { tokenizer: JSON.parse(await tokenizer.text()), tokenizerConfig: JSON.parse(await tokenizerConfig.text()), weights };
  };
  const [runtime, embedder, reranker] = await Promise.all([get(runtimeUrl), getModel(EMBEDDER), getModel(RERANKER)]);

  const count = workerCount();
  const started = Array.from({ length: count }, () => startWorker(pool, { runtime, embedder, reranker }));
  await Promise.any(started); // the others join when they are ready
}

/** Each worker holds both models, about 150 MB. Measured on a desktop computer, a question takes 1.6 s with two of
 * them, 0.8 s with four and 0.6 s with six. */
function workerCount(): number {
  const { hardwareConcurrency = 2, deviceMemory = 8 } = navigator as Navigator & { deviceMemory?: number };
  const small = deviceMemory <= 4 || matchMedia("(pointer: coarse)").matches; // Safari doesn't tell the memory
  const most = small ? 2 : hardwareConcurrency >= 12 ? 6 : 4;
  return Math.max(1, Math.min(most, hardwareConcurrency - 1));
}

function startWorker(pool: Pool, setup: Setup): Promise<void> {
  const worker = new Worker(new URL("../model.worker.ts", import.meta.url), { type: "module" });
  return new Promise((resolve, reject) => {
    worker.onerror = (event) => reject(new Error(event.message));
    worker.onmessage = ({ data }) => {
      if (data !== "ready") {
        worker.terminate();
        reject(new Error(data.failed));
        return;
      }
      const runner = runnerFor(
        (message) => worker.postMessage(message),
        (receive) => (worker.onmessage = (event: MessageEvent<FromWorker>) => receive(event.data)),
      );
      pool.addRunner(runner);
      resolve();
    };
    worker.postMessage(setup);
  });
}
