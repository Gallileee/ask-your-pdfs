import * as ort from "onnxruntime-web/wasm";

import { Bert, type ModelFiles } from "./bert.ts";
import { answer, type ToWorker } from "./pool.ts";

export interface Setup {
  runtime: Blob;
  embedder: { tokenizer: object; tokenizerConfig: object; weights: Blob };
  reranker: { tokenizer: object; tokenizerConfig: object; weights: Blob };
}

const scope = self as unknown as { onmessage: (event: MessageEvent) => void; postMessage(message: unknown): void };

async function setUp({ runtime, embedder, reranker }: Setup): Promise<void> {
  ort.env.wasm.numThreads = 1; // see pool.ts
  ort.env.wasm.wasmBinary = await runtime.arrayBuffer();
  const load = async (files: Setup["embedder"]) =>
    Bert.load(ort, { ...files, weights: new Uint8Array(await files.weights.arrayBuffer()) } satisfies ModelFiles);
  // One after the other: the runtime can't start twice at once.
  const { embed } = await load(embedder);
  const { relevance } = await load(reranker);
  scope.onmessage = async ({ data }: MessageEvent<ToWorker>) => scope.postMessage(await answer(data, embed, relevance));
  scope.postMessage("ready");
}

scope.onmessage = ({ data }: MessageEvent<Setup>) => {
  setUp(data).catch((error) => scope.postMessage({ failed: String(error) }));
};
