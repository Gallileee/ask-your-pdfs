import { readFile } from "node:fs/promises";
import { join } from "node:path";

import * as ort from "onnxruntime-web/wasm";

import { Bert } from "../src/bert.ts";
import { EMBEDDER, folder, type Model, RERANKER } from "../src/model-files.ts";

/** The models as the page loads them, from `root`/models. */
export async function loadModels(root: string) {
  ort.env.wasm.numThreads = 1; // like the page
  const load = async (model: Model) =>
    Bert.load(ort, {
      tokenizer: JSON.parse(await readFile(join(root, folder(model), "tokenizer.json"), "utf8")),
      tokenizerConfig: JSON.parse(await readFile(join(root, folder(model), "tokenizer_config.json"), "utf8")),
      weights: await readFile(join(root, folder(model), "model_quantized.onnx")),
    });
  const [embedder, reranker] = await Promise.all([load(EMBEDDER), load(RERANKER)]);
  return { embed: embedder.embed, relevance: reranker.relevance };
}
