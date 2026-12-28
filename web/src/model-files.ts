/** The two models: the ones of rag/config.py, converted to ONNX and with weights of 8 bits instead of 32. The
 * build downloads them once (scripts/fetch-models.ts) and the site serves them itself. */

export interface Model {
  name: string;
  /** Where the build gets it, at a fixed version. */
  from: string;
  revision: string;
  files: Record<"tokenizer.json" | "tokenizer_config.json" | "model_quantized.onnx", { path: string; bytes: number; sha256: string }>;
}

export const EMBEDDER: Model = {
  name: "bge-small-en-v1.5",
  from: "Xenova/bge-small-en-v1.5",
  revision: "ea104dacec62c0de699686887e3f920caeb4f3e3",
  files: {
    "tokenizer.json": { path: "tokenizer.json", bytes: 711396, sha256: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66" },
    "tokenizer_config.json": { path: "tokenizer_config.json", bytes: 366, sha256: "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3" },
    "model_quantized.onnx": { path: "onnx/model_quantized.onnx", bytes: 34014426, sha256: "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4" },
  },
};

export const RERANKER: Model = {
  name: "ms-marco-MiniLM-L-6-v2",
  from: "Xenova/ms-marco-MiniLM-L-6-v2",
  revision: "a09144355adeed5f58c8ed011d209bf8ee5a1fec",
  files: {
    "tokenizer.json": { path: "tokenizer.json", bytes: 711396, sha256: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66" },
    "tokenizer_config.json": { path: "tokenizer_config.json", bytes: 1242, sha256: "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53" },
    "model_quantized.onnx": { path: "onnx/model_quantized.onnx", bytes: 23143499, sha256: "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe" },
  },
};

/** The version is part of the address, so a browser never mixes two. */
export const folder = (model: Model): string => `models/${model.name}-${model.revision.slice(0, 8)}/`;
