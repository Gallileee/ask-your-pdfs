/** The two models, run by ONNX Runtime. Like rag/bert.py, one text at a time: nothing is padded. */

import { Tokenizer } from "@huggingface/tokenizers";
import type { InferenceSession, Tensor } from "onnxruntime-web";

import type { Embed, Relevance } from "./search.ts";

export interface Runtime {
  InferenceSession: { create(model: Uint8Array, options?: InferenceSession.SessionOptions): Promise<InferenceSession> };
  Tensor: typeof Tensor;
}

export interface ModelFiles {
  tokenizer: object;
  tokenizerConfig: object;
  weights: Uint8Array;
}

const MAX_TOKENS = 512;

export class Bert {
  private readonly runtime: Runtime;
  private readonly tokenizer: Tokenizer;
  private readonly session: InferenceSession;

  private constructor(runtime: Runtime, tokenizer: Tokenizer, session: InferenceSession) {
    this.runtime = runtime;
    this.tokenizer = tokenizer;
    this.session = session;
  }

  static async load(runtime: Runtime, files: ModelFiles): Promise<Bert> {
    const session = await runtime.InferenceSession.create(files.weights, { graphOptimizationLevel: "all" });
    return new Bert(runtime, new Tokenizer(files.tokenizer, files.tokenizerConfig), session);
  }

  private async run(text: string, pair?: string): Promise<Float32Array> {
    const encoded = this.tokenizer.encode(text, {
      text_pair: pair ?? null,
      return_token_type_ids: true,
      truncation: true,
      max_length: MAX_TOKENS,
    });
    const tensor = (values: number[]) =>
      new this.runtime.Tensor("int64", BigInt64Array.from(values, BigInt), [1, values.length]);
    const inputs = {
      input_ids: tensor(encoded.ids),
      attention_mask: tensor(encoded.attention_mask),
      token_type_ids: tensor(encoded.token_type_ids),
    };
    const outputs = await this.session.run(inputs);
    return outputs[this.session.outputNames[0]].data as Float32Array;
  }

  /** The first token's vector, scaled to length 1. */
  embed: Embed = async (texts) => {
    const vectors = [];
    for (const text of texts) {
      const vector = (await this.run(text)).slice(0, 384);
      const length = Math.hypot(...vector);
      vectors.push(vector.map((x) => x / length));
    }
    return vectors;
  };

  relevance: Relevance = async (question, texts) => {
    const scores = [];
    for (const text of texts) scores.push((await this.run(question, text))[0]);
    return scores;
  };
}
