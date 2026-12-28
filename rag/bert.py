"""The two default models, run directly on torch.

sentence-transformers runs them as well, and does for any other model you set. But importing it takes
several times longer than importing torch, and it pads every text of a batch to the longest one.
Both models are BERTs that read their result from the first token, which takes only a few lines. Here each
text is a job of its own for a pool of threads: nothing is padded, and a fast core takes the next
text while a slow one is still busy. The results are the same up to rounding (tests/test_bert.py).
"""

import os
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

_CORES = torch.get_num_threads()
_pool = ThreadPoolExecutor(os.cpu_count(), "bert", initializer=torch.set_num_threads, initargs=(1,))


def use_all_cores() -> None:
    """For a model run by sentence-transformers: torch takes the pool's one core for the setting of every
    thread started after it."""
    torch.set_num_threads(_CORES)


class Bert:
    def __init__(self, model: str, revision: str):
        self.tokenizer = Tokenizer.from_file(hf_hub_download(model, "tokenizer.json", revision=revision))
        self.tokenizer.enable_truncation(512)
        weights = load_file(hf_hub_download(model, "model.safetensors", revision=revision))
        self.weights = {name.removeprefix("bert."): w for name, w in weights.items()}
        self.layers = 1 + max(int(name.split(".")[2]) for name in self.weights if name.startswith("encoder.layer."))

    def _linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weights[f"{name}.weight"], self.weights[f"{name}.bias"])

    def _norm(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:], self.weights[f"{name}.LayerNorm.weight"], self.weights[f"{name}.LayerNorm.bias"], 1e-12)

    def _first_token(self, encoding) -> torch.Tensor:
        """What the last layer makes of the first token."""
        w = self.weights
        x = w["embeddings.word_embeddings.weight"][encoding.ids] + w["embeddings.token_type_embeddings.weight"][encoding.type_ids]
        x = self._norm("embeddings", x + w["embeddings.position_embeddings.weight"][: len(encoding.ids)])
        for i in range(self.layers):
            layer = f"encoder.layer.{i}"
            # Nobody reads the other tokens after the last layer, so it doesn't work them out.
            out = x if i < self.layers - 1 else x[:1]
            q, k, v = (
                self._linear(f"{layer}.attention.self.{name}", source).view(1, len(source), 12, 32).transpose(1, 2)
                for name, source in (("query", out), ("key", x), ("value", x))
            )
            attention = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(len(out), 384)
            x = self._norm(f"{layer}.attention.output", out + self._linear(f"{layer}.attention.output.dense", attention))
            inner = F.gelu(self._linear(f"{layer}.intermediate.dense", x))
            x = self._norm(f"{layer}.output", x + self._linear(f"{layer}.output.dense", inner))
        return x[0]

    def _run(self, job, texts: list) -> list:
        @torch.inference_mode()
        def one(encoding):
            return job(self._first_token(encoding)).tolist()

        encodings = self.tokenizer.encode_batch(texts)
        if len(texts) == 1:  # a question: no need for the pool
            return [one(encodings[0])]
        order = sorted(range(len(texts)), key=lambda i: -len(encodings[i].ids))  # the longest first: none is left for the end
        results = dict(zip(order, _pool.map(one, [encodings[i] for i in order])))
        return [results[i] for i in range(len(texts))]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._run(lambda x: F.normalize(x, dim=0), texts)

    def relevance(self, pairs: list[tuple[str, str]]) -> list[float]:
        return self._run(lambda x: self._linear("classifier", torch.tanh(self._linear("pooler.dense", x)))[0], pairs)
