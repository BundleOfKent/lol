from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np


@dataclass
class EmbeddingResult:
    vectors: np.ndarray  # (n, d)
    model_name: str
    backend: str
    pooling: str


class EvidenceEncoder:
    """Encode evidence spans with a transformer or a deterministic hash fallback."""

    def __init__(
        self,
        model_name: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        device: str | None = None,
        max_length: int = 128,
        prefer_transformer: bool = True,
        pooling: Literal["mean", "cls"] = "mean",
        l2_normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.prefer_transformer = prefer_transformer
        self.pooling = pooling
        self.l2_normalize = l2_normalize
        self.device = device
        self._tokenizer = None
        self._model = None
        self.backend = "hash"

        if prefer_transformer:
            self._try_load_transformer()

    def _try_load_transformer(self) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except Exception:
            return

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self.device)
            self._model.eval()
            self.backend = "transformers"
        except Exception:
            self._tokenizer = None
            self._model = None
            self.backend = "hash"

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> EmbeddingResult:
        if self.backend == "transformers" and self._model is not None:
            vectors = self._encode_transformer(list(texts), batch_size=batch_size)
        else:
            vectors = self._encode_hash(list(texts))
        if self.l2_normalize:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
            vectors = vectors / norms
        return EmbeddingResult(
            vectors=vectors,
            model_name=self.model_name,
            backend=self.backend,
            pooling=self.pooling if self.backend == "transformers" else "hash",
        )

    def _encode_transformer(self, texts: list[str], batch_size: int) -> np.ndarray:
        import torch

        assert self._tokenizer is not None and self._model is not None
        outs: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                toks = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                toks = {k: v.to(self.device) for k, v in toks.items()}
                hidden = self._model(**toks).last_hidden_state
                if self.pooling == "cls":
                    pooled = hidden[:, 0]
                else:
                    mask = toks["attention_mask"].unsqueeze(-1)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                outs.append(pooled.detach().cpu().numpy())
        return np.vstack(outs).astype(np.float64)

    def _encode_hash(self, texts: list[str], dim: int = 384) -> np.ndarray:
        """
        Deterministic bag-of-hashed-ngrams embedding for offline/CI runs.
        Not a clinical encoder — only for pipeline smoke tests when transformers
        weights are unavailable.
        """
        vectors = np.zeros((len(texts), dim), dtype=np.float64)
        for i, text in enumerate(texts):
            tokens = text.lower().split()
            grams = tokens + [" ".join(tokens[j : j + 2]) for j in range(max(0, len(tokens) - 1))]
            for g in grams:
                h = hash(g) % dim
                s = 1.0 if (hash(g + "#sign") % 2 == 0) else -1.0
                vectors[i, h] += s
            n = np.linalg.norm(vectors[i])
            if n > 0:
                vectors[i] /= n
        return vectors
