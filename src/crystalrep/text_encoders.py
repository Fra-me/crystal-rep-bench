"""Frozen text encoders (HuggingFace transformers) with mean pooling. Analysis env.

The text side of the alignment is deliberately simple and frozen: one embedding per
description, computed once and cached, exactly like the structure encoders. Only the small
projection heads are trained (see align.py).
"""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from typing import Any

import numpy as np

DEFAULT_MODEL = "m3rg-iitd/matscibert"


def default_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


class TextEncoder:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_length: int = 512,
        device: str | None = None,
        dtype: str = "float32",
    ):
        self.model_name = model
        self.max_length = max_length
        self.device = device
        self.dtype = dtype
        self._loaded = False
        self.n_truncated = 0
        self.n_seen = 0

    # -- identity ----------------------------------------------------------------------
    @property
    def short_name(self) -> str:
        return self.model_name.rstrip("/").split("/")[-1].lower()

    def meta(self) -> dict[str, Any]:
        return {
            "encoder": self.model_name,
            "max_length": self.max_length,
            "pooling": "mean",
            "dtype": self.dtype,
            "transformers": version("transformers"),
        }

    def cache_key(self) -> str:
        digest = hashlib.sha256(json.dumps(self.meta(), sort_keys=True).encode()).hexdigest()
        return f"{self.short_name}-{digest[:8]}"

    # -- computation -------------------------------------------------------------------
    def load(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = self.device or default_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device).eval()
        if self.dtype == "float16":
            self.model = self.model.half()
        self._loaded = True

    def embed(self, texts: list[str]) -> np.ndarray:
        """(len(texts), hidden) float32: attention-masked mean of the last hidden state."""
        if not self._loaded:
            self.load()
        torch = self._torch
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        # Count truncation honestly: re-tokenise lengths without truncation (cheap).
        full = self.tokenizer(texts, truncation=False)["input_ids"]
        self.n_truncated += sum(len(ids) > self.max_length for ids in full)
        self.n_seen += len(texts)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            hidden = self.model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return pooled.float().cpu().numpy()
