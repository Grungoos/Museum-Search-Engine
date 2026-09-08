from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image


DEFAULT_TEXT_STRATEGY = "template_ensemble"
TEXT_MAX_LENGTH = 64
LOWERCASE_TEXT = True
TEXT_STRATEGIES = {
    "raw": "{query}",
    "photo_template": "This is a photo of {query}.",
    "museum_template": "a museum artwork depicting {query}",
    "artwork_template": "an artwork depicting {query}",
    "template_ensemble": "",
}
ENSEMBLE_TEMPLATES = [
    "{query}",
    "This is a photo of {query}.",
    "an artwork depicting {query}",
    "a museum artwork depicting {query}",
    "a painting or museum object depicting {query}",
]


class VisionLanguageModelService(Protocol):
    device: str

    def encode_image(self, image: Image.Image, model_id: str | None = None) -> np.ndarray:
        ...

    def encode_text(
        self,
        text: str,
        model_id: str | None = None,
        text_strategy: str | None = None,
    ) -> np.ndarray:
        ...

    def get_embedding_dim(self) -> int:
        ...

    def get_device(self) -> str:
        ...

    def get_model_info(self) -> dict[str, object]:
        ...

    def text_prompts(self, text: str, text_strategy: str | None = None) -> list[str]:
        ...


def detect_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def resolve_text_strategy(text_strategy: str | None) -> str:
    strategy = (text_strategy or DEFAULT_TEXT_STRATEGY).strip()
    if strategy not in TEXT_STRATEGIES:
        raise ValueError(
            f"Unknown text_strategy: {strategy}. "
            f"Allowed values: {', '.join(sorted(TEXT_STRATEGIES))}"
        )
    return strategy


def prepare_query(text: str, *, lowercase: bool = LOWERCASE_TEXT) -> str:
    prepared = " ".join(str(text or "").strip().split())
    if not prepared:
        raise ValueError("Search query must not be empty.")
    return prepared.lower() if lowercase else prepared


def text_prompts(text: str, text_strategy: str | None = None) -> list[str]:
    strategy = resolve_text_strategy(text_strategy)
    query = prepare_query(text, lowercase=LOWERCASE_TEXT and strategy != "raw")
    if strategy == "template_ensemble":
        return [template.format(query=query) for template in ENSEMBLE_TEMPLATES]
    return [TEXT_STRATEGIES[strategy].format(query=query)]


def normalize_vector(vector: np.ndarray, *, label: str = "embedding") -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"Cannot normalize {label} with invalid norm.")
    return (vector / norm).astype(np.float32)


def mean_normalized_embeddings(embeddings: list[np.ndarray]) -> np.ndarray:
    if not embeddings:
        raise ValueError("No text embeddings were generated.")
    if len(embeddings) == 1:
        return normalize_vector(embeddings[0], label="text embedding")
    return normalize_vector(np.mean(np.vstack(embeddings), axis=0), label="mean text embedding")
