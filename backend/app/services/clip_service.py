from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PIL import Image

from ..model_registry import ModelConfig, get_model_config
from .vision_language_model import (
    DEFAULT_TEXT_STRATEGY,
    detect_device,
    mean_normalized_embeddings,
    text_prompts,
)

logger = logging.getLogger(__name__)


class CLIPService:
    """Lazy OpenAI CLIP service with the shared retrieval interface."""

    def __init__(self) -> None:
        self.device = detect_device()
        self.active_model_id: str | None = None
        self.active_config: ModelConfig | None = None
        self._model: Any | None = None
        self._preprocess: Any | None = None
        self._clip_module: Any | None = None

    def load_model(self, model_id: str | None = None) -> ModelConfig:
        config = get_model_config(model_id)
        if config.model_family != "clip":
            raise ValueError(f"CLIPService cannot load model family {config.model_family}.")
        if self._model is not None and self.active_model_id == config.model_id:
            return config

        self.unload_model()
        try:
            import clip
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI CLIP is not installed. Please install backend/requirements.txt."
            ) from exc

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading %s on %s", config.display_name, self.device)
        model, preprocess = clip.load(config.loader_name, device=self.device)
        model.eval()
        self._model = model
        self._preprocess = preprocess
        self._clip_module = clip
        self.active_model_id = config.model_id
        self.active_config = config
        return config

    def unload_model(self) -> None:
        self._model = None
        self._preprocess = None
        self._clip_module = None
        self.active_model_id = None
        self.active_config = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def encode_image(self, image: Image.Image, model_id: str | None = None) -> np.ndarray:
        self.load_model(model_id)
        import torch

        assert self._model is not None
        assert self._preprocess is not None

        image_input = self._preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            features = self._model.encode_image(image_input)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return features.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def encode_text(
        self,
        text: str,
        model_id: str | None = None,
        text_strategy: str | None = DEFAULT_TEXT_STRATEGY,
    ) -> np.ndarray:
        self.load_model(model_id)
        assert self._model is not None
        assert self._clip_module is not None

        embeddings = [self._encode_text_prompt(prompt) for prompt in self.text_prompts(text, text_strategy)]
        return mean_normalized_embeddings(embeddings)

    def _encode_text_prompt(self, prompt: str) -> np.ndarray:
        import torch

        assert self._model is not None
        assert self._clip_module is not None

        tokens = self._clip_module.tokenize([prompt], truncate=True).to(self.device)
        with torch.inference_mode():
            features = self._model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return features.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def get_embedding_dim(self) -> int:
        if self.active_config and self.active_config.embedding_dim:
            return int(self.active_config.embedding_dim)
        if self._model is None:
            self.load_model(self.active_model_id)
        assert self._model is not None
        projection = getattr(self._model, "text_projection", None)
        if projection is not None and hasattr(projection, "shape"):
            return int(projection.shape[-1])
        return 0

    def get_device(self) -> str:
        self.device = detect_device()
        return self.device

    def get_model_info(self) -> dict[str, object]:
        config = self.active_config
        return config.public_dict() if config else {}

    @staticmethod
    def text_prompts(text: str, text_strategy: str | None = DEFAULT_TEXT_STRATEGY) -> list[str]:
        return text_prompts(text, text_strategy)
