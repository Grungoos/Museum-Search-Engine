from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PIL import Image

from ..model_registry import ModelConfig, get_model_config
from .vision_language_model import (
    DEFAULT_TEXT_STRATEGY,
    TEXT_MAX_LENGTH,
    detect_device,
    mean_normalized_embeddings,
    normalize_vector,
    prepare_query,
    resolve_text_strategy,
    text_prompts,
)

logger = logging.getLogger(__name__)

SIGLIP2_DEFAULT_MODEL_ID = "siglip2_base_patch16_224"


class SigLIP2Service:
    """Lazy Hugging Face Transformers wrapper for SigLIP 2 retrieval embeddings."""

    def __init__(self) -> None:
        self.device = self._detect_device()
        self.active_model_id: str | None = None
        self.active_config: ModelConfig | None = None
        self._model: Any | None = None
        self._processor: Any | None = None

    @property
    def model_id(self) -> str:
        return self.active_model_id or SIGLIP2_DEFAULT_MODEL_ID

    @property
    def model_name(self) -> str:
        return self.active_config.display_name if self.active_config else get_model_config(SIGLIP2_DEFAULT_MODEL_ID).display_name

    @staticmethod
    def _detect_device() -> str:
        return detect_device()

    def get_device(self) -> str:
        self.device = self._detect_device()
        return self.device

    def load_model(self, model_id: str | None = None) -> ModelConfig:
        config = get_model_config(model_id or SIGLIP2_DEFAULT_MODEL_ID)
        if config.model_family != "siglip2":
            raise ValueError(f"SigLIP2Service cannot load model family {config.model_family}.")
        if self._model is not None and self.active_model_id == config.model_id:
            return config

        self.unload_model()
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Transformers is not installed. Please install backend/requirements.txt."
            ) from exc

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading %s (%s) on %s", config.display_name, config.hf_model_id, self.device)

        try:
            if not config.hf_model_id:
                raise ValueError(f"SigLIP 2 model {config.model_id} has no hf_model_id.")
            processor = AutoProcessor.from_pretrained(config.hf_model_id, use_fast=False)
            model = AutoModel.from_pretrained(config.hf_model_id)
            model.to(self.device)
            model.eval()
        except RuntimeError as exc:
            self._handle_runtime_error(exc, config)
            raise
        except Exception as exc:
            raise RuntimeError(f"SigLIP 2 model could not be loaded: {exc}") from exc

        self._processor = processor
        self._model = model
        self.active_model_id = config.model_id
        self.active_config = config
        return config

    def unload_model(self) -> None:
        self._model = None
        self._processor = None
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
        assert self._processor is not None

        inputs = self._processor(images=[image.convert("RGB")], return_tensors="pt")
        inputs = self._to_device(inputs)
        try:
            with torch.inference_mode():
                features = self._feature_tensor(self._model.get_image_features(**inputs))
        except RuntimeError as exc:
            self._handle_runtime_error(exc, self.active_config)
            raise
        return self._normalize_tensor(features)

    def encode_text(
        self,
        text: str,
        model_id: str | None = None,
        text_strategy: str = DEFAULT_TEXT_STRATEGY,
    ) -> np.ndarray:
        prompts = self.text_prompts(text, text_strategy)
        embeddings = [self._encode_text_prompt(prompt, model_id) for prompt in prompts]
        return mean_normalized_embeddings(embeddings)

    def text_prompts(self, text: str, text_strategy: str = DEFAULT_TEXT_STRATEGY) -> list[str]:
        return text_prompts(text, text_strategy)

    @staticmethod
    def resolve_text_strategy(text_strategy: str | None) -> str:
        return resolve_text_strategy(text_strategy)

    @staticmethod
    def prepare_query(text: str) -> str:
        return prepare_query(text)

    def _encode_text_prompt(self, prompt: str, model_id: str | None = None) -> np.ndarray:
        self.load_model(model_id)
        import torch

        assert self._model is not None
        assert self._processor is not None

        inputs = self._processor(
            text=[prompt],
            padding="max_length",
            truncation=True,
            max_length=TEXT_MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = self._to_device(inputs)
        try:
            with torch.inference_mode():
                features = self._feature_tensor(self._model.get_text_features(**inputs))
        except RuntimeError as exc:
            self._handle_runtime_error(exc, self.active_config)
            raise
        return self._normalize_tensor(features)

    def get_embedding_dim(self) -> int:
        if self._model is None:
            self.load_model(self.active_model_id or SIGLIP2_DEFAULT_MODEL_ID)
        assert self._model is not None
        config = getattr(self._model, "config", None)
        projection_dim = getattr(config, "projection_dim", None)
        if projection_dim:
            return int(projection_dim)
        text_config = getattr(config, "text_config", None)
        if text_config is not None and getattr(text_config, "projection_size", None):
            return int(text_config.projection_size)
        return 0

    def _to_device(self, inputs: Any) -> Any:
        if hasattr(inputs, "to"):
            return inputs.to(self.device)
        return {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in dict(inputs).items()
        }

    @staticmethod
    def _normalize_tensor(features: Any) -> np.ndarray:
        import torch

        features = SigLIP2Service._feature_tensor(features)
        features = features / features.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
        return features.squeeze(0).detach().cpu().numpy().astype(np.float32)

    @staticmethod
    def _normalize_vector(vector: np.ndarray) -> np.ndarray:
        return normalize_vector(vector, label="text embedding")

    def get_model_info(self) -> dict[str, object]:
        config = self.active_config
        return config.public_dict() if config else {}

    @staticmethod
    def _feature_tensor(features: Any) -> Any:
        import torch

        if isinstance(features, torch.Tensor):
            return features
        for attr in ("image_embeds", "text_embeds", "pooler_output"):
            value = getattr(features, attr, None)
            if isinstance(value, torch.Tensor):
                return value
        last_hidden_state = getattr(features, "last_hidden_state", None)
        if isinstance(last_hidden_state, torch.Tensor):
            return last_hidden_state.mean(dim=1)
        if isinstance(features, (tuple, list)):
            for value in features:
                if isinstance(value, torch.Tensor):
                    return value
        return torch.as_tensor(features)

    @staticmethod
    def _handle_runtime_error(exc: RuntimeError, config: ModelConfig | None) -> None:
        message = str(exc).lower()
        if "out of memory" in message or ("cuda" in message and "memory" in message):
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            model_name = config.display_name if config else "SigLIP 2"
            raise RuntimeError(
                f"CUDA out of memory while loading or encoding with {model_name}. "
                "Choose a smaller model or use CPU/more memory."
            ) from exc


ClipService = SigLIP2Service
