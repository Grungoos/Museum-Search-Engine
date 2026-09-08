from __future__ import annotations

import logging
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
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


@dataclass(frozen=True)
class OpenCLIPVerificationResult:
    loader_name: str
    pretrained: str
    available: bool
    open_clip_torch_version: str
    resolved_loader_name: str | None = None
    resolved_pretrained: str | None = None
    load_spec_type: str = "open_clip_pretrained"
    message: str | None = None


def verify_openclip_pretrained_pair(loader_name: str, pretrained: str) -> OpenCLIPVerificationResult:
    try:
        import open_clip
    except ImportError as exc:
        raise RuntimeError("OpenCLIP ist nicht installiert. Bitte backend/requirements.txt installieren.") from exc

    try:
        version = importlib_metadata.version("open-clip-torch")
    except importlib_metadata.PackageNotFoundError:
        version = "unknown"

    available_pairs = _normalized_pretrained_pairs(open_clip.list_pretrained())
    requested_pair = (loader_name, pretrained)
    if requested_pair not in available_pairs:
        nearby = sorted(
            f"{model_name}/{tag}"
            for model_name, tag in available_pairs
            if model_name == loader_name or tag == pretrained
        )[:8]
        detail = f" Verfuegbare aehnliche Eintraege: {', '.join(nearby)}." if nearby else ""
        raise RuntimeError(
            "OpenCLIP-Checkpoint ist in der installierten open_clip_torch-Version nicht verfuegbar: "
            f"({loader_name!r}, {pretrained!r}). Kein Fallback auf ein aehnliches Modell erlaubt.{detail}"
        )

    return OpenCLIPVerificationResult(
        loader_name=loader_name,
        pretrained=pretrained,
        available=True,
        open_clip_torch_version=version,
        resolved_loader_name=loader_name,
        resolved_pretrained=pretrained,
    )


def _normalized_pretrained_pairs(entries: Any) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for entry in entries or []:
        if isinstance(entry, (tuple, list)) and len(entry) >= 2:
            pairs.add((str(entry[0]), str(entry[1])))
        elif isinstance(entry, dict):
            model_name = entry.get("model") or entry.get("model_name") or entry.get("name")
            pretrained = entry.get("pretrained") or entry.get("tag")
            if model_name and pretrained:
                pairs.add((str(model_name), str(pretrained)))
    return pairs


class OpenCLIPService:
    """Lazy OpenCLIP service with the shared retrieval interface."""

    def __init__(self) -> None:
        self.device = detect_device()
        self.active_model_id: str | None = None
        self.active_config: ModelConfig | None = None
        self._model: Any | None = None
        self._preprocess: Any | None = None
        self._tokenizer: Any | None = None

    def load_model(self, model_id: str | None = None) -> ModelConfig:
        config = get_model_config(model_id)
        if config.model_family != "openclip":
            raise ValueError(f"OpenCLIPService cannot load model family {config.model_family}.")
        if self._model is not None and self.active_model_id == config.model_id:
            return config

        self.unload_model()
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "OpenCLIP is not installed. Please install backend/requirements.txt."
            ) from exc

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading %s on %s", config.display_name, self.device)
        if config.load_spec_type == "hf_hub":
            if not config.hf_model_id:
                raise RuntimeError(f"OpenCLIP-Modell {config.model_id} hat keinen hf_model_id fuer hf_hub.")
            load_name = f"hf-hub:{config.hf_model_id}"
            model, _, preprocess = open_clip.create_model_and_transforms(load_name)
            tokenizer_name = load_name
        else:
            verification = verify_openclip_pretrained_pair(str(config.loader_name), config.pretrained)
            model, _, preprocess = open_clip.create_model_and_transforms(
                verification.resolved_loader_name,
                pretrained=verification.resolved_pretrained,
            )
            tokenizer_name = str(config.loader_name)
        model.to(self.device)
        model.eval()
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(tokenizer_name)
        self.active_model_id = config.model_id
        self.active_config = config
        return config

    def unload_model(self) -> None:
        self._model = None
        self._preprocess = None
        self._tokenizer = None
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
        embeddings = [self._encode_text_prompt(prompt) for prompt in self.text_prompts(text, text_strategy)]
        return mean_normalized_embeddings(embeddings)

    def _encode_text_prompt(self, prompt: str) -> np.ndarray:
        import torch

        assert self._model is not None
        assert self._tokenizer is not None

        tokens = self._tokenizer([prompt]).to(self.device)
        with torch.inference_mode():
            features = self._model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return features.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def get_embedding_dim(self) -> int:
        if self.active_config and self.active_config.embedding_dim:
            return int(self.active_config.embedding_dim)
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
