from __future__ import annotations

import gc

from PIL import Image

from ..model_registry import DEFAULT_MODEL_ID, get_model_config
from .clip_service import CLIPService
from .openclip_service import OpenCLIPService
from .siglip2_service import SigLIP2Service
from .vision_language_model import DEFAULT_TEXT_STRATEGY, detect_device, resolve_text_strategy


class ModelFactory:
    """Dispatches model calls to the correct vision-language service."""

    def __init__(self) -> None:
        self.device = detect_device()
        self._services = {
            "clip": CLIPService(),
            "openclip": OpenCLIPService(),
            "siglip2": SigLIP2Service(),
        }
        self._active_family: str | None = None

    @property
    def model_name(self) -> str:
        return get_model_config(DEFAULT_MODEL_ID).display_name

    def get_device(self) -> str:
        self.device = detect_device()
        return self.device

    def get_service(self, model_id: str | None = None):
        config = get_model_config(model_id)
        if self._active_family is not None and self._active_family != config.model_family:
            self.unload_all_models()
        try:
            service = self._services[config.model_family]
        except KeyError as exc:
            raise ValueError(f"Unsupported model family: {config.model_family}") from exc
        self._active_family = config.model_family
        return service

    def unload_all_models(self) -> None:
        for service in self._services.values():
            unload = getattr(service, "unload_model", None)
            if callable(unload):
                unload()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        self._active_family = None

    def release_loaded_models(self) -> bool:
        """Release model weights only when this process actually loaded a model."""
        if self._active_family is None:
            return False
        self.unload_all_models()
        return True

    def encode_image(self, image: Image.Image, model_id: str | None = None):
        service = self.get_service(model_id)
        embedding = service.encode_image(image, get_model_config(model_id).model_id)
        self.device = getattr(service, "device", self.device)
        return embedding

    def encode_text(
        self,
        text: str,
        model_id: str | None = None,
        text_strategy: str | None = DEFAULT_TEXT_STRATEGY,
    ):
        service = self.get_service(model_id)
        embedding = service.encode_text(text, get_model_config(model_id).model_id, text_strategy)
        self.device = getattr(service, "device", self.device)
        return embedding

    def text_prompts(
        self,
        text: str,
        model_id: str | None = None,
        text_strategy: str | None = DEFAULT_TEXT_STRATEGY,
    ) -> list[str]:
        service = self.get_service(model_id)
        return service.text_prompts(text, text_strategy)

    @staticmethod
    def resolve_text_strategy(text_strategy: str | None) -> str:
        return resolve_text_strategy(text_strategy)
