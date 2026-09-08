from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


DEFAULT_MODEL_ID = "openai_clip_vit_b_32"
MAIN_EVALUATION_VLM_MODEL_IDS = (
    "openai_clip_vit_b_16",
    "openclip_vit_b_16_laion2b_s34b_b88k",
    "siglip2_base_patch16_224",
)


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    display_name: str
    model_family: str
    provider: str
    architecture: str
    pretrained: str
    input_resolution: str
    description: str
    recommended_use: str
    speed_hint: str
    embedding_dim: int | None = None
    hf_model_id: str | None = None
    loader_name: str | None = None
    is_experimental: bool = False
    requires_transformers: bool = False
    requires_open_clip: bool = False
    requires_clip_package: bool = False
    vision_size_class: str | None = None
    patch_size: int | None = None
    vision_layers: int | None = None
    vision_width: int | None = None
    vision_heads: int | None = None
    image_patch_count: int | None = None
    text_context_length: int | None = None
    main_evaluation_model: bool = False
    main_evaluation_order: int | None = None
    load_spec_type: str | None = None
    expected_embedding_dim: int | None = None

    @property
    def resolution(self) -> str:
        return self.input_resolution

    @property
    def experimental(self) -> bool:
        return self.is_experimental

    def public_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload.pop("loader_name", None)
        payload["resolution"] = self.input_resolution
        payload["experimental"] = self.is_experimental
        payload["expected_embedding_dim"] = self.expected_embedding_dim or self.embedding_dim
        return payload


MODEL_REGISTRY: dict[str, ModelConfig] = {
    "openai_clip_vit_b_32": ModelConfig(
        model_id="openai_clip_vit_b_32",
        display_name="OpenAI CLIP ViT-B/32",
        model_family="clip",
        provider="OpenAI CLIP",
        architecture="ViT-B/32",
        pretrained="openai",
        input_resolution="224",
        embedding_dim=512,
        expected_embedding_dim=512,
        loader_name="ViT-B/32",
        load_spec_type="openai_clip",
        vision_size_class="Base",
        patch_size=32,
        vision_layers=12,
        vision_width=768,
        vision_heads=12,
        image_patch_count=49,
        text_context_length=77,
        description="Fast OpenAI CLIP baseline model.",
        recommended_use="Baseline, quick iterations, and direct comparison with SigLIP 2 Base.",
        speed_hint="fast",
        requires_clip_package=True,
    ),
    "openai_clip_vit_b_16": ModelConfig(
        model_id="openai_clip_vit_b_16",
        display_name="OpenAI CLIP ViT-B/16",
        model_family="clip",
        provider="OpenAI CLIP",
        architecture="ViT-B/16",
        pretrained="openai",
        input_resolution="224",
        embedding_dim=512,
        expected_embedding_dim=512,
        loader_name="ViT-B/16",
        load_spec_type="openai_clip",
        vision_size_class="Base",
        patch_size=16,
        vision_layers=12,
        vision_width=768,
        vision_heads=12,
        image_patch_count=196,
        text_context_length=77,
        main_evaluation_model=True,
        main_evaluation_order=1,
        description="OpenAI CLIP base model with smaller patches than ViT-B/32.",
        recommended_use="Verbindliches OpenAI-CLIP-Modell der Auswertung.",
        speed_hint="medium",
        requires_clip_package=True,
    ),
    "openclip_vit_b_16_laion2b_s34b_b88k": ModelConfig(
        model_id="openclip_vit_b_16_laion2b_s34b_b88k",
        display_name="OpenCLIP ViT-B/16 LAION-2B",
        model_family="openclip",
        provider="OpenCLIP / LAION",
        architecture="ViT-B-16",
        loader_name="ViT-B-16",
        pretrained="laion2b_s34b_b88k",
        hf_model_id="laion/CLIP-ViT-B-16-laion2B-s34B-b88K",
        input_resolution="224",
        embedding_dim=512,
        expected_embedding_dim=512,
        vision_size_class="Base",
        patch_size=16,
        vision_layers=12,
        vision_width=768,
        vision_heads=12,
        image_patch_count=196,
        text_context_length=77,
        main_evaluation_model=True,
        main_evaluation_order=2,
        load_spec_type="open_clip_pretrained",
        description="OpenCLIP ViT-B/16 trained on the English LAION-2B subset.",
        recommended_use="Verbindliches OpenCLIP-Modell der Auswertung.",
        speed_hint="medium",
        is_experimental=False,
        requires_open_clip=True,
    ),
    "openai_clip_vit_l_14": ModelConfig(
        model_id="openai_clip_vit_l_14",
        display_name="OpenAI CLIP ViT-L/14",
        model_family="clip",
        provider="OpenAI CLIP",
        architecture="ViT-L/14",
        pretrained="openai",
        input_resolution="224",
        embedding_dim=768,
        expected_embedding_dim=768,
        loader_name="ViT-L/14",
        load_spec_type="openai_clip",
        vision_size_class="Large",
        patch_size=14,
        vision_layers=24,
        vision_width=1024,
        vision_heads=16,
        image_patch_count=256,
        text_context_length=77,
        description="Larger OpenAI CLIP model with potentially stronger retrieval quality.",
        recommended_use="Quality-oriented experiments with more time and memory.",
        speed_hint="slow",
        requires_clip_package=True,
    ),
    "openclip_vit_h_14_laion2b": ModelConfig(
        model_id="openclip_vit_h_14_laion2b",
        display_name="OpenCLIP ViT-H/14 LAION-2B",
        model_family="openclip",
        provider="OpenCLIP",
        architecture="ViT-H-14",
        pretrained="laion2b_s32b_b79k",
        input_resolution="224",
        embedding_dim=1024,
        expected_embedding_dim=1024,
        loader_name="ViT-H-14",
        load_spec_type="open_clip_pretrained",
        vision_size_class="Huge",
        patch_size=14,
        vision_layers=32,
        vision_width=1280,
        vision_heads=16,
        image_patch_count=256,
        text_context_length=77,
        description="Large OpenCLIP model with LAION-2B pretraining.",
        recommended_use="Experimental comparisons with GPU and enough memory.",
        speed_hint="very slow",
        is_experimental=True,
        requires_open_clip=True,
    ),
    "siglip2_base_patch16_224": ModelConfig(
        model_id="siglip2_base_patch16_224",
        display_name="SigLIP 2 Base Patch16 224",
        model_family="siglip2",
        provider="Hugging Face / Google",
        hf_model_id="google/siglip2-base-patch16-224",
        architecture="SigLIP 2 Base Patch16",
        pretrained="google/siglip2-base-patch16-224",
        input_resolution="224",
        embedding_dim=768,
        expected_embedding_dim=768,
        load_spec_type="hf_transformers",
        vision_size_class="Base",
        patch_size=16,
        vision_layers=12,
        vision_width=768,
        vision_heads=12,
        image_patch_count=196,
        text_context_length=64,
        main_evaluation_model=True,
        main_evaluation_order=3,
        description="Fast SigLIP 2 baseline for initial retrieval experiments.",
        recommended_use="Verbindliches SigLIP-2-Modell der Auswertung.",
        speed_hint="fast",
        requires_transformers=True,
    ),
    "siglip2_base_patch16_384": ModelConfig(
        model_id="siglip2_base_patch16_384",
        display_name="SigLIP 2 Base Patch16 384",
        model_family="siglip2",
        provider="Hugging Face / Google",
        hf_model_id="google/siglip2-base-patch16-384",
        architecture="SigLIP 2 Base Patch16",
        pretrained="google/siglip2-base-patch16-384",
        input_resolution="384",
        embedding_dim=768,
        expected_embedding_dim=768,
        load_spec_type="hf_transformers",
        vision_size_class="Base",
        patch_size=16,
        vision_layers=12,
        vision_width=768,
        vision_heads=12,
        image_patch_count=576,
        text_context_length=64,
        description="Base model with higher input resolution than 224 px.",
        recommended_use="Experiments with finer visual details.",
        speed_hint="medium",
        requires_transformers=True,
    ),
    "siglip2_large_patch16_384": ModelConfig(
        model_id="siglip2_large_patch16_384",
        display_name="SigLIP 2 Large Patch16 384",
        model_family="siglip2",
        provider="Hugging Face / Google",
        hf_model_id="google/siglip2-large-patch16-384",
        architecture="SigLIP 2 Large Patch16",
        pretrained="google/siglip2-large-patch16-384",
        input_resolution="384",
        embedding_dim=1024,
        expected_embedding_dim=1024,
        load_spec_type="hf_transformers",
        vision_size_class="Large",
        patch_size=16,
        vision_layers=24,
        vision_width=1024,
        vision_heads=16,
        image_patch_count=576,
        text_context_length=64,
        description="Stronger Large model with higher memory and runtime needs.",
        recommended_use="Quality-oriented SigLIP 2 experiments with CUDA/GPU.",
        speed_hint="slow",
        requires_transformers=True,
    ),
    "siglip2_so400m_patch14_384": ModelConfig(
        model_id="siglip2_so400m_patch14_384",
        display_name="SigLIP 2 So400m Patch14 384",
        model_family="siglip2",
        provider="Hugging Face / Google",
        hf_model_id="google/siglip2-so400m-patch14-384",
        architecture="SigLIP 2 So400m Patch14",
        pretrained="google/siglip2-so400m-patch14-384",
        input_resolution="384",
        embedding_dim=1152,
        expected_embedding_dim=1152,
        load_spec_type="hf_transformers",
        vision_size_class="So400m",
        patch_size=14,
        vision_layers=27,
        vision_width=1152,
        vision_heads=16,
        image_patch_count=729,
        text_context_length=64,
        description="Shape-optimized SigLIP 2 model for advanced retrieval tests.",
        recommended_use="Experimental comparisons with enough GPU memory.",
        speed_hint="very slow",
        is_experimental=True,
        requires_transformers=True,
    ),
    "siglip2_giant_opt_patch16_384": ModelConfig(
        model_id="siglip2_giant_opt_patch16_384",
        display_name="SigLIP 2 Giant Opt Patch16 384",
        model_family="siglip2",
        provider="Hugging Face / Google",
        hf_model_id="google/siglip2-giant-opt-patch16-384",
        architecture="SigLIP 2 Giant Opt Patch16",
        pretrained="google/siglip2-giant-opt-patch16-384",
        input_resolution="384",
        embedding_dim=None,
        expected_embedding_dim=1536,
        load_spec_type="hf_transformers",
        vision_size_class="Giant",
        patch_size=16,
        image_patch_count=576,
        text_context_length=64,
        description="Very large experimental SigLIP 2 model with high RAM/VRAM requirements.",
        recommended_use="Only for special tests with very large memory budgets.",
        speed_hint="extremely slow",
        is_experimental=True,
        requires_transformers=True,
    ),
}


def get_model_config(model_id: str | None) -> ModelConfig:
    resolved_id = model_id or DEFAULT_MODEL_ID
    try:
        return MODEL_REGISTRY[resolved_id]
    except KeyError as exc:
        raise ValueError(f"Unknown model_id: {resolved_id}") from exc


def list_model_configs() -> list[ModelConfig]:
    return list(MODEL_REGISTRY.values())


def main_evaluation_model_configs() -> list[ModelConfig]:
    return [MODEL_REGISTRY[model_id] for model_id in MAIN_EVALUATION_VLM_MODEL_IDS]


def is_main_evaluation_model_id(model_id: str) -> bool:
    return model_id in MAIN_EVALUATION_VLM_MODEL_IDS


MODEL_CONFIG_DIGEST_FIELDS = (
    "model_id",
    "display_name",
    "model_family",
    "provider",
    "architecture",
    "loader_name",
    "pretrained",
    "hf_model_id",
    "input_resolution",
    "embedding_dim",
    "expected_embedding_dim",
    "vision_size_class",
    "patch_size",
    "vision_layers",
    "vision_width",
    "vision_heads",
    "image_patch_count",
    "text_context_length",
    "load_spec_type",
)


def model_config_digest_payload(config: ModelConfig) -> dict[str, object]:
    payload = asdict(config)
    payload["expected_embedding_dim"] = config.expected_embedding_dim or config.embedding_dim
    return {field: payload.get(field) for field in MODEL_CONFIG_DIGEST_FIELDS}


def model_config_sha256(config: ModelConfig) -> str:
    canonical = json.dumps(
        model_config_digest_payload(config),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
