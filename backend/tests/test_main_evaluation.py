from __future__ import annotations

import json
import sys
import tempfile
import types
from unittest import mock
from pathlib import Path

import numpy as np

from app.corpus_fingerprint import DatasetFingerprint, compute_dataset_fingerprint
from app.config import EVALUATION_QUERY_CATALOG_PATH
from app.experiment_manifest import ExperimentManifestValidator, canonical_json_sha256
from app.index_service import IndexService
from app.model_registry import (
    MAIN_EVALUATION_VLM_MODEL_IDS,
    get_model_config,
    is_main_evaluation_model_id,
    model_config_sha256,
)
from app.services.model_factory import ModelFactory
from app.services.openclip_service import verify_openclip_pretrained_pair
from app.services.vision_language_model import text_prompts


DISALLOWED_EVALUATION_MODELS = [
    "openai_clip_vit_b_32",
    "openai_clip_vit_l_14",
    "openclip_vit_h_14_laion2b",
    "siglip2_base_patch16_384",
    "siglip2_large_patch16_384",
    "siglip2_so400m_patch14_384",
    "siglip2_giant_opt_patch16_384",
]


def test_exact_main_evaluation_model_list() -> None:
    assert list(MAIN_EVALUATION_VLM_MODEL_IDS) == [
        "openai_clip_vit_b_16",
        "openclip_vit_b_16_laion2b_s34b_b88k",
        "siglip2_base_patch16_224",
    ]


def test_disallowed_models_are_not_evaluation_models() -> None:
    for model_id in DISALLOWED_EVALUATION_MODELS:
        assert not is_main_evaluation_model_id(model_id)


def test_openclip_verification_accepts_exact_pair() -> None:
    fake_open_clip = types.SimpleNamespace(list_pretrained=lambda: [("ViT-B-16", "laion2b_s34b_b88k")])
    with mock.patch.dict(sys.modules, {"open_clip": fake_open_clip}):
        result = verify_openclip_pretrained_pair("ViT-B-16", "laion2b_s34b_b88k")
    assert result.available
    assert result.resolved_loader_name == "ViT-B-16"
    assert result.resolved_pretrained == "laion2b_s34b_b88k"


def test_openclip_verification_blocks_unknown_pair() -> None:
    fake_open_clip = types.SimpleNamespace(list_pretrained=lambda: [("ViT-H-14", "laion2b_s32b_b79k")])
    with mock.patch.dict(sys.modules, {"open_clip": fake_open_clip}):
        try:
            verify_openclip_pretrained_pair("ViT-B-16", "laion2b_s34b_b88k")
        except RuntimeError as exc:
            assert "Kein Fallback" in str(exc)
        else:
            raise AssertionError("unknown OpenCLIP pair was accepted")


def frozen_manifest() -> dict[str, object]:
    dataset = compute_dataset_fingerprint()
    query_payload = json.loads(EVALUATION_QUERY_CATALOG_PATH.read_text(encoding="utf-8"))
    query_sha = canonical_json_sha256(query_payload)
    return {
        "schema_version": "1.0",
        "experiment_id": "muse_bachelor_main_v1",
        "status": "frozen",
        "corpus": {
            "expected_image_count": 2000,
            "expected_sources": {"met": 1000, "cleveland": 1000},
            "expected_corpus_version": "muse_eval_corpus_v2_audited",
            "corpus_fingerprint": dataset.corpus_fingerprint,
            "metadata_sha256": dataset.metadata_sha256,
        },
        "query_catalog_path": "data/query_catalog.evaluation.json",
        "reference_catalog_path": "data/reference_catalog.evaluation.json",
        "catalogs": {
            "query_catalog": {
                "path": "data/query_catalog.evaluation.json",
                "catalog_id": "muse_text_queries_v1",
                "version": "1.0",
                "status": "frozen",
                "count": 30,
                "sha256": query_sha,
            },
            "reference_catalog": {
                "path": "data/reference_catalog.evaluation.json",
                "catalog_id": "muse_reference_images_v1",
                "version": "1.0",
                "status": "draft",
                "count": 0,
                "sha256": None,
            },
        },
        "text_to_image": {
            "enabled": True,
            "top_k": 10,
            "text_strategy": "raw",
            "query_language": "en",
            "source_filters": ["met", "cleveland"],
            "vlm_model_ids": list(MAIN_EVALUATION_VLM_MODEL_IDS),
            "include_bm25": True,
            "bm25_baseline_id": "bm25_metadata_v1",
        },
        "image_to_image": {
            "enabled": True,
            "top_k": 10,
            "source_filters": ["met", "cleveland"],
            "exclude_reference_image": True,
            "vlm_model_ids": list(MAIN_EVALUATION_VLM_MODEL_IDS),
        },
        "execution_policy": {
            "require_full_experiment_freeze_before_any_run": True,
        },
        "models": {
            "openai_clip_vit_b_16": {
                "family": "clip",
                "architecture": "ViT-B/16",
                "resolution": 224,
                "patch_size": 16,
                "expected_embedding_dim": 512,
                "load_spec_type": "openai_clip",
                "loader_name": "ViT-B/16",
                "pretrained": "openai",
            },
            "openclip_vit_b_16_laion2b_s34b_b88k": {
                "family": "openclip",
                "architecture": "ViT-B-16",
                "resolution": 224,
                "patch_size": 16,
                "expected_embedding_dim": 512,
                "load_spec_type": "open_clip_pretrained",
                "loader_name": "ViT-B-16",
                "pretrained": "laion2b_s34b_b88k",
                "hf_model_id": "laion/CLIP-ViT-B-16-laion2B-s34B-b88K",
            },
            "siglip2_base_patch16_224": {
                "family": "siglip2",
                "architecture": "SigLIP 2 Base Patch16",
                "resolution": 224,
                "patch_size": 16,
                "expected_embedding_dim": 768,
                "load_spec_type": "hf_transformers",
                "pretrained": "google/siglip2-base-patch16-224",
                "hf_model_id": "google/siglip2-base-patch16-224",
            },
        },
        "retrieval": {
            "similarity": "cosine",
            "normalize_image_embeddings": True,
            "normalize_text_embeddings": True,
            "compare_raw_scores_across_models": False,
            "fine_tuning": False,
            "quantization": False,
        },
        "evaluation": {
            "relevance_scale": [0, 1, 2, 3],
            "primary_rater_id": "rater_primary_01",
            "secondary_rater_id": "rater_secondary_01",
            "secondary_sample": {"unit": "task_image_pair", "fraction": 0.25, "stratify_by": "task_id", "rounding": "ceil", "seed": 42},
            "agreement": {
                "metric": "weighted_cohen_kappa", "weighting": "linear", "report_exact_agreement": True,
                "report_within_one_category": True, "confidence_level": 0.95,
                "confidence_interval_method": "stratified_paired_percentile_bootstrap", "bootstrap_repetitions": 10000, "bootstrap_seed": 42,
            },
            "retrieval_metrics_source": "primary_rater_only",
        },
    }


def test_manifest_validation_blocks_evaluation_deviations() -> None:
    cases = [
        (lambda m: m["text_to_image"].update({"vlm_model_ids": list(reversed(MAIN_EVALUATION_VLM_MODEL_IDS))}), "Reihenfolge"),
        (lambda m: m["text_to_image"].update({"vlm_model_ids": list(MAIN_EVALUATION_VLM_MODEL_IDS[:2])}), "Reihenfolge"),
        (lambda m: m["text_to_image"].update({"vlm_model_ids": [*MAIN_EVALUATION_VLM_MODEL_IDS, "openai_clip_vit_b_32"]}), "Reihenfolge"),
        (lambda m: m["models"]["openclip_vit_b_16_laion2b_s34b_b88k"].update({"pretrained": "datacomp"}), "pretrained"),
        (lambda m: m["models"]["openai_clip_vit_b_16"].update({"resolution": 384}), "resolution"),
        (lambda m: m["models"]["siglip2_base_patch16_224"].update({"patch_size": 14}), "patch_size"),
        (lambda m: m["text_to_image"].update({"top_k": 20}), "top_k"),
        (lambda m: m["text_to_image"].update({"text_strategy": "template_ensemble"}), "text_strategy"),
        (lambda m: m["text_to_image"].update({"source_filters": ["met"]}), "source_filters"),
        (lambda m: m["evaluation"]["agreement"].update({"weighting": "quadratic"}), "weighting"),
    ]
    dataset = compute_dataset_fingerprint()
    for mutator, expected in cases:
        manifest = frozen_manifest()
        mutator(manifest)
        blockers = ExperimentManifestValidator()._validate_manifest_content(manifest, dataset)
        assert any(expected in blocker for blocker in blockers)


def fake_dataset() -> DatasetFingerprint:
    return DatasetFingerprint(
        metadata_sha256="metadata",
        corpus_fingerprint="corpus",
        indexed_images_fingerprint="indexed",
        image_manifest_sha256="image_manifest",
        ordered_image_ids_sha256="ordered",
        document_count=2000,
        image_file_count=2000,
        source_distribution={"cleveland": 1000, "met": 1000},
        corpus_versions={"muse_eval_corpus_v2_audited": 2000},
        rows=[],
        ordered_image_ids=[str(index) for index in range(2000)],
    )


def write_fake_index(root: Path, model_id: str, **overrides: object) -> None:
    config = get_model_config(model_id)
    model_dir = root / model_id
    model_dir.mkdir(parents=True)
    dim = int(config.expected_embedding_dim or config.embedding_dim or 512)
    embeddings = np.zeros((2000, dim), dtype=np.float32)
    embeddings[:, 0] = 1.0
    np.save(model_dir / "image_embeddings.npy", embeddings)
    records = [{"image_id": str(index), "filename": f"{index}.jpg", "metadata": {}} for index in range(2000)]
    payload = {
        "index_schema_version": "2.0",
        "model_id": model_id,
        "display_name": config.display_name,
        "model_family": config.model_family,
        "provider": config.provider,
        "architecture": config.architecture,
        "loader_name": config.loader_name,
        "pretrained": config.pretrained,
        "hf_model_id": config.hf_model_id,
        "load_spec_type": config.load_spec_type,
        "input_resolution": config.input_resolution,
        "patch_size": config.patch_size,
        "expected_embedding_dim": dim,
        "observed_embedding_dim": dim,
        "embedding_dim": dim,
        "image_count": 2000,
        "failed_image_count": 0,
        "failed_images": [],
        "corpus_fingerprint": "corpus",
        "metadata_sha256": "metadata",
        "image_manifest_sha256": "image_manifest",
        "ordered_image_ids_sha256": "ordered",
        "model_config_sha256": model_config_sha256(config),
        "created_at": "2026-07-09T00:00:00+00:00",
        "images": records,
    }
    payload.update(overrides)
    (model_dir / "image_index.json").write_text(json.dumps(payload), encoding="utf-8")


def test_evaluation_index_validation_blocks_legacy_index() -> None:
    model_id = "openai_clip_vit_b_16"
    with tempfile.TemporaryDirectory() as tempdir:
        root = Path(tempdir)
        write_fake_index(root, model_id)
        path = root / model_id / "image_index.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.pop("image_manifest_sha256")
        path.write_text(json.dumps(payload), encoding="utf-8")
        with mock.patch("app.index_service.model_embeddings_path", lambda value: root / value / "image_embeddings.npy"), mock.patch(
            "app.index_service.model_index_path",
            lambda value: root / value / "image_index.json",
        ):
            result = IndexService(ModelFactory()).validate_evaluation_index(model_id, dataset=fake_dataset())
    assert not result["index_valid"]
    assert any("Indexmetadaten" in blocker for blocker in result["blockers"])


def test_evaluation_index_validation_accepts_complete_index() -> None:
    model_id = "openai_clip_vit_b_16"
    with tempfile.TemporaryDirectory() as tempdir:
        root = Path(tempdir)
        write_fake_index(root, model_id)
        with mock.patch("app.index_service.model_embeddings_path", lambda value: root / value / "image_embeddings.npy"), mock.patch(
            "app.index_service.model_index_path",
            lambda value: root / value / "image_index.json",
        ):
            result = IndexService(ModelFactory()).validate_evaluation_index(model_id, dataset=fake_dataset())
    assert result["index_valid"]


def validate_fake_index(model_id: str, **overrides: object) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as tempdir:
        root = Path(tempdir)
        write_fake_index(root, model_id, **overrides)
        with mock.patch("app.index_service.model_embeddings_path", lambda value: root / value / "image_embeddings.npy"), mock.patch(
            "app.index_service.model_index_path",
            lambda value: root / value / "image_index.json",
        ):
            return IndexService(ModelFactory()).validate_evaluation_index(model_id, dataset=fake_dataset())


def test_siglip_evaluation_index_accepts_null_loader_name_with_hf_spec() -> None:
    result = validate_fake_index("siglip2_base_patch16_224", loader_name=None)
    assert result["index_valid"]


def test_siglip_evaluation_index_blocks_missing_hf_model_id() -> None:
    result = validate_fake_index("siglip2_base_patch16_224", hf_model_id=None)
    assert not result["index_valid"]
    assert any("hf_model_id" in blocker for blocker in result["blockers"])


def test_siglip_evaluation_index_blocks_wrong_hf_model_id() -> None:
    result = validate_fake_index("siglip2_base_patch16_224", hf_model_id="google/wrong-model")
    assert not result["index_valid"]
    assert any("hf_model_id" in blocker for blocker in result["blockers"])


def test_openai_clip_evaluation_index_blocks_missing_loader_name() -> None:
    result = validate_fake_index("openai_clip_vit_b_16", loader_name=None)
    assert not result["index_valid"]
    assert any("loader_name" in blocker for blocker in result["blockers"])


def test_openclip_evaluation_index_blocks_missing_loader_name() -> None:
    result = validate_fake_index("openclip_vit_b_16_laion2b_s34b_b88k", loader_name=None)
    assert not result["index_valid"]
    assert any("loader_name" in blocker for blocker in result["blockers"])


def test_evaluation_index_blocks_unknown_load_spec_type() -> None:
    result = validate_fake_index("openai_clip_vit_b_16", load_spec_type="unknown_loader")
    assert not result["index_valid"]
    assert any("Unbekannter load_spec_type" in blocker for blocker in result["blockers"])


def test_evaluation_index_model_config_sha256_stays_protected() -> None:
    result = validate_fake_index("openai_clip_vit_b_16", model_config_sha256="wrong")
    assert not result["index_valid"]
    assert any("Modellkonfiguration" in blocker for blocker in result["blockers"])


def test_raw_text_strategy_preserves_original_text() -> None:
    assert text_prompts("Portrait of a Woman.", "raw") == ["Portrait of a Woman."]
    assert text_prompts("Portrait of a Woman.", "template_ensemble")[0] == "portrait of a woman."


class DummyService:
    def __init__(self) -> None:
        self.unloaded = 0

    def unload_model(self) -> None:
        self.unloaded += 1


def test_model_factory_unloads_on_family_switch() -> None:
    factory = ModelFactory()
    clip = DummyService()
    openclip = DummyService()
    siglip = DummyService()
    factory._services = {"clip": clip, "openclip": openclip, "siglip2": siglip}
    factory.get_service("openai_clip_vit_b_16")
    factory.get_service("siglip2_base_patch16_224")
    assert clip.unloaded == 1
    assert openclip.unloaded == 1
    assert siglip.unloaded == 1


def test_model_factory_unload_all_models() -> None:
    factory = ModelFactory()
    services = {"clip": DummyService(), "openclip": DummyService(), "siglip2": DummyService()}
    factory._services = services
    factory.unload_all_models()
    assert all(service.unloaded == 1 for service in services.values())
