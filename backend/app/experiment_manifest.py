from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

from PIL import Image

from .bm25_baseline_service import BM25BaselineService
from .config import (
    BACKEND_DIR,
    BM25_BASELINE_ID,
    BM25_EXPECTED_DOCUMENT_COUNT,
    EXPERIMENT_MANIFEST_PATH,
    EVALUATION_QUERY_CATALOG_PATH,
    EVALUATION_REFERENCE_CATALOG_PATH,
    IMAGES_DIR,
    METADATA_PATH,
)
from .corpus_fingerprint import compute_dataset_fingerprint
from .index_service import IndexService
from .model_registry import MAIN_EVALUATION_VLM_MODEL_IDS, get_model_config, model_config_sha256
from .reference_audit import (
    ReferenceAuditOverrides,
    load_audit_index,
    load_reference_audit_overrides,
    normalize_filename,
    resolve_reference_hard_flags,
)


MAIN_EVALUATION_TOP_K = 10
MAIN_EVALUATION_TEXT_STRATEGY = "raw"
MAIN_EVALUATION_SOURCE_FILTERS = ("met", "cleveland")
MANIFEST_SCHEMA_VERSION = "1.0"
EXPECTED_EXPERIMENT_ID = "muse_bachelor_main_v1"
QUERY_CATALOG_ID = "muse_text_queries_v1"
REFERENCE_CATALOG_ID = "muse_reference_images_v1"
CATALOG_SCHEMA_VERSION = "1.0"
QUERY_CATALOG_VERSION = "1.0"
REFERENCE_CATALOG_VERSION = "1.2"
DEFAULT_EXECUTION_POLICY = {"require_full_experiment_freeze_before_any_run": True}
EVALUATION_RELEVANCE_SCALE = [0, 1, 2, 3]
PRIMARY_RATER_ID = "rater_primary_01"
SECONDARY_RATER_ID = "rater_secondary_01"
EVALUATION_KAPPA_WEIGHTING = "linear"
EXPECTED_QUERY_TYPES = ("single_concept", "simple_specification", "compositional")
EXPECTED_QUERY_TEXTS = {
    f"Q{index:02d}": text
    for index, text in enumerate(
        [
            "portrait",
            "woman",
            "horse",
            "vessel",
            "landscape",
            "interior",
            "sculpture",
            "textile",
            "battle",
            "manuscript",
            "portrait of a woman",
            "ceramic vessel",
            "bronze sculpture",
            "blue composition",
            "seated woman",
            "sculpture of a head",
            "mountain landscape",
            "two figures",
            "geometric pattern",
            "floral pattern",
            "man wearing red clothing",
            "blue ceramic vessel",
            "person riding a horse",
            "person playing a musical instrument",
            "woman holding a child",
            "group of people around a table",
            "two figures facing each other",
            "person kneeling before another figure",
            "small figure in the background of a landscape",
            "person in an interior",
        ],
        start=1,
    )
}

REQUIRED_QUERY_FIELDS = {
    "query_id",
    "query_text",
    "query_type",
    "information_need",
    "relevance_criteria",
    "language",
    "is_compositional",
    "capability_tags",
    "progression_group",
    "selection_basis",
    "corpus_check_status",
    "notes",
}

REQUIRED_REFERENCE_FIELDS = {
    "reference_id",
    "image_id",
    "filename",
    "source",
    "primary_image_type",
    "reference_group",
    "title",
    "reference_role",
    "selection_reason",
    "primary_similarity_dimension",
    "secondary_similarity_dimensions",
    "expected_difficulty",
    "relevance_criteria",
    "known_difficulties",
    "audit_status",
    "original_audit_flags",
    "audit_overrides_applied",
    "remaining_hard_audit_flags",
    "reviewer",
    "review_date",
}

EXPECTED_REFERENCE_GROUPS = {
    "person_figure",
    "object_artifact",
    "landscape_nature",
    "architecture_interior",
    "sculpture_3d",
    "scene_action",
    "material_decorative",
    "manuscript_page",
}
GROUP_CODES = {
    "person_figure": "PER",
    "object_artifact": "OBJ",
    "landscape_nature": "LAN",
    "architecture_interior": "ARC",
    "sculpture_3d": "SCU",
    "scene_action": "SCE",
    "material_decorative": "MAT",
    "manuscript_page": "MAN",
}
SOURCE_CODES = {"met": "MET", "cleveland": "CLE"}
EXPECTED_REFERENCE_SPECS = {
    # (source, technical primary_image_type, manual reference_group, reference_role)
    "met_643540": ("met", "person_figure", "person_figure", "content_oriented"),
    "cleveland_311962": ("cleveland", "person_figure", "person_figure", "structure_oriented"),
    "met_451769": ("met", "object_artifact", "object_artifact", "structure_oriented"),
    "cleveland_94972": ("cleveland", "material_decorative", "object_artifact", "content_oriented"),
    "met_36033": ("met", "landscape_nature", "landscape_nature", "structure_oriented"),
    "cleveland_144968": ("cleveland", "landscape_nature", "landscape_nature", "content_oriented"),
    "met_437915": ("met", "architecture_interior", "architecture_interior", "content_oriented"),
    "cleveland_133132": ("cleveland", "architecture_interior", "architecture_interior", "structure_oriented"),
    "met_208578": ("met", "sculpture_3d", "sculpture_3d", "content_oriented"),
    "cleveland_118593": ("cleveland", "sculpture_3d", "sculpture_3d", "structure_oriented"),
    "met_436523": ("met", "scene_action", "scene_action", "structure_oriented"),
    "cleveland_457341": ("cleveland", "sculpture_3d", "scene_action", "content_oriented"),
    "met_42115": ("met", "material_decorative", "material_decorative", "content_oriented"),
    "cleveland_116901": ("cleveland", "scene_action", "material_decorative", "structure_oriented"),
    "met_365313": ("met", "modern_abstract", "manuscript_page", "structure_oriented"),
    "cleveland_160216": ("cleveland", "architecture_interior", "manuscript_page", "content_oriented"),
}
EXPECTED_REFERENCE_IDS_BY_IMAGE_ID = {
    image_id: f"REF-{GROUP_CODES[reference_group]}-{SOURCE_CODES[source]}-01"
    for image_id, (source, _primary_image_type, reference_group, _role) in EXPECTED_REFERENCE_SPECS.items()
}


class ExperimentManifestValidator:
    def __init__(
        self,
        *,
        index_service: IndexService | None = None,
        bm25_service: BM25BaselineService | None = None,
        manifest_path: Path = EXPERIMENT_MANIFEST_PATH,
    ) -> None:
        self.index_service = index_service
        self.bm25_service = bm25_service or BM25BaselineService()
        self.manifest_path = manifest_path

    def validate(self) -> dict[str, Any]:
        status = self.status()
        return {
            "valid": not status["blockers"],
            "can_start": status["full_experiment_ready"],
            "manifest_exists": status["manifest"]["exists"],
            "manifest_path": status["manifest"]["path"] or str(self.manifest_path),
            "experiment_id": status["manifest"]["experiment_id"],
            "title": "MUSE Auswertung",
            "blocking_reasons": status["blockers"],
            "warnings": status["warnings"],
            "dataset_fingerprint": {
                "metadata_path": str(METADATA_PATH),
                "images_dir": str(IMAGES_DIR),
                "metadata_sha256": status["corpus"]["metadata_sha256"],
                "corpus_fingerprint": status["corpus"]["corpus_fingerprint"],
                "image_manifest_sha256": status["corpus"]["image_manifest_sha256"],
                "ordered_image_ids_sha256": status["corpus"]["ordered_image_ids_sha256"],
                "document_count": status["corpus"]["image_count"],
                "image_file_count": status["corpus"]["image_count"],
                "source_distribution": status["corpus"]["source_distribution"],
                "corpus_versions": status["corpus"]["corpus_versions"],
            },
            "manifest_summary": {
                "digest": status["manifest"]["digest"],
                "model_ids": list(MAIN_EVALUATION_VLM_MODEL_IDS),
                "top_k": MAIN_EVALUATION_TOP_K,
                "text_strategy": MAIN_EVALUATION_TEXT_STRATEGY,
                "source_filters": list(MAIN_EVALUATION_SOURCE_FILTERS),
                "bm25_required": status["bm25"]["required_for_text_to_image"],
                "execution_policy": status["execution_policy"],
                "evaluation": status["evaluation"],
                "kappa_weighting": status["evaluation"].get("agreement", {}).get("weighting"),
                "text_to_image_ready": status["text_to_image_ready"],
                "image_to_image_ready": status["image_to_image_ready"],
                "full_experiment_ready": status["full_experiment_ready"],
            },
        }

    def status(self) -> dict[str, Any]:
        dataset = compute_dataset_fingerprint()
        blockers: list[str] = []
        warnings: list[str] = []
        corpus_blockers: list[str] = []
        manifest_exists = self.manifest_path.exists()
        manifest: dict[str, Any] = {}
        manifest_digest: str | None = None

        corpus_valid = True
        if dataset.document_count != BM25_EXPECTED_DOCUMENT_COUNT or dataset.image_file_count != BM25_EXPECTED_DOCUMENT_COUNT:
            corpus_valid = False
            corpus_blockers.append(
                f"Korpus enthaelt nicht exakt {BM25_EXPECTED_DOCUMENT_COUNT} Bilder und Metadatensaetze."
            )
        if dataset.source_distribution != {"cleveland": 1000, "met": 1000}:
            corpus_valid = False
            corpus_blockers.append("Datenquellen muessen exakt 1000 Cleveland- und 1000 Met-Bilder enthalten.")

        if not manifest_exists:
            blockers.append("Experimentmanifest fehlt. Erwartet wird backend/data/experiment_manifest.json.")
        else:
            try:
                manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if not isinstance(manifest, dict):
                    blockers.append("Experimentmanifest muss ein JSON-Objekt sein.")
                    manifest = {}
                manifest_digest = manifest_sha256(manifest)
            except Exception as exc:
                blockers.append(f"Experimentmanifest kann nicht gelesen werden: {exc}")
                manifest = {}

        manifest_blockers: list[str] = []
        if manifest:
            manifest_blockers.extend(self._validate_manifest_content(manifest, dataset))
        catalogs = manifest.get("catalogs") if isinstance(manifest.get("catalogs"), dict) else {}
        query_catalog_spec = catalogs.get("query_catalog") if isinstance(catalogs.get("query_catalog"), dict) else {}
        reference_catalog_spec = catalogs.get("reference_catalog") if isinstance(catalogs.get("reference_catalog"), dict) else {}
        execution_policy = manifest.get("execution_policy") if isinstance(manifest.get("execution_policy"), dict) else {}
        execution_policy = {
            **DEFAULT_EXECUTION_POLICY,
            **execution_policy,
        }

        manifest_model_specs = manifest.get("models") if isinstance(manifest.get("models"), dict) else {}
        model_statuses = []
        model_blockers: list[str] = []
        cross_index_blockers: list[str] = []
        cross_index_values: dict[str, set[str]] = {
            "corpus_fingerprint": set(),
            "metadata_sha256": set(),
            "image_manifest_sha256": set(),
            "ordered_image_ids_sha256": set(),
        }
        for model_id in MAIN_EVALUATION_VLM_MODEL_IDS:
            model_status = self._model_status(model_id, manifest_model_specs.get(model_id, {}), dataset)
            model_statuses.append(model_status)
            model_blockers.extend(model_status["blockers"])
            if model_status["index_valid"]:
                for key in cross_index_values:
                    value = model_status.get(key)
                    if value:
                        cross_index_values[key].add(str(value))
        valid_index_count = sum(1 for item in model_statuses if item["index_valid"])
        if valid_index_count == len(MAIN_EVALUATION_VLM_MODEL_IDS):
            for key, values in cross_index_values.items():
                if len(values) != 1:
                    cross_index_blockers.append(
                        f"Cross-Index-Konsistenz fehlgeschlagen: {key} ist nicht bei allen VLM-Indizes identisch."
                    )

        bm25_status = self._bm25_status(dataset)

        query_result = self.validate_query_catalog(
            query_catalog_spec.get("path") or manifest.get("query_catalog_path") or EVALUATION_QUERY_CATALOG_PATH,
            manifest_catalog=query_catalog_spec,
            legacy_path_value=manifest.get("query_catalog_path"),
        )
        reference_result = self.validate_reference_catalog(
            reference_catalog_spec.get("path") or manifest.get("reference_catalog_path") or EVALUATION_REFERENCE_CATALOG_PATH,
            dataset.rows,
            manifest_catalog=reference_catalog_spec,
            legacy_path_value=manifest.get("reference_catalog_path"),
        )
        warnings.extend(query_result["warnings"])
        warnings.extend(reference_result["warnings"])

        common_blockers = [
            *corpus_blockers,
            *blockers,
            *manifest_blockers,
            *model_blockers,
            *cross_index_blockers,
        ]
        text_to_image_blockers = [
            *common_blockers,
            *bm25_status["blockers"],
            *query_result["blocking_reasons"],
        ]
        image_to_image_blockers = [
            *common_blockers,
            *reference_result["blocking_reasons"],
        ]
        text_to_image_ready = not text_to_image_blockers
        image_to_image_ready = not image_to_image_blockers
        full_experiment_ready = text_to_image_ready and image_to_image_ready
        all_blockers = _dedupe_preserve_order([*text_to_image_blockers, *image_to_image_blockers])

        return {
            "ready": full_experiment_ready,
            "blocked": not full_experiment_ready,
            "text_to_image_ready": text_to_image_ready,
            "image_to_image_ready": image_to_image_ready,
            "full_experiment_ready": full_experiment_ready,
            "text_to_image_blockers": _dedupe_preserve_order(text_to_image_blockers),
            "image_to_image_blockers": _dedupe_preserve_order(image_to_image_blockers),
            "execution_policy": execution_policy,
            "evaluation": manifest.get("evaluation") if isinstance(manifest.get("evaluation"), dict) else {},
            "manifest": {
                "exists": manifest_exists,
                "valid": manifest_exists and not manifest_blockers and bool(manifest),
                "experiment_id": manifest.get("experiment_id") if manifest else None,
                "digest": manifest_digest,
                "path": str(self.manifest_path),
            },
            "corpus": {
                "image_count": dataset.document_count,
                "corpus_fingerprint": dataset.corpus_fingerprint,
                "metadata_sha256": dataset.metadata_sha256,
                "image_manifest_sha256": dataset.image_manifest_sha256,
                "ordered_image_ids_sha256": dataset.ordered_image_ids_sha256,
                "valid": corpus_valid,
                "source_distribution": dataset.source_distribution,
                "corpus_versions": dataset.corpus_versions,
                "blockers": corpus_blockers,
            },
            "query_catalog": query_result["summary"],
            "reference_catalog": reference_result["summary"],
            "models": model_statuses,
            "bm25": bm25_status,
            "blockers": all_blockers,
            "warnings": warnings,
        }

    def _validate_manifest_content(self, manifest: dict[str, Any], dataset: Any) -> list[str]:
        blockers: list[str] = []
        for section in (
            "schema_version",
            "experiment_id",
            "status",
            "corpus",
            "catalogs",
            "query_catalog_path",
            "reference_catalog_path",
            "text_to_image",
            "image_to_image",
            "execution_policy",
            "models",
            "retrieval",
            "evaluation",
        ):
            if section not in manifest:
                blockers.append(f"Experimentmanifest ist unvollstaendig: {section} fehlt.")
        if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            blockers.append(f"schema_version muss {MANIFEST_SCHEMA_VERSION} sein.")
        if manifest.get("experiment_id") != EXPECTED_EXPERIMENT_ID:
            blockers.append(f"experiment_id muss {EXPECTED_EXPERIMENT_ID} sein.")
        if manifest.get("status") != "frozen":
            blockers.append("Experimentmanifest muss status=frozen haben.")

        corpus = manifest.get("corpus") if isinstance(manifest.get("corpus"), dict) else {}
        if corpus.get("expected_image_count") != BM25_EXPECTED_DOCUMENT_COUNT:
            blockers.append(f"corpus.expected_image_count muss {BM25_EXPECTED_DOCUMENT_COUNT} sein.")
        if corpus.get("expected_sources") != {"met": 1000, "cleveland": 1000}:
            blockers.append("corpus.expected_sources muss met=1000 und cleveland=1000 enthalten.")
        if corpus.get("expected_corpus_version") not in dataset.corpus_versions:
            blockers.append("corpus.expected_corpus_version kommt im aktiven Datensatz nicht vor.")
        if corpus.get("corpus_fingerprint") != dataset.corpus_fingerprint:
            blockers.append("corpus_fingerprint im Manifest stimmt nicht mit dem aktiven Korpus ueberein.")
        if corpus.get("metadata_sha256") != dataset.metadata_sha256:
            blockers.append("metadata_sha256 im Manifest stimmt nicht mit der aktiven metadata.csv ueberein.")

        catalogs = manifest.get("catalogs") if isinstance(manifest.get("catalogs"), dict) else {}
        query_catalog = catalogs.get("query_catalog") if isinstance(catalogs.get("query_catalog"), dict) else {}
        reference_catalog = catalogs.get("reference_catalog") if isinstance(catalogs.get("reference_catalog"), dict) else {}
        if not query_catalog:
            blockers.append("catalogs.query_catalog fehlt oder ist kein Objekt.")
        if not reference_catalog:
            blockers.append("catalogs.reference_catalog fehlt oder ist kein Objekt.")
        if query_catalog and manifest.get("query_catalog_path") != query_catalog.get("path"):
            blockers.append("query_catalog_path stimmt nicht mit catalogs.query_catalog.path ueberein.")
        if reference_catalog and manifest.get("reference_catalog_path") != reference_catalog.get("path"):
            blockers.append("reference_catalog_path stimmt nicht mit catalogs.reference_catalog.path ueberein.")

        execution_policy = manifest.get("execution_policy") if isinstance(manifest.get("execution_policy"), dict) else {}
        if execution_policy.get("require_full_experiment_freeze_before_any_run") is not True:
            blockers.append("execution_policy.require_full_experiment_freeze_before_any_run muss true sein.")

        text_to_image = manifest.get("text_to_image") if isinstance(manifest.get("text_to_image"), dict) else {}
        image_to_image = manifest.get("image_to_image") if isinstance(manifest.get("image_to_image"), dict) else {}
        blockers.extend(self._validate_retrieval_section("text_to_image", text_to_image, allow_bm25=True))
        blockers.extend(self._validate_retrieval_section("image_to_image", image_to_image, allow_bm25=False))

        retrieval = manifest.get("retrieval") if isinstance(manifest.get("retrieval"), dict) else {}
        expected_retrieval = {
            "similarity": "cosine",
            "normalize_image_embeddings": True,
            "normalize_text_embeddings": True,
            "compare_raw_scores_across_models": False,
            "fine_tuning": False,
            "quantization": False,
        }
        for key, expected in expected_retrieval.items():
            if retrieval.get(key) != expected:
                blockers.append(f"retrieval.{key} muss {expected!r} sein.")

        models = manifest.get("models") if isinstance(manifest.get("models"), dict) else {}
        if set(models) != set(MAIN_EVALUATION_VLM_MODEL_IDS):
            blockers.append("models muss exakt die drei verbindlichen Hauptmodelle enthalten.")
        for model_id in MAIN_EVALUATION_VLM_MODEL_IDS:
            blockers.extend(self._validate_manifest_model(model_id, models.get(model_id, {})))
        blockers.extend(self._validate_evaluation_section(manifest.get("evaluation")))
        return blockers

    @staticmethod
    def _validate_evaluation_section(value: Any) -> list[str]:
        """Validate the frozen, fail-closed reliability configuration."""
        blockers: list[str] = []
        if not isinstance(value, dict):
            return ["evaluation muss ein Objekt sein."]
        if value.get("relevance_scale") != EVALUATION_RELEVANCE_SCALE:
            blockers.append("evaluation.relevance_scale muss exakt [0, 1, 2, 3] sein.")
        primary = value.get("primary_rater_id")
        secondary = value.get("secondary_rater_id")
        if primary != PRIMARY_RATER_ID:
            blockers.append(f"evaluation.primary_rater_id muss {PRIMARY_RATER_ID} sein.")
        if secondary != SECONDARY_RATER_ID:
            blockers.append(f"evaluation.secondary_rater_id muss {SECONDARY_RATER_ID} sein.")
        if not primary or not secondary or primary == secondary:
            blockers.append("evaluation muss zwei unterschiedliche pseudonymisierte Rater-IDs enthalten.")
        sample = value.get("secondary_sample") if isinstance(value.get("secondary_sample"), dict) else {}
        if sample.get("unit") != "task_image_pair":
            blockers.append("evaluation.secondary_sample.unit muss task_image_pair sein.")
        try:
            fraction = float(sample.get("fraction"))
        except (TypeError, ValueError):
            fraction = 0.0
        if fraction < 0.25:
            blockers.append("evaluation.secondary_sample.fraction darf nicht kleiner als 0.25 sein.")
        if sample.get("stratify_by") != "task_id":
            blockers.append("evaluation.secondary_sample.stratify_by muss task_id sein.")
        if sample.get("rounding") != "ceil":
            blockers.append("evaluation.secondary_sample.rounding muss ceil sein.")
        if sample.get("seed") != 42:
            blockers.append("evaluation.secondary_sample.seed muss 42 sein.")
        agreement = value.get("agreement") if isinstance(value.get("agreement"), dict) else {}
        if agreement.get("metric") != "weighted_cohen_kappa":
            blockers.append("evaluation.agreement.metric muss weighted_cohen_kappa sein.")
        if agreement.get("weighting") != EVALUATION_KAPPA_WEIGHTING:
            blockers.append("evaluation.agreement.weighting muss linear sein.")
        if agreement.get("report_exact_agreement") is not True:
            blockers.append("evaluation.agreement.report_exact_agreement muss true sein.")
        if agreement.get("report_within_one_category") is not True:
            blockers.append("evaluation.agreement.report_within_one_category muss true sein.")
        if agreement.get("confidence_level") != 0.95:
            blockers.append("evaluation.agreement.confidence_level muss 0.95 sein.")
        if agreement.get("confidence_interval_method") != "stratified_paired_percentile_bootstrap":
            blockers.append("evaluation.agreement.confidence_interval_method muss stratified_paired_percentile_bootstrap sein.")
        if agreement.get("bootstrap_repetitions") != 10000:
            blockers.append("evaluation.agreement.bootstrap_repetitions muss 10000 sein.")
        if agreement.get("bootstrap_seed") != 42:
            blockers.append("evaluation.agreement.bootstrap_seed muss 42 sein.")
        if value.get("retrieval_metrics_source") != "primary_rater_only":
            blockers.append("evaluation.retrieval_metrics_source muss primary_rater_only sein.")
        return blockers

    @staticmethod
    def _validate_retrieval_section(name: str, section: dict[str, Any], *, allow_bm25: bool) -> list[str]:
        blockers: list[str] = []
        if section.get("enabled") is not True:
            blockers.append(f"{name}.enabled muss true sein.")
        if section.get("top_k") != MAIN_EVALUATION_TOP_K:
            blockers.append(f"{name}.top_k muss {MAIN_EVALUATION_TOP_K} sein.")
        if tuple(section.get("source_filters") or []) != MAIN_EVALUATION_SOURCE_FILTERS:
            blockers.append(f"{name}.source_filters muss exakt met, cleveland sein.")
        if list(section.get("vlm_model_ids") or []) != list(MAIN_EVALUATION_VLM_MODEL_IDS):
            blockers.append(f"{name}.vlm_model_ids muss exakt die festgelegte Reihenfolge besitzen.")
        if name == "text_to_image":
            if section.get("text_strategy") != MAIN_EVALUATION_TEXT_STRATEGY:
                blockers.append("text_to_image.text_strategy muss raw sein.")
            if section.get("query_language") != "en":
                blockers.append("text_to_image.query_language muss en sein.")
            if section.get("include_bm25") is not True:
                blockers.append("text_to_image.include_bm25 muss true sein.")
            if section.get("bm25_baseline_id") != BM25_BASELINE_ID:
                blockers.append(f"text_to_image.bm25_baseline_id muss {BM25_BASELINE_ID} sein.")
        if not allow_bm25 and ("include_bm25" in section or "bm25_baseline_id" in section):
            blockers.append("image_to_image darf keine BM25-Konfiguration enthalten.")
        if name == "image_to_image" and section.get("exclude_reference_image") is not True:
            blockers.append("image_to_image.exclude_reference_image muss true sein.")
        return blockers

    @staticmethod
    def _validate_manifest_model(model_id: str, spec: Any) -> list[str]:
        blockers: list[str] = []
        if not isinstance(spec, dict):
            return [f"models.{model_id} fehlt oder ist kein Objekt."]
        config = get_model_config(model_id)
        expected_pairs = {
            "family": config.model_family,
            "architecture": config.architecture,
            "resolution": int(config.input_resolution),
            "patch_size": config.patch_size,
            "expected_embedding_dim": config.expected_embedding_dim or config.embedding_dim,
            "load_spec_type": config.load_spec_type,
        }
        for key, expected in expected_pairs.items():
            if spec.get(key) != expected:
                blockers.append(f"models.{model_id}.{key} muss {expected!r} sein.")
        if config.loader_name and spec.get("loader_name") != config.loader_name:
            blockers.append(f"models.{model_id}.loader_name muss {config.loader_name!r} sein.")
        if not config.loader_name and spec.get("loader_name") not in (None, ""):
            blockers.append(f"models.{model_id}.loader_name darf nicht gesetzt sein.")
        if spec.get("pretrained") != config.pretrained:
            blockers.append(f"models.{model_id}.pretrained muss {config.pretrained!r} sein.")
        if config.hf_model_id and spec.get("hf_model_id") != config.hf_model_id:
            blockers.append(f"models.{model_id}.hf_model_id muss {config.hf_model_id!r} sein.")
        return blockers

    def _model_status(self, model_id: str, manifest_model: dict[str, Any], dataset: Any) -> dict[str, Any]:
        config = get_model_config(model_id)
        blockers: list[str] = []
        registry_valid = (
            config.main_evaluation_model
            and config.main_evaluation_order == MAIN_EVALUATION_VLM_MODEL_IDS.index(model_id) + 1
            and config.patch_size == 16
            and str(config.input_resolution) == "224"
            and bool(config.expected_embedding_dim or config.embedding_dim)
        )
        if not registry_valid:
            blockers.append(f"Registry-Eintrag fuer {model_id} ist nicht als verbindliches Hauptmodell markiert.")
        load_spec_valid = self._dependency_and_load_spec_valid(config, blockers)
        if self.index_service is None:
            index_result = {
                "index_exists": False,
                "index_valid": False,
                "image_count": 0,
                "created_at": None,
                "corpus_fingerprint": None,
                "metadata_sha256": None,
                "image_manifest_sha256": None,
                "ordered_image_ids_sha256": None,
                "model_config_sha256": None,
                "index_schema_version": None,
                "blockers": ["VLM-Indexpruefung wurde uebersprungen, weil kein IndexService uebergeben wurde."],
            }
        else:
            index_result = self.index_service.validate_evaluation_index(
                model_id,
                dataset=dataset,
                manifest_model=manifest_model,
            )
        blockers.extend(index_result.get("blockers", []))
        return {
            "model_id": model_id,
            "display_name": config.display_name,
            "family": config.model_family,
            "provider": config.provider,
            "architecture": config.architecture,
            "vision_size_class": config.vision_size_class,
            "patch_size": config.patch_size,
            "input_resolution": config.input_resolution,
            "embedding_dim": index_result.get("embedding_dim") or config.expected_embedding_dim or config.embedding_dim,
            "expected_embedding_dim": config.expected_embedding_dim or config.embedding_dim,
            "checkpoint": config.hf_model_id or config.pretrained,
            "required": True,
            "registry_valid": registry_valid,
            "load_spec_valid": load_spec_valid,
            "index_exists": bool(index_result.get("index_exists")),
            "index_valid": bool(index_result.get("index_valid")),
            "image_count": int(index_result.get("image_count") or 0),
            "created_at": index_result.get("created_at"),
            "corpus_fingerprint": index_result.get("corpus_fingerprint"),
            "metadata_sha256": index_result.get("metadata_sha256"),
            "image_manifest_sha256": index_result.get("image_manifest_sha256"),
            "ordered_image_ids_sha256": index_result.get("ordered_image_ids_sha256"),
            "model_config_sha256": index_result.get("model_config_sha256") or model_config_sha256(config),
            "index_schema_version": index_result.get("index_schema_version"),
            "blockers": blockers,
            "warnings": index_result.get("warnings", []),
        }

    @staticmethod
    def _dependency_and_load_spec_valid(config: Any, blockers: list[str]) -> bool:
        if config.load_spec_type == "openai_clip":
            if not config.loader_name or config.pretrained != "openai":
                blockers.append("OpenAI-CLIP-Registry-Spezifikation ist unvollstaendig.")
                return False
            return True
        if config.load_spec_type == "open_clip_pretrained":
            if not config.loader_name or not config.pretrained:
                blockers.append("OpenCLIP-Registry-Spezifikation ist unvollstaendig.")
                return False
            if config.hf_model_id and not str(config.hf_model_id).startswith("laion/"):
                blockers.append("OpenCLIP-hf_model_id passt nicht zur festgelegten LAION-Spezifikation.")
                return False
            return True
        if config.load_spec_type == "hf_transformers":
            if not config.hf_model_id or config.pretrained != config.hf_model_id:
                blockers.append("Hugging-Face-Transformers-Spezifikation ist unvollstaendig.")
                return False
            if config.loader_name:
                blockers.append("hf_transformers darf keinen loader_name verwenden.")
                return False
            return True
        blockers.append(f"Unbekannter load_spec_type in der Registry: {config.load_spec_type!r}.")
        return False

    def _bm25_status(self, dataset: Any) -> dict[str, Any]:
        status = self.bm25_service.status()
        blockers: list[str] = []
        valid = bool(status.exists and not status.invalid)
        if not valid:
            blockers.append("Der BM25-Index ist fuer Text-zu-Bild nicht gueltig.")
        if status.document_count and status.document_count != BM25_EXPECTED_DOCUMENT_COUNT:
            blockers.append(f"BM25 enthaelt nicht exakt {BM25_EXPECTED_DOCUMENT_COUNT} Dokumente.")
        if status.corpus_fingerprint and status.corpus_fingerprint != dataset.corpus_fingerprint:
            blockers.append("BM25-Korpus-Fingerprint stimmt nicht.")
        if status.metadata_sha256 and status.metadata_sha256 != dataset.metadata_sha256:
            blockers.append("BM25-Metadata-SHA256 stimmt nicht.")
        return {
            "required_for_text_to_image": True,
            "valid": valid and not blockers,
            "index_exists": bool(status.exists),
            "document_count": int(status.document_count or 0),
            "corpus_fingerprint": status.corpus_fingerprint,
            "metadata_sha256": status.metadata_sha256,
            "blockers": blockers,
        }

    @staticmethod
    def validate_query_catalog(
        path_value: Any,
        *,
        manifest_catalog: dict[str, Any] | None = None,
        legacy_path_value: Any = None,
    ) -> dict[str, Any]:
        path = _resolve_backend_path(path_value)
        blocking: list[str] = []
        warnings: list[str] = []
        summary: dict[str, Any] = {
            "exists": False,
            "valid": False,
            "path": str(path) if path else "",
            "catalog_id": None,
            "catalog_version": None,
            "catalog_status": None,
            "query_count": 0,
            "expected_count": 30,
            "query_type_counts": {},
            "catalog_sha256": None,
            "exact_texts_valid": False,
            "blocking_reasons": blocking,
            "warnings": warnings,
        }
        if path is None or not path.exists():
            blocking.append("Querykatalog der Auswertung fehlt oder ist nicht lesbar.")
            return {"blocking_reasons": blocking, "warnings": warnings, "summary": summary}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            blocking.append(f"Querykatalog kann nicht gelesen werden: {exc}")
            return {"blocking_reasons": blocking, "warnings": warnings, "summary": summary}
        summary["exists"] = True
        catalog_sha = canonical_json_sha256(payload)
        summary["catalog_sha256"] = catalog_sha
        if not isinstance(payload, dict):
            blocking.append("Querykatalog der Auswertung muss ein JSON-Objekt mit queries sein.")
            payload = {}
        for key, expected in {
            "schema_version": CATALOG_SCHEMA_VERSION,
            "catalog_id": QUERY_CATALOG_ID,
            "catalog_version": QUERY_CATALOG_VERSION,
            "status": "frozen",
            "language": "en",
            "query_count": 30,
            "created_for_experiment": EXPECTED_EXPERIMENT_ID,
        }.items():
            if payload.get(key) != expected:
                blocking.append(f"Querykatalog.{key} muss {expected!r} sein.")
        summary["catalog_id"] = payload.get("catalog_id")
        summary["catalog_version"] = payload.get("catalog_version")
        summary["catalog_status"] = payload.get("status")
        items = payload.get("queries") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            blocking.append("Querykatalog muss ein JSON-Objekt mit queries-Liste sein.")
            items = []
        summary["query_count"] = len(items)
        if len(items) != 30:
            blocking.append(f"Querykatalog muss genau 30 Eintraege enthalten, gefunden wurden {len(items)}.")
        query_ids: list[str] = []
        query_texts: list[str] = []
        query_type_counts: Counter[str] = Counter()
        exact_texts_valid = True
        for index, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                blocking.append(f"Query {index}: Eintrag ist kein Objekt.")
                exact_texts_valid = False
                continue
            missing = sorted(REQUIRED_QUERY_FIELDS - set(item))
            if missing:
                blocking.append(f"Query {index}: fehlende Felder: {', '.join(missing)}")
            query_id = str(item.get("query_id") or "").strip()
            expected_id = f"Q{index:02d}"
            if query_id in query_ids:
                blocking.append(f"Query-ID ist doppelt: {query_id}")
            query_ids.append(query_id)
            if query_id != expected_id:
                blocking.append(f"Query {index}: query_id muss {expected_id} sein.")
            query_text = str(item.get("query_text") or "")
            query_texts.append(query_text)
            expected_text = EXPECTED_QUERY_TEXTS.get(expected_id)
            if query_text != expected_text:
                exact_texts_valid = False
                blocking.append(f"Query {expected_id}: query_text entspricht nicht dem eingefrorenen Katalog.")
            if query_text != query_text.strip():
                blocking.append(f"Query {query_id or index}: query_text enthaelt fuehrende oder nachgestellte Leerzeichen.")
            if query_text.endswith("."):
                blocking.append(f"Query {query_id or index}: query_text darf keinen automatisch ergaenzten Punkt enthalten.")
            lowered = query_text.lower()
            if lowered.startswith(("a photo of", "an artwork depicting", "a museum object showing")):
                blocking.append(f"Query {query_id or index}: query_text enthaelt einen unzulaessigen Promptpraefix.")
            if str(item.get("language") or "") != "en":
                blocking.append(f"Query {query_id or index}: language muss en sein.")
            expected_type = _expected_query_type(index)
            query_type = str(item.get("query_type") or "")
            query_type_counts[query_type] += 1
            if query_type not in EXPECTED_QUERY_TYPES:
                blocking.append(f"Query {query_id or index}: query_type ist nicht zugelassen.")
            if query_type != expected_type:
                blocking.append(f"Query {query_id or index}: query_type muss {expected_type} sein.")
            expected_compositional = index >= 21
            if item.get("is_compositional") is not expected_compositional:
                blocking.append(f"Query {query_id or index}: is_compositional ist inkonsistent.")
            criteria = item.get("relevance_criteria")
            if not _valid_relevance_criteria(criteria):
                blocking.append(f"Query {query_id or index}: relevance_criteria muss die nicht leeren Stufen 0, 1, 2, 3 enthalten.")
            if not str(item.get("information_need") or "").strip():
                blocking.append(f"Query {query_id or index}: information_need fehlt.")
            if not isinstance(item.get("capability_tags"), list) or not item.get("capability_tags"):
                blocking.append(f"Query {query_id or index}: capability_tags muss eine nicht leere Liste sein.")
            for field in ("progression_group", "selection_basis", "corpus_check_status"):
                if not str(item.get(field) or "").strip():
                    blocking.append(f"Query {query_id or index}: {field} fehlt.")
        if query_ids != [f"Q{index:02d}" for index in range(1, 31)]:
            blocking.append("Query-IDs muessen lueckenlos Q01 bis Q30 sein.")
        duplicate_texts = sorted(text for text, count in Counter(query_texts).items() if text and count > 1)
        if duplicate_texts:
            blocking.append("Querytexte muessen eindeutig sein: " + ", ".join(duplicate_texts))
        if any(query_type_counts.get(query_type, 0) != 10 for query_type in EXPECTED_QUERY_TYPES):
            blocking.append("Querykatalog muss exakt 10 Eintraege je query_type enthalten.")
        summary["query_type_counts"] = dict(sorted(query_type_counts.items()))
        summary["exact_texts_valid"] = exact_texts_valid
        if manifest_catalog is not None or legacy_path_value is not None:
            ExperimentManifestValidator._validate_catalog_manifest_spec(
                "query_catalog",
                manifest_catalog,
                legacy_path_value,
                path,
                {
                    "catalog_id": QUERY_CATALOG_ID,
                    "version": QUERY_CATALOG_VERSION,
                    "status": "frozen",
                    "count": 30,
                    "sha256": catalog_sha,
                },
                blocking,
            )
        summary["valid"] = not blocking
        summary["blocking_reasons"] = blocking
        summary["warnings"] = warnings
        return {
            "blocking_reasons": blocking,
            "warnings": warnings,
            "summary": summary,
        }

    @staticmethod
    def validate_reference_catalog(
        path_value: Any,
        metadata_rows: list[dict[str, str]],
        *,
        manifest_catalog: dict[str, Any] | None = None,
        legacy_path_value: Any = None,
    ) -> dict[str, Any]:
        path = _resolve_backend_path(path_value)
        blocking: list[str] = []
        warnings: list[str] = []
        metadata_by_image_id = {row.get("image_id", ""): row for row in metadata_rows}
        metadata_by_filename = {normalize_filename(row.get("filename", "")): row for row in metadata_rows}
        summary: dict[str, Any] = {
            "exists": False,
            "valid": False,
            "path": str(path) if path else "",
            "catalog_id": None,
            "catalog_version": None,
            "catalog_status": None,
            "reference_count": 0,
            "expected_count": 16,
            "type_counts": {},
            "reference_group_counts": {},
            "source_counts": {},
            "role_counts": {},
            "catalog_sha256": None,
            "blocking_reasons": blocking,
            "warnings": warnings,
        }
        if path is None or not path.exists():
            blocking.append("Auswertungsbezogener Referenzbildkatalog fehlt oder ist nicht lesbar.")
            if manifest_catalog is not None or legacy_path_value is not None:
                ExperimentManifestValidator._validate_catalog_manifest_spec(
                    "reference_catalog",
                    manifest_catalog,
                    legacy_path_value,
                    path,
                    {
                        "catalog_id": REFERENCE_CATALOG_ID,
                        "version": REFERENCE_CATALOG_VERSION,
                        "status": "draft",
                        "count": 0,
                        "sha256": None,
                    },
                    blocking,
                    allow_draft_missing=True,
                )
            return {"blocking_reasons": blocking, "warnings": warnings, "summary": summary}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            blocking.append(f"Referenzbildkatalog kann nicht gelesen werden: {exc}")
            return {"blocking_reasons": blocking, "warnings": warnings, "summary": summary}
        summary["exists"] = True
        catalog_sha = canonical_json_sha256(payload)
        summary["catalog_sha256"] = catalog_sha
        if not isinstance(payload, dict):
            blocking.append("Auswertungsbezogener Referenzbildkatalog muss ein JSON-Objekt mit references sein.")
            payload = {}
        for key, expected in {
            "schema_version": CATALOG_SCHEMA_VERSION,
            "catalog_id": REFERENCE_CATALOG_ID,
            "catalog_version": REFERENCE_CATALOG_VERSION,
            "status": "frozen",
            "reference_count": 16,
            "created_for_experiment": EXPECTED_EXPERIMENT_ID,
        }.items():
            if payload.get(key) != expected:
                blocking.append(f"Referenzbildkatalog.{key} muss {expected!r} sein.")
        summary["catalog_id"] = payload.get("catalog_id")
        summary["catalog_version"] = payload.get("catalog_version")
        summary["catalog_status"] = payload.get("status")
        items = payload.get("references") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            blocking.append("Referenzbildkatalog muss ein JSON-Objekt mit references-Liste sein.")
            items = []
        summary["reference_count"] = len(items)
        if len(items) != 16:
            blocking.append(f"Referenzbildkatalog muss genau 16 Eintraege enthalten, gefunden wurden {len(items)}.")
        audit = load_audit_index()
        try:
            approved_overrides = load_reference_audit_overrides()
        except ValueError as exc:
            blocking.append(f"Referenz-Audit-Overrides sind ungueltig: {exc}")
            approved_overrides = ReferenceAuditOverrides(schema_version="", overrides=())
        seen_reference_ids: set[str] = set()
        seen_images: set[str] = set()
        primary_image_type_counts: Counter[str] = Counter()
        reference_group_counts: Counter[str] = Counter()
        source_counts: Counter[str] = Counter()
        role_counts: Counter[str] = Counter()
        group_source_counts: Counter[tuple[str, str]] = Counter()
        group_role_counts: Counter[tuple[str, str]] = Counter()
        content_by_source: Counter[str] = Counter()
        for index, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                blocking.append(f"Referenzbild {index}: Eintrag ist kein Objekt.")
                continue
            missing = sorted(REQUIRED_REFERENCE_FIELDS - set(item))
            if missing:
                blocking.append(f"Referenzbild {index}: fehlende Felder: {', '.join(missing)}")
            reference_id = str(item.get("reference_id") or "").strip()
            if reference_id in seen_reference_ids:
                blocking.append(f"reference_id ist doppelt: {reference_id}")
            seen_reference_ids.add(reference_id)
            image_id = str(item.get("image_id") or "").strip()
            filename = normalize_filename(item.get("filename"))
            if image_id in seen_images:
                blocking.append(f"Referenzbild ist doppelt: {image_id}")
            seen_images.add(image_id)
            row = metadata_by_image_id.get(image_id) or metadata_by_filename.get(filename)
            if row is None:
                blocking.append(f"Referenzbild {image_id or filename} existiert nicht im aktiven Datensatz.")
            else:
                row_filename = normalize_filename(row.get("filename", filename))
                if filename != row_filename:
                    blocking.append(f"Referenzbild {image_id}: filename stimmt nicht mit metadata.csv ueberein.")
                row_source = str(row.get("download_source") or "").strip()
                if str(item.get("source") or "").strip() != row_source:
                    blocking.append(f"Referenzbild {image_id}: source stimmt nicht mit metadata.csv ueberein.")
                if str(item.get("primary_image_type") or "").strip() != str(row.get("primary_image_type") or "").strip():
                    blocking.append(f"Referenzbild {image_id}: primary_image_type stimmt nicht mit metadata.csv ueberein.")
                image_path = IMAGES_DIR / row_filename
                if not image_path.exists():
                    blocking.append(f"Bilddatei fuer Referenzbild fehlt: {row_filename}")
                else:
                    try:
                        with Image.open(image_path) as image:
                            image.verify()
                    except Exception as exc:
                        blocking.append(f"Bilddatei fuer Referenzbild ist nicht lesbar: {row_filename} ({exc}).")
                audit_resolution = resolve_reference_hard_flags(
                    image_id=image_id,
                    filename=row_filename,
                    audit_index=audit,
                    approved_overrides=approved_overrides,
                )
                expected_audit_documentation = audit_resolution.catalog_documentation()
                if audit_resolution.remaining_hard_audit_flags:
                    blocking.append(
                        f"Referenzbild {image_id}: harter Audit-Ausschluss "
                        f"({', '.join(audit_resolution.remaining_hard_audit_flags)})."
                    )
                for field_name, expected_value in expected_audit_documentation.items():
                    if item.get(field_name) != expected_value:
                        blocking.append(
                            f"Referenzbild {image_id}: {field_name} stimmt nicht mit der "
                            "deterministischen Referenz-Audit-Aufloesung ueberein."
                        )
            image_type = str(item.get("primary_image_type") or "").strip()
            reference_group = str(item.get("reference_group") or "").strip()
            source = str(item.get("source") or "").strip()
            role = str(item.get("reference_role") or "").strip()
            expected_spec = EXPECTED_REFERENCE_SPECS.get(image_id)
            if expected_spec is None:
                blocking.append(f"Referenzbild {image_id or reference_id or index}: image_id ist nicht Teil der eingefrorenen Referenzmenge.")
            else:
                expected_source, expected_type, expected_group, expected_role = expected_spec
                expected_reference_id = EXPECTED_REFERENCE_IDS_BY_IMAGE_ID[image_id]
                if reference_id != expected_reference_id:
                    blocking.append(f"Referenzbild {image_id}: reference_id muss {expected_reference_id} sein.")
                if source != expected_source:
                    blocking.append(f"Referenzbild {image_id}: source muss {expected_source} sein.")
                if image_type != expected_type:
                    blocking.append(f"Referenzbild {image_id}: primary_image_type muss {expected_type} sein.")
                if reference_group != expected_group:
                    blocking.append(f"Referenzbild {image_id}: reference_group muss {expected_group} sein.")
                if role != expected_role:
                    blocking.append(f"Referenzbild {image_id}: reference_role muss {expected_role} sein.")
            primary_image_type_counts[image_type] += 1
            reference_group_counts[reference_group] += 1
            source_counts[source] += 1
            role_counts[role] += 1
            group_source_counts[(reference_group, source)] += 1
            group_role_counts[(reference_group, role)] += 1
            if role == "content_oriented":
                content_by_source[source] += 1
            if source not in MAIN_EVALUATION_SOURCE_FILTERS:
                blocking.append(f"Referenzbild {reference_id or index}: source ist nicht zugelassen.")
            if role not in {"content_oriented", "structure_oriented"}:
                blocking.append(f"Referenzbild {reference_id or index}: reference_role ist nicht zugelassen.")
            if reference_group not in EXPECTED_REFERENCE_GROUPS:
                blocking.append(f"Referenzbild {reference_id or index}: reference_group ist nicht zugelassen.")
            if not _valid_relevance_criteria(item.get("relevance_criteria")):
                blocking.append(f"Referenzbild {reference_id or index}: relevance_criteria muss die nicht leeren Stufen 0, 1, 2, 3 enthalten.")
            for field in ("selection_reason", "primary_similarity_dimension", "known_difficulties", "expected_difficulty", "audit_status", "reviewer", "review_date"):
                if not str(item.get(field) or "").strip():
                    blocking.append(f"Referenzbild {reference_id or index}: {field} fehlt.")
            if not isinstance(item.get("secondary_similarity_dimensions"), list):
                blocking.append(f"Referenzbild {reference_id or index}: secondary_similarity_dimensions muss eine Liste sein.")
            for field in ("original_audit_flags", "audit_overrides_applied", "remaining_hard_audit_flags"):
                if not isinstance(item.get(field), list):
                    blocking.append(f"Referenzbild {reference_id or index}: {field} muss eine Liste sein.")
        missing_reference_ids = sorted(set(EXPECTED_REFERENCE_SPECS) - seen_images)
        if missing_reference_ids:
            blocking.append("Referenzbildkatalog fehlt verbindliche image_ids: " + ", ".join(missing_reference_ids))
        technical_sampling_groups = payload.get("technical_sampling_groups") if isinstance(payload, dict) else {}
        modern_note = ""
        if isinstance(technical_sampling_groups, dict):
            modern_note = str(technical_sampling_groups.get("modern_abstract") or "")
        if "technical sampling group" not in modern_note or "not an art-historical period" not in modern_note:
            blocking.append("modern_abstract muss als technische Samplinggruppe, nicht als kunsthistorische Epoche, dokumentiert sein.")
        for reference_group in sorted(EXPECTED_REFERENCE_GROUPS):
            if reference_group_counts.get(reference_group, 0) != 2:
                blocking.append(f"Referenzbildgruppe {reference_group} muss genau 2 Bilder enthalten.")
            for source in MAIN_EVALUATION_SOURCE_FILTERS:
                if group_source_counts.get((reference_group, source), 0) != 1:
                    blocking.append(f"Referenzbildgruppe {reference_group} muss genau ein {source}-Bild enthalten.")
            for role in ("content_oriented", "structure_oriented"):
                if group_role_counts.get((reference_group, role), 0) != 1:
                    blocking.append(f"Referenzbildgruppe {reference_group} muss genau ein {role}-Bild enthalten.")
        for source in MAIN_EVALUATION_SOURCE_FILTERS:
            if source_counts.get(source, 0) != 8:
                blocking.append(f"Referenzbildkatalog muss genau 8 {source}-Bilder enthalten.")
            if content_by_source.get(source, 0) != 4:
                blocking.append(f"Referenzbildkatalog muss genau 4 content_oriented Referenzen aus {source} enthalten.")
        if manifest_catalog is not None or legacy_path_value is not None:
            ExperimentManifestValidator._validate_catalog_manifest_spec(
                "reference_catalog",
                manifest_catalog,
                legacy_path_value,
                path,
                {
                    "catalog_id": REFERENCE_CATALOG_ID,
                    "version": REFERENCE_CATALOG_VERSION,
                    "status": "frozen",
                    "count": 16,
                    "sha256": catalog_sha,
                },
                blocking,
            )
        summary["type_counts"] = dict(sorted(primary_image_type_counts.items()))
        summary["reference_group_counts"] = dict(sorted(reference_group_counts.items()))
        summary["source_counts"] = dict(sorted(source_counts.items()))
        summary["role_counts"] = dict(sorted(role_counts.items()))
        summary["valid"] = not blocking
        summary["blocking_reasons"] = blocking
        summary["warnings"] = warnings
        return {
            "blocking_reasons": blocking,
            "warnings": warnings,
            "summary": summary,
        }

    @staticmethod
    def _validate_catalog_manifest_spec(
        name: str,
        manifest_catalog: dict[str, Any] | None,
        legacy_path_value: Any,
        resolved_path: Path | None,
        expected: dict[str, Any],
        blockers: list[str],
        *,
        allow_draft_missing: bool = False,
    ) -> None:
        if manifest_catalog is None:
            manifest_catalog = {}
        if not manifest_catalog:
            blockers.append(f"catalogs.{name} fehlt im Manifest.")
            return
        manifest_path = manifest_catalog.get("path")
        if legacy_path_value is not None and manifest_path != legacy_path_value:
            blockers.append(f"{name}: catalogs-Pfad und Rueckwaertskompatibilitaetspfad stimmen nicht ueberein.")
        if resolved_path is not None and manifest_path:
            try:
                expected_relative = resolved_path.resolve().relative_to(BACKEND_DIR.resolve()).as_posix()
            except Exception:
                expected_relative = str(resolved_path)
            if str(manifest_path) != expected_relative:
                blockers.append(f"{name}: Manifestpfad stimmt nicht mit dem validierten Katalogpfad ueberein.")
        for key in ("catalog_id", "version", "status", "count", "sha256"):
            manifest_value = manifest_catalog.get(key)
            expected_value = expected.get(key)
            if allow_draft_missing and key == "sha256" and manifest_value is None and expected_value is None:
                continue
            if manifest_value != expected_value:
                blockers.append(f"{name}: Manifestwert {key} stimmt nicht mit dem Katalog ueberein.")


def canonical_json_sha256(payload: Any) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def manifest_sha256(manifest: dict[str, Any]) -> str:
    return canonical_json_sha256(manifest)


def _expected_query_type(index: int) -> str:
    if 1 <= index <= 10:
        return "single_concept"
    if 11 <= index <= 20:
        return "simple_specification"
    return "compositional"


def _valid_relevance_criteria(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    if set(value.keys()) != {"0", "1", "2", "3"}:
        return False
    return all(isinstance(value[key], str) and bool(value[key].strip()) for key in ("0", "1", "2", "3"))


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value)
        if text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _resolve_backend_path(path_value: Any) -> Path | None:
    if not path_value:
        return None
    path = Path(str(path_value))
    if path.is_absolute():
        return path
    return (BACKEND_DIR / path).resolve()
