from __future__ import annotations

import csv
import io
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .bm25_baseline_service import BM25BaselineService
from .config import BM25_COMPAT_MODEL_ID, BM25_RETRIEVAL_METHOD, EXPERIMENT_MANIFEST_PATH, EXPERIMENTS_DIR
from .experiment_manifest import (
    MAIN_EVALUATION_SOURCE_FILTERS,
    MAIN_EVALUATION_TEXT_STRATEGY,
    MAIN_EVALUATION_TOP_K,
    ExperimentManifestValidator,
    manifest_sha256,
)
from .experiment_store import ExperimentStore
from .evaluation_localization_de import localized_task_de
from .index_service import IndexService
from .model_registry import MAIN_EVALUATION_VLM_MODEL_IDS
from .search_service import SearchService


ERROR_TYPE_CATEGORIES_DE = (
    "Motivfehler",
    "Attributfehler",
    "Relationsfehler",
)
JUDGMENT_EXPORT_FIELDS = (
    "experiment_id", "manifest_digest", "pool_digest", "judgment_id", "assignment_id",
    "rater_id", "rater_name", "rater_role", "task_id", "search_mode", "query_id",
    "query_text", "query_type", "reference_id", "reference_image_id", "reference_filename",
    "information_need_de", "relevance_criteria_de", "candidate_id", "image_id", "filename",
    "source_key", "relevance", "error_type", "comment", "saved_at", "display_order",
)
PROVENANCE_EXPORT_FIELDS = (
    "judgment_id", "assignment_id", "rater_id", "task_id", "image_id", "run_id",
    "retrieval_method", "model_id", "model_display_name", "rank", "score",
)


class ExperimentService:
    def __init__(
        self,
        *,
        index_service: IndexService,
        bm25_service: BM25BaselineService,
        search_service: SearchService | None = None,
        manifest_path: Path = EXPERIMENT_MANIFEST_PATH,
    ) -> None:
        self.index_service = index_service
        self.bm25_service = bm25_service
        self.search_service = search_service
        self.manifest_path = manifest_path
        self._evaluation_runs_lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        validation = self.validate_manifest()
        experiment_id = validation.get("experiment_id")
        return {
            "mode": "main_evaluation",
            "label": "Auswertung",
            "free_search_available": True,
            "validation": validation,
            "database_path": str(self.database_path(str(experiment_id))) if experiment_id else None,
        }

    def validate_manifest(self) -> dict[str, Any]:
        return ExperimentManifestValidator(
            index_service=self.index_service, bm25_service=self.bm25_service, manifest_path=self.manifest_path
        ).validate()

    def main_evaluation_status(self) -> dict[str, Any]:
        validator = ExperimentManifestValidator(
            index_service=self.index_service, bm25_service=self.bm25_service, manifest_path=self.manifest_path
        )
        status = validator.status()
        status["validation"] = validator.validate()
        return status

    def initialize(self, *, force_recreate: bool = False) -> dict[str, Any]:
        validation = self.validate_manifest()
        if not validation["can_start"]:
            raise ValueError("Auswertung kann nicht initialisiert werden: " + "; ".join(validation["blocking_reasons"]))
        manifest = self._load_manifest()
        experiment_id = str(manifest["experiment_id"])
        db_path = self.database_path(experiment_id)
        if force_recreate and db_path.exists():
            raise ValueError("Eine vorhandene Experimentdatenbank wird aus Datenschutz- und Reproduzierbarkeitsgründen nicht automatisch gelöscht.")
        store = ExperimentStore(db_path)
        store.upsert_experiment(manifest)
        # Keep the two manifest-defined technical placeholders for backward
        # compatibility. Blank placeholders are hidden from the dynamic UI.
        store.ensure_rater_profiles(self._rater_roles(self._evaluation_config(manifest)))
        return {
            "status": "initialized",
            "experiment_id": experiment_id,
            "database_path": str(db_path),
            "message": "Experimentdatenbank wurde migrationssicher vorbereitet. Auswertungsbezogene Suchläufe, Assignments und Bewertungen wurden nicht gestartet.",
        }

    def prepare_assignments(self, *, experiment_id: str) -> dict[str, Any]:
        self._ensure_valid_for_experiment(experiment_id)
        manifest = self._load_manifest()
        store = self._store(experiment_id)
        store.upsert_experiment(manifest)
        runs_status = store.evaluation_runs_status(experiment_id)
        if not runs_status["complete"]:
            raise ValueError("Assignments können erst nach vollständigen evaluationen Runs vorbereitet werden: " + "; ".join(runs_status["blockers"]))
        profiles = store.rater_status(experiment_id=experiment_id)
        if not profiles:
            raise ValueError("Bitte fügen Sie mindestens eine bewertende Person hinzu.")
        evaluation = self._evaluation_config(manifest)
        digest = manifest_sha256(manifest)
        pool_digest = store.freeze_pool(experiment_id=experiment_id, manifest_digest=digest)

        primary_results: list[dict[str, Any]] = []
        secondary_results: list[dict[str, Any]] = []
        for profile in profiles:
            rater_id = str(profile["rater_id"])
            role = str(profile["role"])
            if role == "primary":
                primary_results.append({
                    "rater_id": rater_id,
                    **store.create_primary_assignments(
                        experiment_id=experiment_id,
                        rater_id=rater_id,
                        manifest_digest=digest,
                        seed=int(evaluation["secondary_sample"]["seed"]),
                    ),
                })
            elif role == "secondary":
                secondary_results.append({
                    "rater_id": rater_id,
                    **store.create_secondary_sample_assignments(
                        experiment_id=experiment_id,
                        rater_id=rater_id,
                        manifest_digest=digest,
                        fraction=float(evaluation["secondary_sample"]["fraction"]),
                        seed=int(evaluation["secondary_sample"]["seed"]),
                    ),
                })
            else:
                raise ValueError(f"Unbekannte Bewertungsrolle: {role}")

        return {
            "status": "prepared",
            "experiment_id": experiment_id,
            "pool_digest": pool_digest,
            "runs": runs_status,
            "primary": {
                "rater_count": len(primary_results),
                "created": sum(int(item.get("created", 0)) for item in primary_results),
                "raters": primary_results,
            },
            "secondary": {
                "rater_count": len(secondary_results),
                "created": sum(int(item.get("created", 0)) for item in secondary_results),
                "raters": secondary_results,
            },
            "raters": store.rater_status(experiment_id=experiment_id),
        }


    def record_evaluation_run(
        self,
        *,
        experiment_id: str,
        task: dict[str, Any],
        response: Any,
    ) -> None:
        """Persist one explicitly saved evaluation run; it never executes a search itself."""
        self._ensure_valid_for_experiment(experiment_id)
        store = self._store(experiment_id)
        run_id = str(getattr(response, "run_id", "") or "")
        if not run_id:
            raise ValueError("Ein gespeicherter auswertungsbezogener Run benötigt eine run_id.")
        raw_results = list(getattr(response, "results", []) or [])
        results = [item.model_dump() if hasattr(item, "model_dump") else dict(item) for item in raw_results]
        if len(results) != 10:
            raise ValueError("Ein auswertungsbezogener Run muss exakt zehn Treffer enthalten.")
        store.add_task(experiment_id, task)
        store.add_run_results(
            experiment_id=experiment_id,
            task_id=str(task["task_id"]),
            run_id=run_id,
            retrieval_method=str(getattr(response, "retrieval_method", "")),
            model_id=str(getattr(response, "model_id", "")),
            model_family=str(getattr(response, "model_family", "")),
            model_display_name=str(getattr(response, "model_display_name", "")),
            search_mode=str(task["search_mode"]),
            results=results,
        )

    def blinded_queue(self, *, experiment_id: str, rater_id: str, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_valid_for_experiment(experiment_id)
        self._assert_known_rater(experiment_id, rater_id)
        # A pure rating session needs neither model weights nor search indexes.
        # Release only resources that were loaded by an earlier search request.
        release_index = getattr(self.index_service, "release_runtime_cache", None)
        if callable(release_index):
            release_index()
        release_bm25 = getattr(self.bm25_service, "release_runtime_cache", None)
        if callable(release_bm25):
            release_bm25()
        if self.search_service is not None:
            release_models = getattr(self.search_service.model_factory, "release_loaded_models", None)
            if callable(release_models):
                release_models()
        items = self._store(experiment_id).blinded_queue(experiment_id=experiment_id, rater_id=rater_id, limit=limit)
        for item in items:
            task_id = str(item.pop("_task_id"))
            localized = localized_task_de(task_id)
            item["information_need"] = localized["information_need"]
            item["relevance_criteria"] = localized["relevance_criteria"]
        return items

    def blind_preview_filename(self, *, experiment_id: str, assignment_id: str, rater_id: str, reference: bool = False) -> str:
        self._ensure_valid_for_experiment(experiment_id)
        self._assert_known_rater(experiment_id, rater_id)
        return self._store(experiment_id).preview_filename_for_assignment(
            experiment_id=experiment_id, assignment_id=assignment_id, rater_id=rater_id, reference=reference
        )

    def save_judgment(
        self,
        *,
        experiment_id: str,
        assignment_id: str,
        rater_id: str,
        relevance: int,
        error_type: str | None = None,
        comment: str | None = None,
    ) -> str:
        self._ensure_valid_for_experiment(experiment_id)
        self._assert_known_rater(experiment_id, rater_id)
        normalized_error_type = self.normalize_error_type(error_type)
        return self._store(experiment_id).save_judgment_for_assignment(
            experiment_id=experiment_id,
            assignment_id=assignment_id,
            rater_id=rater_id,
            relevance=relevance,
            error_type=normalized_error_type,
            comment=comment,
        )

    def judgment_export(self, *, experiment_id: str, format_name: str) -> tuple[str, str, str]:
        if format_name not in {"json", "csv"}:
            raise ValueError("format muss json oder csv sein.")
        self._ensure_valid_for_experiment(experiment_id)
        store = self._store(experiment_id)
        metadata = store.experiment_export_metadata(experiment_id)
        rows = self._localized_judgment_rows(store.judgment_export_rows(experiment_id))
        if format_name == "csv":
            return (
                self._csv_text(rows, JUDGMENT_EXPORT_FIELDS),
                "text/csv; charset=utf-8",
                f"{experiment_id}_judgments.csv",
            )
        payload = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            **metadata,
            "judgment_count": len(rows),
            "judgments": rows,
        }
        return (
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            "application/json; charset=utf-8",
            f"{experiment_id}_judgments.json",
        )

    def provenance_export(self, *, experiment_id: str, format_name: str) -> tuple[str, str, str]:
        if format_name not in {"json", "csv"}:
            raise ValueError("format muss json oder csv sein.")
        self._ensure_valid_for_experiment(experiment_id)
        store = self._store(experiment_id)
        self._require_primary_evaluation_complete(store, experiment_id)
        metadata = store.experiment_export_metadata(experiment_id)
        rows = store.judgment_provenance_rows(experiment_id)
        if format_name == "csv":
            return (
                self._csv_text(rows, PROVENANCE_EXPORT_FIELDS),
                "text/csv; charset=utf-8",
                f"{experiment_id}_judgment_provenance.csv",
            )
        payload = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            **metadata,
            "provenance_row_count": len(rows),
            "provenance": rows,
        }
        return (
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            "application/json; charset=utf-8",
            f"{experiment_id}_judgment_provenance.json",
        )

    def full_judgment_export(self, *, experiment_id: str) -> tuple[str, str, str]:
        self._ensure_valid_for_experiment(experiment_id)
        store = self._store(experiment_id)
        self._require_primary_evaluation_complete(store, experiment_id)
        metadata = store.experiment_export_metadata(experiment_id)
        judgments = self._localized_judgment_rows(store.judgment_export_rows(experiment_id))
        provenance = store.judgment_provenance_rows(experiment_id)
        payload = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            **metadata,
            "judgment_count": len(judgments),
            "provenance_row_count": len(provenance),
            "judgments": judgments,
            "provenance": provenance,
        }
        return (
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            "application/json; charset=utf-8",
            f"{experiment_id}_complete_judgment_dataset.json",
        )

    def rater_status(self, *, experiment_id: str) -> list[dict[str, Any]]:
        self._ensure_valid_for_experiment(experiment_id)
        return self._store(experiment_id).rater_status(experiment_id=experiment_id)

    def create_rater_profile(self, *, experiment_id: str, role: str, display_name: str) -> dict[str, str]:
        self._ensure_valid_for_experiment(experiment_id)
        normalized_role = str(role).strip().lower()
        if normalized_role not in {"primary", "secondary"}:
            raise ValueError("Bewertungsrolle muss primary oder secondary sein.")
        return self._store(experiment_id).create_rater_profile(
            role=normalized_role,
            display_name=display_name,
        )

    def update_rater_profile(self, *, experiment_id: str, rater_id: str, display_name: str) -> dict[str, str]:
        self._ensure_valid_for_experiment(experiment_id)
        store = self._store(experiment_id)
        role = store.rater_role(rater_id)
        if role is None:
            raise ValueError("Die bewertende Person ist nicht registriert.")
        return store.upsert_rater_profile(
            rater_id=rater_id,
            role=role,
            display_name=display_name,
        )

    def evaluation_runs_status(self, *, experiment_id: str) -> dict[str, Any]:
        self._ensure_valid_for_experiment(experiment_id)
        store = self._store(experiment_id)
        return {**store.evaluation_runs_status(experiment_id), **store.evaluation_execution_guards(experiment_id)}

    def execute_evaluation_runs(self, *, experiment_id: str) -> dict[str, Any]:
        if not self._evaluation_runs_lock.acquire(blocking=False):
            raise ValueError("Die evaluationen Suchläufe werden bereits erstellt.")
        try:
            return self._execute_evaluation_runs_locked(experiment_id=experiment_id)
        finally:
            self._evaluation_runs_lock.release()

    def _execute_evaluation_runs_locked(self, *, experiment_id: str) -> dict[str, Any]:
        self._ensure_valid_for_experiment(experiment_id)
        if self.search_service is None:
            raise RuntimeError("Der Suchservice für die auswertungsbezogene Batchausführung ist nicht konfiguriert.")
        manifest = self._load_manifest()
        store = self._store(experiment_id)
        store.upsert_experiment(manifest)
        guards = store.evaluation_execution_guards(experiment_id)
        if guards["pool_frozen"]:
            raise ValueError("Der Ergebnispool ist bereits eingefroren; neue auswertungsbezogene Runs sind nicht zulässig.")
        if guards["has_assignments"] or guards["has_judgments"]:
            raise ValueError("Auswertungsbezogene Suchläufe dürfen nach Assignments oder Bewertungen nicht mehr gestartet werden.")

        queries = self._evaluation_catalog_items(manifest, "query_catalog", "query_catalog_path", "queries", 30)
        references = self._evaluation_catalog_items(manifest, "reference_catalog", "reference_catalog_path", "references", 16)
        expected_signatures: set[tuple[str, str, str]] = set()
        for query in queries:
            task_id = f"text_{query['query_id']}"
            expected_signatures.add((task_id, BM25_RETRIEVAL_METHOD, BM25_COMPAT_MODEL_ID))
            expected_signatures.update((task_id, "vlm_embedding", model_id) for model_id in MAIN_EVALUATION_VLM_MODEL_IDS)
        for reference in references:
            task_id = f"image_{reference['reference_id']}"
            expected_signatures.update((task_id, "vlm_embedding", model_id) for model_id in MAIN_EVALUATION_VLM_MODEL_IDS)

        inventory = store.evaluation_run_inventory(experiment_id)
        existing_signatures = {
            (item["task_id"], item["retrieval_method"], item["model_id"])
            for item in inventory
        }
        unexpected = sorted(existing_signatures - expected_signatures)
        if unexpected:
            task_id, retrieval_method, model_id = unexpected[0]
            raise ValueError(
                f"Unerwarteter bestehender auswertungsbezogener Run für {task_id}, {retrieval_method}, {model_id}; "
                "der Batch wurde ohne Überschreiben abgebrochen."
            )
        for task_id, retrieval_method, model_id in sorted(expected_signatures & existing_signatures):
            existing = store.evaluation_run_signature_status(
                experiment_id=experiment_id,
                task_id=task_id,
                retrieval_method=retrieval_method,
                model_id=model_id,
            )
            if not existing["complete"]:
                raise ValueError(
                    f"Unvollständiger bestehender Run für {task_id}, {retrieval_method}, {model_id}: "
                    f"{existing['hit_count']} statt 10 Treffer. Der Batch wurde ohne Überschreiben abgebrochen."
                )

        created = 0
        skipped = len(existing_signatures)
        try:
            for query in queries:
                task = self._text_task(query)
                signature = (task["task_id"], BM25_RETRIEVAL_METHOD, BM25_COMPAT_MODEL_ID)
                if signature in existing_signatures:
                    continue
                response = self.bm25_service.search(
                    query=str(query["query_text"]),
                    top_k=MAIN_EVALUATION_TOP_K,
                    save_run=False,
                    query_id=str(query["query_id"]),
                    query_type=str(query.get("query_type") or "evaluation_text"),
                    source_filters=list(MAIN_EVALUATION_SOURCE_FILTERS),
                )
                response.text_strategy = MAIN_EVALUATION_TEXT_STRATEGY
                response.prompts_used = [str(query["query_text"])]
                self._record_evaluation_run(store=store, experiment_id=experiment_id, task=task, response=response)
                created += 1

            for model_id in MAIN_EVALUATION_VLM_MODEL_IDS:
                for query in queries:
                    task = self._text_task(query)
                    signature = (task["task_id"], "vlm_embedding", model_id)
                    if signature in existing_signatures:
                        continue
                    response = self.search_service.search(
                        str(query["query_text"]),
                        MAIN_EVALUATION_TOP_K,
                        model_id=model_id,
                        save_run=False,
                        query_id=str(query["query_id"]),
                        query_type=str(query.get("query_type") or "evaluation_text"),
                        text_strategy=MAIN_EVALUATION_TEXT_STRATEGY,
                        source_filters=list(MAIN_EVALUATION_SOURCE_FILTERS),
                    )
                    self._record_evaluation_run(store=store, experiment_id=experiment_id, task=task, response=response)
                    created += 1
                for reference in references:
                    task = self._image_task(reference)
                    signature = (task["task_id"], "vlm_embedding", model_id)
                    if signature in existing_signatures:
                        continue
                    response = self.search_service.search_by_image(
                        model_id=model_id,
                        reference_image_id=str(reference.get("image_id") or ""),
                        reference_filename=str(reference.get("filename") or ""),
                        top_k=MAIN_EVALUATION_TOP_K,
                        save_run=False,
                        query_id=str(reference["reference_id"]),
                        query_type="evaluation_image_to_image",
                        source_filters=list(MAIN_EVALUATION_SOURCE_FILTERS),
                        exclude_reference_image=True,
                    )
                    self._record_evaluation_run(store=store, experiment_id=experiment_id, task=task, response=response)
                    created += 1
        finally:
            self.search_service.model_factory.unload_all_models()
            release_index = getattr(self.index_service, "release_runtime_cache", None)
            if callable(release_index):
                release_index()
            release_bm25 = getattr(self.bm25_service, "release_runtime_cache", None)
            if callable(release_bm25):
                release_bm25()

        status = {**store.evaluation_runs_status(experiment_id), **store.evaluation_execution_guards(experiment_id)}
        if not status["complete"]:
            raise RuntimeError("Die auswertungsbezogene Batchausführung endete unvollständig: " + "; ".join(status["blockers"]))
        return {"status": "complete", "created_run_count": created, "skipped_run_count": skipped, "runs": status}

    def agreement(self, *, experiment_id: str) -> dict[str, Any]:
        self._ensure_valid_for_experiment(experiment_id)
        evaluation = self._evaluation_config(self._load_manifest())
        store = self._store(experiment_id)
        pair = self._agreement_rater_pair(store, experiment_id)
        if pair is None:
            return {
                "complete": False,
                "experiment_id": experiment_id,
                "primary_rater_id": None,
                "secondary_rater_id": None,
                "warnings": ["Für die Reliabilitätsauswertung wird mindestens eine vollwertige und eine Stichprobenbewertung benötigt."],
            }
        primary_rater_id, secondary_rater_id = pair
        report = store.agreement_report(
            experiment_id=experiment_id,
            primary_rater_id=primary_rater_id,
            secondary_rater_id=secondary_rater_id,
            weighting=str(evaluation["agreement"]["weighting"]),
            bootstrap_repetitions=int(evaluation["agreement"]["bootstrap_repetitions"]),
            bootstrap_seed=int(evaluation["agreement"]["bootstrap_seed"]),
            confidence_level=float(evaluation["agreement"]["confidence_level"]),
        )
        return ExperimentStore._round_for_output({key: value for key, value in report.items() if key != "_pairs"})


    def agreement_export(self, *, experiment_id: str, format_name: str) -> tuple[str, str, str]:
        if format_name not in {"json", "csv"}:
            raise ValueError("format muss json oder csv sein.")
        self._ensure_valid_for_experiment(experiment_id)
        evaluation = self._evaluation_config(self._load_manifest())
        store = self._store(experiment_id)
        pair = self._agreement_rater_pair(store, experiment_id)
        if pair is None:
            raise ValueError("Für den Reliabilitätsexport wird mindestens eine vollwertige und eine Stichprobenbewertung benötigt.")
        primary_rater_id, secondary_rater_id = pair
        report = store.agreement_report(
            experiment_id=experiment_id,
            primary_rater_id=primary_rater_id,
            secondary_rater_id=secondary_rater_id,
            weighting="linear",
            bootstrap_repetitions=int(evaluation["agreement"]["bootstrap_repetitions"]),
            bootstrap_seed=int(evaluation["agreement"]["bootstrap_seed"]),
            confidence_level=float(evaluation["agreement"]["confidence_level"]),
        )
        store.persist_agreement_report(report)
        paths = store.write_agreement_reports(report)
        if format_name == "json":
            path = Path(paths["agreement_report"])
            return path.read_text(encoding="utf-8"), "application/json", path.name
        path = Path(paths["agreement_pairs"])
        return path.read_text(encoding="utf-8"), "text/csv; charset=utf-8", path.name


    def metrics(self, *, experiment_id: str) -> dict[str, Any]:
        validation = self.validate_manifest()
        if validation.get("experiment_id") != experiment_id:
            raise ValueError("experiment_id passt nicht zum aktiven Experimentmanifest.")
        if not validation["can_start"]:
            return {
                "experiment_id": experiment_id,
                "primary_metrics_complete": False,
                "agreement_complete": False,
                "retrieval_metrics_source": None,
                "pooled_metrics": [],
                "agreement": {},
                "incomplete_reasons": validation["blocking_reasons"],
            }
        store = self._store(experiment_id)
        primary_id = self._preferred_primary_rater_id(store, experiment_id)
        agreement = self.agreement(experiment_id=experiment_id)
        if primary_id is None:
            return {
                "experiment_id": experiment_id,
                "primary_metrics_complete": False,
                "agreement_complete": agreement.get("complete", False),
                "retrieval_metrics_source": None,
                "pooled_metrics": [],
                "agreement": agreement,
                "incomplete_reasons": ["Für Retrieval-Metriken wird mindestens eine vollwertige Bewertung benötigt."],
            }
        retrieval = store.retrieval_metrics(experiment_id=experiment_id, primary_rater_id=primary_id)
        return ExperimentStore._round_for_output({
            "experiment_id": experiment_id,
            "primary_metrics_complete": retrieval["complete"],
            "agreement_complete": agreement["complete"],
            "retrieval_metrics_source": primary_id,
            "pooled_metrics": retrieval["pooled_metrics"],
            "agreement": agreement,
            "incomplete_reasons": retrieval["incomplete_reasons"],
        })


    @staticmethod
    def normalize_error_type(error_type: str | None) -> str:
        value = str(error_type or "").strip()
        if not value:
            return ""
        if value in ERROR_TYPE_CATEGORIES_DE:
            return value
        raise ValueError("Der Fehlertyp ist keine zulässige deutsche Kategorie.")

    @staticmethod
    def _localized_judgment_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        localized_rows: list[dict[str, Any]] = []
        for row in rows:
            localized = localized_task_de(str(row["task_id"]))
            localized_rows.append({
                **row,
                "information_need_de": localized["information_need"],
                "relevance_criteria_de": localized["relevance_criteria"],
            })
        return localized_rows

    @staticmethod
    def _csv_text(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> str:
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            encoded = dict(row)
            if isinstance(encoded.get("relevance_criteria_de"), dict):
                encoded["relevance_criteria_de"] = json.dumps(
                    encoded["relevance_criteria_de"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
            writer.writerow({field: encoded.get(field, "") for field in fields})
        return output.getvalue()

    def _require_primary_evaluation_complete(self, store: ExperimentStore, experiment_id: str) -> None:
        profiles = store.rater_status(experiment_id=experiment_id)
        primary_ids = [
            str(profile["rater_id"])
            for profile in profiles
            if str(profile["role"]) == "primary"
        ]
        if not any(
            store.primary_evaluation_complete(experiment_id=experiment_id, primary_rater_id=rater_id)
            for rater_id in primary_ids
        ):
            raise ValueError(
                "Der Export mit Modell- und Ranginformationen bleibt bis zum Abschluss mindestens einer vollwertigen Bewertung gesperrt."
            )

    @staticmethod
    def _preferred_primary_rater_id(store: ExperimentStore, experiment_id: str) -> str | None:
        profiles = [
            profile
            for profile in store.rater_status(experiment_id=experiment_id)
            if str(profile["role"]) == "primary" and int(profile["assignment_count"]) > 0
        ]
        if not profiles:
            return None
        completed = [
            profile for profile in profiles
            if int(profile["completed_count"]) == int(profile["assignment_count"])
        ]
        return str((completed or profiles)[0]["rater_id"])

    @staticmethod
    def _agreement_rater_pair(store: ExperimentStore, experiment_id: str) -> tuple[str, str] | None:
        profiles = store.rater_status(experiment_id=experiment_id)
        primary = next(
            (
                profile for profile in profiles
                if str(profile["role"]) == "primary" and int(profile["assignment_count"]) > 0
            ),
            None,
        )
        secondary = next(
            (
                profile for profile in profiles
                if str(profile["role"]) == "secondary" and int(profile["assignment_count"]) > 0
            ),
            None,
        )
        if primary is None or secondary is None:
            return None
        return str(primary["rater_id"]), str(secondary["rater_id"])


    @staticmethod
    def database_path(experiment_id: str) -> Path:
        return EXPERIMENTS_DIR / experiment_id / "evaluation.sqlite3"

    @staticmethod
    def allowed_retrieval_methods(search_mode: str) -> set[str]:
        if search_mode == "image_to_image":
            return {"vlm_embedding"}
        if search_mode == "text_to_image":
            return {"vlm_embedding", BM25_RETRIEVAL_METHOD}
        raise ValueError(f"Unbekannter Suchmodus: {search_mode}")

    @staticmethod
    def _record_evaluation_run(
        *, store: ExperimentStore, experiment_id: str, task: dict[str, Any], response: Any
    ) -> None:
        run_id = str(getattr(response, "run_id", "") or "")
        if not run_id:
            raise ValueError("Ein gespeicherter auswertungsbezogener Run benötigt eine run_id.")
        raw_results = list(getattr(response, "results", []) or [])
        results = [item.model_dump() if hasattr(item, "model_dump") else dict(item) for item in raw_results]
        if len(results) != MAIN_EVALUATION_TOP_K:
            raise ValueError("Ein auswertungsbezogener Run muss exakt zehn Treffer enthalten.")
        store.add_task(experiment_id, task)
        store.add_run_results(
            experiment_id=experiment_id,
            task_id=str(task["task_id"]),
            run_id=run_id,
            retrieval_method=str(getattr(response, "retrieval_method", "")),
            model_id=str(getattr(response, "model_id", "")),
            model_family=str(getattr(response, "model_family", "")),
            model_display_name=str(getattr(response, "model_display_name", "")),
            search_mode=str(task["search_mode"]),
            results=results,
        )

    def _evaluation_catalog_items(
        self,
        manifest: dict[str, Any],
        catalog_key: str,
        legacy_key: str,
        items_key: str,
        expected_count: int,
    ) -> list[dict[str, Any]]:
        catalogs = manifest.get("catalogs") if isinstance(manifest.get("catalogs"), dict) else {}
        catalog = catalogs.get(catalog_key) if isinstance(catalogs.get(catalog_key), dict) else {}
        value = catalog.get("path") or manifest.get(legacy_key)
        if not value:
            raise ValueError(f"{catalog_key}.path ist im Experimentmanifest nicht gesetzt.")
        path = Path(str(value))
        if not path.is_absolute():
            path = (self.manifest_path.parent.parent / path).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload.get(items_key) if isinstance(payload, dict) else None
        if not isinstance(items, list) or len(items) != expected_count or not all(isinstance(item, dict) for item in items):
            raise ValueError(f"Der auswertungsbezogene {catalog_key} enthält nicht exakt {expected_count} gültige Einträge.")
        return [{str(key): value for key, value in item.items()} for item in items]

    @staticmethod
    def _text_task(query: dict[str, Any]) -> dict[str, Any]:
        return {
            "task_id": f"text_{query['query_id']}",
            "search_mode": "text_to_image",
            "query_id": str(query["query_id"]),
            "query_text": str(query["query_text"]),
            "query_type": str(query.get("query_type") or ""),
            "information_need": str(query.get("information_need") or ""),
            "relevance_criteria": query.get("relevance_criteria") or {},
        }

    @staticmethod
    def _image_task(reference: dict[str, Any]) -> dict[str, Any]:
        return {
            "task_id": f"image_{reference['reference_id']}",
            "search_mode": "image_to_image",
            "reference_id": str(reference["reference_id"]),
            "reference_image_id": str(reference.get("image_id") or ""),
            "reference_filename": str(reference.get("filename") or ""),
            "reference_group": str(reference.get("reference_group") or ""),
            "query_type": "evaluation_image_to_image",
            "information_need": str(reference.get("primary_similarity_dimension") or ""),
            "relevance_criteria": reference.get("relevance_criteria") or {},
        }

    def _store(self, experiment_id: str) -> ExperimentStore:
        db_path = self.database_path(experiment_id)
        if not db_path.exists():
            raise FileNotFoundError("Experimentdatenbank existiert noch nicht. Bitte zuerst initialisieren.")
        return ExperimentStore(db_path)

    def _load_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    @staticmethod
    def _evaluation_config(manifest: dict[str, Any]) -> dict[str, Any]:
        value = manifest.get("evaluation")
        if not isinstance(value, dict):
            raise ValueError("Das Experimentmanifest enthält keine gültige evaluation-Konfiguration.")
        return value

    @staticmethod
    def _rater_roles(evaluation: dict[str, Any]) -> dict[str, str]:
        return {str(evaluation["primary_rater_id"]): "primary", str(evaluation["secondary_rater_id"]): "secondary"}

    def _assert_known_rater(self, experiment_id: str, rater_id: str) -> None:
        if self._store(experiment_id).rater_role(rater_id) is None:
            raise ValueError("Die bewertende Person ist nicht registriert.")

    def _ensure_valid_for_experiment(self, experiment_id: str) -> None:
        validation = self.validate_manifest()
        if validation.get("experiment_id") != experiment_id:
            raise ValueError("experiment_id passt nicht zum aktiven Experimentmanifest.")
        if not validation["can_start"]:
            raise ValueError("Auswertung ist blockiert: " + "; ".join(validation["blocking_reasons"]))
