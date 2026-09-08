from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import HTTPException

from app.config import BM25_COMPAT_MODEL_ID, BM25_RETRIEVAL_METHOD
from app.experiment_service import ExperimentService
from app.experiment_store import ExperimentStore
from app.main import main_evaluation_queries
from app.model_registry import MAIN_EVALUATION_VLM_MODEL_IDS


def _hits(prefix: str, *, excluded_image_id: str = "") -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    index = 0
    while len(results) < 10:
        image_id = f"{prefix}_{index}"
        index += 1
        if image_id == excluded_image_id:
            continue
        results.append({
            "rank": len(results) + 1,
            "image_id": image_id,
            "filename": f"{image_id}.jpg",
            "score": 1.0 / index,
            "metadata": {"download_source": "met" if index % 2 else "cleveland"},
        })
    return results


def _response(*, model_id: str, model_family: str, retrieval_method: str, prefix: str) -> SimpleNamespace:
    return SimpleNamespace(
        run_id=f"run_{prefix}",
        model_id=model_id,
        model_family=model_family,
        model_display_name=model_id,
        retrieval_method=retrieval_method,
        results=_hits(prefix),
        text_strategy="raw",
        prompts_used=[],
    )


class FakeBM25:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def search(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return _response(
            model_id=BM25_COMPAT_MODEL_ID,
            model_family="baseline",
            retrieval_method=BM25_RETRIEVAL_METHOD,
            prefix=f"bm25_{kwargs['query_id']}",
        )


class FakeFactory:
    def __init__(self) -> None:
        self.unload_count = 0

    def unload_all_models(self) -> None:
        self.unload_count += 1


class FakeSearch:
    def __init__(self) -> None:
        self.model_factory = FakeFactory()
        self.text_calls: list[dict[str, object]] = []
        self.image_calls: list[dict[str, object]] = []

    def search(self, query: str, top_k: int, **kwargs: object) -> SimpleNamespace:
        self.text_calls.append({"query": query, "top_k": top_k, **kwargs})
        model_id = str(kwargs["model_id"])
        return _response(
            model_id=model_id,
            model_family=model_id.split("_")[0],
            retrieval_method="vlm_embedding",
            prefix=f"text_{model_id}_{kwargs['query_id']}",
        )

    def search_by_image(self, **kwargs: object) -> SimpleNamespace:
        self.image_calls.append(kwargs)
        model_id = str(kwargs["model_id"])
        return _response(
            model_id=model_id,
            model_family=model_id.split("_")[0],
            retrieval_method="vlm_embedding",
            prefix=f"image_{model_id}_{kwargs['query_id']}",
        )


def _catalogs(root: Path) -> tuple[Path, Path]:
    data = root / "backend" / "data"
    data.mkdir(parents=True)
    queries = [
        {
            "query_id": f"Q{index:02d}",
            "query_text": f"query {index}",
            "query_type": "single_concept" if index <= 10 else "simple_specification" if index <= 20 else "compositional",
            "information_need": f"need {index}",
            "relevance_criteria": {str(level): f"level {level}" for level in range(4)},
            "capability_tags": ["evaluation"],
            "progression_group": "group",
        }
        for index in range(1, 31)
    ]
    references = [
        {
            "reference_id": f"R{index:02d}",
            "image_id": f"reference_{index}",
            "filename": f"reference_{index}.jpg",
            "reference_group": "group",
            "primary_similarity_dimension": f"dimension {index}",
            "relevance_criteria": {str(level): f"level {level}" for level in range(4)},
        }
        for index in range(1, 17)
    ]
    query_path = data / "queries.json"
    reference_path = data / "references.json"
    query_path.write_text(json.dumps({"queries": queries}), encoding="utf-8")
    reference_path.write_text(json.dumps({"references": references}), encoding="utf-8")
    return query_path, reference_path


def _manifest(path: Path) -> dict[str, object]:
    return {
        "experiment_id": "evaluation_test",
        "catalogs": {
            "query_catalog": {"path": "data/queries.json"},
            "reference_catalog": {"path": "data/references.json"},
        },
        "evaluation": {
            "primary_rater_id": "rater_primary_01",
            "secondary_rater_id": "rater_secondary_01",
            "secondary_sample": {"fraction": 0.25, "seed": 42},
        },
    }


def test_rater_schema_migration_and_profile_validation() -> None:
    with tempfile.TemporaryDirectory() as tempdir:
        db = Path(tempdir) / "legacy.sqlite3"
        with closing(sqlite3.connect(db)) as connection:
            connection.execute("CREATE TABLE raters (rater_id TEXT PRIMARY KEY, role TEXT NOT NULL, created_at TEXT NOT NULL)")
            connection.commit()
        store = ExperimentStore(db)
        with closing(sqlite3.connect(db)) as connection:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(raters)")}
        assert {"display_name", "updated_at"} <= columns

        profile = store.upsert_rater_profile(
            rater_id="rater_primary_01", role="primary", display_name="  Völker Jovanović  "
        )
        assert profile["display_name"] == "Völker Jovanović"
        with pytest.raises(ValueError, match="nicht leer"):
            store.upsert_rater_profile(rater_id="rater_primary_01", role="primary", display_name="  ")
        with pytest.raises(ValueError, match="120"):
            store.upsert_rater_profile(rater_id="rater_primary_01", role="primary", display_name="x" * 121)
        with pytest.raises(ValueError, match="anderen Rolle"):
            store.upsert_rater_profile(rater_id="rater_primary_01", role="secondary", display_name="Anderer Name")
        status = store.rater_status(experiment_id="evaluation_test", raters={"rater_primary_01": "primary"})
        assert status[0]["display_name"] == "Völker Jovanović"
        assert status[0]["role"] == "primary"


def test_dynamic_rater_profiles_allow_arbitrary_people_per_role() -> None:
    with tempfile.TemporaryDirectory() as tempdir:
        store = ExperimentStore(Path(tempdir) / "evaluation.sqlite3")
        first = store.create_rater_profile(role="primary", display_name="Person A")
        second = store.create_rater_profile(role="primary", display_name="Person B")
        sample = store.create_rater_profile(role="secondary", display_name="Person C")
        assert len({first["rater_id"], second["rater_id"], sample["rater_id"]}) == 3
        status = store.rater_status(experiment_id="evaluation_test")
        assert [(item["display_name"], item["role"]) for item in status] == [
            ("Person A", "primary"),
            ("Person B", "primary"),
            ("Person C", "secondary"),
        ]


def test_assignments_can_start_with_one_person_and_extend_to_more_people() -> None:
    with tempfile.TemporaryDirectory() as tempdir:
        root = Path(tempdir)
        _catalogs(root)
        manifest_path = root / "backend" / "data" / "manifest.json"
        manifest = _manifest(manifest_path)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        db = root / "evaluation.sqlite3"
        store = ExperimentStore(db)
        store.upsert_experiment(manifest)
        store.add_task("evaluation_test", {
            "task_id": "text_Q01", "search_mode": "text_to_image", "query_id": "Q01",
            "query_text": "portrait", "information_need": "need", "relevance_criteria": {},
        })
        store.add_run_results(
            experiment_id="evaluation_test", task_id="text_Q01", run_id="run_one",
            retrieval_method="vlm_embedding", model_id="model", model_family="clip",
            model_display_name="Model", search_mode="text_to_image", results=_hits("candidate"),
        )
        first = store.create_rater_profile(role="primary", display_name="Person A")

        service = ExperimentService(index_service=SimpleNamespace(), bm25_service=FakeBM25(), manifest_path=manifest_path)
        service._ensure_valid_for_experiment = lambda experiment_id: None  # type: ignore[method-assign]
        complete_runs = {
            "complete": True,
            "blockers": [],
            "stored_total_runs": 168,
            "expected_total_runs": 168,
        }
        with mock.patch.object(ExperimentService, "database_path", staticmethod(lambda experiment_id: db)):
            with mock.patch.object(ExperimentStore, "evaluation_runs_status", return_value=complete_runs):
                prepared = service.prepare_assignments(experiment_id="evaluation_test")
                assert prepared["primary"]["rater_count"] == 1
                assert prepared["secondary"]["rater_count"] == 0
                first_status = {item["rater_id"]: item for item in service.rater_status(experiment_id="evaluation_test")}
                assert first_status[first["rater_id"]]["assignment_count"] == 10

                second = store.create_rater_profile(role="primary", display_name="Person B")
                sample = store.create_rater_profile(role="secondary", display_name="Person C")
                extended = service.prepare_assignments(experiment_id="evaluation_test")
                assert extended["primary"]["rater_count"] == 2
                assert extended["secondary"]["rater_count"] == 1
                status = {item["rater_id"]: item for item in service.rater_status(experiment_id="evaluation_test")}
                assert status[first["rater_id"]]["assignment_count"] == 10
                assert status[second["rater_id"]]["assignment_count"] == 10
                assert status[sample["rater_id"]]["assignment_count"] == 3


def test_name_change_keeps_assignment_judgment_technical_keys() -> None:
    with tempfile.TemporaryDirectory() as tempdir:
        store = ExperimentStore(Path(tempdir) / "evaluation.sqlite3")
        store.add_task("evaluation_test", {
            "task_id": "text_Q01", "search_mode": "text_to_image", "query_id": "Q01",
            "query_text": "portrait", "information_need": "need", "relevance_criteria": {},
        })
        store.add_run_results(
            experiment_id="evaluation_test", task_id="text_Q01", run_id="run_one",
            retrieval_method="vlm_embedding", model_id="model", model_family="clip",
            model_display_name="Model", search_mode="text_to_image", results=_hits("candidate"),
        )
        store.create_assignments(experiment_id="evaluation_test", task_id="text_Q01", rater_id="rater_primary_01", role="primary", seed=42)
        store.freeze_pool(experiment_id="evaluation_test", manifest_digest="manifest")
        queue = store.blinded_queue(experiment_id="evaluation_test", rater_id="rater_primary_01", limit=1)
        store.save_judgment_for_assignment(
            experiment_id="evaluation_test", assignment_id=queue[0]["assignment_id"],
            rater_id="rater_primary_01", relevance=3,
        )
        store.upsert_rater_profile(rater_id="rater_primary_01", role="primary", display_name="Erster Name")
        store.upsert_rater_profile(rater_id="rater_primary_01", role="primary", display_name="Neuer Name")
        with closing(sqlite3.connect(store.db_path)) as connection:
            assignment_ids = {row[0] for row in connection.execute("SELECT DISTINCT rater_id FROM assignments")}
            judgment_ids = {row[0] for row in connection.execute("SELECT DISTINCT rater_id FROM judgments")}
        assert assignment_ids == judgment_ids == {"rater_primary_01"}


def test_unknown_manifest_rater_is_rejected_before_assignment() -> None:
    with tempfile.TemporaryDirectory() as tempdir:
        root = Path(tempdir)
        _catalogs(root)
        manifest_path = root / "backend" / "data" / "manifest.json"
        manifest_path.write_text(json.dumps(_manifest(manifest_path)), encoding="utf-8")
        db = root / "evaluation.sqlite3"
        store = ExperimentStore(db)
        store.upsert_experiment(_manifest(manifest_path))
        service = ExperimentService(index_service=SimpleNamespace(), bm25_service=FakeBM25(), manifest_path=manifest_path)
        service._ensure_valid_for_experiment = lambda experiment_id: None  # type: ignore[method-assign]
        with mock.patch.object(ExperimentService, "database_path", staticmethod(lambda experiment_id: db)):
            with pytest.raises(ValueError, match="nicht registriert"):
                service.update_rater_profile(experiment_id="evaluation_test", rater_id="unknown", display_name="Name")


def test_initialization_creates_manifest_profiles_without_assignments() -> None:
    with tempfile.TemporaryDirectory() as tempdir:
        root = Path(tempdir)
        _catalogs(root)
        manifest_path = root / "backend" / "data" / "manifest.json"
        manifest = _manifest(manifest_path)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        db = root / "evaluation.sqlite3"
        service = ExperimentService(index_service=SimpleNamespace(), bm25_service=FakeBM25(), manifest_path=manifest_path)
        service.validate_manifest = lambda: {  # type: ignore[method-assign]
            "can_start": True, "experiment_id": "evaluation_test", "blocking_reasons": []
        }
        with mock.patch.object(ExperimentService, "database_path", staticmethod(lambda experiment_id: db)):
            service.initialize()
        store = ExperimentStore(db)
        profiles = store.rater_status(
            experiment_id="evaluation_test",
            raters={"rater_primary_01": "primary", "rater_secondary_01": "secondary"},
        )
        assert [profile["role"] for profile in profiles] == ["primary", "secondary"]
        assert all(profile["display_name"] == "" for profile in profiles)
        assert all(profile["assignment_count"] == 0 for profile in profiles)


def test_empty_and_complete_evaluation_run_status_and_idempotent_batch() -> None:
    with tempfile.TemporaryDirectory() as tempdir:
        root = Path(tempdir)
        query_path, reference_path = _catalogs(root)
        manifest_path = root / "backend" / "data" / "manifest.json"
        manifest = _manifest(manifest_path)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        query_hash = hashlib.sha256(query_path.read_bytes()).hexdigest()
        reference_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest()
        db = root / "evaluation.sqlite3"
        store = ExperimentStore(db)
        store.upsert_experiment(manifest)
        empty = store.evaluation_runs_status("evaluation_test")
        assert empty["stored_text_runs"] == 0
        assert empty["stored_image_runs"] == 0
        assert not empty["complete"]

        bm25 = FakeBM25()
        search = FakeSearch()
        service = ExperimentService(
            index_service=SimpleNamespace(), bm25_service=bm25, search_service=search, manifest_path=manifest_path
        )
        service._ensure_valid_for_experiment = lambda experiment_id: None  # type: ignore[method-assign]
        with mock.patch.object(ExperimentService, "database_path", staticmethod(lambda experiment_id: db)):
            result = service.execute_evaluation_runs(experiment_id="evaluation_test")
            repeated = service.execute_evaluation_runs(experiment_id="evaluation_test")

        assert result["created_run_count"] == 168
        assert repeated["created_run_count"] == 0
        assert repeated["skipped_run_count"] == 168
        status = result["runs"]
        assert status["complete"]
        assert (status["stored_text_tasks"], status["stored_image_tasks"]) == (30, 16)
        assert (status["stored_text_runs"], status["stored_image_runs"], status["stored_total_runs"]) == (120, 48, 168)
        assert status["incomplete_run_count"] == 0
        assert len(bm25.calls) == 30
        assert len(search.text_calls) == 90
        assert len(search.image_calls) == 48
        assert {str(call["model_id"]) for call in search.text_calls + search.image_calls} == set(MAIN_EVALUATION_VLM_MODEL_IDS)
        assert all(call["exclude_reference_image"] is True for call in search.image_calls)
        assert hashlib.sha256(query_path.read_bytes()).hexdigest() == query_hash
        assert hashlib.sha256(reference_path.read_bytes()).hexdigest() == reference_hash
        assert store.evaluation_data_status("evaluation_test")["judgments"] == 0


def test_incomplete_run_and_pool_freeze_block_batch_without_overwrite() -> None:
    with tempfile.TemporaryDirectory() as tempdir:
        root = Path(tempdir)
        _catalogs(root)
        manifest_path = root / "backend" / "data" / "manifest.json"
        manifest = _manifest(manifest_path)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        db = root / "evaluation.sqlite3"
        store = ExperimentStore(db)
        store.upsert_experiment(manifest)
        store.add_task("evaluation_test", {
            "task_id": "text_Q01", "search_mode": "text_to_image", "query_id": "Q01",
            "query_text": "query 1", "query_type": "single_concept", "information_need": "need",
            "relevance_criteria": {},
        })
        incomplete = _response(
            model_id=BM25_COMPAT_MODEL_ID, model_family="baseline",
            retrieval_method=BM25_RETRIEVAL_METHOD, prefix="incomplete",
        )
        store.add_run_results(
            experiment_id="evaluation_test", task_id="text_Q01", run_id=incomplete.run_id,
            retrieval_method=incomplete.retrieval_method, model_id=incomplete.model_id,
            model_family=incomplete.model_family, model_display_name=incomplete.model_display_name,
            search_mode="text_to_image", results=incomplete.results[:9],
        )
        service = ExperimentService(
            index_service=SimpleNamespace(), bm25_service=FakeBM25(), search_service=FakeSearch(), manifest_path=manifest_path
        )
        service._ensure_valid_for_experiment = lambda experiment_id: None  # type: ignore[method-assign]
        with mock.patch.object(ExperimentService, "database_path", staticmethod(lambda experiment_id: db)):
            with pytest.raises(ValueError, match="9 statt 10"):
                service.execute_evaluation_runs(experiment_id="evaluation_test")
        assert store.evaluation_run_signature_status(
            experiment_id="evaluation_test", task_id="text_Q01",
            retrieval_method=BM25_RETRIEVAL_METHOD, model_id=BM25_COMPAT_MODEL_ID,
        )["hit_count"] == 9

        with closing(sqlite3.connect(db)) as connection:
            connection.execute(
                "INSERT INTO pool_freezes (experiment_id, pool_digest, frozen_at, manifest_digest) VALUES (?, ?, ?, ?)",
                ("evaluation_test", "digest", "now", "manifest"),
            )
            connection.commit()
        with mock.patch.object(ExperimentService, "database_path", staticmethod(lambda experiment_id: db)):
            with pytest.raises(ValueError, match="eingefroren"):
                service.execute_evaluation_runs(experiment_id="evaluation_test")


def test_query_overview_returns_only_30_frozen_query_fields_in_order() -> None:
    source = Path(__file__).resolve().parents[1] / "data" / "query_catalog.evaluation.json"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    with mock.patch("app.main.experiment_service.main_evaluation_status", return_value={"query_catalog": {"valid": True}}), mock.patch(
        "app.main._load_active_manifest", return_value={}
    ), mock.patch("app.main._resolve_catalog_path", return_value=source):
        result = main_evaluation_queries()
    assert [item.query_id for item in result] == [f"Q{index:02d}" for index in range(1, 31)]
    assert [sum(item.query_type == kind for item in result) for kind in ("single_concept", "simple_specification", "compositional")] == [10, 10, 10]
    assert all(isinstance(item.relevance_criteria, dict) for item in result)
    assert not ({"model_id", "rank", "score", "results"} & set(result[0].model_dump()))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_query_overview_rejects_invalid_catalog() -> None:
    with mock.patch("app.main.experiment_service.main_evaluation_status", return_value={
        "query_catalog": {"valid": False, "blocking_reasons": ["SHA stimmt nicht"]}
    }):
        with pytest.raises(HTTPException, match="Querykatalog"):
            main_evaluation_queries()
