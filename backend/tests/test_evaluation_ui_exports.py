from __future__ import annotations

import csv
import io
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from PIL import Image

from app.evaluation_localization_de import EVALUATION_LOCALIZATION_DE, localized_task_de
from app.experiment_manifest import canonical_json_sha256
from app.experiment_service import ERROR_TYPE_CATEGORIES_DE, ExperimentService
from app.experiment_store import ExperimentStore
from app.preview_service import PreviewService


QUERY_CATALOG_SHA256 = "c60b9c4d5c7f2a16757619e2eacf601a5025f2f8ea32bb1209aa2a597aecfd7e"
REFERENCE_CATALOG_SHA256 = "941f5342bc91c76cd6b6cac62e50bfe931bf34658751839b0fc14fe5b7da74aa"


def _sha256(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return canonical_json_sha256(payload)


def test_static_german_localization_covers_all_frozen_tasks_without_changing_catalogs() -> None:
    backend = Path(__file__).resolve().parents[1]
    query_path = backend / "data" / "query_catalog.evaluation.json"
    reference_path = backend / "data" / "reference_catalog.evaluation.json"
    before = (_sha256(query_path), _sha256(reference_path))
    assert before == (QUERY_CATALOG_SHA256, REFERENCE_CATALOG_SHA256)

    queries = json.loads(query_path.read_text(encoding="utf-8"))["queries"]
    references = json.loads(reference_path.read_text(encoding="utf-8"))["references"]
    original_query_texts = {item["query_id"]: item["query_text"] for item in queries}
    expected_ids = {f"text_Q{index:02d}" for index in range(1, 31)} | {
        f"image_{item['reference_id']}" for item in references
    }
    assert len(queries) == 30
    assert len(references) == 16
    assert set(EVALUATION_LOCALIZATION_DE) == expected_ids

    forbidden_english_fragments = ("Find ", "No ", " is visible", " are present", "Clearly ", "Only one requirement")
    for task_id in sorted(expected_ids):
        localized = localized_task_de(task_id)
        assert localized["information_need"].strip()
        assert set(localized["relevance_criteria"]) == {"0", "1", "2", "3"}
        combined = " ".join([localized["information_need"], *localized["relevance_criteria"].values()])
        assert not any(fragment in combined for fragment in forbidden_english_fragments)

    assert {item["query_id"]: item["query_text"] for item in queries} == original_query_texts
    assert (_sha256(query_path), _sha256(reference_path)) == before


def test_error_type_normalization_accepts_only_reduced_categories() -> None:
    assert ERROR_TYPE_CATEGORIES_DE == ("Motivfehler", "Attributfehler", "Relationsfehler")
    for category in ERROR_TYPE_CATEGORIES_DE:
        assert ExperimentService.normalize_error_type(category) == category
    assert ExperimentService.normalize_error_type(None) == ""
    assert ExperimentService.normalize_error_type("") == ""
    for invalid in ("Motiv- oder Objektfehler", "Relations- oder Rollenfehler", "Andere Kategorie", "Legacy-Freitext"):
        with pytest.raises(ValueError, match="zulässige"):
            ExperimentService.normalize_error_type(invalid)


def _results(model: str) -> list[dict[str, object]]:
    return [
        {"image_id": "image_1", "filename": "one.jpg", "rank": 1, "score": 0.9, "metadata": {"source": "met"}},
        {"image_id": "image_2", "filename": "two.jpg", "rank": 2, "score": 0.8, "metadata": {"source": "cleveland"}},
    ]


def _export_fixture(root: Path) -> tuple[ExperimentStore, ExperimentService, Path]:
    manifest = {
        "experiment_id": "evaluation_test",
        "title": "Test",
        "evaluation": {
            "primary_rater_id": "rater_primary_01",
            "secondary_rater_id": "rater_secondary_01",
            "secondary_sample": {"fraction": 0.25, "seed": 42},
        },
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    db = root / "evaluation.sqlite3"
    store = ExperimentStore(db)
    store.upsert_experiment(manifest)
    store.add_task("evaluation_test", {
        "task_id": "text_Q01",
        "search_mode": "text_to_image",
        "query_id": "Q01",
        "query_text": "portrait",
        "query_type": "single_concept",
        "information_need": "Original English need",
        "relevance_criteria": {str(level): f"English {level}" for level in range(4)},
    })
    for model_id in ("model_a", "model_b"):
        store.add_run_results(
            experiment_id="evaluation_test",
            task_id="text_Q01",
            run_id=f"run_{model_id}",
            retrieval_method="vlm_embedding",
            model_id=model_id,
            model_family="clip",
            model_display_name=model_id.upper(),
            search_mode="text_to_image",
            results=_results(model_id),
        )
    store.freeze_pool(experiment_id="evaluation_test", manifest_digest="manifest_digest")
    store.create_assignments(
        experiment_id="evaluation_test",
        task_id="text_Q01",
        rater_id="rater_primary_01",
        role="primary",
        seed=42,
    )
    store.upsert_rater_profile(rater_id="rater_primary_01", role="primary", display_name="Völke Test")
    service = ExperimentService(
        index_service=SimpleNamespace(release_runtime_cache=lambda: False),
        bm25_service=SimpleNamespace(release_runtime_cache=lambda: False),
        manifest_path=manifest_path,
    )
    service._ensure_valid_for_experiment = lambda experiment_id: None  # type: ignore[method-assign]
    return store, service, db


def _database_rows(db: Path) -> dict[str, list[tuple[object, ...]]]:
    with closing(sqlite3.connect(db)) as connection:
        tables = [row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )]
        return {table: connection.execute(f'SELECT * FROM "{table}" ORDER BY rowid').fetchall() for table in tables}


def test_judgment_exports_are_lossless_sorted_read_only_and_gate_provenance() -> None:
    with tempfile.TemporaryDirectory() as tempdir:
        store, service, db = _export_fixture(Path(tempdir))
        queue = store.blinded_queue(experiment_id="evaluation_test", rater_id="rater_primary_01", limit=2)
        first = queue[0]
        first_id = store.save_judgment_for_assignment(
            experiment_id="evaluation_test",
            assignment_id=first["assignment_id"],
            rater_id="rater_primary_01",
            relevance=2,
            error_type="Ältere freie Kategorie",
            comment="Mehrzeilig; mit Umlaut\nähnlich",
        )
        before = _database_rows(db)
        with mock.patch.object(ExperimentService, "database_path", staticmethod(lambda experiment_id: db)):
            csv_content, csv_type, _ = service.judgment_export(experiment_id="evaluation_test", format_name="csv")
            json_content, json_type, _ = service.judgment_export(experiment_id="evaluation_test", format_name="json")
            with pytest.raises(ValueError, match="vollwertigen Bewertung"):
                service.provenance_export(experiment_id="evaluation_test", format_name="json")
        assert _database_rows(db) == before

        csv_rows = list(csv.DictReader(io.StringIO(csv_content)))
        json_payload = json.loads(json_content)
        assert csv_type == "text/csv; charset=utf-8"
        assert json_type == "application/json; charset=utf-8"
        assert len(csv_rows) == json_payload["judgment_count"] == 1
        assert csv_rows[0]["judgment_id"] == first_id
        assert csv_rows[0]["error_type"] == "Ältere freie Kategorie"
        assert csv_rows[0]["comment"] == "Mehrzeilig; mit Umlaut\nähnlich"
        assert json_payload["manifest_digest"] == "manifest_digest"
        assert json_payload["pool_digest"]
        assert json_payload["judgments"][0]["query_text"] == "portrait"
        assert json_payload["judgments"][0]["information_need_de"].startswith("Finde Bilder")
        assert set(json_payload["judgments"][0]["relevance_criteria_de"]) == {"0", "1", "2", "3"}

        second = store.blinded_queue(experiment_id="evaluation_test", rater_id="rater_primary_01", limit=1)[0]
        store.save_judgment_for_assignment(
            experiment_id="evaluation_test",
            assignment_id=second["assignment_id"],
            rater_id="rater_primary_01",
            relevance=3,
            error_type="Attributfehler",
            comment="unabhängiger Kommentar",
        )
        before_complete_export = _database_rows(db)
        with mock.patch.object(ExperimentService, "database_path", staticmethod(lambda experiment_id: db)):
            provenance_content, _, _ = service.provenance_export(experiment_id="evaluation_test", format_name="json")
            full_content, _, _ = service.full_judgment_export(experiment_id="evaluation_test")
        assert _database_rows(db) == before_complete_export
        provenance = json.loads(provenance_content)["provenance"]
        assert len([row for row in provenance if row["judgment_id"] == first_id]) == 2
        assert {row["model_id"] for row in provenance if row["judgment_id"] == first_id} == {"model_a", "model_b"}
        full = json.loads(full_content)
        assert full["judgment_count"] == 2
        assert full["provenance_row_count"] == 4


def test_evaluation_save_is_append_only_and_identical_retry_is_idempotent() -> None:
    with tempfile.TemporaryDirectory() as tempdir:
        store, _, db = _export_fixture(Path(tempdir))
        item = store.blinded_queue(experiment_id="evaluation_test", rater_id="rater_primary_01", limit=1)[0]
        first_id = store.save_judgment_for_assignment(
            experiment_id="evaluation_test", assignment_id=item["assignment_id"], rater_id="rater_primary_01",
            relevance=1, error_type="Attributfehler", comment="Kommentar",
        )
        before = _database_rows(db)
        repeated_id = store.save_judgment_for_assignment(
            experiment_id="evaluation_test", assignment_id=item["assignment_id"], rater_id="rater_primary_01",
            relevance=1, error_type="Attributfehler", comment="Kommentar",
        )
        assert repeated_id == first_id
        assert _database_rows(db) == before
        with pytest.raises(ValueError, match="nicht überschrieben"):
            store.save_judgment_for_assignment(
                experiment_id="evaluation_test", assignment_id=item["assignment_id"], rater_id="rater_primary_01",
                relevance=0, error_type="", comment="geändert",
            )
        assert _database_rows(db) == before


def test_preview_is_disk_cached_jpeg_with_at_most_640_pixels() -> None:
    with tempfile.TemporaryDirectory() as tempdir:
        root = Path(tempdir)
        images = root / "images"
        previews = root / "previews"
        images.mkdir()
        previews.mkdir()
        source = images / "large.png"
        Image.new("RGB", (1600, 1200), (20, 40, 60)).save(source)
        with mock.patch("app.preview_service.IMAGES_DIR", images), mock.patch("app.preview_service.PREVIEWS_DIR", previews):
            path = PreviewService().get_preview_path("large.png")
            repeated = PreviewService().get_preview_path("large.png")
        assert path == repeated
        assert path.is_file()
        with Image.open(path) as preview:
            assert preview.format == "JPEG"
            assert max(preview.size) <= 640
