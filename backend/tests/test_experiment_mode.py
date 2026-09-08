from __future__ import annotations

import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from app.bm25_baseline_service import BM25BaselineService
from app.config import BM25_RETRIEVAL_METHOD, EVALUATION_QUERY_CATALOG_PATH, EVALUATION_REFERENCE_CATALOG_PATH, IMAGES_DIR, METADATA_PATH
from app.experiment_manifest import ExperimentManifestValidator, canonical_json_sha256
from app.experiment_service import ExperimentService
from app.experiment_store import ExperimentStore
from app.index_service import IndexService
from app.reference_audit import (
    ReferenceAuditOverrides,
    load_audit_index,
    load_reference_audit_overrides,
    resolve_reference_hard_flags,
)
from app.search_service import SearchService
from app.services.model_factory import ModelFactory


class ExperimentStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "evaluation.sqlite3"
        self.store = ExperimentStore(self.db_path)
        self.experiment_id = "exp_test"
        self.task_id = "task_text_001"
        self.store.upsert_experiment({"experiment_id": self.experiment_id, "title": "Test"})
        self.store.add_task(
            self.experiment_id,
            {
                "task_id": self.task_id,
                "search_mode": "text_to_image",
                "query_id": "q001",
                "query_text": "portrait of a woman",
                "query_type": "person_figure",
                "information_need": "Find visually plausible portraits.",
                "relevance_criteria": "Visible person or portrait-like depiction.",
            },
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_pooling_merges_same_image_within_task(self) -> None:
        self._add_run("run_clip", "vlm_embedding", "openai_clip_vit_b_32", [("img_1", 1), ("img_2", 2)])
        self._add_run("run_bm25", BM25_RETRIEVAL_METHOD, "bm25_metadata_baseline_v1", [("img_1", 1), ("img_3", 2)])
        with self.store._connect() as connection:
            count = connection.execute("SELECT COUNT(*) AS value FROM pool_entries").fetchone()["value"]
            hit_count = connection.execute("SELECT COUNT(*) AS value FROM hits").fetchone()["value"]
        self.assertEqual(count, 3)
        self.assertEqual(hit_count, 4)

    def test_same_image_can_be_judged_separately_for_different_tasks(self) -> None:
        second_task = "task_text_002"
        self.store.add_task(
            self.experiment_id,
            {
                "task_id": second_task,
                "search_mode": "text_to_image",
                "query_id": "q002",
                "query_text": "landscape",
                "query_type": "landscape_nature",
                "information_need": "Find landscapes.",
                "relevance_criteria": "Landscape or nature scene.",
            },
        )
        self._add_run("run_a", "vlm_embedding", "openai_clip_vit_b_32", [("img_same", 1)], task_id=self.task_id)
        self._add_run("run_b", "vlm_embedding", "openai_clip_vit_b_32", [("img_same", 1)], task_id=second_task)
        first = self.store.save_judgment(
            experiment_id=self.experiment_id,
            task_id=self.task_id,
            image_id="img_same",
            rater_id="r1",
            relevance=3,
        )
        second = self.store.save_judgment(
            experiment_id=self.experiment_id,
            task_id=second_task,
            image_id="img_same",
            rater_id="r1",
            relevance=0,
        )
        self.assertNotEqual(first, second)

    def test_two_raters_are_independent_and_update_only_own_judgment(self) -> None:
        self._add_run("run_clip", "vlm_embedding", "openai_clip_vit_b_32", [("img_1", 1)])
        first_id = self.store.save_judgment(
            experiment_id=self.experiment_id,
            task_id=self.task_id,
            image_id="img_1",
            rater_id="primary",
            relevance=1,
        )
        second_id = self.store.save_judgment(
            experiment_id=self.experiment_id,
            task_id=self.task_id,
            image_id="img_1",
            rater_id="secondary",
            relevance=3,
        )
        updated_first_id = self.store.save_judgment(
            experiment_id=self.experiment_id,
            task_id=self.task_id,
            image_id="img_1",
            rater_id="primary",
            relevance=2,
        )
        self.assertEqual(first_id, updated_first_id)
        self.assertNotEqual(first_id, second_id)
        with self.store._connect() as connection:
            values = {
                row["rater_id"]: row["relevance"]
                for row in connection.execute("SELECT rater_id, relevance FROM judgments").fetchall()
            }
        self.assertEqual(values, {"primary": 2, "secondary": 3})

    def test_blinded_order_is_stable_and_hides_model_rank_score(self) -> None:
        self._add_run("run_clip", "vlm_embedding", "openai_clip_vit_b_32", [("img_1", 1), ("img_2", 2), ("img_3", 3)])
        self.store.freeze_pool(experiment_id=self.experiment_id, manifest_digest="test")
        first_count = self.store.create_assignments(
            experiment_id=self.experiment_id,
            task_id=self.task_id,
            rater_id="rater_a",
            role="primary",
            seed=42,
        )
        second_count = self.store.create_assignments(
            experiment_id=self.experiment_id,
            task_id=self.task_id,
            rater_id="rater_a",
            role="primary",
            seed=42,
        )
        first_queue = self.store.blinded_queue(experiment_id=self.experiment_id, rater_id="rater_a")
        second_queue = self.store.blinded_queue(experiment_id=self.experiment_id, rater_id="rater_a")
        self.assertEqual(first_count, second_count)
        self.assertEqual([item["assignment_id"] for item in first_queue], [item["assignment_id"] for item in second_queue])
        for item in first_queue:
            self.assertNotIn("model_id", item)
            self.assertNotIn("rank", item)
            self.assertNotIn("score", item)
            self.assertNotIn("image_id", item)
            self.assertNotIn("filename", item)
            self.assertIn("candidate_id", item)

    def _add_run(
        self,
        run_id: str,
        retrieval_method: str,
        model_id: str,
        images: list[tuple[str, int]],
        *,
        task_id: str | None = None,
    ) -> None:
        self.store.add_run_results(
            experiment_id=self.experiment_id,
            task_id=task_id or self.task_id,
            run_id=run_id,
            retrieval_method=retrieval_method,
            model_id=model_id,
            model_family="baseline" if retrieval_method == BM25_RETRIEVAL_METHOD else "clip",
            model_display_name=model_id,
            search_mode="text_to_image",
            results=[
                {
                    "image_id": image_id,
                    "filename": f"{image_id}.jpg",
                    "rank": rank,
                    "score": 1.0 / rank,
                    "metadata": {},
                }
                for image_id, rank in images
            ],
        )


class ExperimentMetricTests(unittest.TestCase):
    def test_bm25_is_rejected_for_image_to_image(self) -> None:
        self.assertNotIn(BM25_RETRIEVAL_METHOD, ExperimentService.allowed_retrieval_methods("image_to_image"))
        self.assertIn(BM25_RETRIEVAL_METHOD, ExperimentService.allowed_retrieval_methods("text_to_image"))

    def test_mrr_at_10(self) -> None:
        self.assertEqual(ExperimentStore.mrr_at_10([0, 1, 2, 3]), 1 / 3)
        self.assertEqual(ExperimentStore.mrr_at_10([0, 1, 1, 0]), 0.0)

    def test_pooled_idcg_shared_across_rankings(self) -> None:
        pooled = [3, 2, 2, 1, 0]
        idcg_a = ExperimentStore.pooled_idcg_at_10(pooled)
        idcg_b = ExperimentStore.pooled_idcg_at_10(list(reversed(pooled)))
        self.assertEqual(idcg_a, idcg_b)
        self.assertGreater(ExperimentStore.ndcg_with_pooled_idcg([3, 2, 0], pooled), 0)

    def test_weighted_kappa(self) -> None:
        result = ExperimentStore.weighted_cohen_kappa([(0, 0), (1, 1), (2, 3), (3, 3)], "quadratic")
        self.assertEqual(result["n_common"], 4)
        self.assertEqual(result["weighting"], "quadratic")
        self.assertIsNotNone(result["kappa"])


class EvaluationReferenceCatalogTests(unittest.TestCase):
    EXPECTED_IMAGE_IDS = {
        "met_643540",
        "cleveland_311962",
        "met_451769",
        "cleveland_94972",
        "cleveland_144968",
        "met_36033",
        "met_437915",
        "cleveland_133132",
        "met_208578",
        "cleveland_118593",
        "met_436523",
        "cleveland_457341",
        "met_42115",
        "cleveland_116901",
        "met_365313",
        "cleveland_160216",
    }
    REMOVED_IMAGE_IDS = {
        "cleveland_98053",
        "cleveland_152448",
        "cleveland_170816",
        "cleveland_156773",
        "met_453317",
        "cleveland_149986",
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
    CONTENT_BY_SOURCE = {
        "met": {"met_643540", "met_437915", "met_208578", "met_42115"},
        "cleveland": {"cleveland_94972", "cleveland_144968", "cleveland_457341", "cleveland_160216"},
    }

    def _catalog_payload(self) -> dict[str, object]:
        return json.loads(EVALUATION_REFERENCE_CATALOG_PATH.read_text(encoding="utf-8"))

    def _metadata_rows(self) -> list[dict[str, str]]:
        with METADATA_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
            return [{str(key): str(value or "") for key, value in row.items()} for row in csv.DictReader(handle)]

    def _write_temp_catalog(self, tempdir: str, mutator) -> Path:
        payload = self._catalog_payload()
        mutator(payload)
        path = Path(tempdir) / "reference_catalog.evaluation.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_reference_catalog_exact_ids_balance_audit_and_criteria(self) -> None:
        payload = self._catalog_payload()
        references = payload["references"]
        image_ids = {item["image_id"] for item in references}
        self.assertEqual(image_ids, self.EXPECTED_IMAGE_IDS)
        self.assertFalse(image_ids & self.REMOVED_IMAGE_IDS)
        self.assertEqual(len(image_ids), 16)
        self.assertEqual(len({item["reference_id"] for item in references}), 16)
        group_counts: dict[str, int] = {}
        group_source_counts: dict[tuple[str, str], int] = {}
        group_role_counts: dict[tuple[str, str], int] = {}
        source_counts: dict[str, int] = {}
        content_by_source: dict[str, int] = {}
        audit = load_audit_index()
        approved_overrides = load_reference_audit_overrides()
        metadata_by_image_id = {row["image_id"]: row for row in self._metadata_rows()}
        for item in references:
            group = str(item["reference_group"])
            source = str(item["source"])
            role = str(item["reference_role"])
            group_counts[group] = group_counts.get(group, 0) + 1
            source_counts[source] = source_counts.get(source, 0) + 1
            group_source_counts[(group, source)] = group_source_counts.get((group, source), 0) + 1
            group_role_counts[(group, role)] = group_role_counts.get((group, role), 0) + 1
            if role == "content_oriented":
                content_by_source[source] = content_by_source.get(source, 0) + 1
                self.assertIn(item["image_id"], self.CONTENT_BY_SOURCE[source])
            self.assertEqual(item["primary_image_type"], metadata_by_image_id[item["image_id"]]["primary_image_type"])
            audit_resolution = resolve_reference_hard_flags(
                image_id=item["image_id"],
                filename=item["filename"],
                audit_index=audit,
                approved_overrides=approved_overrides,
            )
            self.assertEqual(audit_resolution.remaining_hard_audit_flags, ())
            self.assertEqual(
                {
                    field: item[field]
                    for field in (
                        "audit_status",
                        "original_audit_flags",
                        "audit_overrides_applied",
                        "remaining_hard_audit_flags",
                    )
                },
                audit_resolution.catalog_documentation(),
            )
            self.assertTrue((IMAGES_DIR / item["filename"]).exists())
            self.assertEqual(set(item["relevance_criteria"]), {"0", "1", "2", "3"})
            self.assertTrue(all(str(item["relevance_criteria"][level]).strip() for level in ("0", "1", "2", "3")))
        self.assertEqual(set(group_counts), self.EXPECTED_REFERENCE_GROUPS)
        self.assertTrue(all(count == 2 for count in group_counts.values()))
        for group in group_counts:
            self.assertEqual(group_source_counts[(group, "met")], 1)
            self.assertEqual(group_source_counts[(group, "cleveland")], 1)
            self.assertEqual(group_role_counts[(group, "content_oriented")], 1)
            self.assertEqual(group_role_counts[(group, "structure_oriented")], 1)
        self.assertEqual(source_counts, {"met": 8, "cleveland": 8})
        self.assertEqual(content_by_source, {"met": 4, "cleveland": 4})

    def test_reference_catalog_manifest_sha_blocks_later_change(self) -> None:
        payload = self._catalog_payload()
        manifest_catalog = {
            "path": "data/reference_catalog.evaluation.json",
            "catalog_id": "muse_reference_images_v1",
            "version": "1.2",
            "status": "frozen",
            "count": 16,
            "sha256": "not-the-catalog-sha",
        }
        result = ExperimentManifestValidator.validate_reference_catalog(
            EVALUATION_REFERENCE_CATALOG_PATH,
            self._metadata_rows(),
            manifest_catalog=manifest_catalog,
            legacy_path_value="data/reference_catalog.evaluation.json",
        )
        self.assertNotEqual(manifest_catalog["sha256"], canonical_json_sha256(payload))
        self.assertTrue(any("sha256" in reason for reason in result["blocking_reasons"]))

    def test_changed_reference_image_id_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = self._write_temp_catalog(
                tempdir,
                lambda payload: payload["references"][0].update({"image_id": "met_643540_changed"}),
            )
            result = ExperimentManifestValidator.validate_reference_catalog(path, self._metadata_rows())
        reasons = " ".join(result["blocking_reasons"])
        self.assertIn("image_id", reasons)
        self.assertIn("fehlt verbindliche", reasons)

    def test_wrong_reference_role_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = self._write_temp_catalog(
                tempdir,
                lambda payload: payload["references"][0].update({"reference_role": "structure_oriented"}),
            )
            result = ExperimentManifestValidator.validate_reference_catalog(path, self._metadata_rows())
        self.assertTrue(any("reference_role muss content_oriented" in reason for reason in result["blocking_reasons"]))

    def test_removed_reference_image_ids_are_rejected(self) -> None:
        for removed_id in self.REMOVED_IMAGE_IDS:
            with self.subTest(removed_id=removed_id), tempfile.TemporaryDirectory() as tempdir:
                path = self._write_temp_catalog(
                    tempdir,
                    lambda payload, value=removed_id: payload["references"][0].update({"image_id": value}),
                )
                result = ExperimentManifestValidator.validate_reference_catalog(path, self._metadata_rows())
            reasons = " ".join(result["blocking_reasons"])
            self.assertIn("nicht Teil der eingefrorenen Referenzmenge", reasons)

    def test_ref_abs_ids_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = self._write_temp_catalog(
                tempdir,
                lambda payload: payload["references"][0].update({"reference_id": "REF-ABS-MET-01"}),
            )
            result = ExperimentManifestValidator.validate_reference_catalog(path, self._metadata_rows())
        self.assertTrue(any("reference_id muss REF-PER-MET-01" in reason for reason in result["blocking_reasons"]))

    def test_manuscript_reference_ids_are_accepted(self) -> None:
        result = ExperimentManifestValidator.validate_reference_catalog(EVALUATION_REFERENCE_CATALOG_PATH, self._metadata_rows())
        payload = self._catalog_payload()
        reference_ids = {item["reference_id"] for item in payload["references"]}
        self.assertEqual(result["blocking_reasons"], [])
        self.assertTrue({"REF-MAN-MET-01", "REF-MAN-CLE-01"}.issubset(reference_ids))

    def test_manuscript_reference_replacements_keep_ids_roles_and_sampling_groups(self) -> None:
        references = {item["reference_id"]: item for item in self._catalog_payload()["references"]}
        met_reference = references["REF-MAN-MET-01"]
        cleveland_reference = references["REF-MAN-CLE-01"]
        self.assertEqual(met_reference["image_id"], "met_365313")
        self.assertEqual(met_reference["title"], "Hypnerotomachia Poliphili")
        self.assertEqual(met_reference["reference_role"], "structure_oriented")
        self.assertEqual(met_reference["primary_image_type"], "modern_abstract")
        self.assertEqual(cleveland_reference["image_id"], "cleveland_160216")
        self.assertEqual(cleveland_reference["title"], "Book of Hours (Use of Utrecht): fol. 174v, Text")
        self.assertEqual(cleveland_reference["reference_role"], "content_oriented")
        self.assertEqual(cleveland_reference["primary_image_type"], "architecture_interior")
        self.assertEqual(met_reference["reference_group"], "manuscript_page")
        self.assertEqual(cleveland_reference["reference_group"], "manuscript_page")

    def test_primary_image_type_may_differ_from_reference_group(self) -> None:
        payload = self._catalog_payload()
        mismatches = {
            item["image_id"]
            for item in payload["references"]
            if item["primary_image_type"] != item["reference_group"]
        }
        self.assertEqual(
            mismatches,
            {"cleveland_94972", "cleveland_457341", "cleveland_116901", "met_365313", "cleveland_160216"},
        )
        result = ExperimentManifestValidator.validate_reference_catalog(EVALUATION_REFERENCE_CATALOG_PATH, self._metadata_rows())
        self.assertEqual(result["blocking_reasons"], [])

    def test_primary_image_type_must_still_match_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = self._write_temp_catalog(
                tempdir,
                lambda payload: payload["references"][3].update({"primary_image_type": "object_artifact"}),
            )
            result = ExperimentManifestValidator.validate_reference_catalog(path, self._metadata_rows())
        self.assertTrue(any("primary_image_type stimmt nicht mit metadata.csv" in reason for reason in result["blocking_reasons"]))

    def test_reference_group_must_match_frozen_specification(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = self._write_temp_catalog(
                tempdir,
                lambda payload: payload["references"][3].update({"reference_group": "material_decorative"}),
            )
            result = ExperimentManifestValidator.validate_reference_catalog(path, self._metadata_rows())
        self.assertTrue(any("reference_group muss object_artifact" in reason for reason in result["blocking_reasons"]))

    def test_new_reference_images_pass_hard_audit(self) -> None:
        payload = self._catalog_payload()
        new_ids = {"cleveland_94972", "cleveland_133132", "cleveland_457341", "cleveland_116901", "met_365313", "cleveland_160216"}
        audit = load_audit_index()
        approved_overrides = load_reference_audit_overrides()
        for item in payload["references"]:
            if item["image_id"] in new_ids:
                resolution = resolve_reference_hard_flags(
                    image_id=item["image_id"],
                    filename=item["filename"],
                    audit_index=audit,
                    approved_overrides=approved_overrides,
                )
                self.assertEqual(resolution.remaining_hard_audit_flags, ())

    def test_exact_near_duplicate_override_is_accepted_only_for_met_365313(self) -> None:
        audit = load_audit_index()
        approved_overrides = load_reference_audit_overrides()
        resolution = resolve_reference_hard_flags(
            image_id="met_365313",
            filename="met_365313.jpg",
            audit_index=audit,
            approved_overrides=approved_overrides,
        )
        self.assertEqual(resolution.original_hard_audit_flags, ("near_duplicate:near_t8_006",))
        self.assertEqual([item.flag for item in resolution.audit_overrides_applied], ["near_duplicate:near_t8_006"])
        self.assertEqual(resolution.remaining_hard_audit_flags, ())
        self.assertEqual(resolution.audit_status, "reviewed_with_override")

    def test_override_file_rejects_wildcard_image_id(self) -> None:
        payload = {
            "schema_version": "1.0",
            "overrides": [
                {
                    "image_id": "met_*",
                    "filename": "met_365313.jpg",
                    "flag": "near_duplicate:near_t8_006",
                    "decision": "false_positive",
                    "scope": "evaluation_reference_catalog",
                    "reviewer": "Volker Jovanovic",
                    "review_date": "2026-07-10",
                    "rationale": "invalid wildcard",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "reference_audit_overrides.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Wildcard"):
                load_reference_audit_overrides(path)

    def test_near_duplicate_without_or_with_wrong_override_remains_blocking(self) -> None:
        audit = load_audit_index()
        approved_overrides = load_reference_audit_overrides()
        original = approved_overrides.overrides[0]
        invalid_variants = (
            ReferenceAuditOverrides(schema_version="1.0", overrides=()),
            ReferenceAuditOverrides(schema_version="1.0", overrides=(replace(original, image_id="met_365313_wrong"),)),
            ReferenceAuditOverrides(schema_version="1.0", overrides=(replace(original, filename="met_365313_wrong.jpg"),)),
            ReferenceAuditOverrides(schema_version="1.0", overrides=(replace(original, flag="near_duplicate:near_t8_wrong"),)),
        )
        for overrides in invalid_variants:
            with self.subTest(overrides=overrides):
                resolution = resolve_reference_hard_flags(
                    image_id="met_365313",
                    filename="met_365313.jpg",
                    audit_index=audit,
                    approved_overrides=overrides,
                )
                self.assertEqual(resolution.remaining_hard_audit_flags, ("near_duplicate:near_t8_006",))
                self.assertEqual(resolution.audit_status, "blocked_hard_audit_flags")

    def test_other_near_duplicate_cluster_members_remain_blocked(self) -> None:
        resolution = resolve_reference_hard_flags(
            image_id="met_464130",
            filename="met_464130.jpg",
            audit_index=load_audit_index(),
            approved_overrides=load_reference_audit_overrides(),
        )
        self.assertEqual(resolution.audit_overrides_applied, ())
        self.assertEqual(resolution.remaining_hard_audit_flags, ("near_duplicate:near_t8_006",))

    def test_cleveland_manuscript_text_hint_is_not_a_hard_audit_exclusion(self) -> None:
        audit = load_audit_index()
        self.assertIn(
            "manuscript_folio_leaf_page_text_letter_document_print",
            audit.flags_for(image_id="cleveland_160216", filename="cleveland_160216.jpg"),
        )
        resolution = resolve_reference_hard_flags(
            image_id="cleveland_160216",
            filename="cleveland_160216.jpg",
            audit_index=audit,
            approved_overrides=load_reference_audit_overrides(),
        )
        self.assertEqual(resolution.original_hard_audit_flags, ())
        self.assertEqual(resolution.audit_overrides_applied, ())
        self.assertEqual(resolution.audit_status, "passed_hard_exclusion_checks")

    def test_query_catalog_sha_remains_frozen(self) -> None:
        query_payload = json.loads(EVALUATION_QUERY_CATALOG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(canonical_json_sha256(query_payload), "c60b9c4d5c7f2a16757619e2eacf601a5025f2f8ea32bb1209aa2a597aecfd7e")

    def test_frontend_uses_reference_groups_and_manuscript_label(self) -> None:
        component = (Path(__file__).resolve().parents[2] / "frontend" / "src" / "components" / "MainEvaluationPanel.tsx").read_text(encoding="utf-8")
        self.assertIn('manuscript_page: "Manuskript / Buchseite"', component)
        self.assertIn("reference.reference_group === group", component)
        self.assertNotIn("modern_abstract", component)

    def test_modern_abstract_is_documented_as_technical_group(self) -> None:
        payload = self._catalog_payload()
        note = payload["technical_sampling_groups"]["modern_abstract"]
        self.assertIn("technical sampling group", note)
        self.assertIn("not an art-historical period", note)

    def test_image_to_image_excludes_reference_from_own_hits(self) -> None:
        service = SearchService(ModelFactory(), IndexService(ModelFactory()))
        embeddings = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        records = [
            {"image_id": "ref", "filename": "ref.jpg", "metadata": {"download_source": "met"}},
            {"image_id": "same_direction", "filename": "same.jpg", "metadata": {"download_source": "met"}},
            {"image_id": "other", "filename": "other.jpg", "metadata": {"download_source": "cleveland"}},
        ]
        index_payload = {
            "model_id": "openai_clip_vit_b_16",
            "display_name": "OpenAI CLIP ViT-B/16",
            "model_family": "clip",
            "provider": "OpenAI",
            "embedding_dim": 2,
            "image_count": 3,
        }
        service._load_validated_index = lambda _model_id: (embeddings, records, index_payload)  # type: ignore[method-assign]
        response = service.search_by_image(
            model_id="openai_clip_vit_b_16",
            reference_image_id="ref",
            reference_filename="ref.jpg",
            top_k=3,
            save_run=False,
            source_filters=["met", "cleveland"],
            exclude_reference_image=True,
        )
        self.assertNotIn("ref", {result.image_id for result in response.results})
        self.assertEqual(response.candidate_count_after_filter, 2)


class ExperimentManifestValidationTests(unittest.TestCase):
    def _write_query_catalog(self, tempdir: str, mutator=None) -> Path:
        payload = json.loads(EVALUATION_QUERY_CATALOG_PATH.read_text(encoding="utf-8"))
        if mutator:
            mutator(payload)
        path = Path(tempdir) / "query_catalog.evaluation.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_evaluation_query_catalog_accepts_exact_30_queries(self) -> None:
        result = ExperimentManifestValidator.validate_query_catalog(EVALUATION_QUERY_CATALOG_PATH)
        self.assertEqual(result["blocking_reasons"], [])
        self.assertTrue(result["summary"]["exact_texts_valid"])
        self.assertEqual(
            result["summary"]["query_type_counts"],
            {"compositional": 10, "simple_specification": 10, "single_concept": 10},
        )

    def test_query_catalog_requires_exactly_30_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = self._write_query_catalog(tempdir, lambda payload: payload.update({"queries": payload["queries"][:29], "query_count": 29}))
            result = ExperimentManifestValidator.validate_query_catalog(path)
        self.assertTrue(any("genau 30" in reason for reason in result["blocking_reasons"]))

    def test_query_catalog_blocks_wrong_query_text(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            def mutate(payload: dict[str, object]) -> None:
                payload["queries"][0]["query_text"] = "a photo of portrait"

            path = self._write_query_catalog(tempdir, mutate)
            result = ExperimentManifestValidator.validate_query_catalog(path)
        self.assertTrue(any("query_text" in reason for reason in result["blocking_reasons"]))

    def test_query_catalog_blocks_wrong_language_type_and_relevance_levels(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            def mutate(payload: dict[str, object]) -> None:
                payload["queries"][0]["language"] = "de"
                payload["queries"][10]["query_type"] = "single_concept"
                payload["queries"][20]["is_compositional"] = False
                payload["queries"][1]["relevance_criteria"].pop("2")

            path = self._write_query_catalog(tempdir, mutate)
            result = ExperimentManifestValidator.validate_query_catalog(path)
        reasons = " ".join(result["blocking_reasons"])
        self.assertIn("language", reasons)
        self.assertIn("query_type", reasons)
        self.assertIn("is_compositional", reasons)
        self.assertIn("relevance_criteria", reasons)

    def test_query_catalog_manifest_sha_blocks_later_change(self) -> None:
        original = json.loads(EVALUATION_QUERY_CATALOG_PATH.read_text(encoding="utf-8"))
        manifest_catalog = {
            "path": "query_catalog.evaluation.json",
            "catalog_id": "muse_text_queries_v1",
            "version": "1.0",
            "status": "frozen",
            "count": 30,
            "sha256": canonical_json_sha256(original),
        }
        with tempfile.TemporaryDirectory() as tempdir:
            def mutate(payload: dict[str, object]) -> None:
                payload["queries"][0]["notes"] = "changed after freeze"

            path = self._write_query_catalog(tempdir, mutate)
            manifest_catalog["path"] = path.name
            result = ExperimentManifestValidator.validate_query_catalog(path, manifest_catalog=manifest_catalog, legacy_path_value=path.name)
        self.assertTrue(any("sha256" in reason for reason in result["blocking_reasons"]))

    def test_old_queries_json_is_not_evaluation_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "queries.json"
            path.write_text(json.dumps([{"query_id": "Q001", "query_text": "portrait of a woman"}]), encoding="utf-8")
            result = ExperimentManifestValidator.validate_query_catalog(path)
        self.assertTrue(any("JSON-Objekt" in reason or "queries-Liste" in reason for reason in result["blocking_reasons"]))

    def test_reference_catalog_requires_two_per_group(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "refs.json"
            path.write_text(json.dumps([]), encoding="utf-8")
            result = ExperimentManifestValidator.validate_reference_catalog(path, [])
        self.assertTrue(any("genau 16" in reason for reason in result["blocking_reasons"]))
        self.assertTrue(any("muss genau 2 Bilder enthalten" in reason for reason in result["blocking_reasons"]))

    def test_placeholder_reference_catalog_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "reference_catalog.evaluation.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "catalog_id": "muse_reference_images_v1",
                        "catalog_version": "1.0",
                        "status": "draft",
                        "reference_count": 0,
                        "created_for_experiment": "muse_bachelor_main_v1",
                        "references": [],
                    }
                ),
                encoding="utf-8",
            )
            result = ExperimentManifestValidator.validate_reference_catalog(path, [])
        self.assertTrue(any("status" in reason for reason in result["blocking_reasons"]))
        self.assertTrue(any("genau 16" in reason for reason in result["blocking_reasons"]))

    def test_main_status_is_ready_after_valid_reference_catalog(self) -> None:
        result = ExperimentManifestValidator(
            index_service=IndexService(ModelFactory()),
            bm25_service=BM25BaselineService(),
        ).status()
        self.assertTrue(result["text_to_image_ready"])
        self.assertTrue(result["image_to_image_ready"])
        self.assertTrue(result["full_experiment_ready"])
        self.assertFalse(result["blocked"])
        self.assertTrue(all(model["index_valid"] for model in result["models"]))

    def test_missing_manifest_blocks_main_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            validator = ExperimentManifestValidator(manifest_path=Path(tempdir) / "missing.json")
            result = validator.validate()
        self.assertFalse(result["can_start"])
        self.assertFalse(result["manifest_exists"])


if __name__ == "__main__":
    unittest.main()
