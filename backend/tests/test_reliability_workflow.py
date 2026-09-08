from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.experiment_store import ExperimentStore


class ReliabilityWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.store = ExperimentStore(Path(self.tempdir.name) / "evaluation.sqlite3")
        self.experiment_id = "exp_reliability"
        self.store.upsert_experiment({"experiment_id": self.experiment_id, "title": "Test", "evaluation": {}})

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _task(self, task_id: str, *, query_type: str = "single_concept") -> None:
        self.store.add_task(self.experiment_id, {
            "task_id": task_id, "search_mode": "text_to_image", "query_id": task_id,
            "query_text": "portrait", "query_type": query_type, "information_need": "need",
            "relevance_criteria": {"0": "no", "1": "weak", "2": "yes", "3": "good"},
        })

    def _run(self, task_id: str, images: list[str]) -> None:
        self.store.add_run_results(
            experiment_id=self.experiment_id, task_id=task_id, run_id=f"run_{task_id}",
            retrieval_method="vlm_embedding", model_id="model", model_family="clip", model_display_name="Model",
            search_mode="text_to_image",
            results=[{"image_id": image, "filename": f"{image}.jpg", "rank": rank, "score": 1 / rank, "metadata": {}}
                     for rank, image in enumerate(images, start=1)],
        )

    def test_perfect_agreement_with_variation_is_one(self) -> None:
        result = self.store.weighted_cohen_kappa([(0, 0), (1, 1), (2, 2), (3, 3)], "linear")
        self.assertEqual(result["status"], "defined")
        self.assertEqual(result["kappa"], 1.0)

    def test_linear_weights_and_descriptive_agreement(self) -> None:
        one_step = self.store.weighted_cohen_kappa([(3, 2), (2, 1), (1, 0)], "linear")
        three_steps = self.store.weighted_cohen_kappa([(3, 0), (2, 1), (1, 0)], "linear")
        self.assertEqual(one_step["within_one_category_rate"], 1.0)
        self.assertEqual(one_step["observed_weighted_disagreement"], 1 / 3)
        self.assertEqual(three_steps["observed_weighted_disagreement"], 5 / 9)
        self.assertEqual(one_step["absolute_difference_counts"], {"0": 0, "1": 3, "2": 0, "3": 0})

    def test_linear_and_quadratic_are_distinct_and_invalid_values_fail(self) -> None:
        pairs = [(0, 1), (1, 3), (2, 2), (3, 0), (3, 3)]
        linear = self.store.weighted_cohen_kappa(pairs, "linear")
        quadratic = self.store.weighted_cohen_kappa(pairs, "quadratic")
        self.assertNotEqual(linear["kappa"], quadratic["kappa"])
        with self.assertRaisesRegex(ValueError, "0 bis 3"):
            self.store.weighted_cohen_kappa([(0, 4)], "linear")

    def test_undefined_kappa_cases(self) -> None:
        empty = self.store.weighted_cohen_kappa([], "linear")
        constant = self.store.weighted_cohen_kappa([(2, 2), (2, 2)], "linear")
        self.assertIsNone(empty["kappa"])
        self.assertEqual(empty["reason"], "no_common_judgments")
        self.assertIsNone(constant["kappa"])
        self.assertEqual(constant["reason"], "zero_expected_disagreement")

    def test_confusion_matrix_is_primary_rows_secondary_columns(self) -> None:
        result = self.store.weighted_cohen_kappa([(0, 3), (2, 1), (2, 1)], "linear")
        self.assertEqual(result["confusion_matrix"][0][3], 1)
        self.assertEqual(result["confusion_matrix"][2][1], 2)
        self.assertEqual(result["exact_agreement_count"], 0)
        self.assertEqual(result["within_one_category_count"], 2)

    def test_stratified_bootstrap_is_reproducible(self) -> None:
        pairs = {"task_a": [(0, 0), (1, 2), (2, 2)], "task_b": [(3, 3), (2, 1), (1, 1)]}
        first, _ = self.store._bootstrap_ci(pairs, repetitions=300, seed=42, confidence_level=0.95)
        second, _ = self.store._bootstrap_ci(pairs, repetitions=300, seed=42, confidence_level=0.95)
        self.assertEqual(first, second)
        self.assertLessEqual(first["ci_lower"], first["ci_upper"])

    def test_secondary_sample_is_stratified_and_idempotent(self) -> None:
        self._task("task_a")
        self._task("task_b")
        self._run("task_a", ["a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10"])
        self._run("task_b", ["b1", "b2", "b3", "b4"])
        digest = self.store.freeze_pool(experiment_id=self.experiment_id, manifest_digest="manifest")
        primary = self.store.create_primary_assignments(experiment_id=self.experiment_id, rater_id="primary", manifest_digest="manifest")
        secondary = self.store.create_secondary_sample_assignments(experiment_id=self.experiment_id, rater_id="secondary", manifest_digest="manifest")
        repeated = self.store.create_secondary_sample_assignments(experiment_id=self.experiment_id, rater_id="secondary", manifest_digest="manifest")
        self.assertEqual(primary["assignment_count"], 14)
        self.assertEqual(secondary["assignment_count"], 4)
        self.assertTrue(repeated["idempotent"])
        self.assertEqual(secondary["sample_summary"]["by_task_id"], {"task_a": 3, "task_b": 1})
        self.assertEqual(self.store.assert_pool_unchanged(self.experiment_id), digest)

    def test_blind_queue_has_no_sensitive_identifiers_or_direct_paths(self) -> None:
        self._task("task_a")
        self._run("task_a", ["met_secret", "cleveland_secret"])
        self.store.freeze_pool(experiment_id=self.experiment_id, manifest_digest="manifest")
        self.store.create_primary_assignments(experiment_id=self.experiment_id, rater_id="primary", manifest_digest="manifest")
        queue = self.store.blinded_queue(experiment_id=self.experiment_id, rater_id="primary")
        self.assertEqual(len(queue), 2)
        forbidden = {"image_id", "filename", "source_key", "model_id", "model_family", "retrieval_method", "rank", "score", "run_id", "task_id"}
        for item in queue:
            self.assertFalse(forbidden & set(item))
            self.assertNotIn("met_", item["opaque_preview_url"])
            self.assertNotIn("cleveland_", item["opaque_preview_url"])
            self.assertNotIn(".jpg", item["opaque_preview_url"])

    def test_assignment_ownership_and_primary_only_metrics(self) -> None:
        self._task("task_a")
        self._run("task_a", [f"img_{index}" for index in range(1, 11)])
        self.store.freeze_pool(experiment_id=self.experiment_id, manifest_digest="manifest")
        self.store.create_primary_assignments(experiment_id=self.experiment_id, rater_id="primary", manifest_digest="manifest")
        self.store.create_secondary_sample_assignments(experiment_id=self.experiment_id, rater_id="secondary", manifest_digest="manifest")
        primary_queue = self.store.blinded_queue(experiment_id=self.experiment_id, rater_id="primary")
        with self.assertRaisesRegex(ValueError, "gehört nicht"):
            self.store.save_judgment_for_assignment(experiment_id=self.experiment_id, assignment_id=primary_queue[0]["assignment_id"], rater_id="secondary", relevance=3)
        for item in primary_queue:
            self.store.save_judgment_for_assignment(experiment_id=self.experiment_id, assignment_id=item["assignment_id"], rater_id="primary", relevance=2)
        before = self.store.retrieval_metrics(experiment_id=self.experiment_id, primary_rater_id="primary")["pooled_metrics"][0]["average_relevance_at_10"]
        secondary_queue = self.store.blinded_queue(experiment_id=self.experiment_id, rater_id="secondary")
        for item in secondary_queue:
            self.store.save_judgment_for_assignment(experiment_id=self.experiment_id, assignment_id=item["assignment_id"], rater_id="secondary", relevance=0)
        after = self.store.retrieval_metrics(experiment_id=self.experiment_id, primary_rater_id="primary")["pooled_metrics"][0]["average_relevance_at_10"]
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
