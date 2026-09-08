from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from app.bm25_baseline_service import BM25BaselineService, build_document_text, normalize_and_tokenize
from app.config import (
    BM25_BASELINE_ID,
    BM25_COMPAT_MODEL_ID,
    BM25_EXCLUDED_FIELDS,
    BM25_RETRIEVAL_METHOD,
    BM25_SCORE_TYPE,
    BM25_SEARCH_FIELDS,
    IMAGES_DIR,
    METADATA_PATH,
)


def base_row(image_id: str, filename: str, **overrides: str) -> dict[str, str]:
    row = {
        "image_id": image_id,
        "filename": filename,
        "source": overrides.pop("source", "The Met"),
        "institution": "Test Museum",
        "license": "CC0",
        "license_url": "",
        "rights_statement": "",
        "object_id": image_id,
        "title": "",
        "artist": "",
        "object_date": "",
        "date_begin": "",
        "date_end": "",
        "epoch_bucket": "unknown_date",
        "department": "",
        "object_name": "",
        "classification": "",
        "medium": "",
        "culture": "",
        "period": "",
        "description": "",
        "tags": "",
        "primary_image_type": "person_figure",
        "object_url": "",
        "image_url": "",
        "thumbnail_url": "",
        "download_query": "leak_query",
        "download_source": overrides.pop("download_source", "met"),
        "corpus_version": "test_corpus",
        "sampling_cell": "leak_cell",
        "is_modern_candidate": "true",
        "is_abstract_candidate": "true",
        "local_path": "leak_path",
    }
    row.update({key: str(value) for key, value in overrides.items()})
    return row


class TempCorpus:
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.images_dir = self.root / "images"
        self.images_dir.mkdir()
        self.metadata_path = self.root / "metadata.csv"
        for row in rows:
            image_path = self.images_dir / row["filename"]
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(b"test-image")
        pd.DataFrame(rows).to_csv(self.metadata_path, index=False, encoding="utf-8")
        self.index_path = self.root / "bm25_index.json"

    def service(self) -> BM25BaselineService:
        return BM25BaselineService(
            metadata_path=self.metadata_path,
            images_dir=self.images_dir,
            index_path=self.index_path,
            expected_document_count=None,
        )

    def cleanup(self) -> None:
        self.tmp.cleanup()


class BM25TokenizerTests(unittest.TestCase):
    def test_unicode_normalization_and_casefold(self) -> None:
        self.assertEqual(normalize_and_tokenize("Straße CAFÉ"), ["strasse", "café"])

    def test_same_tokenizer_for_query_and_document(self) -> None:
        text = "Portrait of a Woman"
        self.assertEqual(normalize_and_tokenize(text), normalize_and_tokenize(text))

    def test_separators_are_word_boundaries(self) -> None:
        self.assertEqual(normalize_and_tokenize("gold-silver/blue_green"), ["gold", "silver", "blue", "green"])

    def test_html_tags_are_removed(self) -> None:
        self.assertEqual(normalize_and_tokenize("<b>Portrait</b> &amp; Figure"), ["portrait", "figure"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(normalize_and_tokenize(None), [])
        self.assertEqual(normalize_and_tokenize(""), [])

    def test_excluded_fields_are_not_in_document_text(self) -> None:
        row = base_row(
            "1",
            "a.jpg",
            title="Visible Title",
            **{field: f"LEAK_{field}" for field in BM25_EXCLUDED_FIELDS if field not in {"image_id", "filename"}},
        )
        text = build_document_text(row)
        self.assertIn("Visible Title", text)
        for field in BM25_EXCLUDED_FIELDS:
            self.assertNotIn(f"LEAK_{field}", text)

    def test_allowed_field_order_is_stable(self) -> None:
        row = base_row("1", "a.jpg", **{field: f"value_{index}" for index, field in enumerate(BM25_SEARCH_FIELDS)})
        self.assertEqual(build_document_text(row), " ".join(f"value_{index}" for index, _ in enumerate(BM25_SEARCH_FIELDS)))


class BM25ServiceTests(unittest.TestCase):
    def make_corpus(self, rows: list[dict[str, str]]) -> TempCorpus:
        corpus = TempCorpus(rows)
        self.addCleanup(corpus.cleanup)
        return corpus

    def test_ranking_synthetic_example(self) -> None:
        corpus = self.make_corpus(
            [
                base_row("1", "b.jpg", title="quiet bowl"),
                base_row("2", "a.jpg", title="mountain landscape river"),
                base_row("3", "c.jpg", title="portrait figure"),
            ]
        )
        service = corpus.service()
        service.build_index(force_rebuild=True)
        response = service.search(query="mountain river", top_k=3)
        self.assertEqual(response.results[0].image_id, "2")

    def test_tie_sorting_by_filename_and_image_id(self) -> None:
        corpus = self.make_corpus(
            [
                base_row("2", "b.jpg", title="same"),
                base_row("1", "a.jpg", title="same"),
            ]
        )
        service = corpus.service()
        service.build_index(force_rebuild=True)
        response = service.search(query="missingtoken", top_k=2)
        self.assertEqual([result.filename for result in response.results], ["a.jpg", "b.jpg"])

    def test_all_zero_scores_are_deterministic(self) -> None:
        corpus = self.make_corpus(
            [
                base_row("2", "b.jpg", title="same"),
                base_row("1", "a.jpg", title="same"),
            ]
        )
        service = corpus.service()
        service.build_index(force_rebuild=True)
        first = service.search(query="missingtoken", top_k=2)
        second = service.search(query="missingtoken", top_k=2)
        self.assertTrue(first.retrieval_parameters["all_scores_zero"])
        self.assertEqual(
            [(result.image_id, result.score) for result in first.results],
            [(result.image_id, result.score) for result in second.results],
        )

    def test_source_filter_does_not_rebuild_index(self) -> None:
        corpus = self.make_corpus(
            [
                base_row("1", "a.jpg", title="portrait woman", download_source="met"),
                base_row("2", "b.jpg", title="portrait woman", source="Cleveland Museum of Art", download_source="cleveland"),
            ]
        )
        service = corpus.service()
        service.build_index(force_rebuild=True)
        all_response = service.search(query="portrait", top_k=2)
        filtered = service.search(query="portrait", top_k=2, source_filters=["cleveland"])
        cleveland_all_score = next(result.score for result in all_response.results if result.image_id == "2")
        self.assertEqual(filtered.results[0].image_id, "2")
        self.assertEqual(filtered.results[0].score, cleveland_all_score)

    def test_duplicate_image_id_detected(self) -> None:
        corpus = self.make_corpus([base_row("1", "a.jpg"), base_row("1", "b.jpg")])
        with self.assertRaisesRegex(ValueError, "Doppelte image_id"):
            corpus.service().build_index(force_rebuild=True)

    def test_duplicate_filename_detected(self) -> None:
        rows = [base_row("1", "a.jpg"), base_row("2", "a.jpg")]
        corpus = self.make_corpus(rows)
        with self.assertRaisesRegex(ValueError, "Doppelte filename"):
            corpus.service().build_index(force_rebuild=True)

    def test_missing_image_detected(self) -> None:
        corpus = self.make_corpus([base_row("1", "a.jpg")])
        (corpus.images_dir / "a.jpg").unlink()
        with self.assertRaisesRegex(ValueError, "fehlende Bilddateien"):
            corpus.service().build_index(force_rebuild=True)

    def test_fingerprint_stable_for_identical_data(self) -> None:
        rows = [base_row("1", "a.jpg", title="Portrait")]
        first = self.make_corpus(rows).service()._prepare_records()[2]
        second = self.make_corpus(rows).service()._prepare_records()[2]
        self.assertEqual(first, second)

    def test_fingerprint_changes_for_allowed_field_change(self) -> None:
        first = self.make_corpus([base_row("1", "a.jpg", title="Portrait")]).service()._prepare_records()[2]
        second = self.make_corpus([base_row("1", "a.jpg", title="Landscape")]).service()._prepare_records()[2]
        self.assertNotEqual(first, second)

    def test_excluded_field_change_does_not_change_document_text(self) -> None:
        first = build_document_text(base_row("1", "a.jpg", title="Portrait", download_query="portrait"))
        second = build_document_text(base_row("1", "a.jpg", title="Portrait", download_query="landscape"))
        self.assertEqual(first, second)

    def test_response_contains_baseline_fields(self) -> None:
        corpus = self.make_corpus([base_row("1", "a.jpg", title="Portrait")])
        service = corpus.service()
        service.build_index(force_rebuild=True)
        response = service.search(query="portrait", top_k=1)
        self.assertEqual(response.retrieval_method, BM25_RETRIEVAL_METHOD)
        self.assertEqual(response.score_type, BM25_SCORE_TYPE)
        self.assertEqual(response.baseline_id, BM25_BASELINE_ID)

    def test_baseline_never_uses_vlm_model_id(self) -> None:
        corpus = self.make_corpus([base_row("1", "a.jpg", title="Portrait")])
        service = corpus.service()
        service.build_index(force_rebuild=True)
        response = service.search(query="portrait", top_k=1)
        self.assertEqual(response.model_id, BM25_COMPAT_MODEL_ID)
        self.assertNotIn("clip", response.model_family)
        self.assertEqual(response.model_family, "baseline")

    def test_identical_search_runs_have_same_order_and_scores(self) -> None:
        corpus = self.make_corpus(
            [
                base_row("1", "a.jpg", title="portrait woman"),
                base_row("2", "b.jpg", title="portrait man"),
                base_row("3", "c.jpg", title="landscape"),
            ]
        )
        service = corpus.service()
        service.build_index(force_rebuild=True)
        first = service.search(query="portrait", top_k=3)
        second = service.search(query="portrait", top_k=3)
        self.assertEqual(
            [(result.image_id, result.score) for result in first.results],
            [(result.image_id, result.score) for result in second.results],
        )


class BM25RealCorpusSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not METADATA_PATH.exists() or not IMAGES_DIR.exists():
            raise unittest.SkipTest("Real MUSE corpus is not available.")
        cls.service = BM25BaselineService()
        if not cls.service.status().exists or cls.service.status().invalid:
            raise unittest.SkipTest("Real BM25 index is not available or invalid.")

    def test_real_index_has_expected_size_and_sources(self) -> None:
        status = self.service.status()
        self.assertTrue(status.exists)
        self.assertEqual(status.document_count, 2000)
        self.assertEqual(status.source_distribution.get("met"), 1000)
        self.assertEqual(status.source_distribution.get("cleveland"), 1000)

    def test_real_queries_return_ten_unique_results(self) -> None:
        for query in ["portrait of a woman", "abstract geometric composition"]:
            response = self.service.search(query=query, top_k=10)
            keys = {(result.image_id, result.filename) for result in response.results}
            self.assertEqual(len(response.results), 10)
            self.assertEqual(len(keys), 10)

    def test_real_source_filters(self) -> None:
        for source in ["cleveland", "met"]:
            response = self.service.search(query="portrait of a woman", top_k=10, source_filters=[source])
            self.assertEqual(len(response.results), 10)
            for result in response.results:
                self.assertEqual(str(result.metadata.get("download_source")), source)

    def test_real_query_is_reproducible(self) -> None:
        first = self.service.search(query="portrait of a woman", top_k=10)
        second = self.service.search(query="portrait of a woman", top_k=10)
        self.assertEqual(
            [(result.image_id, result.score) for result in first.results],
            [(result.image_id, result.score) for result in second.results],
        )


if __name__ == "__main__":
    unittest.main()
