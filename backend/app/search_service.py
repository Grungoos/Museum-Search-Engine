from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from urllib.parse import quote

import numpy as np
import pandas as pd

from .config import CATALOG_TOP_K, QUERIES_PATH, SEARCH_RUNS_DIR, ensure_directories
from .index_service import IndexService
from .model_registry import DEFAULT_MODEL_ID, get_model_config
from .schemas import CatalogQuery, SearchResponse, SearchResult, SearchRunResponse
from .services.model_factory import ModelFactory
from .source_utils import source_info_from_metadata

NORM_TOLERANCE = 1e-3


class SearchService:
    def __init__(self, model_factory: ModelFactory, index_service: IndexService) -> None:
        self.model_factory = model_factory
        self.index_service = index_service

    def search(
        self,
        query: str,
        top_k: int,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        save_run: bool = False,
        query_id: str | None = None,
        query_type: str | None = None,
        text_strategy: str = "template_ensemble",
        source_filters: list[str] | None = None,
    ) -> SearchResponse:
        config = get_model_config(model_id)
        embeddings, records, index_payload = self._load_validated_index(config.model_id)
        candidate_embeddings, candidate_records, normalized_source_filters, source_filter_labels = self._filter_candidates(
            embeddings,
            records,
            source_filters,
        )

        text_prompts = self.model_factory.text_prompts(query, config.model_id, text_strategy)
        text_embedding = self.model_factory.encode_text(query, config.model_id, text_strategy=text_strategy)
        query_embedding = self._validated_query_embedding(text_embedding, candidate_embeddings.shape[1], "Text")
        results = self._rank_records(candidate_embeddings, candidate_records, query_embedding, top_k)

        response = self._build_response(
            query=query,
            query_id=query_id or None,
            query_type=query_type or "free_text",
            search_mode="text_to_image",
            top_k=top_k,
            config_model_id=config.model_id,
            index_payload=index_payload,
            text_strategy=self.model_factory.resolve_text_strategy(text_strategy),
            text_prompts_used=text_prompts,
            source_filters=normalized_source_filters,
            source_filter_labels=source_filter_labels,
            candidate_count_after_filter=len(candidate_records),
            results=results,
        )
        if save_run:
            self.save_search_run(response)
        return response

    def search_by_image(
        self,
        *,
        reference_image_id: str | None,
        reference_filename: str | None,
        top_k: int,
        model_id: str = DEFAULT_MODEL_ID,
        save_run: bool = False,
        query_id: str | None = None,
        query_type: str | None = "image_to_image",
        source_filters: list[str] | None = None,
        exclude_reference_image: bool = True,
    ) -> SearchResponse:
        if not (reference_image_id or reference_filename):
            raise ValueError("Bitte zuerst ein Referenzbild auswählen.")

        config = get_model_config(model_id)
        embeddings, records, index_payload = self._load_validated_index(config.model_id)
        reference_index = self._find_reference_index(records, reference_image_id, reference_filename)
        reference_record = records[reference_index]
        reference_embedding = self._validated_query_embedding(
            embeddings[reference_index],
            embeddings.shape[1],
            "Referenzbild",
        )

        candidate_embeddings, candidate_records, normalized_source_filters, source_filter_labels = self._filter_candidates(
            embeddings,
            records,
            source_filters,
        )
        if exclude_reference_image:
            reference_image_id_value = str(reference_record.get("image_id") or "")
            reference_filename_value = str(reference_record.get("filename") or "")
            keep_indices = [
                index
                for index, record in enumerate(candidate_records)
                if str(record.get("image_id") or "") != reference_image_id_value
                and str(record.get("filename") or "") != reference_filename_value
            ]
            if keep_indices:
                index_array = np.asarray(keep_indices, dtype=np.int64)
                candidate_embeddings = candidate_embeddings[index_array]
                candidate_records = [candidate_records[index] for index in keep_indices]
            else:
                candidate_embeddings = np.empty((0, embeddings.shape[1]), dtype=np.float32)
                candidate_records = []

        if len(candidate_records) == 0:
            raise ValueError("Für die ausgewählten Datenquellen sind keine indexierten Bilder vorhanden.")

        reference_filename_value = str(reference_record.get("filename") or "")
        reference_image_id_value = str(reference_record.get("image_id") or "")
        encoded_reference = quote(reference_filename_value, safe="/")
        results = self._rank_records(candidate_embeddings, candidate_records, reference_embedding, top_k)

        response = self._build_response(
            query=f"image_to_image:{reference_image_id_value or reference_filename_value}",
            query_id=query_id or (f"imgref_{reference_image_id_value}" if reference_image_id_value else None),
            query_type=query_type or "image_to_image",
            search_mode="image_to_image",
            top_k=top_k,
            config_model_id=config.model_id,
            index_payload=index_payload,
            text_strategy="image_reference",
            text_prompts_used=[],
            source_filters=normalized_source_filters,
            source_filter_labels=source_filter_labels,
            candidate_count_after_filter=len(candidate_records),
            results=results,
            reference_image_id=reference_image_id_value or None,
            reference_filename=reference_filename_value or None,
            reference_image_url=f"/api/images/{encoded_reference}" if reference_filename_value else None,
            reference_preview_url=f"/api/previews/{encoded_reference}" if reference_filename_value else None,
            reference_metadata=dict(reference_record.get("metadata", {})),
        )
        if save_run:
            self.save_search_run(response)
        return response

    def save_search_run(self, response: SearchResponse) -> SearchResponse:
        ensure_directories()
        json_path = SEARCH_RUNS_DIR / f"search_run_{response.run_id}.json"
        csv_path = SEARCH_RUNS_DIR / f"search_run_{response.run_id}.csv"
        payload = self._run_payload(response)

        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(self._run_rows(response)).to_csv(csv_path, index=False, encoding="utf-8")

        response.saved = True
        response.json_path = str(json_path)
        response.csv_path = str(csv_path)
        return response

    @staticmethod
    def load_queries() -> list[CatalogQuery]:
        if not QUERIES_PATH.exists():
            return []
        payload = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
        return [CatalogQuery(**item) for item in payload]

    def run_catalog(self, model_id: str = DEFAULT_MODEL_ID) -> SearchRunResponse:
        ensure_directories()
        config = get_model_config(model_id)
        queries = self.load_queries()
        created_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        responses: list[SearchResponse] = []
        rows: list[dict[str, object]] = []

        for query in queries:
            response = self.search(
                query.query_text,
                CATALOG_TOP_K,
                model_id=config.model_id,
                save_run=True,
                query_id=query.query_id,
                query_type=query.query_type,
                text_strategy="template_ensemble",
            )
            responses.append(response)
            rows.extend(self._run_rows(response))

        run_payload = {
            "created_at": created_at,
            "top_k": CATALOG_TOP_K,
            "model_id": config.model_id,
            "model_family": config.model_family,
            "model_display_name": config.display_name,
            "provider": config.provider,
            "hf_model_id": config.hf_model_id,
            "retrieval_method": "vlm_embedding",
            "retrieval_method_label": "VLM-Embedding-Suche",
            "score_type": "cosine_similarity",
            "baseline_id": None,
            "baseline_version": None,
            "run_ids": [response.run_id for response in responses],
            "runs": [self._run_payload(response) for response in responses],
        }

        json_path = SEARCH_RUNS_DIR / f"catalog_run_{config.model_id}_{created_at}.json"
        csv_path = SEARCH_RUNS_DIR / f"catalog_run_{config.model_id}_{created_at}.csv"
        json_path.write_text(json.dumps(run_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")

        return SearchRunResponse(
            status="saved",
            query_count=len(queries),
            result_count=len(rows),
            model_id=config.model_id,
            model_family=config.model_family,
            model_display_name=config.display_name,
            provider=config.provider,
            hf_model_id=config.hf_model_id,
            retrieval_method="vlm_embedding",
            retrieval_method_label="VLM-Embedding-Suche",
            score_type="cosine_similarity",
            baseline_id=None,
            baseline_version=None,
            run_ids=[response.run_id for response in responses],
            json_path=str(json_path),
            csv_path=str(csv_path),
        )

    def _load_validated_index(
        self,
        model_id: str,
    ) -> tuple[np.ndarray, list[dict[str, object]], dict[str, object]]:
        embeddings, records, index_payload = self.index_service.load_index(model_id)
        return self._validated_image_embeddings(embeddings, records, index_payload), records, index_payload

    def _filter_candidates(
        self,
        embeddings: np.ndarray,
        records: list[dict[str, object]],
        source_filters: list[str] | None,
    ) -> tuple[np.ndarray, list[dict[str, object]], list[str], list[str]]:
        normalized_source_filters = self._normalize_source_filters(source_filters)
        if not normalized_source_filters:
            return embeddings, records, [], []

        allowed_sources = set(normalized_source_filters)
        filtered_indices: list[int] = []
        labels_by_key: dict[str, str] = {}
        for index, record in enumerate(records):
            source_key, source_label = source_info_from_metadata(
                dict(record.get("metadata", {})),
                str(record.get("filename") or ""),
            )
            labels_by_key[source_key] = source_label
            if source_key in allowed_sources:
                filtered_indices.append(index)

        source_filter_labels = [
            labels_by_key.get(source_key, source_key)
            for source_key in normalized_source_filters
        ]
        if not filtered_indices:
            raise ValueError("Für die ausgewählten Datenquellen sind keine indexierten Bilder vorhanden.")

        index_array = np.asarray(filtered_indices, dtype=np.int64)
        return (
            embeddings[index_array],
            [records[index] for index in filtered_indices],
            normalized_source_filters,
            source_filter_labels,
        )

    def _rank_records(
        self,
        embeddings: np.ndarray,
        records: list[dict[str, object]],
        query_embedding: np.ndarray,
        top_k: int,
    ) -> list[SearchResult]:
        if len(records) == 0 or embeddings.shape[0] == 0:
            raise ValueError("Für die Suche sind keine indexierten Bilder vorhanden.")

        scores = embeddings @ query_embedding
        if not np.all(np.isfinite(scores)):
            raise ValueError("Search produced invalid scores. Please rebuild the index.")

        actual_top_k = min(top_k, len(records))
        top_indices = np.argsort(-scores)[:actual_top_k]

        results: list[SearchResult] = []
        for rank, idx in enumerate(top_indices, start=1):
            record = records[int(idx)]
            filename = str(record["filename"])
            encoded_filename = quote(filename, safe="/")
            results.append(
                SearchResult(
                    rank=rank,
                    image_id=str(record["image_id"]),
                    filename=filename,
                    score=round(float(scores[int(idx)]), 4),
                    image_url=f"/api/images/{encoded_filename}",
                    preview_url=f"/api/previews/{encoded_filename}",
                    metadata=dict(record.get("metadata", {})),
                )
            )
        return results

    def _build_response(
        self,
        *,
        query: str,
        query_id: str | None,
        query_type: str,
        search_mode: str,
        top_k: int,
        config_model_id: str,
        index_payload: dict[str, object],
        text_strategy: str,
        text_prompts_used: list[str],
        source_filters: list[str],
        source_filter_labels: list[str],
        candidate_count_after_filter: int,
        results: list[SearchResult],
        reference_image_id: str | None = None,
        reference_filename: str | None = None,
        reference_image_url: str | None = None,
        reference_preview_url: str | None = None,
        reference_metadata: dict[str, object] | None = None,
    ) -> SearchResponse:
        config = get_model_config(config_model_id)
        return SearchResponse(
            run_id=str(uuid.uuid4()),
            created_at=datetime.now(timezone.utc).isoformat(),
            query=query,
            query_id=query_id,
            query_type=query_type,
            search_mode=search_mode,
            reference_image_id=reference_image_id,
            reference_filename=reference_filename,
            reference_image_url=reference_image_url,
            reference_preview_url=reference_preview_url,
            reference_metadata=dict(reference_metadata or {}),
            top_k=top_k,
            model_id=str(index_payload.get("model_id") or config.model_id),
            model_name=str(index_payload.get("display_name") or config.display_name),
            model_display_name=str(index_payload.get("display_name") or config.display_name),
            model_family=str(index_payload.get("model_family") or config.model_family),
            provider=str(index_payload.get("provider") or config.provider),
            hf_model_id=index_payload.get("hf_model_id") or config.hf_model_id,
            embedding_dim=index_payload.get("embedding_dim"),
            text_strategy=text_strategy,
            text_prompts_used=text_prompts_used,
            prompts_used=text_prompts_used,
            device=str(index_payload.get("device") or self.model_factory.device),
            index_created_at=index_payload.get("created_at"),
            index_image_count=int(index_payload.get("image_count") or 0),
            index_schema_version=index_payload.get("index_schema_version"),
            model_config_sha256=index_payload.get("model_config_sha256"),
            corpus_fingerprint=index_payload.get("corpus_fingerprint"),
            metadata_sha256=index_payload.get("metadata_sha256"),
            image_manifest_sha256=index_payload.get("image_manifest_sha256"),
            ordered_image_ids_sha256=index_payload.get("ordered_image_ids_sha256"),
            exact_model_id=str(index_payload.get("model_id") or config.model_id),
            resolved_checkpoint=str(index_payload.get("hf_model_id") or index_payload.get("pretrained") or config.pretrained),
            source_filters=source_filters,
            source_filter_labels=source_filter_labels,
            candidate_count_after_filter=candidate_count_after_filter,
            retrieval_method="vlm_embedding",
            retrieval_method_label="VLM-Embedding-Suche",
            score_type="cosine_similarity",
            baseline_id=None,
            baseline_version=None,
            retrieval_parameters={},
            results=results,
        )

    @staticmethod
    def _run_payload(response: SearchResponse) -> dict[str, object]:
        return {
            "run_id": response.run_id,
            "created_at": response.created_at,
            "query": response.query,
            "query_id": response.query_id,
            "query_type": response.query_type,
            "search_mode": response.search_mode,
            "reference_image_id": response.reference_image_id,
            "reference_filename": response.reference_filename,
            "reference_image_url": response.reference_image_url,
            "reference_preview_url": response.reference_preview_url,
            "reference_metadata": response.reference_metadata,
            "top_k": response.top_k,
            "model_id": response.model_id,
            "model_family": response.model_family,
            "model_name": response.model_name,
            "model_display_name": response.model_display_name,
            "provider": response.provider,
            "hf_model_id": response.hf_model_id,
            "embedding_dim": response.embedding_dim,
            "text_strategy": response.text_strategy,
            "text_prompts_used": response.text_prompts_used,
            "prompts_used": response.prompts_used,
            "device": response.device,
            "index_created_at": response.index_created_at,
            "index_image_count": response.index_image_count,
            "index_schema_version": response.index_schema_version,
            "model_config_sha256": response.model_config_sha256,
            "corpus_fingerprint": response.corpus_fingerprint,
            "metadata_sha256": response.metadata_sha256,
            "image_manifest_sha256": response.image_manifest_sha256,
            "ordered_image_ids_sha256": response.ordered_image_ids_sha256,
            "experiment_id": response.experiment_id,
            "manifest_digest": response.manifest_digest,
            "evaluation_mode": response.evaluation_mode,
            "exact_model_id": response.exact_model_id,
            "resolved_checkpoint": response.resolved_checkpoint,
            "source_filters": response.source_filters,
            "source_filter_labels": response.source_filter_labels,
            "candidate_count_after_filter": response.candidate_count_after_filter,
            "retrieval_method": response.retrieval_method,
            "retrieval_method_label": response.retrieval_method_label,
            "score_type": response.score_type,
            "baseline_id": response.baseline_id,
            "baseline_version": response.baseline_version,
            "retrieval_parameters": response.retrieval_parameters,
            "results": [
                {
                    "rank": result.rank,
                    "image_id": result.image_id,
                    "filename": result.filename,
                    "score": result.score,
                    "metadata": result.metadata,
                }
                for result in response.results
            ],
        }

    @staticmethod
    def _run_rows(response: SearchResponse) -> list[dict[str, object]]:
        return [
            {
                "run_id": response.run_id,
                "created_at": response.created_at,
                "query": response.query,
                "query_id": response.query_id or "",
                "query_type": response.query_type,
                "search_mode": response.search_mode,
                "reference_image_id": response.reference_image_id or "",
                "reference_filename": response.reference_filename or "",
                "reference_image_url": response.reference_image_url or "",
                "reference_preview_url": response.reference_preview_url or "",
                "top_k": response.top_k,
                "model_id": response.model_id,
                "model_family": response.model_family,
                "model_name": response.model_name,
                "model_display_name": response.model_display_name,
                "provider": response.provider,
                "hf_model_id": response.hf_model_id or "",
                "embedding_dim": response.embedding_dim or "",
                "text_strategy": response.text_strategy,
                "text_prompts_used": " | ".join(response.text_prompts_used),
                "prompts_used": " | ".join(response.prompts_used),
                "device": response.device,
                "index_created_at": response.index_created_at or "",
                "index_image_count": response.index_image_count,
                "index_schema_version": response.index_schema_version or "",
                "model_config_sha256": response.model_config_sha256 or "",
                "corpus_fingerprint": response.corpus_fingerprint or "",
                "metadata_sha256": response.metadata_sha256 or "",
                "image_manifest_sha256": response.image_manifest_sha256 or "",
                "ordered_image_ids_sha256": response.ordered_image_ids_sha256 or "",
                "experiment_id": response.experiment_id or "",
                "manifest_digest": response.manifest_digest or "",
                "evaluation_mode": response.evaluation_mode or "",
                "exact_model_id": response.exact_model_id or "",
                "resolved_checkpoint": response.resolved_checkpoint or "",
                "source_filters": " | ".join(response.source_filters),
                "source_filter_labels": " | ".join(response.source_filter_labels),
                "candidate_count_after_filter": response.candidate_count_after_filter,
                "retrieval_method": response.retrieval_method,
                "retrieval_method_label": response.retrieval_method_label,
                "score_type": response.score_type,
                "baseline_id": response.baseline_id or "",
                "baseline_version": response.baseline_version or "",
                "rank": result.rank,
                "image_id": result.image_id,
                "filename": result.filename,
                "score": result.score,
            }
            for result in response.results
        ]

    @staticmethod
    def _validated_image_embeddings(
        embeddings: np.ndarray,
        records: list[dict[str, object]],
        index_payload: dict[str, object],
    ) -> np.ndarray:
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("Image embedding matrix is invalid. Please rebuild the index.")
        if len(records) == 0 or matrix.size == 0:
            raise ValueError("The selected index is empty. Please rebuild the index.")
        if matrix.shape[0] != len(records):
            raise ValueError("Index metadata and image embeddings differ in length. Please rebuild the index.")
        embedding_dim = int(index_payload.get("embedding_dim") or 0)
        if embedding_dim <= 0 or matrix.shape[1] != embedding_dim:
            raise ValueError("Index embedding dimension is invalid. Please rebuild the index.")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Index contains NaN or Inf values. Please rebuild the index.")

        norms = np.linalg.norm(matrix, axis=1)
        if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
            raise ValueError("Index contains embeddings with invalid norms. Please rebuild the index.")
        if not np.allclose(norms, 1.0, atol=NORM_TOLERANCE, rtol=NORM_TOLERANCE):
            matrix = (matrix / norms[:, None]).astype(np.float32)
        return matrix

    @staticmethod
    def _validated_query_embedding(query_embedding: np.ndarray, expected_dim: int, label: str) -> np.ndarray:
        vector = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if vector.ndim != 1 or vector.shape[0] != expected_dim:
            raise ValueError(
                f"{label} embedding dimension does not match the image index. "
                "Please rebuild the index for the selected model."
            )
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{label} embedding contains NaN or Inf values.")
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError(f"{label} embedding has an invalid norm.")
        if not np.isclose(norm, 1.0, atol=NORM_TOLERANCE, rtol=NORM_TOLERANCE):
            vector = (vector / norm).astype(np.float32)
        return vector

    @staticmethod
    def _find_reference_index(
        records: list[dict[str, object]],
        reference_image_id: str | None,
        reference_filename: str | None,
    ) -> int:
        if reference_image_id:
            target = reference_image_id.strip()
            for index, record in enumerate(records):
                if str(record.get("image_id") or "") == target:
                    return index
        if reference_filename:
            target = reference_filename.replace("\\", "/").strip()
            for index, record in enumerate(records):
                filename = str(record.get("filename") or "")
                if filename == target or filename.replace("\\", "/") == target:
                    return index
        raise ValueError("Referenzbild ist im ausgewählten Modellindex nicht vorhanden. Bitte Index prüfen oder neu berechnen.")

    @staticmethod
    def _normalize_source_filters(source_filters: list[str] | None) -> list[str]:
        if not source_filters:
            return []
        normalized: list[str] = []
        seen: set[str] = set()
        for value in source_filters:
            source_key = str(value or "").strip()
            if not source_key or source_key in seen:
                continue
            normalized.append(source_key)
            seen.add(source_key)
        return normalized
