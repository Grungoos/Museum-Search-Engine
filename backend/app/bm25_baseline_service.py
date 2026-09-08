from __future__ import annotations

import html
import json
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
from rank_bm25 import BM25Okapi

from .corpus_fingerprint import compute_dataset_fingerprint
from .config import (
    BM25_B,
    BM25_BASELINE_ID,
    BM25_BASELINE_VERSION,
    BM25_COMPAT_MODEL_ID,
    BM25_DISPLAY_NAME,
    BM25_EPSILON,
    BM25_EXCLUDED_FIELDS,
    BM25_EXPECTED_DOCUMENT_COUNT,
    BM25_INDEX_PATH,
    BM25_K1,
    BM25_MODEL_FAMILY,
    BM25_PROVIDER,
    BM25_RETRIEVAL_METHOD,
    BM25_RETRIEVAL_METHOD_LABEL,
    BM25_SCORE_TYPE,
    BM25_SEARCH_FIELDS,
    BM25_TOKENIZER_VERSION,
    CATALOG_TOP_K,
    IMAGES_DIR,
    METADATA_PATH,
    QUERIES_PATH,
    SEARCH_RUNS_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    ensure_directories,
)
from .schemas import (
    BM25IndexBuildResponse,
    BM25IndexStatusResponse,
    CatalogQuery,
    SearchResponse,
    SearchResult,
    SearchRunResponse,
)
from .source_utils import source_info_from_metadata

_TAG_RE = re.compile(r"<[^>]+>")
_SEPARATOR_RE = re.compile(r"[_\-/\\‐‑‒–—―|]+")
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_and_tokenize(text: str | None) -> list[str]:
    normalized = html.unescape("" if text is None else str(text))
    normalized = _TAG_RE.sub(" ", normalized)
    normalized = __import__("unicodedata").normalize("NFKC", normalized)
    normalized = _SEPARATOR_RE.sub(" ", normalized)
    normalized = normalized.casefold()
    return [token for token in _TOKEN_RE.findall(normalized) if token]


def build_document_text(metadata: dict[str, Any]) -> str:
    values: list[str] = []
    for field in BM25_SEARCH_FIELDS:
        value = metadata.get(field)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            values.append(text)
    return " ".join(values)


class BM25BaselineService:
    def __init__(
        self,
        *,
        metadata_path: Path = METADATA_PATH,
        images_dir: Path = IMAGES_DIR,
        index_path: Path = BM25_INDEX_PATH,
        expected_document_count: int | None = BM25_EXPECTED_DOCUMENT_COUNT,
    ) -> None:
        self.metadata_path = metadata_path
        self.images_dir = images_dir
        self.index_path = index_path
        self.expected_document_count = expected_document_count
        self._payload_cache: dict[str, Any] | None = None
        self._bm25_cache: BM25Okapi | None = None
        self._index_mtime: float | None = None

    def status(self) -> BM25IndexStatusResponse:
        if not self.index_path.exists():
            return BM25IndexStatusResponse(exists=False, index_path=str(self.index_path))
        try:
            payload = self._read_index_payload()
            current_fingerprint = self._current_corpus_fingerprint()
            stored_fingerprint = str(payload.get("corpus_fingerprint") or "")
            if current_fingerprint and stored_fingerprint != current_fingerprint:
                return self._status_from_payload(
                    payload,
                    exists=False,
                    invalid=True,
                    invalid_reason="Der aktuelle Metadaten-Fingerprint stimmt nicht mit dem gespeicherten BM25-Index überein. Bitte neu aufbauen.",
                    current_corpus_fingerprint=current_fingerprint,
                )
            valid, reason = self._validate_payload(payload)
            return self._status_from_payload(
                payload,
                exists=valid,
                invalid=not valid,
                invalid_reason=reason,
                current_corpus_fingerprint=current_fingerprint,
            )
        except Exception as exc:
            return BM25IndexStatusResponse(
                exists=False,
                invalid=True,
                invalid_reason=f"BM25-Index kann nicht gelesen werden: {exc}",
                index_path=str(self.index_path),
            )

    def build_index(self, *, force_rebuild: bool = False) -> BM25IndexBuildResponse:
        ensure_directories()
        if self.index_path.exists() and not force_rebuild:
            status = self.status()
            if status.exists and not status.invalid:
                return BM25IndexBuildResponse(
                    status="skipped",
                    message="BM25-Index ist bereits vorhanden. Mit --force oder force_rebuild=true neu aufbauen.",
                    document_count=status.document_count,
                    created_at=status.created_at,
                    index_path=str(self.index_path),
                    corpus_fingerprint=status.corpus_fingerprint,
                    metadata_sha256=status.metadata_sha256,
                    source_distribution=status.source_distribution,
                    corpus_versions=status.corpus_versions,
                    bm25_parameters=status.bm25_parameters,
                    tokenizer_version=status.tokenizer_version,
                    search_fields=status.search_fields,
                )

        (
            records,
            validation_report,
            corpus_fingerprint,
            metadata_sha256,
            image_manifest_sha256,
            ordered_image_ids_sha256,
        ) = self._prepare_records()
        tokenized_documents = [record["tokens"] for record in records]
        rank_bm25_version = self._rank_bm25_version()
        created_at = datetime.now(timezone.utc).isoformat()
        payload = {
            "baseline_id": BM25_BASELINE_ID,
            "baseline_version": BM25_BASELINE_VERSION,
            "retrieval_method": BM25_RETRIEVAL_METHOD,
            "retrieval_method_label": BM25_RETRIEVAL_METHOD_LABEL,
            "display_name": BM25_DISPLAY_NAME,
            "model_id": BM25_COMPAT_MODEL_ID,
            "model_family": BM25_MODEL_FAMILY,
            "provider": BM25_PROVIDER,
            "score_type": BM25_SCORE_TYPE,
            "created_at": created_at,
            "metadata_path": self._relative_backend_path(self.metadata_path),
            "image_dir": self._relative_backend_path(self.images_dir),
            "index_path": self._relative_backend_path(self.index_path),
            "document_count": len(records),
            "corpus_fingerprint": corpus_fingerprint,
            "metadata_sha256": metadata_sha256,
            "image_manifest_sha256": image_manifest_sha256,
            "ordered_image_ids_sha256": ordered_image_ids_sha256,
            "source_distribution": validation_report["source_distribution"],
            "corpus_versions": validation_report["corpus_versions"],
            "search_fields": list(BM25_SEARCH_FIELDS),
            "excluded_fields": list(BM25_EXCLUDED_FIELDS),
            "tokenizer_version": BM25_TOKENIZER_VERSION,
            "tokenizer_rules": [
                "None wird als leerer Text behandelt.",
                "HTML-Entities werden mit html.unescape aufgelöst.",
                "Einfache HTML-Tags werden deterministisch entfernt.",
                "Unicode-Normalisierung NFKC.",
                "Unterstriche, Bindestriche, Schrägstriche und ähnliche Trenner werden als Worttrennung behandelt.",
                "Kleinschreibung über casefold().",
                "Unicode-fähige Regex-Tokenisierung.",
                "Keine Stopwortentfernung, kein Stemming, keine Lemmatisierung, keine Übersetzung, keine Synonyme.",
            ],
            "bm25_parameters": {"k1": BM25_K1, "b": BM25_B, "epsilon": BM25_EPSILON},
            "rank_bm25_version": rank_bm25_version,
            "validation_report": validation_report,
            "records": records,
            "tokenized_documents": tokenized_documents,
        }
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self._clear_cache()
        return BM25IndexBuildResponse(
            status="built",
            message="BM25-Baseline-Index wurde erstellt.",
            document_count=len(records),
            created_at=created_at,
            index_path=str(self.index_path),
            corpus_fingerprint=corpus_fingerprint,
            metadata_sha256=metadata_sha256,
            image_manifest_sha256=image_manifest_sha256,
            ordered_image_ids_sha256=ordered_image_ids_sha256,
            source_distribution=validation_report["source_distribution"],
            corpus_versions=validation_report["corpus_versions"],
            bm25_parameters=payload["bm25_parameters"],
            tokenizer_version=BM25_TOKENIZER_VERSION,
            search_fields=list(BM25_SEARCH_FIELDS),
            warnings=validation_report["warnings"],
        )

    def search(
        self,
        *,
        query: str,
        top_k: int,
        save_run: bool = False,
        query_id: str | None = None,
        query_type: str | None = None,
        source_filters: list[str] | None = None,
    ) -> SearchResponse:
        query_tokens = normalize_and_tokenize(query)
        if not query_tokens:
            raise ValueError("Die BM25-Anfrage enthält nach der Tokenisierung keine Tokens.")
        payload, bm25 = self._load_index()
        records = payload["records"]
        scores = bm25.get_scores(query_tokens)
        normalized_source_filters = self._normalize_source_filters(source_filters)
        source_filter_labels: list[str] = []
        allowed_indices: list[int] = []
        if normalized_source_filters:
            allowed = set(normalized_source_filters)
            labels_by_key: dict[str, str] = {}
            for index, record in enumerate(records):
                source_key, source_label = source_info_from_metadata(record.get("metadata", {}), record.get("filename", ""))
                labels_by_key[source_key] = source_label
                if source_key in allowed:
                    allowed_indices.append(index)
            source_filter_labels = [labels_by_key.get(key, key) for key in normalized_source_filters]
        else:
            allowed_indices = list(range(len(records)))
        if not allowed_indices:
            raise ValueError("Für die ausgewählten Datenquellen sind keine BM25-Dokumente vorhanden.")

        all_scores_zero = all(float(scores[index]) == 0.0 for index in allowed_indices)
        ranked_indices = sorted(
            allowed_indices,
            key=lambda index: (
                -float(scores[index]),
                str(records[index].get("filename", "")).casefold(),
                str(records[index].get("image_id", "")).casefold(),
            ),
        )[: min(top_k, len(allowed_indices))]
        results: list[SearchResult] = []
        seen: set[tuple[str, str]] = set()
        for rank, index in enumerate(ranked_indices, start=1):
            record = records[index]
            filename = str(record["filename"])
            image_id = str(record["image_id"])
            key = (image_id, filename)
            if key in seen:
                continue
            seen.add(key)
            encoded_filename = quote(filename, safe="/")
            results.append(
                SearchResult(
                    rank=rank,
                    image_id=image_id,
                    filename=filename,
                    score=round(float(scores[index]), 6),
                    image_url=f"/api/images/{encoded_filename}",
                    preview_url=f"/api/previews/{encoded_filename}",
                    metadata=dict(record.get("metadata", {})),
                )
            )

        response = SearchResponse(
            run_id=str(uuid.uuid4()),
            created_at=datetime.now(timezone.utc).isoformat(),
            query=query,
            query_id=query_id or None,
            query_type=query_type or "free_text",
            search_mode="text_to_image",
            top_k=top_k,
            model_id=BM25_COMPAT_MODEL_ID,
            model_name=BM25_DISPLAY_NAME,
            model_display_name=BM25_DISPLAY_NAME,
            model_family=BM25_MODEL_FAMILY,
            provider=BM25_PROVIDER,
            hf_model_id=None,
            embedding_dim=None,
            text_strategy="bm25_raw",
            text_prompts_used=[],
            prompts_used=[query],
            device="cpu",
            index_created_at=payload.get("created_at"),
            index_image_count=int(payload.get("document_count") or 0),
            corpus_fingerprint=payload.get("corpus_fingerprint"),
            metadata_sha256=payload.get("metadata_sha256"),
            image_manifest_sha256=payload.get("image_manifest_sha256"),
            ordered_image_ids_sha256=payload.get("ordered_image_ids_sha256"),
            source_filters=normalized_source_filters,
            source_filter_labels=source_filter_labels,
            candidate_count_after_filter=len(allowed_indices),
            retrieval_method=BM25_RETRIEVAL_METHOD,
            retrieval_method_label=BM25_RETRIEVAL_METHOD_LABEL,
            score_type=BM25_SCORE_TYPE,
            baseline_id=BM25_BASELINE_ID,
            baseline_version=BM25_BASELINE_VERSION,
            retrieval_parameters=self._retrieval_parameters(payload, query_tokens, all_scores_zero),
            results=results,
        )
        if save_run:
            self.save_search_run(response)
        return response

    def save_search_run(self, response: SearchResponse) -> SearchResponse:
        ensure_directories()
        json_path = SEARCH_RUNS_DIR / f"search_run_bm25_{response.run_id}.json"
        csv_path = SEARCH_RUNS_DIR / f"search_run_bm25_{response.run_id}.csv"
        json_path.write_text(json.dumps(self._run_payload(response), indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(self._run_rows(response)).to_csv(csv_path, index=False, encoding="utf-8")
        response.saved = True
        response.json_path = str(json_path)
        response.csv_path = str(csv_path)
        return response

    def run_catalog(self) -> SearchRunResponse:
        ensure_directories()
        queries = self.load_queries()
        created_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        responses: list[SearchResponse] = []
        rows: list[dict[str, object]] = []
        for query in queries:
            response = self.search(
                query=query.query_text,
                top_k=CATALOG_TOP_K,
                save_run=True,
                query_id=query.query_id,
                query_type=query.query_type,
            )
            responses.append(response)
            rows.extend(self._run_rows(response))
        run_payload = {
            "created_at": created_at,
            "top_k": CATALOG_TOP_K,
            "retrieval_method": BM25_RETRIEVAL_METHOD,
            "retrieval_method_label": BM25_RETRIEVAL_METHOD_LABEL,
            "score_type": BM25_SCORE_TYPE,
            "baseline_id": BM25_BASELINE_ID,
            "baseline_version": BM25_BASELINE_VERSION,
            "model_id": BM25_COMPAT_MODEL_ID,
            "model_family": BM25_MODEL_FAMILY,
            "model_display_name": BM25_DISPLAY_NAME,
            "provider": BM25_PROVIDER,
            "run_ids": [response.run_id for response in responses],
            "runs": [self._run_payload(response) for response in responses],
        }
        json_path = SEARCH_RUNS_DIR / f"catalog_run_bm25_metadata_v1_{created_at}.json"
        csv_path = SEARCH_RUNS_DIR / f"catalog_run_bm25_metadata_v1_{created_at}.csv"
        json_path.write_text(json.dumps(run_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")
        return SearchRunResponse(
            status="saved",
            query_count=len(queries),
            result_count=len(rows),
            model_id=BM25_COMPAT_MODEL_ID,
            model_family=BM25_MODEL_FAMILY,
            model_display_name=BM25_DISPLAY_NAME,
            provider=BM25_PROVIDER,
            retrieval_method=BM25_RETRIEVAL_METHOD,
            retrieval_method_label=BM25_RETRIEVAL_METHOD_LABEL,
            score_type=BM25_SCORE_TYPE,
            baseline_id=BM25_BASELINE_ID,
            baseline_version=BM25_BASELINE_VERSION,
            run_ids=[response.run_id for response in responses],
            json_path=str(json_path),
            csv_path=str(csv_path),
        )

    @staticmethod
    def load_queries() -> list[CatalogQuery]:
        if not QUERIES_PATH.exists():
            return []
        payload = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
        return [CatalogQuery(**item) for item in payload]

    def _prepare_records(self) -> tuple[list[dict[str, Any]], dict[str, Any], str, str, str, str]:
        if not self.metadata_path.exists():
            raise ValueError(f"metadata.csv wurde nicht gefunden: {self.metadata_path}")
        if not self.images_dir.exists():
            raise ValueError(f"Bildordner wurde nicht gefunden: {self.images_dir}")
        frame = pd.read_csv(self.metadata_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        problems: list[str] = []
        required = {"filename", "image_id", *BM25_SEARCH_FIELDS}
        missing_columns = sorted(required - set(frame.columns))
        if missing_columns:
            problems.append(f"Fehlende Metadatenspalten: {', '.join(missing_columns)}")

        rows = frame.to_dict(orient="records")
        normalized_filenames: list[str] = []
        image_ids: list[str] = []
        for row_index, row in enumerate(rows, start=1):
            filename = self._normalize_filename(row.get("filename", ""))
            image_id = str(row.get("image_id") or "").strip()
            if not filename:
                problems.append(f"Zeile {row_index}: filename fehlt.")
            if not image_id:
                problems.append(f"Zeile {row_index}: image_id fehlt.")
            normalized_filenames.append(filename)
            image_ids.append(image_id)

        duplicate_filenames = [value for value, count in Counter(normalized_filenames).items() if value and count > 1]
        duplicate_image_ids = [value for value, count in Counter(image_ids).items() if value and count > 1]
        if duplicate_filenames:
            problems.append(f"Doppelte filename-Werte: {', '.join(duplicate_filenames[:10])}")
        if duplicate_image_ids:
            problems.append(f"Doppelte image_id-Werte: {', '.join(duplicate_image_ids[:10])}")

        image_files = sorted(
            [
                path.relative_to(self.images_dir).as_posix()
                for path in self.images_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ],
            key=lambda value: value.casefold(),
        )
        metadata_filenames = set(normalized_filenames)
        image_file_set = set(image_files)
        missing_images = sorted(metadata_filenames - image_file_set)
        images_without_metadata = sorted(image_file_set - metadata_filenames)
        if missing_images:
            problems.append(f"Metadaten referenzieren fehlende Bilddateien: {', '.join(missing_images[:10])}")
        if images_without_metadata:
            problems.append(f"Bilddateien ohne Metadaten: {', '.join(images_without_metadata[:10])}")
        if len(rows) != len(image_files):
            problems.append(f"Anzahl Metadatensätze ({len(rows)}) entspricht nicht der Anzahl Bilddateien ({len(image_files)}).")
        if self.expected_document_count is not None and len(rows) != self.expected_document_count:
            problems.append(f"Für den aktuellen Datensatz werden {self.expected_document_count} Dokumente erwartet, gefunden wurden {len(rows)}.")

        if problems:
            raise ValueError("BM25-Index wurde nicht geschrieben:\n- " + "\n- ".join(problems))

        sorted_rows = sorted(
            rows,
            key=lambda row: (self._normalize_filename(row.get("filename", "")).casefold(), str(row.get("image_id") or "").casefold()),
        )
        records: list[dict[str, Any]] = []
        empty_documents: list[str] = []
        for row in sorted_rows:
            metadata = {str(key): str(value) for key, value in row.items()}
            filename = self._normalize_filename(metadata.get("filename", ""))
            image_id = metadata.get("image_id", "").strip()
            document_text = build_document_text(metadata)
            tokens = normalize_and_tokenize(document_text)
            if not tokens:
                empty_documents.append(filename)
            records.append(
                {
                    "image_id": image_id,
                    "filename": filename,
                    "metadata": metadata,
                    "document_text": document_text,
                    "tokens": tokens,
                }
            )

        source_counter: Counter[str] = Counter()
        for record in records:
            source_key, _ = source_info_from_metadata(record["metadata"], record["filename"])
            source_counter[source_key] += 1
        corpus_versions = Counter(record["metadata"].get("corpus_version", "") for record in records)
        validation_report = {
            "metadata_rows": len(rows),
            "image_files": len(image_files),
            "document_count": len(records),
            "expected_document_count": self.expected_document_count,
            "source_distribution": dict(sorted(source_counter.items())),
            "corpus_versions": dict(sorted(corpus_versions.items())),
            "empty_document_count": len(empty_documents),
            "empty_documents": empty_documents,
            "warnings": [f"{len(empty_documents)} Dokumente haben leeren BM25-Suchtext."] if empty_documents else [],
        }
        dataset = compute_dataset_fingerprint(metadata_path=self.metadata_path, images_dir=self.images_dir)
        return (
            records,
            validation_report,
            dataset.corpus_fingerprint,
            dataset.metadata_sha256,
            dataset.image_manifest_sha256,
            dataset.ordered_image_ids_sha256,
        )

    def _load_index(self) -> tuple[dict[str, Any], BM25Okapi]:
        if not self.index_path.exists():
            raise FileNotFoundError("Der BM25-Baseline-Index existiert noch nicht. Bitte zuerst aufbauen.")
        current_mtime = self.index_path.stat().st_mtime
        if self._payload_cache is not None and self._bm25_cache is not None and self._index_mtime == current_mtime:
            return self._payload_cache, self._bm25_cache
        payload = self._read_index_payload()
        valid, reason = self._validate_payload(payload)
        if not valid:
            raise ValueError(f"BM25-Baseline-Index ist ungültig. {reason}")
        current_fingerprint = self._current_corpus_fingerprint()
        if current_fingerprint and current_fingerprint != payload.get("corpus_fingerprint"):
            raise ValueError("Der aktuelle Datensatz stimmt nicht mit dem BM25-Baseline-Index überein. Bitte neu aufbauen.")
        tokenized_documents = payload.get("tokenized_documents") or [record.get("tokens", []) for record in payload.get("records", [])]
        bm25 = BM25Okapi(tokenized_documents, k1=BM25_K1, b=BM25_B, epsilon=BM25_EPSILON)
        self._payload_cache = payload
        self._bm25_cache = bm25
        self._index_mtime = current_mtime
        return payload, bm25

    def _current_corpus_fingerprint(self) -> str | None:
        _, _, corpus_fingerprint, _, _, _ = self._prepare_records()
        return corpus_fingerprint

    def _read_index_payload(self) -> dict[str, Any]:
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    @staticmethod
    def _validate_payload(payload: dict[str, Any]) -> tuple[bool, str | None]:
        if payload.get("baseline_id") != BM25_BASELINE_ID:
            return False, "baseline_id stimmt nicht."
        if payload.get("retrieval_method") != BM25_RETRIEVAL_METHOD:
            return False, "retrieval_method stimmt nicht."
        records = payload.get("records")
        tokenized = payload.get("tokenized_documents")
        if not isinstance(records, list) or not records:
            return False, "Index enthält keine Records."
        if not isinstance(tokenized, list) or len(tokenized) != len(records):
            return False, "Tokenisierte Dokumente fehlen oder passen nicht zu den Records."
        if int(payload.get("document_count") or 0) != len(records):
            return False, "document_count passt nicht zur Record-Anzahl."
        parameters = payload.get("bm25_parameters", {})
        if parameters.get("k1") != BM25_K1 or parameters.get("b") != BM25_B or parameters.get("epsilon") != BM25_EPSILON:
            return False, "BM25-Parameter stimmen nicht."
        if tuple(payload.get("search_fields", [])) != BM25_SEARCH_FIELDS:
            return False, "Suchfeldliste stimmt nicht."
        if payload.get("tokenizer_version") != BM25_TOKENIZER_VERSION:
            return False, "Tokenizer-Version stimmt nicht."
        return True, None

    def _status_from_payload(
        self,
        payload: dict[str, Any],
        *,
        exists: bool,
        invalid: bool,
        invalid_reason: str | None,
        current_corpus_fingerprint: str | None,
    ) -> BM25IndexStatusResponse:
        return BM25IndexStatusResponse(
            exists=exists,
            invalid=invalid,
            invalid_reason=invalid_reason,
            baseline_id=str(payload.get("baseline_id") or BM25_BASELINE_ID),
            baseline_version=str(payload.get("baseline_version") or BM25_BASELINE_VERSION),
            retrieval_method=str(payload.get("retrieval_method") or BM25_RETRIEVAL_METHOD),
            retrieval_method_label=BM25_RETRIEVAL_METHOD_LABEL,
            score_type=str(payload.get("score_type") or BM25_SCORE_TYPE),
            document_count=int(payload.get("document_count") or 0),
            created_at=payload.get("created_at"),
            index_path=str(self.index_path),
            corpus_fingerprint=payload.get("corpus_fingerprint"),
            current_corpus_fingerprint=current_corpus_fingerprint,
            metadata_sha256=payload.get("metadata_sha256"),
            image_manifest_sha256=payload.get("image_manifest_sha256"),
            ordered_image_ids_sha256=payload.get("ordered_image_ids_sha256"),
            source_distribution=dict(payload.get("source_distribution") or {}),
            corpus_versions=dict(payload.get("corpus_versions") or {}),
            bm25_parameters=dict(payload.get("bm25_parameters") or {}),
            tokenizer_version=payload.get("tokenizer_version"),
            search_fields=list(payload.get("search_fields") or []),
            excluded_fields=list(payload.get("excluded_fields") or []),
        )

    @staticmethod
    def _retrieval_parameters(payload: dict[str, Any], query_tokens: list[str], all_scores_zero: bool) -> dict[str, Any]:
        return {
            "baseline_id": BM25_BASELINE_ID,
            "baseline_version": BM25_BASELINE_VERSION,
            "bm25_parameters": {"k1": BM25_K1, "b": BM25_B, "epsilon": BM25_EPSILON},
            "search_fields": list(BM25_SEARCH_FIELDS),
            "excluded_fields": list(BM25_EXCLUDED_FIELDS),
            "tokenizer_version": BM25_TOKENIZER_VERSION,
            "rank_bm25_version": payload.get("rank_bm25_version"),
            "corpus_fingerprint": payload.get("corpus_fingerprint"),
            "metadata_sha256": payload.get("metadata_sha256"),
            "query_tokens": query_tokens,
            "all_scores_zero": all_scores_zero,
        }

    @staticmethod
    def _run_payload(response: SearchResponse) -> dict[str, object]:
        return {
            "run_id": response.run_id,
            "created_at": response.created_at,
            "query": response.query,
            "query_id": response.query_id,
            "query_type": response.query_type,
            "search_mode": response.search_mode,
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
            "corpus_fingerprint": response.corpus_fingerprint,
            "metadata_sha256": response.metadata_sha256,
            "image_manifest_sha256": response.image_manifest_sha256,
            "ordered_image_ids_sha256": response.ordered_image_ids_sha256,
            "experiment_id": response.experiment_id,
            "manifest_digest": response.manifest_digest,
            "evaluation_mode": response.evaluation_mode,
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
        parameters = response.retrieval_parameters
        bm25_parameters = parameters.get("bm25_parameters", {}) if isinstance(parameters, dict) else {}
        return [
            {
                "run_id": response.run_id,
                "created_at": response.created_at,
                "query": response.query,
                "query_id": response.query_id or "",
                "query_type": response.query_type,
                "search_mode": response.search_mode,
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
                "device": response.device,
                "index_created_at": response.index_created_at or "",
                "index_image_count": response.index_image_count,
                "source_filters": " | ".join(response.source_filters),
                "source_filter_labels": " | ".join(response.source_filter_labels),
                "candidate_count_after_filter": response.candidate_count_after_filter,
                "retrieval_method": response.retrieval_method,
                "retrieval_method_label": response.retrieval_method_label,
                "score_type": response.score_type,
                "baseline_id": response.baseline_id or "",
                "baseline_version": response.baseline_version or "",
                "bm25_k1": bm25_parameters.get("k1", ""),
                "bm25_b": bm25_parameters.get("b", ""),
                "bm25_epsilon": bm25_parameters.get("epsilon", ""),
                "bm25_fields": " | ".join(parameters.get("search_fields", [])) if isinstance(parameters, dict) else "",
                "tokenizer_version": parameters.get("tokenizer_version", "") if isinstance(parameters, dict) else "",
                "corpus_fingerprint": parameters.get("corpus_fingerprint", "") if isinstance(parameters, dict) else "",
                "query_tokens": " | ".join(parameters.get("query_tokens", [])) if isinstance(parameters, dict) else "",
                "all_scores_zero": parameters.get("all_scores_zero", "") if isinstance(parameters, dict) else "",
                "rank": result.rank,
                "image_id": result.image_id,
                "filename": result.filename,
                "score": result.score,
            }
            for result in response.results
        ]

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

    @staticmethod
    def _normalize_filename(value: Any) -> str:
        return str(value or "").replace("\\", "/").strip().lstrip("/")

    @staticmethod
    def _rank_bm25_version() -> str:
        try:
            return importlib_metadata.version("rank-bm25")
        except importlib_metadata.PackageNotFoundError:
            return "unknown"

    @staticmethod
    def _relative_backend_path(path: Path) -> str:
        try:
            from .config import BACKEND_DIR

            return path.resolve().relative_to(BACKEND_DIR.resolve()).as_posix()
        except Exception:
            return str(path)

    def _clear_cache(self) -> None:
        self._payload_cache = None
        self._bm25_cache = None
        self._index_mtime = None

    def release_runtime_cache(self) -> bool:
        had_cache = self._payload_cache is not None or self._bm25_cache is not None or self._index_mtime is not None
        self._clear_cache()
        return had_cache
