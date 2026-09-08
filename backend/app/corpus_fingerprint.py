from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import BM25_SEARCH_FIELDS, IMAGES_DIR, METADATA_PATH, SUPPORTED_IMAGE_EXTENSIONS
from .source_utils import source_info_from_metadata


@dataclass(frozen=True)
class DatasetFingerprint:
    metadata_sha256: str
    corpus_fingerprint: str
    indexed_images_fingerprint: str
    image_manifest_sha256: str
    ordered_image_ids_sha256: str
    document_count: int
    image_file_count: int
    source_distribution: dict[str, int]
    corpus_versions: dict[str, int]
    rows: list[dict[str, str]]
    ordered_image_ids: list[str]


def read_metadata_rows(metadata_path: Path = METADATA_PATH) -> list[dict[str, str]]:
    frame = pd.read_csv(metadata_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    return [{str(key): str(value) for key, value in row.items()} for row in frame.to_dict(orient="records")]


def discover_image_paths(images_dir: Path = IMAGES_DIR) -> list[Path]:
    if not images_dir.exists():
        return []
    return sorted(
        [
            path
            for path in images_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ],
        key=lambda path: path.relative_to(images_dir).as_posix().casefold(),
    )


def discover_image_filenames(images_dir: Path = IMAGES_DIR) -> list[str]:
    return [path.relative_to(images_dir).as_posix() for path in discover_image_paths(images_dir)]


def compute_dataset_fingerprint(
    *,
    metadata_path: Path = METADATA_PATH,
    images_dir: Path = IMAGES_DIR,
) -> DatasetFingerprint:
    rows = read_metadata_rows(metadata_path)
    sorted_rows = sorted(
        rows,
        key=lambda row: (
            _normalize_filename(row.get("filename", "")).casefold(),
            str(row.get("image_id") or "").casefold(),
        ),
    )
    fingerprint_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, str]] = []
    source_counter: Counter[str] = Counter()
    corpus_versions: Counter[str] = Counter()
    ordered_image_ids: list[str] = []

    for row in sorted_rows:
        filename = _normalize_filename(row.get("filename", ""))
        image_id = str(row.get("image_id") or "").strip()
        metadata = {field: row.get(field, "") for field in BM25_SEARCH_FIELDS}
        fingerprint_rows.append(
            {
                "image_id": image_id,
                "filename": filename,
                "source": row.get("source", ""),
                "download_source": row.get("download_source", ""),
                "corpus_version": row.get("corpus_version", ""),
                "metadata": metadata,
            }
        )
        image_rows.append({"image_id": image_id, "filename": filename})
        ordered_image_ids.append(image_id)
        source_key, _ = source_info_from_metadata(row, filename)
        source_counter[source_key] += 1
        corpus_versions[row.get("corpus_version", "")] += 1

    corpus_json = json.dumps(fingerprint_rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    image_json = json.dumps(image_rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    ordered_ids_json = json.dumps(ordered_image_ids, ensure_ascii=False, separators=(",", ":"))
    return DatasetFingerprint(
        metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        corpus_fingerprint=hashlib.sha256(corpus_json.encode("utf-8")).hexdigest(),
        indexed_images_fingerprint=hashlib.sha256(image_json.encode("utf-8")).hexdigest(),
        image_manifest_sha256=compute_image_manifest_sha256(images_dir),
        ordered_image_ids_sha256=hashlib.sha256(ordered_ids_json.encode("utf-8")).hexdigest(),
        document_count=len(sorted_rows),
        image_file_count=len(discover_image_filenames(images_dir)),
        source_distribution=dict(sorted(source_counter.items())),
        corpus_versions=dict(sorted(corpus_versions.items())),
        rows=sorted_rows,
        ordered_image_ids=ordered_image_ids,
    )


def compute_image_manifest_sha256(images_dir: Path = IMAGES_DIR) -> str:
    entries: list[dict[str, object]] = []
    for image_path in discover_image_paths(images_dir):
        entries.append(
            {
                "filename": image_path.relative_to(images_dir).as_posix(),
                "size": image_path.stat().st_size,
                "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            }
        )
    canonical = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ordered_image_ids_sha256(image_ids: list[str]) -> str:
    canonical = json.dumps([str(image_id) for image_id in image_ids], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_filename(value: str) -> str:
    return str(value or "").replace("\\", "/").strip()
