from __future__ import annotations

import json
import logging
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

from .services.model_factory import ModelFactory
from .corpus_fingerprint import DatasetFingerprint, compute_dataset_fingerprint, ordered_image_ids_sha256
from .config import (
    BM25_EXPECTED_DOCUMENT_COUNT,
    IMAGES_DIR,
    METADATA_PATH,
    SUPPORTED_IMAGE_EXTENSIONS,
    ensure_directories,
    model_embeddings_dir,
    model_embeddings_path,
    model_index_path,
)
from .model_registry import DEFAULT_MODEL_ID, get_model_config, model_config_digest_payload, model_config_sha256
from .schemas import IndexBuildResponse, IndexStatusResponse

ImageFile.LOAD_TRUNCATED_IMAGES = True
logger = logging.getLogger(__name__)


class IndexService:
    def __init__(self, model_factory: ModelFactory) -> None:
        self.model_factory = model_factory
        self._embedding_cache: dict[str, np.ndarray] = {}
        self._record_cache: dict[str, list[dict[str, Any]]] = {}
        self._index_mtime: dict[str, float] = {}

    def index_exists(self, model_id: str | None = None) -> bool:
        config = get_model_config(model_id)
        valid, _, _ = self._validate_index_files(config.model_id)
        return valid

    def get_status(self, model_id: str | None = None) -> IndexStatusResponse:
        config = get_model_config(model_id)
        embeddings_path = model_embeddings_path(config.model_id)
        index_path = model_index_path(config.model_id)

        if not embeddings_path.exists() or not index_path.exists():
            return IndexStatusResponse(
                exists=False,
                model_id=config.model_id,
                model_name=config.display_name,
                model_display_name=config.display_name,
                model_family=config.model_family,
                provider=config.provider,
                hf_model_id=config.hf_model_id,
                architecture=config.architecture,
                resolution=config.resolution,
                pretrained=config.pretrained,
            )

        valid, invalid_reason, payload = self._validate_index_files(config.model_id)
        if not valid:
            return IndexStatusResponse(
                exists=False,
                invalid=True,
                invalid_reason=invalid_reason,
                model_id=config.model_id,
                model_name=config.display_name,
                model_display_name=config.display_name,
                model_family=config.model_family,
                provider=config.provider,
                hf_model_id=config.hf_model_id,
                architecture=config.architecture,
                resolution=config.resolution,
                pretrained=config.pretrained,
            )

        try:
            dataset = compute_dataset_fingerprint()
            current_corpus_fingerprint = dataset.corpus_fingerprint
            corpus_versions = dataset.corpus_versions
        except Exception:
            current_corpus_fingerprint = None
            corpus_versions = {}
        legacy_index = not all(
            payload.get(field)
            for field in (
                "corpus_fingerprint",
                "metadata_sha256",
                "image_manifest_sha256",
                "ordered_image_ids_sha256",
                "model_config_sha256",
            )
        )

        return IndexStatusResponse(
            exists=True,
            image_count=len(payload.get("images", [])),
            last_created_at=payload.get("created_at"),
            model_id=str(payload.get("model_id") or config.model_id),
            model_name=str(payload.get("display_name") or config.display_name),
            model_display_name=str(payload.get("display_name") or config.display_name),
            model_family=str(payload.get("model_family") or config.model_family),
            provider=str(payload.get("provider") or config.provider),
            hf_model_id=payload.get("hf_model_id") or config.hf_model_id,
            architecture=str(payload.get("architecture") or config.architecture),
            resolution=str(payload.get("resolution") or config.resolution),
            pretrained=str(payload.get("pretrained") or config.pretrained),
            device=payload.get("device"),
            embedding_dim=payload.get("embedding_dim"),
            embedding_path=str(embeddings_path),
            metadata_path=str(index_path),
            legacy_index=legacy_index,
            corpus_fingerprint=payload.get("corpus_fingerprint"),
            current_corpus_fingerprint=current_corpus_fingerprint,
            metadata_sha256=payload.get("metadata_sha256"),
            indexed_images_fingerprint=payload.get("indexed_images_fingerprint"),
            image_manifest_sha256=payload.get("image_manifest_sha256"),
            ordered_image_ids_sha256=payload.get("ordered_image_ids_sha256"),
            index_schema_version=payload.get("index_schema_version"),
            model_config_sha256=payload.get("model_config_sha256"),
            expected_embedding_dim=payload.get("expected_embedding_dim"),
            observed_embedding_dim=payload.get("observed_embedding_dim") or payload.get("embedding_dim"),
            failed_image_count=int(payload.get("failed_image_count") or len(payload.get("failed_images") or [])),
            loader_name=payload.get("loader_name"),
            patch_size=payload.get("patch_size"),
            vision_size_class=payload.get("vision_size_class"),
            input_resolution=payload.get("input_resolution"),
            corpus_versions=payload.get("corpus_versions") or corpus_versions,
        )

    def build_index(
        self,
        model_id: str | None = None,
        force_rebuild: bool = False,
        strict_mode: bool = False,
    ) -> IndexBuildResponse:
        ensure_directories()
        config = get_model_config(model_id)
        model_embeddings_dir(config.model_id).mkdir(parents=True, exist_ok=True)
        embeddings_path = model_embeddings_path(config.model_id)

        if self.index_exists(config.model_id) and not force_rebuild:
            status = self.get_status(config.model_id)
            return IndexBuildResponse(
                status="skipped",
                message="Existing index found. Use force_rebuild=true to rebuild it.",
                model_id=config.model_id,
                model_name=config.display_name,
                model_display_name=config.display_name,
                model_family=config.model_family,
                provider=config.provider,
                hf_model_id=config.hf_model_id,
                image_count=status.image_count,
                created_at=status.last_created_at,
                embedding_dim=status.embedding_dim,
                embedding_path=str(embeddings_path),
                corpus_fingerprint=status.corpus_fingerprint,
                metadata_sha256=status.metadata_sha256,
                indexed_images_fingerprint=status.indexed_images_fingerprint,
                image_manifest_sha256=status.image_manifest_sha256,
                ordered_image_ids_sha256=status.ordered_image_ids_sha256,
                index_schema_version=status.index_schema_version,
                model_config_sha256=status.model_config_sha256,
                expected_embedding_dim=status.expected_embedding_dim,
                observed_embedding_dim=status.observed_embedding_dim,
                failed_image_count=status.failed_image_count,
            )

        metadata_by_filename = self._load_metadata()
        image_paths = self._discover_images()
        dataset = compute_dataset_fingerprint()
        if strict_mode and len(image_paths) != BM25_EXPECTED_DOCUMENT_COUNT:
            raise ValueError(
                f"Strict index for {config.model_id} erwartet exakt {BM25_EXPECTED_DOCUMENT_COUNT} Bilder, "
                f"gefunden wurden {len(image_paths)}."
            )
        if strict_mode and dataset.document_count != BM25_EXPECTED_DOCUMENT_COUNT:
            raise ValueError(
                f"Strict index for {config.model_id} erwartet exakt {BM25_EXPECTED_DOCUMENT_COUNT} Metadatensaetze, "
                f"gefunden wurden {dataset.document_count}."
            )
        embeddings: list[np.ndarray] = []
        records: list[dict[str, Any]] = []
        failed_images: list[dict[str, str]] = []

        for image_path in image_paths:
            relative_filename = image_path.relative_to(IMAGES_DIR).as_posix()
            try:
                with Image.open(image_path) as image:
                    embedding = self.model_factory.encode_image(image.convert("RGB"), config.model_id)
                    embedding = self._validated_single_embedding(embedding)
            except Exception as exc:
                logger.exception("Failed to index image %s with %s", image_path, config.model_id)
                if strict_mode:
                    raise ValueError(
                        f"Strict index for {config.model_id} abgebrochen bei {relative_filename}: {exc}"
                    ) from exc
                failed_images.append({"filename": relative_filename, "error": str(exc)})
                continue

            metadata = self._metadata_for_image(relative_filename, metadata_by_filename)
            if strict_mode and not metadata:
                raise ValueError(
                    f"Strict index for {config.model_id} abgebrochen bei {relative_filename}: "
                    "keine Metadaten gefunden."
                )
            image_id = str(metadata.get("image_id") or Path(relative_filename).stem)
            records.append(
                {
                    "image_id": image_id,
                    "filename": relative_filename,
                    "metadata": metadata,
                }
            )
            embeddings.append(embedding)

        embedding_matrix = (
            np.vstack(embeddings).astype(np.float32)
            if embeddings
            else np.empty((0, 0), dtype=np.float32)
        )
        if not embeddings:
            raise ValueError(
                "No images could be indexed successfully. "
                "Index was not written; please check image files and model setup."
            )
        if strict_mode and failed_images:
            raise ValueError(f"Strict index for {config.model_id} enthaelt fehlgeschlagene Bilder.")
        if strict_mode and len(records) != BM25_EXPECTED_DOCUMENT_COUNT:
            raise ValueError(
                f"Strict index for {config.model_id} enthaelt {len(records)} statt "
                f"{BM25_EXPECTED_DOCUMENT_COUNT} Bilder."
            )
        created_at = datetime.now(timezone.utc).isoformat()
        embedding_dim = int(embedding_matrix.shape[1]) if embedding_matrix.ndim == 2 else 0
        expected_embedding_dim = int(config.expected_embedding_dim or config.embedding_dim or 0)
        if strict_mode and expected_embedding_dim and embedding_dim != expected_embedding_dim:
            raise ValueError(
                f"Strict index for {config.model_id} hat Dimension {embedding_dim}, "
                f"erwartet wurde {expected_embedding_dim}."
            )
        ordered_ids_hash = ordered_image_ids_sha256([str(record.get("image_id") or "") for record in records])
        software_versions = self._software_versions()
        payload = {
            "index_schema_version": "2.0",
            "model_id": config.model_id,
            "display_name": config.display_name,
            "model_family": config.model_family,
            "provider": config.provider,
            "hf_model_id": config.hf_model_id,
            "architecture": config.architecture,
            "loader_name": config.loader_name,
            "resolution": config.resolution,
            "input_resolution": config.input_resolution,
            "patch_size": config.patch_size,
            "vision_size_class": config.vision_size_class,
            "expected_embedding_dim": expected_embedding_dim or None,
            "observed_embedding_dim": embedding_dim,
            "pretrained": config.pretrained,
            "load_spec_type": config.load_spec_type,
            "created_at": created_at,
            "device": self.model_factory.device,
            "embedding_file": embeddings_path.name,
            "image_count": len(records),
            "failed_image_count": len(failed_images),
            "embedding_dim": embedding_dim,
            "corpus_version": dataset.corpus_versions,
            "metadata_sha256": dataset.metadata_sha256,
            "corpus_fingerprint": dataset.corpus_fingerprint,
            "indexed_images_fingerprint": dataset.indexed_images_fingerprint,
            "image_manifest_sha256": dataset.image_manifest_sha256,
            "ordered_image_ids_sha256": ordered_ids_hash,
            "source_distribution": dataset.source_distribution,
            "corpus_versions": dataset.corpus_versions,
            "model_config_sha256": model_config_sha256(config),
            "model_config_digest_payload": model_config_digest_payload(config),
            "git_commit": self._git_commit(),
            "torch_version": software_versions.get("torch"),
            "cuda_version": self._cuda_version(),
            "transformers_version": software_versions.get("transformers"),
            "open_clip_torch_version": software_versions.get("open-clip-torch"),
            "openai_clip_version": software_versions.get("clip"),
            "pillow_version": software_versions.get("pillow"),
            "numpy_version": software_versions.get("numpy"),
            "preprocessing_summary": "PIL RGB conversion; model-native preprocessing; L2-normalized image embeddings.",
            "normalization": "l2",
            "score_type": "cosine_similarity",
            "preprocessing": {
                "image_loader": "PIL.Image.open(...).convert('RGB')",
                "embedding_normalization": "l2",
                "image_order": "backend/data/images recursive, relative filename case-insensitive sort",
            },
            "software_versions": software_versions,
            "images": records,
            "processed_images": records,
            "failed_images": failed_images,
        }

        self._write_index_files(config.model_id, embedding_matrix, payload, atomic=strict_mode)
        self._clear_cache(config.model_id)

        return IndexBuildResponse(
            status="built",
            message="Index built successfully.",
            model_id=config.model_id,
            model_name=config.display_name,
            model_display_name=config.display_name,
            model_family=config.model_family,
            provider=config.provider,
            hf_model_id=config.hf_model_id,
            image_count=len(records),
            failed_images=failed_images,
            created_at=created_at,
            embedding_dim=embedding_dim,
            embedding_path=str(embeddings_path),
            corpus_fingerprint=dataset.corpus_fingerprint,
            metadata_sha256=dataset.metadata_sha256,
            indexed_images_fingerprint=dataset.indexed_images_fingerprint,
            image_manifest_sha256=dataset.image_manifest_sha256,
            ordered_image_ids_sha256=ordered_ids_hash,
            index_schema_version="2.0",
            model_config_sha256=model_config_sha256(config),
            expected_embedding_dim=expected_embedding_dim or None,
            observed_embedding_dim=embedding_dim,
            failed_image_count=len(failed_images),
        )

    def load_index(self, model_id: str | None = None) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
        config = get_model_config(model_id)
        valid, invalid_reason, _ = self._validate_index_files(config.model_id)
        if not valid:
            raise FileNotFoundError(
                f"Für das ausgewählte Modell existiert kein gültiger Bildindex. {invalid_reason} "
                "Bitte den Index für dieses Modell neu aufbauen."
            )

        embeddings_path = model_embeddings_path(config.model_id)
        index_path = model_index_path(config.model_id)
        current_mtime = max(embeddings_path.stat().st_mtime, index_path.stat().st_mtime)
        if (
            config.model_id in self._embedding_cache
            and config.model_id in self._record_cache
            and self._index_mtime.get(config.model_id) == current_mtime
        ):
            return (
                self._embedding_cache[config.model_id],
                self._record_cache[config.model_id],
                self._read_index_payload(config.model_id),
            )

        # Search requests use one model at a time. Keeping parsed metadata and
        # embeddings for every model grows the process monotonically, so retain
        # only the currently requested index.
        self._clear_cache()
        embeddings = np.load(embeddings_path)
        payload = self._read_index_payload(config.model_id)
        records = payload.get("images", [])

        valid, invalid_reason, _ = self._validate_index_payload(embeddings, payload, config.model_id)
        if not valid:
            raise ValueError(f"Index is invalid. {invalid_reason} Please rebuild the index.")

        self._embedding_cache[config.model_id] = embeddings.astype(np.float32)
        self._record_cache[config.model_id] = records
        self._index_mtime[config.model_id] = current_mtime
        return self._embedding_cache[config.model_id], self._record_cache[config.model_id], payload

    def validate_evaluation_index(
        self,
        model_id: str,
        *,
        dataset: DatasetFingerprint | None = None,
        manifest_model: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        config = get_model_config(model_id)
        dataset = dataset or compute_dataset_fingerprint()
        embeddings_path = model_embeddings_path(config.model_id)
        index_path = model_index_path(config.model_id)
        blockers: list[str] = []
        result: dict[str, Any] = {
            "model_id": config.model_id,
            "display_name": config.display_name,
            "family": config.model_family,
            "provider": config.provider,
            "architecture": config.architecture,
            "vision_size_class": config.vision_size_class,
            "patch_size": config.patch_size,
            "input_resolution": config.input_resolution,
            "embedding_dim": config.expected_embedding_dim or config.embedding_dim,
            "expected_embedding_dim": config.expected_embedding_dim or config.embedding_dim,
            "checkpoint": config.hf_model_id or config.pretrained,
            "required": True,
            "registry_valid": True,
            "load_spec_valid": True,
            "index_exists": embeddings_path.exists() and index_path.exists(),
            "index_valid": False,
            "image_count": 0,
            "created_at": None,
            "corpus_fingerprint": None,
            "metadata_sha256": None,
            "image_manifest_sha256": None,
            "ordered_image_ids_sha256": None,
            "model_config_sha256": None,
            "index_schema_version": None,
            "blockers": blockers,
            "warnings": [],
        }
        if not result["index_exists"]:
            blockers.append(f"Index fuer {config.display_name} fehlt.")
            return result

        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            embeddings = np.load(embeddings_path)
        except Exception as exc:
            blockers.append(f"Index fuer {config.display_name} kann nicht gelesen werden: {exc}")
            return result

        records = payload.get("images")
        matrix = np.asarray(embeddings)
        result.update(
            {
                "image_count": int(payload.get("image_count") or (len(records) if isinstance(records, list) else 0)),
                "created_at": payload.get("created_at"),
                "corpus_fingerprint": payload.get("corpus_fingerprint"),
                "metadata_sha256": payload.get("metadata_sha256"),
                "image_manifest_sha256": payload.get("image_manifest_sha256"),
                "ordered_image_ids_sha256": payload.get("ordered_image_ids_sha256"),
                "model_config_sha256": payload.get("model_config_sha256"),
                "index_schema_version": payload.get("index_schema_version"),
                "embedding_dim": payload.get("observed_embedding_dim") or payload.get("embedding_dim"),
            }
        )

        required_metadata = [
            "index_schema_version",
            "model_id",
            "model_family",
            "provider",
            "pretrained",
            "architecture",
            "load_spec_type",
            "input_resolution",
            "patch_size",
            "expected_embedding_dim",
            "observed_embedding_dim",
            "image_count",
            "failed_image_count",
            "corpus_fingerprint",
            "metadata_sha256",
            "image_manifest_sha256",
            "ordered_image_ids_sha256",
            "model_config_sha256",
        ]
        missing = [field for field in required_metadata if payload.get(field) in (None, "")]
        if missing:
            blockers.append("Indexmetadaten unvollstaendig: " + ", ".join(missing))
        if payload.get("model_id") != config.model_id:
            blockers.append("model_id im Index stimmt nicht.")
        if payload.get("model_family") != config.model_family:
            blockers.append("model_family im Index stimmt nicht.")
        if payload.get("provider") != config.provider:
            blockers.append("provider im Index stimmt nicht.")
        if payload.get("architecture") != config.architecture:
            blockers.append("architecture im Index stimmt nicht.")
        self._validate_index_load_spec(config, payload, blockers)
        if payload.get("pretrained") != config.pretrained:
            blockers.append("pretrained im Index stimmt nicht.")
        if (payload.get("hf_model_id") or None) != (config.hf_model_id or None):
            blockers.append("hf_model_id im Index stimmt nicht.")
        if str(payload.get("input_resolution") or payload.get("resolution") or "") != "224":
            blockers.append("Index wurde nicht mit 224 px Aufloesung erstellt.")
        if int(payload.get("patch_size") or 0) != 16:
            blockers.append("Index wurde nicht mit Patchgroesse 16 erstellt.")
        expected_dim = int(config.expected_embedding_dim or config.embedding_dim or 0)
        observed_dim = int(payload.get("observed_embedding_dim") or payload.get("embedding_dim") or 0)
        if expected_dim <= 0 or observed_dim != expected_dim:
            blockers.append(f"Embedding-Dimension {observed_dim} passt nicht zur erwarteten Dimension {expected_dim}.")
        if int(payload.get("image_count") or 0) != BM25_EXPECTED_DOCUMENT_COUNT:
            blockers.append(f"Index enthaelt nicht exakt {BM25_EXPECTED_DOCUMENT_COUNT} Bilder.")
        if int(payload.get("failed_image_count") or len(payload.get("failed_images") or [])) != 0:
            blockers.append("Index enthaelt fehlgeschlagene Bilder.")
        if payload.get("corpus_fingerprint") != dataset.corpus_fingerprint:
            blockers.append("Korpus-Fingerprint stimmt nicht.")
        if payload.get("metadata_sha256") != dataset.metadata_sha256:
            blockers.append("Metadata-SHA256 stimmt nicht.")
        if payload.get("image_manifest_sha256") != dataset.image_manifest_sha256:
            blockers.append("Image-Manifest-SHA256 stimmt nicht.")
        if payload.get("ordered_image_ids_sha256") != dataset.ordered_image_ids_sha256:
            blockers.append("Bildreihenfolge stimmt nicht.")
        if payload.get("model_config_sha256") != model_config_sha256(config):
            blockers.append("Index wurde mit einer anderen Modellkonfiguration erstellt.")
        if manifest_model:
            self._validate_against_manifest_model(config, payload, manifest_model, blockers)
        if matrix.ndim != 2:
            blockers.append("Embedding-Matrix ist nicht zweidimensional.")
        elif isinstance(records, list):
            if len(records) != matrix.shape[0]:
                blockers.append("Image-Records und Embeddings haben unterschiedliche Laengen.")
            if matrix.shape[1] != expected_dim:
                blockers.append("Embedding-Matrix hat falsche Dimension.")
            if not np.all(np.isfinite(matrix)):
                blockers.append("Embedding-Matrix enthaelt NaN oder Inf.")
            else:
                norms = np.linalg.norm(matrix.astype(np.float32), axis=1)
                if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
                    blockers.append("Embedding-Matrix ist nicht L2-normalisierbar.")
                elif not np.allclose(norms, 1.0, atol=1e-3, rtol=1e-3):
                    blockers.append("Embedding-Matrix ist nicht L2-normalisiert.")
        else:
            blockers.append("Index enthaelt keine Bildrecords.")

        result["index_valid"] = not blockers
        result["blockers"] = blockers
        return result

    @staticmethod
    def _validate_index_load_spec(config: Any, payload: dict[str, Any], blockers: list[str]) -> None:
        load_spec_type = payload.get("load_spec_type")
        if load_spec_type not in {"openai_clip", "open_clip_pretrained", "hf_transformers"}:
            blockers.append(f"Unbekannter load_spec_type im Index: {load_spec_type!r}.")
            return
        if load_spec_type != config.load_spec_type:
            blockers.append("load_spec_type im Index stimmt nicht.")
            return
        loader_name = payload.get("loader_name")
        pretrained = payload.get("pretrained")
        hf_model_id = payload.get("hf_model_id")
        if load_spec_type == "openai_clip":
            if not loader_name:
                blockers.append("loader_name fehlt fuer OpenAI CLIP.")
            elif loader_name != config.loader_name:
                blockers.append("loader_name im OpenAI-CLIP-Index stimmt nicht.")
            if pretrained != "openai" or pretrained != config.pretrained:
                blockers.append("pretrained muss fuer OpenAI CLIP exakt 'openai' sein.")
            if hf_model_id not in (None, ""):
                blockers.append("hf_model_id darf fuer OpenAI CLIP nicht gesetzt sein.")
            return
        if load_spec_type == "open_clip_pretrained":
            if not loader_name:
                blockers.append("loader_name fehlt fuer OpenCLIP.")
            elif loader_name != config.loader_name:
                blockers.append("loader_name im OpenCLIP-Index stimmt nicht.")
            if not pretrained:
                blockers.append("pretrained fehlt fuer OpenCLIP.")
            elif pretrained != config.pretrained:
                blockers.append("pretrained im OpenCLIP-Index stimmt nicht.")
            if config.hf_model_id and hf_model_id != config.hf_model_id:
                blockers.append("hf_model_id im OpenCLIP-Index stimmt nicht.")
            return
        if load_spec_type == "hf_transformers":
            if not hf_model_id:
                blockers.append("hf_model_id fehlt fuer Hugging-Face-Transformers-Modell.")
            elif hf_model_id != config.hf_model_id:
                blockers.append("hf_model_id im Hugging-Face-Index stimmt nicht.")
            if pretrained != config.pretrained:
                blockers.append("pretrained im Hugging-Face-Index stimmt nicht.")
            if loader_name not in (None, ""):
                blockers.append("loader_name darf fuer hf_transformers nicht kuenstlich gesetzt sein.")
            return

    def _clear_cache(self, model_id: str | None = None) -> None:
        if model_id is None:
            self._embedding_cache.clear()
            self._record_cache.clear()
            self._index_mtime.clear()
            return
        self._embedding_cache.pop(model_id, None)
        self._record_cache.pop(model_id, None)
        self._index_mtime.pop(model_id, None)

    def release_runtime_cache(self) -> bool:
        had_cache = bool(self._embedding_cache or self._record_cache or self._index_mtime)
        self._clear_cache()
        return had_cache

    @staticmethod
    def _write_index_files(
        model_id: str,
        embedding_matrix: np.ndarray,
        payload: dict[str, Any],
        *,
        atomic: bool,
    ) -> None:
        embeddings_path = model_embeddings_path(model_id)
        index_path = model_index_path(model_id)
        if not atomic:
            np.save(embeddings_path, embedding_matrix)
            index_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            return

        tmp_embeddings = embeddings_path.with_name(f"{embeddings_path.stem}.tmp{embeddings_path.suffix}")
        tmp_index = index_path.with_name(f"{index_path.stem}.tmp{index_path.suffix}")
        try:
            np.save(tmp_embeddings, embedding_matrix)
            tmp_index.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_embeddings.replace(embeddings_path)
            tmp_index.replace(index_path)
        except Exception:
            tmp_embeddings.unlink(missing_ok=True)
            tmp_index.unlink(missing_ok=True)
            raise

    @staticmethod
    def _validate_against_manifest_model(
        config: Any,
        payload: dict[str, Any],
        manifest_model: dict[str, Any],
        blockers: list[str],
    ) -> None:
        manifest_family = manifest_model.get("family")
        if manifest_family and manifest_family != config.model_family:
            blockers.append("Manifest-Familie passt nicht zur Registry.")
        manifest_resolution = manifest_model.get("resolution")
        if manifest_resolution is not None and str(manifest_resolution) != str(config.input_resolution):
            blockers.append("Manifest-Aufloesung passt nicht zur Registry.")
        manifest_patch_size = manifest_model.get("patch_size")
        if manifest_patch_size is not None and int(manifest_patch_size) != int(config.patch_size or 0):
            blockers.append("Manifest-Patchgroesse passt nicht zur Registry.")
        manifest_dim = manifest_model.get("expected_embedding_dim")
        if manifest_dim is not None and int(manifest_dim) != int(config.expected_embedding_dim or config.embedding_dim or 0):
            blockers.append("Manifest-Embedding-Dimension passt nicht zur Registry.")
        manifest_loader = manifest_model.get("loader_name")
        if manifest_loader is not None and manifest_loader != config.loader_name:
            blockers.append("Manifest-loader_name passt nicht zur Registry.")
        manifest_pretrained = manifest_model.get("pretrained")
        if manifest_pretrained is not None and manifest_pretrained != config.pretrained:
            blockers.append("Manifest-Checkpoint passt nicht zur Registry.")
        manifest_hf = manifest_model.get("hf_model_id")
        if manifest_hf is not None and (payload.get("hf_model_id") or None) != manifest_hf:
            blockers.append("Manifest-hf_model_id passt nicht zum Index.")

    @staticmethod
    def _discover_images() -> list[Path]:
        if not IMAGES_DIR.exists():
            return []
        return sorted(
            [
                path
                for path in IMAGES_DIR.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ],
            key=lambda path: path.relative_to(IMAGES_DIR).as_posix().lower(),
        )

    @staticmethod
    def _read_index_payload(model_id: str | None = None) -> dict[str, Any]:
        config = get_model_config(model_id or DEFAULT_MODEL_ID)
        return json.loads(model_index_path(config.model_id).read_text(encoding="utf-8"))

    @staticmethod
    def _validated_single_embedding(embedding: np.ndarray) -> np.ndarray:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vector.size == 0:
            raise ValueError("Empty image embedding.")
        if not np.all(np.isfinite(vector)):
            raise ValueError("Image embedding contains NaN or Inf.")
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Image embedding has invalid norm.")
        return (vector / norm).astype(np.float32)

    @staticmethod
    def _validate_index_files(model_id: str) -> tuple[bool, str | None, dict[str, Any]]:
        embeddings_path = model_embeddings_path(model_id)
        index_path = model_index_path(model_id)
        if not embeddings_path.exists() or not index_path.exists():
            return False, "Index files are missing.", {}
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"Index metadata cannot be read: {exc}", {}
        try:
            embeddings = np.load(embeddings_path)
        except Exception as exc:
            return False, f"Embedding file cannot be read: {exc}", payload
        return IndexService._validate_index_payload(embeddings, payload, model_id)

    @staticmethod
    def _validate_index_payload(
        embeddings: np.ndarray,
        payload: dict[str, Any],
        model_id: str,
    ) -> tuple[bool, str | None, dict[str, Any]]:
        records = payload.get("images", [])
        if payload.get("model_id") != model_id:
            return False, "Index metadata belongs to a different model.", payload
        matrix = np.asarray(embeddings)
        if matrix.ndim != 2:
            return False, "Embedding matrix is not two-dimensional.", payload
        if matrix.size == 0 or matrix.shape[0] == 0:
            return False, "Embedding matrix is empty.", payload
        if not isinstance(records, list) or len(records) == 0:
            return False, "Index contains no image records.", payload
        if len(records) != matrix.shape[0]:
            return False, "Image record count does not match embedding count.", payload
        embedding_dim = int(payload.get("embedding_dim") or 0)
        image_count = int(payload.get("image_count") or 0)
        if image_count <= 0:
            return False, "Index image_count is zero.", payload
        if image_count != len(records):
            return False, "Index image_count does not match record count.", payload
        if embedding_dim <= 0 or matrix.shape[1] != embedding_dim:
            return False, "Embedding dimension is invalid.", payload
        if not np.all(np.isfinite(matrix)):
            return False, "Embedding matrix contains NaN or Inf.", payload
        norms = np.linalg.norm(matrix.astype(np.float32), axis=1)
        if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
            return False, "Embedding matrix contains invalid norms.", payload
        return True, None, payload

    @staticmethod
    def _load_metadata() -> dict[str, dict[str, Any]]:
        if not METADATA_PATH.exists():
            return {}

        frame = pd.read_csv(METADATA_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        metadata: dict[str, dict[str, Any]] = {}
        for row in frame.to_dict(orient="records"):
            cleaned = {str(key): value for key, value in row.items() if str(value).strip() != ""}
            filename = cleaned.get("filename")
            if filename:
                metadata[str(filename)] = cleaned
                metadata[Path(str(filename)).name] = cleaned
        return metadata

    @staticmethod
    def _metadata_for_image(
        relative_filename: str,
        metadata_by_filename: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        metadata = metadata_by_filename.get(relative_filename)
        if metadata is None:
            metadata = metadata_by_filename.get(Path(relative_filename).name, {})
        return dict(metadata)

    @staticmethod
    def _software_versions() -> dict[str, str]:
        packages = ["numpy", "pandas", "pillow", "torch", "transformers", "open-clip-torch", "clip"]
        versions: dict[str, str] = {"python": platform.python_version()}
        for package in packages:
            try:
                versions[package] = importlib_metadata.version(package)
            except importlib_metadata.PackageNotFoundError:
                versions[package] = "not_installed"
        return versions

    @staticmethod
    def _cuda_version() -> str | None:
        try:
            import torch

            return getattr(torch.version, "cuda", None)
        except Exception:
            return None

    @staticmethod
    def _git_commit() -> str | None:
        try:
            from .config import PROJECT_ROOT

            completed = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return completed.stdout.strip() or None
        except Exception:
            return None
