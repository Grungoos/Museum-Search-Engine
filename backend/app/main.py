from __future__ import annotations

import logging
import csv
import json
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from .bm25_baseline_service import BM25BaselineService
from .config import CORS_ORIGINS, IMAGES_DIR, METADATA_PATH, SUPPORTED_IMAGE_EXTENSIONS, ensure_directories
from .evaluation_localization_de import localized_task_de
from .experiment_service import ExperimentService
from .index_service import IndexService
from .model_registry import DEFAULT_MODEL_ID, MAIN_EVALUATION_VLM_MODEL_IDS, get_model_config, list_model_configs
from .config import BM25_BASELINE_ID, BM25_COMPAT_MODEL_ID
from .experiment_manifest import MAIN_EVALUATION_SOURCE_FILTERS, MAIN_EVALUATION_TEXT_STRATEGY, MAIN_EVALUATION_TOP_K
from .preview_service import PreviewService
from .schemas import (
    BM25IndexBuildRequest,
    BM25IndexBuildResponse,
    BM25IndexStatusResponse,
    BM25SearchRequest,
    CatalogQuery,
    DatasetSourceInfo,
    ExperimentInitRequest,
    ExperimentInitResponse,
    AssignmentPrepareResponse,
    ExperimentJudgmentRequest,
    ExperimentJudgmentResponse,
    ExperimentManifestValidationResponse,
    ExperimentMetricsResponse,
    ExperimentStatusResponse,
    BlindedEvaluationItem,
    RaterStatusResponse,
    HealthResponse,
    ImageSearchRequest,
    IndexBuildRequest,
    IndexBuildResponse,
    IndexStatusResponse,
    MainEvaluationStatusResponse,
    MainEvaluationQuery,
    MainEvaluationReference,
    MainEvaluationImageSearchRequest,
    MainEvaluationTextSearchRequest,
    ModelInfo,
    SearchRequest,
    SearchResponse,
    SearchRunResponse,
    EvaluationRunsExecuteResponse,
    EvaluationRunsStatusResponse,
    RaterProfileCreate,
    RaterProfileResponse,
    RaterProfileUpdate,
)
from .search_service import SearchService
from .services.model_factory import ModelFactory
from .source_utils import source_info_from_metadata

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ensure_directories()

model_factory = ModelFactory()
index_service = IndexService(model_factory)
search_service = SearchService(model_factory, index_service)
preview_service = PreviewService()
bm25_service = BM25BaselineService()
experiment_service = ExperimentService(
    index_service=index_service,
    bm25_service=bm25_service,
    search_service=search_service,
)

app = FastAPI(title="CLIP + SigLIP 2 Museum Search API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": "CLIP + SigLIP 2 Museum Search API",
        "status": "ok",
        "docs": "/docs",
        "health": "/api/health",
        "models": "/api/models",
    }


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    default_config = get_model_config(DEFAULT_MODEL_ID)
    status = index_service.get_status(DEFAULT_MODEL_ID)
    return HealthResponse(
        status="ok",
        device=model_factory.get_device(),
        model_name=default_config.display_name,
        default_model_id=default_config.model_id,
        default_model_name=default_config.display_name,
        default_model_family=default_config.model_family,
        default_hf_model_id=default_config.hf_model_id,
        indexed_images=status.image_count,
    )


@app.get("/api/models", response_model=list[ModelInfo])
def list_models() -> list[dict[str, object]]:
    return [config.public_dict() for config in list_model_configs()]


@app.get("/api/dataset/sources", response_model=list[DatasetSourceInfo])
def dataset_sources() -> list[DatasetSourceInfo]:
    metadata_by_filename = _load_metadata_by_filename()
    counts: dict[str, dict[str, object]] = {}
    image_paths = (
        sorted(
            [
                path
                for path in IMAGES_DIR.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ],
            key=lambda path: path.relative_to(IMAGES_DIR).as_posix().lower(),
        )
        if IMAGES_DIR.exists()
        else []
    )
    for image_path in image_paths:
        relative_filename = image_path.relative_to(IMAGES_DIR).as_posix()
        metadata = metadata_by_filename.get(relative_filename) or metadata_by_filename.get(image_path.name) or {}
        source_key, label = source_info_from_metadata(metadata, relative_filename)
        entry = counts.setdefault(source_key, {"source_key": source_key, "label": label, "count": 0})
        entry["count"] = int(entry["count"]) + 1

    return [
        DatasetSourceInfo(**entry)
        for entry in sorted(
            counts.values(),
            key=lambda item: (-int(item["count"]), str(item["label"]).lower()),
        )
    ]


@app.get("/api/models/{model_id}/status", response_model=IndexStatusResponse)
def model_status(model_id: str) -> IndexStatusResponse:
    try:
        return index_service.get_status(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/index/build", response_model=IndexBuildResponse)
def build_index(request: IndexBuildRequest = IndexBuildRequest()) -> IndexBuildResponse:
    try:
        return index_service.build_index(
            model_id=request.model_id,
            force_rebuild=request.force_rebuild,
            strict_mode=request.strict_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Index build failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/index/status", response_model=IndexStatusResponse)
def index_status(model_id: str = DEFAULT_MODEL_ID) -> IndexStatusResponse:
    try:
        return index_service.get_status(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/baselines/bm25/status", response_model=BM25IndexStatusResponse)
def bm25_status() -> BM25IndexStatusResponse:
    return bm25_service.status()


@app.post("/api/baselines/bm25/build", response_model=BM25IndexBuildResponse)
def build_bm25_index(request: BM25IndexBuildRequest = BM25IndexBuildRequest()) -> BM25IndexBuildResponse:
    try:
        return bm25_service.build_index(force_rebuild=request.force_rebuild)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("BM25 baseline build failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    try:
        return search_service.search(
            request.query.strip(),
            request.top_k,
            model_id=request.model_id,
            save_run=request.save_run,
            query_id=request.query_id,
            query_type=request.query_type,
            text_strategy=request.text_strategy,
            source_filters=request.source_filters,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Search failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/search/bm25", response_model=SearchResponse)
def search_bm25(request: BM25SearchRequest) -> SearchResponse:
    try:
        return bm25_service.search(
            query=request.query.strip(),
            top_k=request.top_k,
            save_run=request.save_run,
            query_id=request.query_id,
            query_type=request.query_type,
            source_filters=request.source_filters,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("BM25 search failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/search/by-image", response_model=SearchResponse)
def search_by_image(request: ImageSearchRequest) -> SearchResponse:
    if not (request.reference_image_id or request.reference_filename):
        raise HTTPException(status_code=400, detail="Bitte zuerst ein Referenzbild auswählen.")
    try:
        return search_service.search_by_image(
            model_id=request.model_id,
            reference_image_id=request.reference_image_id,
            reference_filename=request.reference_filename,
            top_k=request.top_k,
            save_run=request.save_run,
            query_id=request.query_id,
            query_type=request.query_type,
            source_filters=request.source_filters,
            exclude_reference_image=request.exclude_reference_image,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Image-to-image search failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/search/save-run", response_model=SearchResponse)
def save_search_run(response: SearchResponse) -> SearchResponse:
    try:
        if response.retrieval_method == "metadata_keyword_baseline":
            return bm25_service.save_search_run(response)
        return search_service.save_search_run(response)
    except Exception as exc:
        logger.exception("Saving search run failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/images/{filename:path}")
def get_image(filename: str) -> FileResponse:
    try:
        image_path = (IMAGES_DIR / filename).resolve()
        image_path.relative_to(IMAGES_DIR.resolve())
    except Exception as exc:
        raise HTTPException(status_code=404, detail="Image not found.") from exc

    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(str(image_path), headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/previews/{filename:path}")
def get_preview(filename: str) -> FileResponse:
    try:
        preview_path = preview_service.get_preview_path(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Preview generation failed for %s", filename)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return FileResponse(
        str(preview_path),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@app.get("/api/queries", response_model=list[CatalogQuery])
def get_queries() -> list[CatalogQuery]:
    try:
        return search_service.load_queries()
    except Exception as exc:
        logger.exception("Could not load query catalog.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/search/run-catalog", response_model=SearchRunResponse)
def run_catalog(model_id: str = DEFAULT_MODEL_ID) -> SearchRunResponse:
    try:
        return search_service.run_catalog(model_id=model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Catalog run failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/search/bm25/run-catalog", response_model=SearchRunResponse)
def run_bm25_catalog() -> SearchRunResponse:
    try:
        return bm25_service.run_catalog()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("BM25 catalog run failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/experiments/status", response_model=ExperimentStatusResponse)
def experiment_status() -> ExperimentStatusResponse:
    return ExperimentStatusResponse(**experiment_service.status())


@app.get("/api/main-evaluation/status", response_model=MainEvaluationStatusResponse)
def main_evaluation_status() -> MainEvaluationStatusResponse:
    return MainEvaluationStatusResponse(**experiment_service.main_evaluation_status())


@app.get("/api/main-evaluation/references", response_model=list[MainEvaluationReference])
def main_evaluation_references() -> list[MainEvaluationReference]:
    status = experiment_service.main_evaluation_status()
    reference_status = status.get("reference_catalog") if isinstance(status.get("reference_catalog"), dict) else {}
    if not reference_status.get("valid"):
        reasons = reference_status.get("blocking_reasons") if isinstance(reference_status.get("blocking_reasons"), list) else []
        raise HTTPException(status_code=409, detail="Referenzbildkatalog ist nicht gueltig: " + "; ".join(map(str, reasons)))
    manifest = _load_active_manifest()
    path = _resolve_catalog_path(manifest, "reference_catalog", "reference_catalog_path")
    payload = json.loads(path.read_text(encoding="utf-8"))
    references = payload.get("references") if isinstance(payload, dict) else None
    if not isinstance(references, list):
        raise HTTPException(status_code=409, detail="Auswertungsbezogener Referenzbildkatalog ist nicht validierbar.")
    response: list[MainEvaluationReference] = []
    for item in references:
        if not isinstance(item, dict):
            continue
        filename = str(item.get("filename") or "")
        encoded = quote(filename, safe="/")
        localized = localized_task_de(f"image_{item.get('reference_id')}")
        response.append(
            MainEvaluationReference(
                reference_id=str(item.get("reference_id") or ""),
                image_id=str(item.get("image_id") or ""),
                title=str(item.get("title") or ""),
                source=str(item.get("source") or ""),
                primary_image_type=str(item.get("primary_image_type") or ""),
                reference_group=str(item.get("reference_group") or ""),
                reference_role=str(item.get("reference_role") or ""),
                primary_similarity_dimension=localized["information_need"],
                secondary_similarity_dimensions=[
                    str(value)
                    for value in item.get("secondary_similarity_dimensions", [])
                    if str(value).strip()
                ],
                expected_difficulty=str(item.get("expected_difficulty") or ""),
                relevance_criteria=localized["relevance_criteria"],
                image_url=f"/api/images/{encoded}",
                preview_url=f"/api/previews/{encoded}",
            )
        )
    return response


@app.get("/api/main-evaluation/queries", response_model=list[MainEvaluationQuery])
def main_evaluation_queries() -> list[MainEvaluationQuery]:
    status = experiment_service.main_evaluation_status()
    query_status = status.get("query_catalog") if isinstance(status.get("query_catalog"), dict) else {}
    if not query_status.get("valid"):
        reasons = query_status.get("blocking_reasons") if isinstance(query_status.get("blocking_reasons"), list) else []
        raise HTTPException(status_code=409, detail="Der auswertungsbezogene Querykatalog ist nicht gültig: " + "; ".join(map(str, reasons)))
    manifest = _load_active_manifest()
    path = _resolve_catalog_path(manifest, "query_catalog", "query_catalog_path")
    payload = json.loads(path.read_text(encoding="utf-8"))
    queries = payload.get("queries") if isinstance(payload, dict) else None
    expected_ids = [f"Q{index:02d}" for index in range(1, 31)]
    if not isinstance(queries, list) or len(queries) != 30:
        raise HTTPException(status_code=409, detail="Der eingefrorene auswertungsbezogene Querykatalog muss exakt 30 Anfragen enthalten.")
    if [str(item.get("query_id") or "") for item in queries if isinstance(item, dict)] != expected_ids:
        raise HTTPException(status_code=409, detail="Die evaluationen Suchanfragen müssen vollständig in der Reihenfolge Q01 bis Q30 vorliegen.")
    try:
        return [
            MainEvaluationQuery(
                query_id=str(item["query_id"]),
                query_text=str(item["query_text"]),
                query_type=str(item["query_type"]),
                information_need=localized_task_de(f"text_{item['query_id']}")["information_need"],
                relevance_criteria=localized_task_de(f"text_{item['query_id']}")["relevance_criteria"],
                capability_tags=[str(value) for value in item.get("capability_tags", [])],
                progression_group=str(item.get("progression_group") or "") or None,
            )
            for item in queries
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail="Der auswertungsbezogene Querykatalog enthält einen ungültigen Eintrag.") from exc


@app.post("/api/main-evaluation/search/text", response_model=SearchResponse)
def main_evaluation_text_search(request: MainEvaluationTextSearchRequest) -> SearchResponse:
    status = experiment_service.main_evaluation_status()
    _ensure_evaluation_scenario_ready(status, "text_to_image")
    _validate_evaluation_common(request.top_k, request.source_filters, request.text_strategy)
    manifest = _load_active_manifest()
    query = _evaluation_query_by_id(manifest, request.query_id)
    model_id = request.model_id
    try:
        if model_id in MAIN_EVALUATION_VLM_MODEL_IDS:
            response = search_service.search(
                str(query["query_text"]),
                MAIN_EVALUATION_TOP_K,
                model_id=model_id,
                save_run=False,
                query_id=str(query["query_id"]),
                query_type=str(query.get("query_type") or "evaluation_text"),
                text_strategy=MAIN_EVALUATION_TEXT_STRATEGY,
                source_filters=list(MAIN_EVALUATION_SOURCE_FILTERS),
            )
        elif model_id in {BM25_BASELINE_ID, BM25_COMPAT_MODEL_ID}:
            response = bm25_service.search(
                query=str(query["query_text"]),
                top_k=MAIN_EVALUATION_TOP_K,
                save_run=False,
                query_id=str(query["query_id"]),
                query_type=str(query.get("query_type") or "evaluation_text"),
                source_filters=list(MAIN_EVALUATION_SOURCE_FILTERS),
            )
            response.text_strategy = MAIN_EVALUATION_TEXT_STRATEGY
            response.prompts_used = [str(query["query_text"])]
        else:
            raise HTTPException(status_code=422, detail="Modell ist fuer die auswertungsbezogene Text-zu-Bild-Auswertung nicht zugelassen.")
        _apply_evaluation_metadata(response, status)
        if request.save_run:
            response = bm25_service.save_search_run(response) if response.model_id == BM25_COMPAT_MODEL_ID else search_service.save_search_run(response)
            experiment_service.record_evaluation_run(
                experiment_id=str(response.experiment_id or manifest["experiment_id"]),
                task={
                    "task_id": f"text_{query['query_id']}",
                    "search_mode": "text_to_image",
                    "query_id": str(query["query_id"]),
                    "query_text": str(query["query_text"]),
                    "query_type": str(query.get("query_type") or ""),
                    "information_need": str(query.get("information_need") or ""),
                    "relevance_criteria": query.get("relevance_criteria") or {},
                },
                response=response,
            )
        return response
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/main-evaluation/search/image", response_model=SearchResponse)
def main_evaluation_image_search(request: MainEvaluationImageSearchRequest) -> SearchResponse:
    status = experiment_service.main_evaluation_status()
    _ensure_evaluation_scenario_ready(status, "image_to_image")
    if request.top_k != MAIN_EVALUATION_TOP_K:
        raise HTTPException(status_code=422, detail="Auswertungsbezogene Bild-zu-Bild-Auswertung akzeptiert nur top_k = 10.")
    if tuple(request.source_filters) != MAIN_EVALUATION_SOURCE_FILTERS:
        raise HTTPException(status_code=422, detail="Auswertungsbezogene Bild-zu-Bild-Auswertung akzeptiert nur met und cleveland.")
    if request.exclude_reference_image is not True:
        raise HTTPException(status_code=422, detail="Das Referenzbild muss in der evaluationen Bild-zu-Bild-Auswertung ausgeschlossen werden.")
    if request.model_id not in MAIN_EVALUATION_VLM_MODEL_IDS:
        raise HTTPException(status_code=422, detail="BM25 oder ein freies Modell ist fuer Bild-zu-Bild nicht zugelassen.")
    manifest = _load_active_manifest()
    reference = _evaluation_reference_by_id(manifest, request.reference_id)
    try:
        response = search_service.search_by_image(
            model_id=request.model_id,
            reference_image_id=str(reference.get("image_id") or ""),
            reference_filename=str(reference.get("filename") or ""),
            top_k=MAIN_EVALUATION_TOP_K,
            save_run=False,
            query_id=str(reference.get("reference_id") or ""),
            query_type="evaluation_image_to_image",
            source_filters=list(MAIN_EVALUATION_SOURCE_FILTERS),
            exclude_reference_image=True,
        )
        _apply_evaluation_metadata(response, status)
        if request.save_run:
            response = search_service.save_search_run(response)
            experiment_service.record_evaluation_run(
                experiment_id=str(response.experiment_id or manifest["experiment_id"]),
                task={
                    "task_id": f"image_{reference['reference_id']}",
                    "search_mode": "image_to_image",
                    "reference_id": str(reference["reference_id"]),
                    "reference_image_id": str(reference.get("image_id") or ""),
                    "reference_filename": str(reference.get("filename") or ""),
                    "reference_group": str(reference.get("reference_group") or ""),
                    "query_type": "evaluation_image_to_image",
                    "information_need": str(reference.get("primary_similarity_dimension") or ""),
                    "relevance_criteria": reference.get("relevance_criteria") or {},
                },
                response=response,
            )
        return response
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/experiments/validate-manifest", response_model=ExperimentManifestValidationResponse)
def validate_experiment_manifest() -> ExperimentManifestValidationResponse:
    return ExperimentManifestValidationResponse(**experiment_service.validate_manifest())


@app.post("/api/experiments/init", response_model=ExperimentInitResponse)
def init_experiment(request: ExperimentInitRequest = ExperimentInitRequest()) -> ExperimentInitResponse:
    try:
        return ExperimentInitResponse(**experiment_service.initialize(force_recreate=request.force_recreate))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/experiments/{experiment_id}/assignments/prepare", response_model=AssignmentPrepareResponse)
def prepare_experiment_assignments(experiment_id: str) -> AssignmentPrepareResponse:
    try:
        return AssignmentPrepareResponse(**experiment_service.prepare_assignments(experiment_id=experiment_id))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/experiments/{experiment_id}/evaluation-runs/status", response_model=EvaluationRunsStatusResponse)
def evaluation_runs_status(experiment_id: str) -> EvaluationRunsStatusResponse:
    try:
        return EvaluationRunsStatusResponse(**experiment_service.evaluation_runs_status(experiment_id=experiment_id))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/experiments/{experiment_id}/evaluation-runs/execute", response_model=EvaluationRunsExecuteResponse)
def execute_evaluation_runs(experiment_id: str) -> EvaluationRunsExecuteResponse:
    try:
        return EvaluationRunsExecuteResponse(**experiment_service.execute_evaluation_runs(experiment_id=experiment_id))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post(
    "/api/experiments/{experiment_id}/raters",
    response_model=RaterProfileResponse,
)
def create_rater_profile(experiment_id: str, request: RaterProfileCreate) -> RaterProfileResponse:
    try:
        return RaterProfileResponse(**experiment_service.create_rater_profile(
            experiment_id=experiment_id,
            role=request.role,
            display_name=request.display_name,
        ))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/experiments/{experiment_id}/raters/status", response_model=list[RaterStatusResponse])
def experiment_rater_status(experiment_id: str) -> list[RaterStatusResponse]:
    try:
        return [RaterStatusResponse(**item) for item in experiment_service.rater_status(experiment_id=experiment_id)]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.put(
    "/api/experiments/{experiment_id}/raters/{rater_id}/profile",
    response_model=RaterProfileResponse,
)
def update_rater_profile(
    experiment_id: str, rater_id: str, request: RaterProfileUpdate
) -> RaterProfileResponse:
    try:
        return RaterProfileResponse(**experiment_service.update_rater_profile(
            experiment_id=experiment_id,
            rater_id=rater_id,
            display_name=request.display_name,
        ))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/experiments/{experiment_id}/blind-queue", response_model=list[BlindedEvaluationItem])
def blinded_queue(experiment_id: str, rater_id: str, limit: int = 1) -> list[BlindedEvaluationItem]:
    try:
        return [
            BlindedEvaluationItem(**item)
            for item in experiment_service.blinded_queue(
                experiment_id=experiment_id, rater_id=rater_id, limit=min(max(limit, 1), 1)
            )
        ]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/experiments/{experiment_id}/blind-preview/{assignment_id}")
def blinded_preview(experiment_id: str, assignment_id: str, rater_id: str) -> FileResponse:
    return _blinded_preview_response(experiment_id, assignment_id, rater_id, reference=False)


@app.get("/api/experiments/{experiment_id}/blind-reference-preview/{assignment_id}")
def blinded_reference_preview(experiment_id: str, assignment_id: str, rater_id: str) -> FileResponse:
    return _blinded_preview_response(experiment_id, assignment_id, rater_id, reference=True)


@app.post("/api/experiments/{experiment_id}/judgments", response_model=ExperimentJudgmentResponse)
def save_experiment_judgment(experiment_id: str, request: ExperimentJudgmentRequest) -> ExperimentJudgmentResponse:
    try:
        judgment_id = experiment_service.save_judgment(
            experiment_id=experiment_id,
            assignment_id=request.assignment_id,
            rater_id=request.rater_id,
            relevance=request.relevance,
            error_type=request.error_type,
            comment=request.comment,
        )
        return ExperimentJudgmentResponse(status="saved", judgment_id=judgment_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/experiments/{experiment_id}/judgments/export")
def experiment_judgments_export(experiment_id: str, format: str = "json") -> Response:
    try:
        content, media_type, filename = experiment_service.judgment_export(
            experiment_id=experiment_id, format_name=format
        )
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"},
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/experiments/{experiment_id}/judgments/provenance/export")
def experiment_judgment_provenance_export(experiment_id: str, format: str = "json") -> Response:
    try:
        content, media_type, filename = experiment_service.provenance_export(
            experiment_id=experiment_id, format_name=format
        )
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"},
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        status_code = 409 if "vollwertigen Bewertung" in str(exc) else 400
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc


@app.get("/api/experiments/{experiment_id}/judgments/full-export")
def experiment_full_judgment_export(experiment_id: str) -> Response:
    try:
        content, media_type, filename = experiment_service.full_judgment_export(experiment_id=experiment_id)
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"},
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/experiments/{experiment_id}/agreement")
def experiment_agreement(experiment_id: str) -> dict[str, object]:
    try:
        return experiment_service.agreement(experiment_id=experiment_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/experiments/{experiment_id}/agreement/export")
def experiment_agreement_export(experiment_id: str, format: str = "json") -> Response:
    try:
        content, media_type, filename = experiment_service.agreement_export(experiment_id=experiment_id, format_name=format)
        return Response(content=content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{filename}"'})
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/experiments/{experiment_id}/metrics", response_model=ExperimentMetricsResponse)
def experiment_metrics(experiment_id: str) -> ExperimentMetricsResponse:
    try:
        return ExperimentMetricsResponse(**experiment_service.metrics(experiment_id=experiment_id))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _blinded_preview_response(experiment_id: str, assignment_id: str, rater_id: str, *, reference: bool) -> FileResponse:
    try:
        filename = experiment_service.blind_preview_filename(
            experiment_id=experiment_id, assignment_id=assignment_id, rater_id=rater_id, reference=reference
        )
        preview_path = preview_service.get_preview_path(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Blind preview not available.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Blinded preview generation failed")
        raise HTTPException(status_code=500, detail="Blind preview could not be generated.") from exc
    return FileResponse(
        str(preview_path),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=86400"},
    )


def _validate_evaluation_common(top_k: int, source_filters: list[str], text_strategy: str) -> None:
    if top_k != MAIN_EVALUATION_TOP_K:
        raise HTTPException(status_code=422, detail="Auswertung akzeptiert nur top_k = 10.")
    if text_strategy != MAIN_EVALUATION_TEXT_STRATEGY:
        raise HTTPException(status_code=422, detail="Auswertung akzeptiert nur text_strategy = raw.")
    if tuple(source_filters) != MAIN_EVALUATION_SOURCE_FILTERS:
        raise HTTPException(status_code=422, detail="Auswertung akzeptiert nur die Quellen met und cleveland.")


def _load_active_manifest() -> dict[str, object]:
    return json.loads(experiment_service.manifest_path.read_text(encoding="utf-8"))


def _ensure_evaluation_scenario_ready(status: dict[str, object], scenario: str) -> None:
    policy = status.get("execution_policy") if isinstance(status.get("execution_policy"), dict) else {}
    require_full = policy.get("require_full_experiment_freeze_before_any_run") is not False
    if require_full and not status.get("full_experiment_ready"):
        reasons = status.get("blockers") if isinstance(status.get("blockers"), list) else []
        raise HTTPException(
            status_code=409,
            detail="Auswertung ist bis zum vollständigen Freeze beider Szenarien blockiert: " + "; ".join(map(str, reasons)),
        )
    ready_key = "text_to_image_ready" if scenario == "text_to_image" else "image_to_image_ready"
    blockers_key = "text_to_image_blockers" if scenario == "text_to_image" else "image_to_image_blockers"
    if not status.get(ready_key):
        reasons = status.get(blockers_key) if isinstance(status.get(blockers_key), list) else []
        label = "Text-zu-Bild" if scenario == "text_to_image" else "Bild-zu-Bild"
        raise HTTPException(status_code=409, detail=f"{label} ist blockiert: " + "; ".join(map(str, reasons)))


def _resolve_backend_manifest_path(manifest: dict[str, object], key: str) -> Path:
    value = manifest.get(key)
    if not value:
        raise HTTPException(status_code=409, detail=f"{key} ist im Experimentmanifest nicht gesetzt.")
    path = Path(str(value))
    if path.is_absolute():
        return path
    from .config import BACKEND_DIR

    return (BACKEND_DIR / path).resolve()


def _resolve_catalog_path(manifest: dict[str, object], catalog_key: str, legacy_key: str) -> Path:
    catalogs = manifest.get("catalogs") if isinstance(manifest.get("catalogs"), dict) else {}
    catalog = catalogs.get(catalog_key) if isinstance(catalogs.get(catalog_key), dict) else {}
    value = catalog.get("path") or manifest.get(legacy_key)
    if not value:
        raise HTTPException(status_code=409, detail=f"{catalog_key}.path ist im Experimentmanifest nicht gesetzt.")
    path = Path(str(value))
    if path.is_absolute():
        return path
    from .config import BACKEND_DIR

    return (BACKEND_DIR / path).resolve()


def _evaluation_query_by_id(manifest: dict[str, object], query_id: str) -> dict[str, object]:
    path = _resolve_catalog_path(manifest, "query_catalog", "query_catalog_path")
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("queries") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise HTTPException(status_code=409, detail="Querykatalog der Auswertung ist nicht validierbar.")
    for item in items:
        if isinstance(item, dict) and str(item.get("query_id") or "") == query_id:
            return {str(key): value for key, value in item.items()}
    raise HTTPException(status_code=422, detail="query_id ist nicht im eingefrorenen Querykatalog enthalten.")


def _evaluation_reference_by_id(manifest: dict[str, object], reference_id: str) -> dict[str, object]:
    path = _resolve_catalog_path(manifest, "reference_catalog", "reference_catalog_path")
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("references") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise HTTPException(status_code=409, detail="Auswertungsbezogener Referenzbildkatalog ist nicht validierbar.")
    for item in items:
        if isinstance(item, dict) and str(item.get("reference_id") or "") == reference_id:
            return {str(key): value for key, value in item.items()}
    raise HTTPException(status_code=422, detail="reference_id ist nicht im eingefrorenen Referenzbildkatalog enthalten.")


def _apply_evaluation_metadata(response: SearchResponse, status: dict[str, object]) -> None:
    manifest = status.get("manifest", {}) if isinstance(status.get("manifest"), dict) else {}
    response.experiment_id = str(manifest.get("experiment_id") or "")
    response.manifest_digest = str(manifest.get("digest") or "")
    response.evaluation_mode = "evaluation_main"
    response.exact_model_id = response.model_id
    if response.text_strategy == MAIN_EVALUATION_TEXT_STRATEGY and response.search_mode == "text_to_image":
        response.prompts_used = [response.query]


def _load_metadata_by_filename() -> dict[str, dict[str, str]]:
    if not METADATA_PATH.exists():
        return {}
    with METADATA_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    metadata: dict[str, dict[str, str]] = {}
    for row in rows:
        cleaned = {str(key): str(value) for key, value in row.items() if str(value or "").strip()}
        filename = cleaned.get("filename")
        if not filename:
            continue
        metadata[filename] = cleaned
        metadata[Path(filename).name] = cleaned
    return metadata
