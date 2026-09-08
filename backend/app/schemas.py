from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .model_registry import DEFAULT_MODEL_ID
from .config import (
    BM25_BASELINE_ID,
    BM25_BASELINE_VERSION,
    BM25_DISPLAY_NAME,
    BM25_RETRIEVAL_METHOD,
    BM25_RETRIEVAL_METHOD_LABEL,
    BM25_SCORE_TYPE,
)


class ModelInfo(BaseModel):
    model_id: str
    display_name: str
    model_family: str
    provider: str
    hf_model_id: str | None = None
    architecture: str
    input_resolution: str
    resolution: str | None = None
    pretrained: str
    embedding_dim: int | None = None
    expected_embedding_dim: int | None = None
    vision_size_class: str | None = None
    patch_size: int | None = None
    vision_layers: int | None = None
    vision_width: int | None = None
    vision_heads: int | None = None
    image_patch_count: int | None = None
    text_context_length: int | None = None
    main_evaluation_model: bool = False
    main_evaluation_order: int | None = None
    load_spec_type: str | None = None
    description: str
    recommended_use: str
    speed_hint: str
    is_experimental: bool = False
    requires_transformers: bool
    requires_open_clip: bool = False
    requires_clip_package: bool = False
    experimental: bool = False


class HealthResponse(BaseModel):
    status: str
    device: str
    model_name: str
    default_model_id: str = DEFAULT_MODEL_ID
    default_model_name: str
    default_model_family: str
    default_hf_model_id: str | None = None
    indexed_images: int


class IndexBuildRequest(BaseModel):
    model_id: str = DEFAULT_MODEL_ID
    force_rebuild: bool = False
    strict_mode: bool = False


class IndexBuildResponse(BaseModel):
    status: str
    message: str
    model_id: str
    model_name: str
    model_display_name: str
    model_family: str
    provider: str
    hf_model_id: str | None = None
    image_count: int
    failed_images: list[dict[str, str]] = Field(default_factory=list)
    created_at: str | None = None
    embedding_dim: int | None = None
    embedding_path: str | None = None
    corpus_fingerprint: str | None = None
    metadata_sha256: str | None = None
    indexed_images_fingerprint: str | None = None
    image_manifest_sha256: str | None = None
    ordered_image_ids_sha256: str | None = None
    index_schema_version: str | None = None
    model_config_sha256: str | None = None
    expected_embedding_dim: int | None = None
    observed_embedding_dim: int | None = None
    failed_image_count: int = 0


class IndexStatusResponse(BaseModel):
    exists: bool
    invalid: bool = False
    invalid_reason: str | None = None
    image_count: int = 0
    last_created_at: str | None = None
    model_id: str
    model_name: str
    model_display_name: str
    model_family: str
    provider: str
    hf_model_id: str | None = None
    architecture: str
    resolution: str | None = None
    pretrained: str
    device: str | None = None
    embedding_dim: int | None = None
    embedding_path: str | None = None
    metadata_path: str | None = None
    legacy_index: bool = False
    corpus_fingerprint: str | None = None
    current_corpus_fingerprint: str | None = None
    metadata_sha256: str | None = None
    indexed_images_fingerprint: str | None = None
    image_manifest_sha256: str | None = None
    ordered_image_ids_sha256: str | None = None
    index_schema_version: str | None = None
    model_config_sha256: str | None = None
    expected_embedding_dim: int | None = None
    observed_embedding_dim: int | None = None
    failed_image_count: int = 0
    loader_name: str | None = None
    patch_size: int | None = None
    vision_size_class: str | None = None
    input_resolution: str | None = None
    corpus_versions: dict[str, int] = Field(default_factory=dict)


class DatasetSourceInfo(BaseModel):
    source_key: str
    label: str
    count: int


class BM25IndexBuildRequest(BaseModel):
    force_rebuild: bool = False


class BM25IndexBuildResponse(BaseModel):
    status: str
    message: str
    baseline_id: str = BM25_BASELINE_ID
    baseline_version: str = BM25_BASELINE_VERSION
    retrieval_method: str = BM25_RETRIEVAL_METHOD
    retrieval_method_label: str = BM25_RETRIEVAL_METHOD_LABEL
    score_type: str = BM25_SCORE_TYPE
    document_count: int = 0
    created_at: str | None = None
    index_path: str | None = None
    corpus_fingerprint: str | None = None
    metadata_sha256: str | None = None
    image_manifest_sha256: str | None = None
    ordered_image_ids_sha256: str | None = None
    source_distribution: dict[str, int] = Field(default_factory=dict)
    corpus_versions: dict[str, int] = Field(default_factory=dict)
    bm25_parameters: dict[str, float] = Field(default_factory=dict)
    tokenizer_version: str | None = None
    search_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class BM25IndexStatusResponse(BaseModel):
    exists: bool
    invalid: bool = False
    invalid_reason: str | None = None
    baseline_id: str = BM25_BASELINE_ID
    baseline_version: str = BM25_BASELINE_VERSION
    retrieval_method: str = BM25_RETRIEVAL_METHOD
    retrieval_method_label: str = BM25_RETRIEVAL_METHOD_LABEL
    score_type: str = BM25_SCORE_TYPE
    document_count: int = 0
    created_at: str | None = None
    index_path: str | None = None
    corpus_fingerprint: str | None = None
    current_corpus_fingerprint: str | None = None
    metadata_sha256: str | None = None
    image_manifest_sha256: str | None = None
    ordered_image_ids_sha256: str | None = None
    source_distribution: dict[str, int] = Field(default_factory=dict)
    corpus_versions: dict[str, int] = Field(default_factory=dict)
    bm25_parameters: dict[str, float] = Field(default_factory=dict)
    tokenizer_version: str | None = None
    search_fields: list[str] = Field(default_factory=list)
    excluded_fields: list[str] = Field(default_factory=list)


class BM25SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=100)
    save_run: bool = False
    query_id: str | None = None
    query_type: str | None = None
    source_filters: list[str] | None = None


class SearchRequest(BaseModel):
    model_id: str = DEFAULT_MODEL_ID
    query: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=100)
    save_run: bool = False
    query_id: str | None = None
    query_type: str | None = None
    text_strategy: str = "template_ensemble"
    source_filters: list[str] | None = None


class ImageSearchRequest(BaseModel):
    model_id: str = DEFAULT_MODEL_ID
    reference_image_id: str | None = None
    reference_filename: str | None = None
    top_k: int = Field(default=10, ge=1, le=100)
    save_run: bool = False
    query_id: str | None = None
    query_type: str | None = "image_to_image"
    source_filters: list[str] | None = None
    exclude_reference_image: bool = True


class MainEvaluationTextSearchRequest(BaseModel):
    query_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    top_k: int = 10
    text_strategy: str = "raw"
    source_filters: list[str] = Field(default_factory=lambda: ["met", "cleveland"])
    save_run: bool = False


class MainEvaluationImageSearchRequest(BaseModel):
    reference_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    top_k: int = 10
    source_filters: list[str] = Field(default_factory=lambda: ["met", "cleveland"])
    exclude_reference_image: bool = True
    save_run: bool = False


class RelevanceCriteria(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    score_0: str = Field(alias="0")
    score_1: str = Field(alias="1")
    score_2: str = Field(alias="2")
    score_3: str = Field(alias="3")


class EvaluationQuery(BaseModel):
    query_id: str
    query_text: str
    query_type: str
    information_need: str
    relevance_criteria: RelevanceCriteria
    language: str
    is_compositional: bool
    capability_tags: list[str] = Field(default_factory=list)
    progression_group: str
    selection_basis: str
    corpus_check_status: str
    notes: str = ""


class EvaluationReference(BaseModel):
    reference_id: str
    image_id: str
    filename: str
    source: str
    primary_image_type: str
    reference_group: str
    title: str
    reference_role: str
    selection_reason: str
    primary_similarity_dimension: str
    secondary_similarity_dimensions: list[str] = Field(default_factory=list)
    expected_difficulty: str
    relevance_criteria: RelevanceCriteria
    known_difficulties: str
    audit_status: str
    reviewer: str
    review_date: str


class MainEvaluationReference(BaseModel):
    reference_id: str
    image_id: str
    title: str
    source: str
    primary_image_type: str
    reference_group: str
    reference_role: str
    primary_similarity_dimension: str
    secondary_similarity_dimensions: list[str] = Field(default_factory=list)
    expected_difficulty: str
    relevance_criteria: RelevanceCriteria
    image_url: str
    preview_url: str


class MainEvaluationQuery(BaseModel):
    query_id: str
    query_text: str
    query_type: str
    information_need: str
    relevance_criteria: dict[str, str]
    capability_tags: list[str] = Field(default_factory=list)
    progression_group: str | None = None


class SearchResult(BaseModel):
    rank: int
    image_id: str
    filename: str
    score: float
    image_url: str
    preview_url: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    run_id: str
    created_at: str
    query: str
    query_id: str | None = None
    query_type: str
    search_mode: str = "text_to_image"
    reference_image_id: str | None = None
    reference_filename: str | None = None
    reference_image_url: str | None = None
    reference_preview_url: str | None = None
    reference_metadata: dict[str, Any] = Field(default_factory=dict)
    top_k: int
    model_id: str
    model_name: str
    model_display_name: str
    model_family: str
    provider: str
    hf_model_id: str | None = None
    embedding_dim: int | None = None
    text_strategy: str = "template_ensemble"
    text_prompts_used: list[str] = Field(default_factory=list)
    prompts_used: list[str] = Field(default_factory=list)
    device: str
    index_created_at: str | None = None
    index_image_count: int
    index_schema_version: str | None = None
    model_config_sha256: str | None = None
    corpus_fingerprint: str | None = None
    metadata_sha256: str | None = None
    image_manifest_sha256: str | None = None
    ordered_image_ids_sha256: str | None = None
    experiment_id: str | None = None
    manifest_digest: str | None = None
    evaluation_mode: str | None = None
    exact_model_id: str | None = None
    resolved_checkpoint: str | None = None
    source_filters: list[str] = Field(default_factory=list)
    source_filter_labels: list[str] = Field(default_factory=list)
    candidate_count_after_filter: int = 0
    retrieval_method: str = "vlm_embedding"
    retrieval_method_label: str = "VLM-Embedding-Suche"
    score_type: str = "cosine_similarity"
    baseline_id: str | None = None
    baseline_version: str | None = None
    retrieval_parameters: dict[str, Any] = Field(default_factory=dict)
    saved: bool = False
    json_path: str | None = None
    csv_path: str | None = None
    results: list[SearchResult]


class CatalogQuery(BaseModel):
    query_id: str
    query_text: str
    query_type: str = "unspecified"


class SearchRunResponse(BaseModel):
    status: str
    query_count: int
    result_count: int
    model_id: str = DEFAULT_MODEL_ID
    model_display_name: str | None = None
    model_family: str | None = None
    provider: str | None = None
    hf_model_id: str | None = None
    retrieval_method: str = "vlm_embedding"
    retrieval_method_label: str = "VLM-Embedding-Suche"
    score_type: str = "cosine_similarity"
    baseline_id: str | None = None
    baseline_version: str | None = None
    run_ids: list[str] = Field(default_factory=list)
    json_path: str
    csv_path: str


class ExperimentManifestValidationResponse(BaseModel):
    valid: bool
    can_start: bool
    manifest_exists: bool
    manifest_path: str
    experiment_id: str | None = None
    title: str | None = None
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    dataset_fingerprint: dict[str, Any] = Field(default_factory=dict)
    manifest_summary: dict[str, Any] = Field(default_factory=dict)


class MainEvaluationManifestStatus(BaseModel):
    exists: bool
    valid: bool
    experiment_id: str | None = None
    digest: str | None = None
    path: str | None = None


class MainEvaluationCorpusStatus(BaseModel):
    image_count: int = 0
    corpus_fingerprint: str | None = None
    metadata_sha256: str | None = None
    image_manifest_sha256: str | None = None
    ordered_image_ids_sha256: str | None = None
    valid: bool = False
    source_distribution: dict[str, int] = Field(default_factory=dict)
    corpus_versions: dict[str, int] = Field(default_factory=dict)
    blockers: list[str] = Field(default_factory=list)


class MainEvaluationCatalogStatus(BaseModel):
    exists: bool = False
    valid: bool = False
    path: str = ""
    catalog_id: str | None = None
    catalog_version: str | None = None
    catalog_status: str | None = None
    query_count: int | None = None
    reference_count: int | None = None
    expected_count: int | None = None
    query_type_counts: dict[str, int] = Field(default_factory=dict)
    type_counts: dict[str, int] = Field(default_factory=dict)
    reference_group_counts: dict[str, int] = Field(default_factory=dict)
    source_counts: dict[str, int] = Field(default_factory=dict)
    role_counts: dict[str, int] = Field(default_factory=dict)
    catalog_sha256: str | None = None
    exact_texts_valid: bool | None = None
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MainEvaluationModelStatus(BaseModel):
    model_id: str
    display_name: str
    family: str
    provider: str | None = None
    architecture: str | None = None
    vision_size_class: str | None = None
    patch_size: int | None = None
    input_resolution: str | None = None
    embedding_dim: int | None = None
    expected_embedding_dim: int | None = None
    checkpoint: str | None = None
    required: bool = True
    registry_valid: bool = False
    load_spec_valid: bool = False
    index_exists: bool = False
    index_valid: bool = False
    image_count: int = 0
    created_at: str | None = None
    corpus_fingerprint: str | None = None
    metadata_sha256: str | None = None
    image_manifest_sha256: str | None = None
    ordered_image_ids_sha256: str | None = None
    model_config_sha256: str | None = None
    index_schema_version: str | None = None
    blockers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MainEvaluationBM25Status(BaseModel):
    required_for_text_to_image: bool = True
    valid: bool = False
    index_exists: bool = False
    document_count: int = 0
    corpus_fingerprint: str | None = None
    metadata_sha256: str | None = None
    blockers: list[str] = Field(default_factory=list)


class MainEvaluationExecutionPolicy(BaseModel):
    require_full_experiment_freeze_before_any_run: bool = True


class MainEvaluationStatusResponse(BaseModel):
    ready: bool
    blocked: bool
    text_to_image_ready: bool = False
    image_to_image_ready: bool = False
    full_experiment_ready: bool = False
    text_to_image_blockers: list[str] = Field(default_factory=list)
    image_to_image_blockers: list[str] = Field(default_factory=list)
    execution_policy: MainEvaluationExecutionPolicy = Field(default_factory=MainEvaluationExecutionPolicy)
    manifest: MainEvaluationManifestStatus
    corpus: MainEvaluationCorpusStatus
    query_catalog: MainEvaluationCatalogStatus = Field(default_factory=MainEvaluationCatalogStatus)
    reference_catalog: MainEvaluationCatalogStatus = Field(default_factory=MainEvaluationCatalogStatus)
    models: list[MainEvaluationModelStatus]
    bm25: MainEvaluationBM25Status
    blockers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    validation: ExperimentManifestValidationResponse | None = None


class ExperimentStatusResponse(BaseModel):
    mode: str = "main_evaluation"
    label: str = "Auswertung"
    free_search_available: bool = True
    validation: ExperimentManifestValidationResponse
    database_path: str | None = None


class ExperimentInitRequest(BaseModel):
    force_recreate: bool = False


class ExperimentInitResponse(BaseModel):
    status: str
    experiment_id: str
    database_path: str
    message: str


class BlindedEvaluationItem(BaseModel):
    experiment_id: str
    assignment_id: str
    candidate_id: str
    task_type: str
    prompt_text: str | None = None
    information_need: str
    relevance_criteria: dict[str, str] | str
    opaque_preview_url: str
    opaque_reference_preview_url: str | None = None
    progress_index: int
    progress_total: int


class ExperimentJudgmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assignment_id: str = Field(min_length=1)
    rater_id: str = Field(min_length=1)
    relevance: int = Field(ge=0, le=3)
    error_type: str | None = Field(default=None, max_length=300)
    comment: str | None = Field(default=None, max_length=1000)


class ExperimentJudgmentResponse(BaseModel):
    status: str
    judgment_id: str


class ExperimentMetricsResponse(BaseModel):
    experiment_id: str
    primary_metrics_complete: bool = False
    agreement_complete: bool = False
    retrieval_metrics_source: str | None = None
    pooled_metrics: list[dict[str, Any]] = Field(default_factory=list)
    agreement: dict[str, Any] = Field(default_factory=dict)
    incomplete_reasons: list[str] = Field(default_factory=list)


class AssignmentPrepareResponse(BaseModel):
    status: str
    experiment_id: str
    pool_digest: str
    runs: dict[str, Any]
    primary: dict[str, Any]
    secondary: dict[str, Any]
    raters: list[dict[str, Any]]


class EvaluationRunsStatusResponse(BaseModel):
    complete: bool
    expected_text_tasks: int = 30
    stored_text_tasks: int = 0
    expected_image_tasks: int = 16
    stored_image_tasks: int = 0
    expected_text_runs: int = 120
    stored_text_runs: int = 0
    expected_image_runs: int = 48
    stored_image_runs: int = 0
    expected_total_runs: int = 168
    stored_total_runs: int = 0
    expected_hits_per_run: int = 10
    incomplete_run_count: int = 0
    incomplete_run_ids: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    pool_frozen: bool = False
    has_assignments: bool = False
    has_judgments: bool = False


class EvaluationRunsExecuteResponse(BaseModel):
    status: str
    created_run_count: int
    skipped_run_count: int
    runs: EvaluationRunsStatusResponse


class RaterProfileCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    display_name: str = Field(min_length=1, max_length=120)


class RaterProfileUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: str = Field(min_length=1, max_length=120)


class RaterProfileResponse(BaseModel):
    rater_id: str
    role: str
    display_name: str
    updated_at: str


class RaterStatusResponse(BaseModel):
    rater_id: str
    role: str
    display_name: str = ""
    updated_at: str | None = None
    assignment_count: int
    completed_count: int
    remaining_count: int
    completion_rate: float
    sample_fraction: float
    ready: bool
