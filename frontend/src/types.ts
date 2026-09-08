export type Metadata = Record<string, string | number | boolean | null>;
export type SearchMode = "text_to_image" | "image_to_image";
export type RetrievalMethod = "vlm_embedding" | "metadata_keyword_baseline";
export type AppMode = "search" | "main_evaluation";

export interface ClipModel {
  model_id: string;
  display_name: string;
  model_family: "clip" | "openclip" | "siglip2" | string;
  provider: string;
  hf_model_id: string | null;
  architecture: string;
  input_resolution: string;
  resolution: string;
  pretrained: string;
  embedding_dim: number | null;
  expected_embedding_dim: number | null;
  vision_size_class: string | null;
  patch_size: number | null;
  vision_layers: number | null;
  vision_width: number | null;
  vision_heads: number | null;
  image_patch_count: number | null;
  text_context_length: number | null;
  main_evaluation_model: boolean;
  main_evaluation_order: number | null;
  load_spec_type: string | null;
  description: string;
  recommended_use: string;
  speed_hint: string;
  requires_transformers: boolean;
  requires_open_clip: boolean;
  requires_clip_package: boolean;
  is_experimental: boolean;
  experimental: boolean;
}

export interface BackendStatus {
  status: string;
  device: string;
  model_name: string;
  default_model_id: string;
  default_model_name: string;
  default_model_family: string;
  default_hf_model_id: string | null;
  indexed_images: number;
}

export interface DatasetSource {
  source_key: string;
  label: string;
  count: number;
}

export interface IndexStatus {
  exists: boolean;
  invalid: boolean;
  invalid_reason: string | null;
  image_count: number;
  last_created_at: string | null;
  model_id: string;
  model_name: string;
  model_display_name: string;
  model_family: string;
  provider: string;
  hf_model_id: string | null;
  architecture: string;
  resolution: string | null;
  pretrained: string;
  device: string | null;
  embedding_dim: number | null;
  embedding_path: string | null;
  metadata_path: string | null;
  legacy_index?: boolean;
  corpus_fingerprint?: string | null;
  current_corpus_fingerprint?: string | null;
  metadata_sha256?: string | null;
  indexed_images_fingerprint?: string | null;
  image_manifest_sha256?: string | null;
  ordered_image_ids_sha256?: string | null;
  index_schema_version?: string | null;
  model_config_sha256?: string | null;
  expected_embedding_dim?: number | null;
  observed_embedding_dim?: number | null;
  failed_image_count?: number;
  loader_name?: string | null;
  patch_size?: number | null;
  vision_size_class?: string | null;
  input_resolution?: string | null;
  corpus_versions?: Record<string, number>;
}

export interface IndexBuildResponse {
  status: string;
  message: string;
  model_id: string;
  model_name: string;
  model_display_name: string;
  model_family: string;
  provider: string;
  hf_model_id: string | null;
  image_count: number;
  failed_images: Array<{ filename: string; error: string }>;
  created_at: string | null;
  embedding_dim: number | null;
  embedding_path: string | null;
  corpus_fingerprint?: string | null;
  metadata_sha256?: string | null;
  indexed_images_fingerprint?: string | null;
  image_manifest_sha256?: string | null;
  ordered_image_ids_sha256?: string | null;
  index_schema_version?: string | null;
  model_config_sha256?: string | null;
  expected_embedding_dim?: number | null;
  observed_embedding_dim?: number | null;
  failed_image_count: number;
}

export interface BM25IndexStatus {
  exists: boolean;
  invalid: boolean;
  invalid_reason: string | null;
  baseline_id: string;
  baseline_version: string;
  retrieval_method: RetrievalMethod | string;
  retrieval_method_label: string;
  score_type: string;
  document_count: number;
  created_at: string | null;
  index_path: string | null;
  corpus_fingerprint: string | null;
  current_corpus_fingerprint: string | null;
  metadata_sha256: string | null;
  image_manifest_sha256: string | null;
  ordered_image_ids_sha256: string | null;
  source_distribution: Record<string, number>;
  corpus_versions: Record<string, number>;
  bm25_parameters: Record<string, number>;
  tokenizer_version: string | null;
  search_fields: string[];
  excluded_fields: string[];
}

export interface BM25IndexBuildResponse {
  status: string;
  message: string;
  baseline_id: string;
  baseline_version: string;
  retrieval_method: RetrievalMethod | string;
  retrieval_method_label: string;
  score_type: string;
  document_count: number;
  created_at: string | null;
  index_path: string | null;
  corpus_fingerprint: string | null;
  metadata_sha256: string | null;
  image_manifest_sha256: string | null;
  ordered_image_ids_sha256: string | null;
  source_distribution: Record<string, number>;
  corpus_versions: Record<string, number>;
  bm25_parameters: Record<string, number>;
  tokenizer_version: string | null;
  search_fields: string[];
  warnings: string[];
}

export interface SearchResult {
  rank: number;
  image_id: string;
  filename: string;
  score: number;
  image_url: string;
  preview_url: string;
  metadata: Metadata;
}

export interface SearchResponse {
  run_id: string;
  created_at: string;
  query: string;
  query_id: string | null;
  query_type: string;
  search_mode: SearchMode;
  reference_image_id: string | null;
  reference_filename: string | null;
  reference_image_url: string | null;
  reference_preview_url: string | null;
  reference_metadata: Metadata;
  text_strategy: string;
  top_k: number;
  model_id: string;
  model_name: string;
  model_display_name: string;
  model_family: string;
  provider: string;
  hf_model_id: string | null;
  embedding_dim: number | null;
  text_prompts_used: string[];
  prompts_used: string[];
  device: string;
  index_created_at: string | null;
  index_image_count: number;
  index_schema_version: string | null;
  model_config_sha256: string | null;
  corpus_fingerprint: string | null;
  metadata_sha256: string | null;
  image_manifest_sha256: string | null;
  ordered_image_ids_sha256: string | null;
  experiment_id: string | null;
  manifest_digest: string | null;
  evaluation_mode: string | null;
  exact_model_id: string | null;
  resolved_checkpoint: string | null;
  source_filters: string[];
  source_filter_labels: string[];
  candidate_count_after_filter: number;
  retrieval_method: RetrievalMethod | string;
  retrieval_method_label: string;
  score_type: string;
  baseline_id: string | null;
  baseline_version: string | null;
  retrieval_parameters: Record<string, unknown>;
  saved: boolean;
  json_path: string | null;
  csv_path: string | null;
  results: SearchResult[];
}

export interface ImageSearchPayload {
  model_id: string;
  reference_image_id?: string;
  reference_filename?: string;
  top_k: number;
  save_run: boolean;
  query_id?: string | null;
  query_type?: string | null;
  source_filters?: string[] | null;
  exclude_reference_image: boolean;
}

export interface BM25SearchPayload {
  query: string;
  top_k: number;
  save_run: boolean;
  query_id?: string | null;
  query_type?: string | null;
  source_filters?: string[] | null;
}

export interface ExperimentManifestValidation {
  valid: boolean;
  can_start: boolean;
  manifest_exists: boolean;
  manifest_path: string;
  experiment_id: string | null;
  title: string | null;
  blocking_reasons: string[];
  warnings: string[];
  dataset_fingerprint: Record<string, unknown>;
  manifest_summary: Record<string, unknown>;
}

export interface MainEvaluationManifestStatus {
  exists: boolean;
  valid: boolean;
  experiment_id: string | null;
  digest: string | null;
  path: string | null;
}

export interface MainEvaluationCorpusStatus {
  image_count: number;
  corpus_fingerprint: string | null;
  metadata_sha256: string | null;
  image_manifest_sha256: string | null;
  ordered_image_ids_sha256: string | null;
  valid: boolean;
  source_distribution: Record<string, number>;
  corpus_versions: Record<string, number>;
  blockers: string[];
}

export interface MainEvaluationModelStatus {
  model_id: string;
  display_name: string;
  family: string;
  provider: string | null;
  architecture: string | null;
  vision_size_class: string | null;
  patch_size: number | null;
  input_resolution: string | null;
  embedding_dim: number | null;
  expected_embedding_dim: number | null;
  checkpoint: string | null;
  required: boolean;
  registry_valid: boolean;
  load_spec_valid: boolean;
  index_exists: boolean;
  index_valid: boolean;
  image_count: number;
  created_at: string | null;
  corpus_fingerprint: string | null;
  metadata_sha256: string | null;
  image_manifest_sha256: string | null;
  ordered_image_ids_sha256: string | null;
  model_config_sha256: string | null;
  index_schema_version: string | null;
  blockers: string[];
  warnings: string[];
}

export interface MainEvaluationBM25Status {
  required_for_text_to_image: boolean;
  valid: boolean;
  index_exists: boolean;
  document_count: number;
  corpus_fingerprint: string | null;
  metadata_sha256: string | null;
  blockers: string[];
}

export interface MainEvaluationCatalogStatus {
  exists: boolean;
  valid: boolean;
  path: string;
  catalog_id: string | null;
  catalog_version: string | null;
  catalog_status: string | null;
  query_count?: number | null;
  reference_count?: number | null;
  expected_count?: number | null;
  query_type_counts: Record<string, number>;
  type_counts: Record<string, number>;
  reference_group_counts: Record<string, number>;
  source_counts: Record<string, number>;
  role_counts: Record<string, number>;
  catalog_sha256: string | null;
  exact_texts_valid?: boolean | null;
  blocking_reasons: string[];
  warnings: string[];
}

export interface MainEvaluationReference {
  reference_id: string;
  image_id: string;
  title: string;
  source: string;
  primary_image_type: string;
  reference_group: string;
  reference_role: "content_oriented" | "structure_oriented" | string;
  primary_similarity_dimension: string;
  secondary_similarity_dimensions: string[];
  expected_difficulty: string;
  relevance_criteria: Record<"0" | "1" | "2" | "3", string>;
  image_url: string;
  preview_url: string;
}

export interface MainEvaluationQuery {
  query_id: string;
  query_text: string;
  query_type: "single_concept" | "simple_specification" | "compositional" | string;
  information_need: string;
  relevance_criteria: Record<"0" | "1" | "2" | "3", string>;
  capability_tags: string[];
  progression_group: string | null;
}

export interface EvaluationRunsStatus {
  complete: boolean;
  expected_text_tasks: number;
  stored_text_tasks: number;
  expected_image_tasks: number;
  stored_image_tasks: number;
  expected_text_runs: number;
  stored_text_runs: number;
  expected_image_runs: number;
  stored_image_runs: number;
  expected_total_runs: number;
  stored_total_runs: number;
  expected_hits_per_run: number;
  incomplete_run_count: number;
  incomplete_run_ids: string[];
  blockers: string[];
  pool_frozen: boolean;
  has_assignments: boolean;
  has_judgments: boolean;
}

export interface EvaluationRunsExecuteResponse {
  status: string;
  created_run_count: number;
  skipped_run_count: number;
  runs: EvaluationRunsStatus;
}

export interface RaterProfileUpdate {
  display_name: string;
}

export interface RaterProfile {
  rater_id: string;
  role: string;
  display_name: string;
  updated_at: string;
}

export interface MainEvaluationExecutionPolicy {
  require_full_experiment_freeze_before_any_run: boolean;
}

export interface MainEvaluationStatus {
  ready: boolean;
  blocked: boolean;
  text_to_image_ready: boolean;
  image_to_image_ready: boolean;
  full_experiment_ready: boolean;
  text_to_image_blockers: string[];
  image_to_image_blockers: string[];
  execution_policy: MainEvaluationExecutionPolicy;
  manifest: MainEvaluationManifestStatus;
  corpus: MainEvaluationCorpusStatus;
  query_catalog: MainEvaluationCatalogStatus;
  reference_catalog: MainEvaluationCatalogStatus;
  models: MainEvaluationModelStatus[];
  bm25: MainEvaluationBM25Status;
  blockers: string[];
  warnings: string[];
  validation: ExperimentManifestValidation | null;
}

export type ExperimentStatus = MainEvaluationStatus;

export interface ExperimentInitResponse {
  status: string;
  experiment_id: string;
  database_path: string;
  message: string;
}

export interface BlindedEvaluationItem {
  experiment_id: string;
  assignment_id: string;
  candidate_id: string;
  task_type: SearchMode | string;
  prompt_text: string | null;
  information_need: string;
  relevance_criteria: Record<string, string> | string;
  opaque_preview_url: string;
  opaque_reference_preview_url: string | null;
  progress_index: number;
  progress_total: number;
}

export interface RaterStatus {
  rater_id: string;
  role: "primary" | "secondary" | string;
  display_name: string;
  updated_at: string | null;
  assignment_count: number;
  completed_count: number;
  remaining_count: number;
  completion_rate: number;
  sample_fraction: number;
  ready: boolean;
}

export interface ExperimentMetrics {
  experiment_id: string;
  primary_metrics_complete: boolean;
  agreement_complete: boolean;
  retrieval_metrics_source: string | null;
  pooled_metrics: Array<Record<string, unknown>>;
  agreement: Record<string, unknown>;
  incomplete_reasons: string[];
}
