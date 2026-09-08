from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

API_PREFIX = "/api"
DEFAULT_TOP_K = 10
CATALOG_TOP_K = 10

DATA_DIR = BACKEND_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
METADATA_PATH = DATA_DIR / "metadata.csv"
QUERIES_PATH = DATA_DIR / "queries.json"
EVALUATION_QUERY_CATALOG_PATH = DATA_DIR / "query_catalog.evaluation.json"
EVALUATION_REFERENCE_CATALOG_PATH = DATA_DIR / "reference_catalog.evaluation.json"
REFERENCE_CANDIDATES_DIR = DATA_DIR / "reference_candidates"
REFERENCE_AUDIT_OVERRIDES_PATH = REFERENCE_CANDIDATES_DIR / "reference_audit_overrides.json"
EXPERIMENT_MANIFEST_PATH = DATA_DIR / "experiment_manifest.json"
EXPERIMENT_MANIFEST_EXAMPLE_PATH = DATA_DIR / "experiment_manifest.example.json"

OUTPUTS_DIR = BACKEND_DIR / "outputs"
EMBEDDINGS_DIR = OUTPUTS_DIR / "embeddings"
SEARCH_RUNS_DIR = OUTPUTS_DIR / "search_runs"
PREVIEWS_DIR = OUTPUTS_DIR / "previews"
BASELINES_DIR = OUTPUTS_DIR / "baselines"
EXPERIMENTS_DIR = OUTPUTS_DIR / "experiments"

BM25_BASELINE_ID = "bm25_metadata_v1"
BM25_BASELINE_VERSION = "1"
BM25_COMPAT_MODEL_ID = "bm25_metadata_baseline_v1"
BM25_RETRIEVAL_METHOD = "metadata_keyword_baseline"
BM25_RETRIEVAL_METHOD_LABEL = "BM25-basierte Metadatensuche"
BM25_DISPLAY_NAME = "BM25-basierte Metadatensuche"
BM25_MODEL_FAMILY = "baseline"
BM25_PROVIDER = "MUSE"
BM25_SCORE_TYPE = "bm25"
BM25_K1 = 1.5
BM25_B = 0.75
BM25_EPSILON = 0.25
BM25_TOKENIZER_VERSION = "muse_unicode_tokenizer_v1"
BM25_EXPECTED_DOCUMENT_COUNT = 2000
BM25_SEARCH_FIELDS = (
    "title",
    "artist",
    "object_date",
    "department",
    "object_name",
    "classification",
    "medium",
    "culture",
    "period",
    "description",
    "tags",
)
BM25_EXCLUDED_FIELDS = (
    "image_id",
    "filename",
    "source",
    "institution",
    "license",
    "license_url",
    "rights_statement",
    "object_id",
    "date_begin",
    "date_end",
    "epoch_bucket",
    "primary_image_type",
    "object_url",
    "image_url",
    "thumbnail_url",
    "download_query",
    "download_source",
    "corpus_version",
    "sampling_cell",
    "is_modern_candidate",
    "is_abstract_candidate",
    "local_path",
)
BM25_INDEX_DIR = BASELINES_DIR / BM25_BASELINE_ID
BM25_INDEX_PATH = BM25_INDEX_DIR / "bm25_index.json"

PREVIEW_MAX_EDGE = 640
PREVIEW_JPEG_QUALITY = 85

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

CORS_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:5174",
    "http://localhost:5174",
    "http://127.0.0.1:5175",
    "http://localhost:5175",
]


def ensure_directories() -> None:
    for path in [
        DATA_DIR,
        IMAGES_DIR,
        OUTPUTS_DIR,
        EMBEDDINGS_DIR,
        SEARCH_RUNS_DIR,
        PREVIEWS_DIR,
        BASELINES_DIR,
        BM25_INDEX_DIR,
        EXPERIMENTS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def model_embeddings_dir(model_id: str) -> Path:
    return EMBEDDINGS_DIR / model_id


def model_embeddings_path(model_id: str) -> Path:
    return model_embeddings_dir(model_id) / "image_embeddings.npy"


def model_index_path(model_id: str) -> Path:
    return model_embeddings_dir(model_id) / "image_index.json"
