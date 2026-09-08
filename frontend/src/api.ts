import type {
  BackendStatus,
  BM25IndexBuildResponse,
  BM25IndexStatus,
  BM25SearchPayload,
  ClipModel,
  DatasetSource,
  ExperimentInitResponse,
  ExperimentStatus,
  BlindedEvaluationItem,
  ImageSearchPayload,
  IndexBuildResponse,
  IndexStatus,
  MainEvaluationReference,
  MainEvaluationQuery,
  EvaluationRunsExecuteResponse,
  EvaluationRunsStatus,
  RaterProfile,
  RaterStatus,
  SearchResponse,
} from "./types";

const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL as string | undefined;
export const API_BASE_URL = (configuredBaseUrl ?? "http://127.0.0.1:8000/api").replace(/\/+$/, "");
const API_ORIGIN = API_BASE_URL.replace(/\/api$/, "");

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options?.headers ?? {}),
    },
    ...options,
  });

  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      message = payload.detail ?? message;
    } catch {
      // Keep the HTTP status as fallback.
    }
    throw new Error(message);
  }

  return response.json() as Promise<T>;
}

export function imageUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }
  return `${API_ORIGIN}${path}`;
}


export function experimentJudgmentsExportUrl(experimentId: string, format: "csv" | "json" = "json"): string {
  return `${API_BASE_URL}/experiments/${encodeURIComponent(experimentId)}/judgments/export?format=${format}`;
}

export function experimentFullJudgmentExportUrl(experimentId: string): string {
  return `${API_BASE_URL}/experiments/${encodeURIComponent(experimentId)}/judgments/full-export`;
}

export function getHealth(): Promise<BackendStatus> {
  return request<BackendStatus>("/health");
}

export function getModels(): Promise<ClipModel[]> {
  return request<ClipModel[]>("/models");
}

export function getDatasetSources(): Promise<DatasetSource[]> {
  return request<DatasetSource[]>("/dataset/sources");
}

export function getIndexStatus(modelId: string): Promise<IndexStatus> {
  return request<IndexStatus>(`/models/${encodeURIComponent(modelId)}/status`);
}

export function buildIndex(modelId: string, forceRebuild: boolean): Promise<IndexBuildResponse> {
  return request<IndexBuildResponse>("/index/build", {
    method: "POST",
    body: JSON.stringify({ model_id: modelId, force_rebuild: forceRebuild }),
  });
}

export function getBm25Status(): Promise<BM25IndexStatus> {
  return request<BM25IndexStatus>("/baselines/bm25/status");
}

export function buildBm25Index(forceRebuild: boolean): Promise<BM25IndexBuildResponse> {
  return request<BM25IndexBuildResponse>("/baselines/bm25/build", {
    method: "POST",
    body: JSON.stringify({ force_rebuild: forceRebuild }),
  });
}

export function searchImages(
  query: string,
  topK: number,
  modelId: string,
  saveRun = false,
  queryId?: string | null,
  queryType?: string | null,
  sourceFilters?: string[] | null,
): Promise<SearchResponse> {
  return request<SearchResponse>("/search", {
    method: "POST",
    body: JSON.stringify({
      model_id: modelId,
      query,
      top_k: topK,
      save_run: saveRun,
      query_id: queryId,
      query_type: queryType,
      source_filters: sourceFilters,
    }),
  });
}

export function searchBm25(payload: BM25SearchPayload): Promise<SearchResponse> {
  return request<SearchResponse>("/search/bm25", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runBm25Catalog(): Promise<unknown> {
  return request<unknown>("/search/bm25/run-catalog", {
    method: "POST",
  });
}

export function searchByImage(payload: ImageSearchPayload): Promise<SearchResponse> {
  return request<SearchResponse>("/search/by-image", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}


export function getExperimentStatus(): Promise<ExperimentStatus> {
  return request<ExperimentStatus>("/main-evaluation/status");
}

export function getMainEvaluationReferences(signal?: AbortSignal): Promise<MainEvaluationReference[]> {
  return request<MainEvaluationReference[]>("/main-evaluation/references", { signal });
}

export function getMainEvaluationQueries(signal?: AbortSignal): Promise<MainEvaluationQuery[]> {
  return request<MainEvaluationQuery[]>("/main-evaluation/queries", { signal });
}

export function validateExperimentManifest(): Promise<ExperimentStatus["validation"]> {
  return request<ExperimentStatus["validation"]>("/experiments/validate-manifest", {
    method: "POST",
  });
}

export function initExperiment(forceRecreate = false): Promise<ExperimentInitResponse> {
  return request<ExperimentInitResponse>("/experiments/init", {
    method: "POST",
    body: JSON.stringify({ force_recreate: forceRecreate }),
  });
}

export function getBlindedQueue(experimentId: string, raterId: string, limit = 1): Promise<BlindedEvaluationItem[]> {
  const params = new URLSearchParams({ rater_id: raterId, limit: String(limit) });
  return request<BlindedEvaluationItem[]>(`/experiments/${encodeURIComponent(experimentId)}/blind-queue?${params.toString()}`);
}

export function prepareExperimentAssignments(experimentId: string): Promise<Record<string, unknown>> {
  return request<Record<string, unknown>>(`/experiments/${encodeURIComponent(experimentId)}/assignments/prepare`, {
    method: "POST",
  });
}

export function getRaterStatus(experimentId: string): Promise<RaterStatus[]> {
  return request<RaterStatus[]>(`/experiments/${encodeURIComponent(experimentId)}/raters/status`);
}

export function createRaterProfile(
  experimentId: string,
  role: "primary" | "secondary",
  displayName: string,
): Promise<RaterProfile> {
  return request<RaterProfile>(`/experiments/${encodeURIComponent(experimentId)}/raters`, {
    method: "POST",
    body: JSON.stringify({ role, display_name: displayName }),
  });
}

export function getEvaluationRunsStatus(experimentId: string): Promise<EvaluationRunsStatus> {
  return request<EvaluationRunsStatus>(`/experiments/${encodeURIComponent(experimentId)}/evaluation-runs/status`);
}

export function executeEvaluationRuns(experimentId: string): Promise<EvaluationRunsExecuteResponse> {
  return request<EvaluationRunsExecuteResponse>(`/experiments/${encodeURIComponent(experimentId)}/evaluation-runs/execute`, {
    method: "POST",
  });
}

export function updateRaterProfile(experimentId: string, raterId: string, displayName: string): Promise<RaterProfile> {
  return request<RaterProfile>(
    `/experiments/${encodeURIComponent(experimentId)}/raters/${encodeURIComponent(raterId)}/profile`,
    {
      method: "PUT",
      body: JSON.stringify({ display_name: displayName }),
    },
  );
}

export function saveExperimentJudgment(
  experimentId: string,
  payload: {
    rater_id: string;
    assignment_id: string;
    relevance: number;
    error_type?: string;
    comment?: string;
  },
): Promise<{ status: string; judgment_id: string }> {
  return request<{ status: string; judgment_id: string }>(`/experiments/${encodeURIComponent(experimentId)}/judgments`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
