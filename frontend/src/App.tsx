import { AlertCircle, ExternalLink, ImagePlus, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import {
  buildBm25Index,
  buildIndex,
  createRaterProfile,
  getBm25Status,
  getDatasetSources,
  getExperimentStatus,
  getEvaluationRunsStatus,
  getBlindedQueue,
  getRaterStatus,
  getIndexStatus,
  getModels,
  initExperiment,
  executeEvaluationRuns,
  prepareExperimentAssignments,
  imageUrl,
  saveExperimentJudgment,
  searchBm25,
  searchByImage,
  searchImages,
} from "./api";
import IndexPanel, { type SourceCount } from "./components/IndexPanel";
import MainEvaluationPanel from "./components/MainEvaluationPanel";
import ResultGrid from "./components/ResultGrid";
import SearchBar from "./components/SearchBar";
import { getSourceInfo, getSourceLabel, metadataText } from "./metadata";
import MuseLogo from "./components/MuseLogo";
import type {
  AppMode,
  ClipModel,
  BM25IndexStatus,
  BlindedEvaluationItem,
  DatasetSource,
  ExperimentStatus,
  EvaluationRunsStatus,
  IndexStatus,
  RetrievalMethod,
  RaterStatus,
  SearchMode,
  SearchResponse,
  SearchResult,
} from "./types";


function formatUiError(message: string): string {
  const normalized = message.toLowerCase();
  if (/[A-Za-z]:\\/.test(message)) {
    return "Ein lokaler Vorgang konnte nicht abgeschlossen werden. Bitte Backend-Log prüfen.";
  }
  if (message.includes("No image index exists")) {
    return "Es ist noch kein Bildindex vorhanden. Bitte zuerst den Index erstellen.";
  }
  if (normalized.includes("bildindex") && normalized.includes("modell")) {
    return "Für das ausgewählte Modell existiert noch kein Bildindex. Bitte zuerst den Index für dieses Modell erstellen.";
  }
  if (message.includes("Backend is not reachable")) {
    return "Das Backend ist nicht erreichbar. Bitte FastAPI starten.";
  }
  return message;
}

function indexMessage(status: string, failedCount: number): string | null {
  if (failedCount > 0) {
    return `${failedCount} Bilder konnten nicht verarbeitet werden.`;
  }
  if (status === "skipped") {
    return "Ein Bildindex ist bereits vorhanden.";
  }
  return null;
}

function firstMetadataValue(result: SearchResult, keys: string[]): string {
  for (const key of keys) {
    const value = metadataText(result.metadata, key);
    if (value) {
      return value;
    }
  }
  return "";
}

function referenceTitle(result: SearchResult | null): string {
  if (!result) return "";
  return firstMetadataValue(result, ["title", "short_description"]) || result.filename;
}


function sourceCountsFromResults(results: SearchResult[]): SourceCount[] {
  const counts = new Map<string, SourceCount>();
  for (const result of results) {
    const source = getSourceInfo(result.metadata, result.filename);
    const current = counts.get(source.source_key);
    counts.set(source.source_key, {
      source_key: source.source_key,
      label: source.label,
      count: (current?.count ?? 0) + 1,
    });
  }
  return Array.from(counts.values())
    .sort((left, right) => right.count - left.count || left.label.localeCompare(right.label));
}

export default function App() {
  const [mode, setMode] = useState<AppMode>("search");
  const [retrievalMethod, setRetrievalMethod] = useState<RetrievalMethod>("vlm_embedding");
  const [searchMode, setSearchMode] = useState<SearchMode>("text_to_image");
  const [models, setModels] = useState<ClipModel[]>([]);
  const [selectedModelId, setSelectedModelId] = useState("openai_clip_vit_b_16");
  const [indexStatus, setIndexStatus] = useState<IndexStatus | null>(null);
  const [bm25Status, setBm25Status] = useState<BM25IndexStatus | null>(null);
  const [datasetSources, setDatasetSources] = useState<DatasetSource[]>([]);
  const [selectedSources, setSelectedSources] = useState<string[]>([]);
  const [query, setQuery] = useState("portrait of a woman");
  const [topK, setTopK] = useState(10);
  const [referenceResult, setReferenceResult] = useState<SearchResult | null>(null);
  const [excludeReferenceImage, setExcludeReferenceImage] = useState(true);
  const [searchResponse, setSearchResponse] = useState<SearchResponse | null>(null);
  const [experimentStatus, setExperimentStatus] = useState<ExperimentStatus | null>(null);
  const [blindedQueue, setBlindedQueue] = useState<BlindedEvaluationItem[]>([]);
  const [raterStatuses, setRaterStatuses] = useState<RaterStatus[]>([]);
  const [evaluationRunsStatus, setEvaluationRunsStatus] = useState<EvaluationRunsStatus | null>(null);
  const [selectedRaterId, setSelectedRaterId] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [lightboxResult, setLightboxResult] = useState<SearchResult | null>(null);
  const [modalTechOpen, setModalTechOpen] = useState(false);

  const [modelsLoading, setModelsLoading] = useState(true);
  const [statusLoading, setStatusLoading] = useState(false);
  const [bm25StatusLoading, setBm25StatusLoading] = useState(false);
  const [sourcesLoading, setSourcesLoading] = useState(false);
  const [indexLoading, setIndexLoading] = useState(false);
  const [bm25Loading, setBm25Loading] = useState(false);
  const [searchLoading, setSearchLoading] = useState(false);
  const [experimentLoading, setExperimentLoading] = useState(false);
  const [experimentActionLoading, setExperimentActionLoading] = useState(false);
  const [evaluationRunsExecuting, setEvaluationRunsExecuting] = useState(false);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [bm25StatusError, setBm25StatusError] = useState<string | null>(null);
  const [sourcesError, setSourcesError] = useState<string | null>(null);
  const [experimentError, setExperimentError] = useState<string | null>(null);

  const refreshModels = useCallback(async () => {
    setModelsLoading(true);
    setModelsError(null);
    try {
      const modelPayload = await getModels();
      setModels(modelPayload);
      setSelectedModelId((currentModelId) => {
        if (modelPayload.some((model) => model.model_id === currentModelId)) {
          return currentModelId;
        }
        return modelPayload.find((model) => model.model_id === "openai_clip_vit_b_16")?.model_id
          ?? modelPayload[0]?.model_id
          ?? currentModelId;
      });
    } catch (err) {
      setModelsError(err instanceof Error ? err.message : "Modelle konnten nicht geladen werden.");
    } finally {
      setModelsLoading(false);
    }
  }, []);

  const refreshSources = useCallback(async () => {
    setSourcesLoading(true);
    setSourcesError(null);
    try {
      const sourcePayload = await getDatasetSources();
      setDatasetSources(sourcePayload);
      setSelectedSources((currentSources) => {
        const availableKeys = sourcePayload.map((source) => source.source_key);
        if (availableKeys.length === 0) {
          return [];
        }
        if (currentSources.length === 0) {
          return availableKeys;
        }
        const stillAvailable = currentSources.filter((sourceKey) => availableKeys.includes(sourceKey));
        return stillAvailable.length > 0 ? stillAvailable : availableKeys;
      });
    } catch (err) {
      setSourcesError(err instanceof Error ? err.message : "Datenquellen konnten nicht geladen werden.");
    } finally {
      setSourcesLoading(false);
    }
  }, []);

  const refreshStatus = useCallback(async () => {
    setStatusLoading(true);
    setStatusError(null);
    try {
      const indexPayload = await getIndexStatus(selectedModelId);
      setIndexStatus(indexPayload);
    } catch (err) {
      setIndexStatus(null);
      setStatusError(err instanceof Error ? err.message : "Indexstatus konnte nicht geladen werden.");
    } finally {
      setStatusLoading(false);
    }
  }, [selectedModelId]);

  const refreshBm25Status = useCallback(async () => {
    setBm25StatusLoading(true);
    setBm25StatusError(null);
    try {
      const payload = await getBm25Status();
      setBm25Status(payload);
    } catch (err) {
      setBm25Status(null);
      setBm25StatusError(err instanceof Error ? err.message : "BM25-Status konnte nicht geladen werden.");
    } finally {
      setBm25StatusLoading(false);
    }
  }, []);


  const refreshExperimentStatus = useCallback(async () => {
    setExperimentLoading(true);
    setExperimentError(null);
    try {
      const payload = await getExperimentStatus();
      setExperimentStatus(payload);
      setBlindedQueue([]);
      if (payload.manifest.experiment_id) {
        try {
          const raters = await getRaterStatus(payload.manifest.experiment_id);
          setRaterStatuses(raters);
          setSelectedRaterId((current) => raters.some((rater) => rater.rater_id === current) ? current : (raters[0]?.rater_id ?? current));
        } catch {
          setRaterStatuses([]);
        }
        try {
          setEvaluationRunsStatus(await getEvaluationRunsStatus(payload.manifest.experiment_id));
        } catch {
          setEvaluationRunsStatus(null);
        }
      }
    } catch (err) {
      setExperimentError(err instanceof Error ? err.message : "Status der Auswertung konnte nicht geladen werden.");
    } finally {
      setExperimentLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshModels();
    void refreshSources();
    void refreshExperimentStatus();
  }, [refreshExperimentStatus, refreshModels, refreshSources]);


  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  useEffect(() => {
    void refreshBm25Status();
  }, [refreshBm25Status]);

  useEffect(() => {
    setModalTechOpen(false);
  }, [lightboxResult?.image_id]);

  useEffect(() => {
    if (!lightboxResult) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setLightboxResult(null);
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [lightboxResult]);

  async function handleBuild(force: boolean) {
    setIndexLoading(true);
    setError(null);
    setMessage(null);
    try {
      const response = await buildIndex(selectedModelId, force);
      setMessage(indexMessage(response.status, response.failed_images.length));
      await refreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Index konnte nicht erstellt werden.");
    } finally {
      setIndexLoading(false);
    }
  }

  async function handleBuildBm25(force: boolean) {
    setBm25Loading(true);
    setError(null);
    setMessage(null);
    try {
      const response = await buildBm25Index(force);
      setMessage(
        response.status === "skipped"
          ? "BM25-Index ist bereits vorhanden."
          : `BM25-Index wurde erstellt: ${response.document_count.toLocaleString("de-DE")} Dokumente.`,
      );
      await refreshBm25Status();
    } catch (err) {
      setError(err instanceof Error ? err.message : "BM25-Index konnte nicht erstellt werden.");
    } finally {
      setBm25Loading(false);
    }
  }

  async function handleInitializeExperiment() {
    setExperimentActionLoading(true);
    setExperimentError(null);
    setMessage(null);
    try {
      await initExperiment(false);
      await refreshExperimentStatus();
    } catch (err) {
      setExperimentError(err instanceof Error ? err.message : "Auswertung konnte nicht vorbereitet werden.");
    } finally {
      setExperimentActionLoading(false);
    }
  }

  async function handleExecuteEvaluationRuns() {
    const experimentId = experimentStatus?.manifest.experiment_id;
    if (!experimentId) return;
    setExperimentActionLoading(true);
    setEvaluationRunsExecuting(true);
    setExperimentError(null);
    try {
      await executeEvaluationRuns(experimentId);
      await refreshExperimentStatus();
    } catch (err) {
      setExperimentError(err instanceof Error ? err.message : "Auswertungsbezogene Suchläufe konnten nicht erstellt werden.");
    } finally {
      setEvaluationRunsExecuting(false);
      setExperimentActionLoading(false);
    }
  }

  async function handleAddRater(role: "primary" | "secondary", displayName: string): Promise<void> {
    const experimentId = experimentStatus?.manifest.experiment_id;
    if (!experimentId) {
      throw new Error("Die Experimentdatenbank ist noch nicht vorbereitet.");
    }
    setExperimentActionLoading(true);
    setExperimentError(null);
    try {
      const profile = await createRaterProfile(experimentId, role, displayName);
      await refreshExperimentStatus();
      setSelectedRaterId(profile.rater_id);
      setBlindedQueue([]);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Die bewertende Person konnte nicht hinzugefügt werden.";
      setExperimentError(message);
      throw new Error(message);
    } finally {
      setExperimentActionLoading(false);
    }
  }


  async function handlePrepareAssignments() {
    const experimentId = experimentStatus?.manifest.experiment_id;
    if (!experimentId) return;
    setExperimentActionLoading(true);
    setExperimentError(null);
    try {
      await prepareExperimentAssignments(experimentId);
      setMessage("Assignments wurden vorbereitet.");
      await refreshExperimentStatus();
    } catch (err) {
      setExperimentError(err instanceof Error ? err.message : "Assignments konnten nicht vorbereitet werden.");
    } finally {
      setExperimentActionLoading(false);
    }
  }

  async function handleLoadBlindQueue() {
    const experimentId = experimentStatus?.manifest.experiment_id;
    if (!experimentId || !selectedRaterId) return;
    setExperimentLoading(true);
    setExperimentError(null);
    try {
      setBlindedQueue(await getBlindedQueue(experimentId, selectedRaterId, 1));
    } catch (err) {
      setExperimentError(err instanceof Error ? err.message : "Blind-Queue konnte nicht geladen werden.");
    } finally {
      setExperimentLoading(false);
    }
  }

  async function handleSaveBlindJudgment(
    item: BlindedEvaluationItem,
    relevance: number,
    errorType: string,
    comment: string,
  ): Promise<void> {
    setExperimentActionLoading(true);
    setExperimentError(null);
    try {
      await saveExperimentJudgment(item.experiment_id, {
        assignment_id: item.assignment_id,
        rater_id: selectedRaterId,
        relevance,
        error_type: errorType || undefined,
        comment: comment || undefined,
      });
      await refreshExperimentStatus();
      await handleLoadBlindQueue();
    } catch (err) {
      const message = err instanceof Error ? err.message : "Bewertung konnte nicht gespeichert werden.";
      setExperimentError(message);
      throw new Error(message);
    } finally {
      setExperimentActionLoading(false);
    }
  }

  function currentSourceFilters(): string[] | null {
    if (datasetSources.length > 0 && selectedSources.length === 0) {
      throw new Error("Bitte mindestens eine Datenquelle auswählen.");
    }
    return datasetSources.length > 0 && selectedSources.length < datasetSources.length
      ? selectedSources
      : null;
  }

  async function handleSearch() {
    setSearchLoading(true);
    setError(null);
    setMessage(null);
    try {
      if (retrievalMethod === "metadata_keyword_baseline") {
        if (!bm25Status?.exists || bm25Status.invalid) {
          throw new Error("Für die BM25-Baseline existiert noch kein gültiger Index.");
        }
        const sourceFilters = currentSourceFilters();
        const response = await searchBm25({
          query: query.trim(),
          top_k: topK,
          save_run: false,
          query_id: null,
          query_type: "free_text",
          source_filters: sourceFilters,
        });
        setSearchResponse(response);
        return;
      }

      if (!indexStatus?.exists) {
        throw new Error("Für das ausgewählte Modell existiert noch kein Bildindex.");
      }
      const sourceFilters = currentSourceFilters();
      const response =
        searchMode === "text_to_image"
          ? await searchImages(
              query.trim(),
              topK,
              selectedModelId,
              false,
              null,
              "free_text",
              sourceFilters,
            )
          : await searchByImage({
              model_id: selectedModelId,
              reference_image_id: referenceResult?.image_id,
              reference_filename: referenceResult?.filename,
              top_k: topK,
              save_run: false,
              query_id: referenceResult?.image_id ? `imgref_${referenceResult.image_id}` : null,
              query_type: "image_to_image",
              source_filters: sourceFilters,
              exclude_reference_image: excludeReferenceImage,
            });
      setSearchResponse(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Suche fehlgeschlagen.");
    } finally {
      setSearchLoading(false);
    }
  }

  function handleUseAsReference(result: SearchResult) {
    if (retrievalMethod === "metadata_keyword_baseline") {
      return;
    }
    setReferenceResult(result);
    setSearchMode("image_to_image");
    setMessage(null);
    setError(null);
    setLightboxResult(null);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  const isBm25 = retrievalMethod === "metadata_keyword_baseline";
  const searchDisabled = isBm25
    ? bm25StatusLoading || bm25Loading || !bm25Status?.exists || Boolean(bm25Status.invalid)
    : modelsLoading || statusLoading || indexLoading || !indexStatus?.exists;
  const fallbackSourceCounts = useMemo(
    () => sourceCountsFromResults(searchResponse?.results ?? []),
    [searchResponse?.results],
  );
  const sourceCounts = datasetSources.length > 0 ? datasetSources : fallbackSourceCounts;

  function handleSourceToggle(sourceKey: string) {
    setSelectedSources((currentSources) =>
      currentSources.includes(sourceKey)
        ? currentSources.filter((value) => value !== sourceKey)
        : [...currentSources, sourceKey],
    );
    setSearchResponse(null);
    setLightboxResult(null);
    setMessage(null);
  }

  function handleSelectAllSources() {
    setSelectedSources(sourceCounts.map((source) => source.source_key));
    setSearchResponse(null);
    setLightboxResult(null);
    setMessage(null);
  }

  function handleClearSources() {
    setSelectedSources([]);
    setSearchResponse(null);
    setLightboxResult(null);
    setMessage(null);
  }

  const lightboxSource = lightboxResult ? getSourceLabel(lightboxResult.metadata, lightboxResult.filename) : "";
  const lightboxTitle = lightboxResult ? firstMetadataValue(lightboxResult, ["title", "short_description"]) : "";
  const lightboxArtist = lightboxResult ? firstMetadataValue(lightboxResult, ["artist"]) : "";
  const lightboxObject = lightboxResult
    ? firstMetadataValue(lightboxResult, ["object_name", "classification", "object_type", "category"])
    : "";
  const lightboxDate = lightboxResult ? firstMetadataValue(lightboxResult, ["object_date", "date"]) : "";
  const lightboxMedium = lightboxResult ? firstMetadataValue(lightboxResult, ["medium"]) : "";
  const lightboxObjectUrl = lightboxResult ? metadataText(lightboxResult.metadata, "object_url") : "";

  return (
    <div className="min-h-screen bg-[var(--mannheim-page)] text-black">
      <header className="border-b border-[var(--mannheim-border)] bg-white">
        <div className="mx-auto flex max-w-7xl items-center px-5 py-3">
          <MuseLogo />
        </div>
      </header>

      <main className={`mx-auto grid max-w-7xl gap-5 px-5 py-5 ${mode === "main_evaluation" ? "lg:grid-cols-1" : "lg:grid-cols-[320px_minmax(0,1fr)]"}`}>
        {mode !== "main_evaluation" && (
        <aside className="grid min-w-0 content-start gap-4">
          <IndexPanel
            status={indexStatus}
            bm25Status={bm25Status}
            retrievalMethod={retrievalMethod}
            models={models}
            selectedModelId={selectedModelId}
            sourceCounts={sourceCounts}
            loading={indexLoading}
            bm25Loading={bm25Loading}
            modelsLoading={modelsLoading}
            sourcesLoading={sourcesLoading}
            selectedSources={selectedSources}
            message={message}
            onRetrievalMethodChange={(method) => {
              setRetrievalMethod(method);
              setSearchMode("text_to_image");
              setSearchResponse(null);
              setLightboxResult(null);
              setReferenceResult(null);
              setMessage(null);
              setError(null);
            }}
            onModelChange={(modelId) => {
              setSelectedModelId(modelId);
              setIndexStatus(null);
              setSearchResponse(null);
              setLightboxResult(null);
              setMessage(null);
              setError(null);
            }}
            onSourceToggle={handleSourceToggle}
            onSelectAllSources={handleSelectAllSources}
            onClearSources={handleClearSources}
            onBuild={(force) => void handleBuild(force)}
            onBuildBm25={(force) => void handleBuildBm25(force)}
          />
        </aside>
        )}

        <div className="grid min-w-0 gap-5">
          <section className="mannheim-panel p-4 sm:p-5">
            {mode !== "main_evaluation" && (
              <SearchBar
                query={query}
                topK={topK}
                retrievalMethod={retrievalMethod}
                searchMode={searchMode}
                response={searchResponse}
                referenceResult={referenceResult}
                excludeReferenceImage={excludeReferenceImage}
                loading={searchLoading}
                disabled={searchDisabled}
                onQueryChange={setQuery}
                onTopKChange={setTopK}
                onSearchModeChange={(value) => {
                  setSearchMode(value);
                  setError(null);
                  setMessage(null);
                }}
                onReferenceClear={() => setReferenceResult(null)}
                onExcludeReferenceImageChange={setExcludeReferenceImage}
                onSearch={() => void handleSearch()}
              />
            )}

            <div className="mt-3 flex justify-end">
              <div className="inline-flex rounded border border-[var(--mannheim-border)] bg-[var(--mannheim-gray-10)] p-1">
                {(["search", "main_evaluation"] as const).map((item) => (
                  <button
                    key={item}
                    type="button"
                    onClick={() => {
                      setMode(item);
                      setError(null);
                      setMessage(null);
                      setLightboxResult(null);
                      if (item === "main_evaluation") {
                        setSearchResponse(null);
                        setReferenceResult(null);
                      }
                    }}
                    aria-current={mode === item ? "page" : undefined}
                    className={`rounded-sm px-3 py-1.5 text-sm transition ${
                      mode === item
                        ? "bg-white font-bold text-[var(--mannheim-red)] shadow-sm"
                        : "font-semibold text-black/65 hover:text-black"
                    }`}
                  >
                    {item === "search" ? "Suche" : "Auswertung"}
                  </button>
                ))}
              </div>
            </div>

            {mode !== "main_evaluation" && (isBm25 ? (
              (!bm25Status?.exists || bm25Status.invalid) && (
                <p className="mt-4 rounded border border-[var(--mannheim-border)] bg-[var(--mannheim-gray-10)] px-3 py-2 text-sm text-black/75">
                  {bm25Status?.invalid
                    ? "BM25-Index ungültig. Bitte neu aufbauen."
                    : "Für die BM25-Baseline wurde noch kein Index erstellt. Bitte erstellen Sie zuerst den BM25-Index in der Seitenleiste."}
                </p>
              )
            ) : (
              !indexStatus?.exists && (
                <p className="mt-4 rounded border border-[var(--mannheim-border)] bg-[var(--mannheim-gray-10)] px-3 py-2 text-sm text-black/75">
                  {indexStatus?.invalid
                    ? "Index ungültig. Bitte neu aufbauen."
                    : "Für dieses Modell wurde noch kein Index erstellt. Bitte erstellen Sie zuerst den Index in der Seitenleiste."}
                </p>
              )
            ))}
          </section>

          {mode === "main_evaluation" ? (
            <MainEvaluationPanel
              status={experimentStatus}
              queue={blindedQueue}
              loading={experimentLoading}
              actionLoading={experimentActionLoading}
              error={experimentError}
              raters={raterStatuses}
              evaluationRunsStatus={evaluationRunsStatus}
              evaluationRunsExecuting={evaluationRunsExecuting}
              selectedRaterId={selectedRaterId}
              onRefresh={() => void refreshExperimentStatus()}
              onInitialize={() => void handleInitializeExperiment()}
              onPrepareAssignments={() => void handlePrepareAssignments()}
              onExecuteEvaluationRuns={() => void handleExecuteEvaluationRuns()}
              onAddRater={handleAddRater}
              onSelectRater={(raterId) => {
                setSelectedRaterId(raterId);
                setBlindedQueue([]);
              }}
              onLoadQueue={() => void handleLoadBlindQueue()}
              onSaveJudgment={handleSaveBlindJudgment}
            />
          ) : (
            <>
          {(modelsError || statusError || bm25StatusError || sourcesError) && (
            <div className="grid gap-2">
              {modelsError && (
                <div className="flex items-start gap-3 rounded border border-[var(--mannheim-border)] bg-white px-4 py-3 text-sm text-black">
                  <AlertCircle className="mt-0.5 h-4 w-4 flex-none text-[var(--mannheim-red)]" />
                  <p>Modelle konnten nicht geladen werden: {formatUiError(modelsError)}</p>
                </div>
              )}
              {statusError && (
                <div className="flex items-start gap-3 rounded border border-[var(--mannheim-border)] bg-white px-4 py-3 text-sm text-black">
                  <AlertCircle className="mt-0.5 h-4 w-4 flex-none text-[var(--mannheim-red)]" />
                  <p>Indexstatus konnte nicht geladen werden: {formatUiError(statusError)}</p>
                </div>
              )}
              {bm25StatusError && (
                <div className="flex items-start gap-3 rounded border border-[var(--mannheim-border)] bg-white px-4 py-3 text-sm text-black">
                  <AlertCircle className="mt-0.5 h-4 w-4 flex-none text-[var(--mannheim-red)]" />
                  <p>BM25-Status konnte nicht geladen werden: {formatUiError(bm25StatusError)}</p>
                </div>
              )}
              {sourcesError && (
                <div className="flex items-start gap-3 rounded border border-[var(--mannheim-border)] bg-white px-4 py-3 text-sm text-black">
                  <AlertCircle className="mt-0.5 h-4 w-4 flex-none text-[var(--mannheim-red)]" />
                  <p>Datenquellen konnten nicht geladen werden: {formatUiError(sourcesError)}</p>
                </div>
              )}
            </div>
          )}

          {error && (
            <div className="flex items-start gap-3 rounded border border-[var(--mannheim-red)] bg-white px-4 py-3 text-sm text-black">
              <AlertCircle className="mt-0.5 h-4 w-4 flex-none text-[var(--mannheim-red)]" />
              <p>{formatUiError(error)}</p>
            </div>
          )}

          <ResultGrid
            key={searchResponse?.run_id ?? "empty-results"}
            response={searchResponse}
            loading={searchLoading}
            onOpenImage={setLightboxResult}
            onUseAsReference={isBm25 ? undefined : handleUseAsReference}
          />
            </>
          )}
        </div>
      </main>

      {lightboxResult && searchResponse && (
        <div className="fixed inset-0 z-50 grid bg-black/80 p-4" role="dialog" aria-modal="true" aria-label="Bilddetails">
          <div className="mannheim-panel relative grid min-h-0 grid-rows-[auto_minmax(0,1fr)_auto] gap-4 overflow-hidden p-4">
            <div className="flex items-start justify-between gap-4">
              <div className="min-w-0">
                <p className="mannheim-label">Bilddetails</p>
                <h2 className="mt-1 clamp-2 text-lg font-semibold text-black">
                  {lightboxTitle || "Ohne Titel"}
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setLightboxResult(null)}
                className="mannheim-button-secondary h-10 w-10 flex-none px-0"
                title="Schließen"
                aria-label="Schließen"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="grid min-h-0 gap-4 lg:grid-cols-[minmax(0,1.35fr)_minmax(300px,0.65fr)]">
              <div className="min-h-0 rounded bg-[var(--mannheim-gray-10)]">
                <img
                  src={imageUrl(lightboxResult.preview_url)}
                  alt={lightboxTitle || lightboxResult.filename}
                  className="h-full w-full object-contain"
                />
              </div>

              <aside className="grid min-h-0 content-start gap-4 overflow-y-auto pr-1">
                <dl className="grid gap-3 text-sm">
                  {[
                    ["Datenquelle", lightboxSource],
                    ["Institution", metadataText(lightboxResult.metadata, "institution")],
                    ["Künstler", lightboxArtist],
                    ["Objekt", lightboxObject],
                    ["Datierung", lightboxDate],
                    ["Medium", lightboxMedium],
                    ["Rechte", metadataText(lightboxResult.metadata, "rights_statement")],
                    ["Rang", `#${lightboxResult.rank}`],
                    ["Score", lightboxResult.score.toFixed(4)],
                    ["Modell", searchResponse.model_display_name],
                    ["Suchmodus", searchResponse.search_mode === "image_to_image" ? "Bild-zu-Bild" : "Text-zu-Bild"],
                    ["Suchanfrage", searchResponse.query],
                  ]
                    .filter(([, value]) => String(value ?? "").trim() !== "")
                    .map(([label, value]) => (
                      <div key={label} className="grid grid-cols-[112px_minmax(0,1fr)] gap-3">
                        <dt className="text-black/55">{label}</dt>
                        <dd className="break-words font-medium text-black">{value}</dd>
                      </div>
                    ))}
                </dl>

                <div className="flex flex-wrap gap-2">
                  {!isBm25 && (
                    <button
                      type="button"
                      onClick={() => handleUseAsReference(lightboxResult)}
                      className="mannheim-button-secondary h-10 text-sm"
                    >
                      <ImagePlus className="h-4 w-4" />
                      Als Referenzbild verwenden
                    </button>
                  )}
                  {lightboxObjectUrl && (
                    <a
                      href={lightboxObjectUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="mannheim-button-secondary h-10 text-sm"
                    >
                      <ExternalLink className="h-4 w-4" />
                      Original öffnen
                    </a>
                  )}
                  <a
                    href={imageUrl(lightboxResult.image_url)}
                    target="_blank"
                    rel="noreferrer"
                    className="mannheim-button-secondary h-10 text-sm"
                  >
                    Bilddatei öffnen
                  </a>
                </div>

                <button
                  type="button"
                  onClick={() => setModalTechOpen((value) => !value)}
                  className="text-left text-sm font-semibold text-black/65 hover:text-black"
                  aria-expanded={modalTechOpen}
                >
                  {modalTechOpen ? "Technische Details ausblenden" : "Technische Details anzeigen"}
                </button>

                {modalTechOpen && (
                  <dl className="grid gap-2 rounded border border-[var(--mannheim-border)] bg-[var(--mannheim-gray-10)] p-3 text-xs">
                    <div className="grid grid-cols-[90px_minmax(0,1fr)] gap-3">
                      <dt className="text-black/50">filename</dt>
                      <dd className="break-all text-black">{lightboxResult.filename}</dd>
                    </div>
                    <div className="grid grid-cols-[90px_minmax(0,1fr)] gap-3">
                      <dt className="text-black/50">image_id</dt>
                      <dd className="break-all text-black">{lightboxResult.image_id}</dd>
                    </div>
                    <div className="grid grid-cols-[90px_minmax(0,1fr)] gap-3">
                      <dt className="text-black/50">run_id</dt>
                      <dd className="break-all text-black">{searchResponse.run_id}</dd>
                    </div>
                    <div className="grid grid-cols-[90px_minmax(0,1fr)] gap-3">
                      <dt className="text-black/50">model_id</dt>
                      <dd className="break-all text-black">{searchResponse.model_id}</dd>
                    </div>
                  </dl>
                )}
              </aside>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
