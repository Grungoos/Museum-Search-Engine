import { ChevronDown, ChevronUp, Database, RefreshCw } from "lucide-react";
import { useState } from "react";

import type { BM25IndexStatus, ClipModel, IndexStatus, RetrievalMethod } from "../types";

export interface SourceCount {
  source_key: string;
  label: string;
  count: number;
}

interface IndexPanelProps {
  status: IndexStatus | null;
  bm25Status: BM25IndexStatus | null;
  retrievalMethod: RetrievalMethod;
  models: ClipModel[];
  selectedModelId: string;
  sourceCounts: SourceCount[];
  loading: boolean;
  bm25Loading: boolean;
  modelsLoading: boolean;
  sourcesLoading: boolean;
  selectedSources: string[];
  message: string | null;
  onRetrievalMethodChange: (method: RetrievalMethod) => void;
  onModelChange: (modelId: string) => void;
  onSourceToggle: (sourceKey: string) => void;
  onSelectAllSources: () => void;
  onClearSources: () => void;
  onBuild: (force: boolean) => void;
  onBuildBm25: (force: boolean) => void;
}

const MODEL_FAMILY_LABELS: Record<string, string> = {
  clip: "CLIP",
  openclip: "OpenCLIP",
  siglip2: "SigLIP 2",
};

function groupedModels(models: ClipModel[]): Array<[string, ClipModel[]]> {
  const order = ["clip", "openclip", "siglip2"];
  return order
    .map((family) => [family, models.filter((model) => model.model_family === family)] as [string, ClipModel[]])
    .filter(([, familyModels]) => familyModels.length > 0);
}

function formatNumber(value: number | null | undefined): string {
  return new Intl.NumberFormat("de-DE").format(value ?? 0);
}

function compactFingerprint(value: string | null | undefined): string {
  if (!value) return "-";
  return value.length > 16 ? `${value.slice(0, 12)}...` : value;
}

export default function IndexPanel({
  status,
  bm25Status,
  retrievalMethod,
  models,
  selectedModelId,
  sourceCounts,
  loading,
  bm25Loading,
  modelsLoading,
  sourcesLoading,
  selectedSources,
  message,
  onRetrievalMethodChange,
  onModelChange,
  onSourceToggle,
  onSelectAllSources,
  onClearSources,
  onBuild,
  onBuildBm25,
}: IndexPanelProps) {
  const [detailsOpen, setDetailsOpen] = useState(false);
  const isBm25 = retrievalMethod === "metadata_keyword_baseline";
  const selectedModel = models.find((model) => model.model_id === selectedModelId) ?? null;
  const hasIndex = Boolean(status?.exists && !status.invalid);
  const hasBm25Index = Boolean(bm25Status?.exists && !bm25Status.invalid);
  const actionLoading = isBm25 ? bm25Loading : loading;
  const buildLabel = isBm25
    ? hasBm25Index
      ? "BM25 neu berechnen"
      : "BM25-Index erstellen"
    : hasIndex
      ? "Index neu berechnen"
      : "Index erstellen";

  return (
    <section className="mannheim-panel min-w-0 p-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="mannheim-label">Modell und Index</h2>
        </div>
        <div className="grid h-9 w-9 place-items-center rounded bg-[var(--mannheim-gray-10)] text-black/70">
          <Database className="h-4 w-4" />
        </div>
      </div>

      <label className="mt-4 block min-w-0">
        <span className="mannheim-label mb-2 block">Suchverfahren</span>
        <select
          value={retrievalMethod}
          onChange={(event) => onRetrievalMethodChange(event.target.value as RetrievalMethod)}
          className="mannheim-field h-11 px-3"
        >
          <option value="vlm_embedding">Vision-Language-Modell</option>
          <option value="metadata_keyword_baseline">BM25-basierte Metadatensuche</option>
        </select>
      </label>

      {!isBm25 && (
        <label className="mt-4 block min-w-0">
          <span className="mannheim-label mb-2 block">Vision-Language-Modell</span>
          <select
            value={selectedModelId}
            disabled={modelsLoading || models.length === 0}
            onChange={(event) => onModelChange(event.target.value)}
            className="mannheim-field h-11 px-3 disabled:bg-[var(--mannheim-gray-10)]"
          >
            {models.length === 0 && (
              <option value={selectedModelId}>
                {modelsLoading ? "Modelle werden geladen" : "Keine Modelle verfügbar"}
              </option>
            )}
            {groupedModels(models).map(([family, familyModels]) => (
              <optgroup key={family} label={MODEL_FAMILY_LABELS[family] ?? family}>
                {familyModels.map((model) => (
                  <option key={model.model_id} value={model.model_id}>
                    {model.display_name}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
      )}


      {message && (
        <p className="mt-4 break-words border-l-4 border-[var(--mannheim-red)] bg-[var(--mannheim-gray-10)] px-3 py-2 text-sm text-black">
          {message}
        </p>
      )}

      <button
        type="button"
        disabled={actionLoading}
        onClick={() => (isBm25 ? onBuildBm25(hasBm25Index) : onBuild(hasIndex))}
        className="mannheim-button-primary mt-4 h-11 w-full text-sm"
      >
        <RefreshCw className={`h-4 w-4 ${actionLoading ? "animate-spin" : ""}`} />
        {buildLabel}
      </button>

      <button
        type="button"
        onClick={() => setDetailsOpen((value) => !value)}
        className="mt-4 inline-flex w-full items-center justify-between border-t border-[var(--mannheim-border)] pt-3 text-sm font-semibold text-black/70 hover:text-black"
        aria-expanded={detailsOpen}
      >
        {detailsOpen ? "Indexdetails ausblenden" : "Indexdetails anzeigen"}
        {detailsOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
      </button>

      {detailsOpen && (
        <dl className="mt-3 grid gap-2 text-sm">
          {isBm25 ? (
            <>
              <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                <dt className="text-black/55">Baseline-ID</dt>
                <dd className="truncate text-right text-black" title={bm25Status?.baseline_id ?? ""}>
                  {bm25Status?.baseline_id ?? "bm25_metadata_v1"}
                </dd>
              </div>
              <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                <dt className="text-black/55">Aufbau</dt>
                <dd className="truncate text-right text-black">
                  {bm25Status?.created_at ? new Date(bm25Status.created_at).toLocaleString() : "Nie"}
                </dd>
              </div>
              <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                <dt className="text-black/55">k1 / b / eps</dt>
                <dd className="text-right text-black">
                  {bm25Status?.bm25_parameters?.k1 ?? "1.5"} / {bm25Status?.bm25_parameters?.b ?? "0.75"} /{" "}
                  {bm25Status?.bm25_parameters?.epsilon ?? "0.25"}
                </dd>
              </div>
              <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                <dt className="text-black/55">Tokenizer</dt>
                <dd className="truncate text-right text-black" title={bm25Status?.tokenizer_version ?? ""}>
                  {bm25Status?.tokenizer_version ?? "muse_unicode_tokenizer_v1"}
                </dd>
              </div>
              <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                <dt className="text-black/55">Fingerprint</dt>
                <dd className="truncate text-right text-black" title={bm25Status?.corpus_fingerprint ?? ""}>
                  {compactFingerprint(bm25Status?.corpus_fingerprint)}
                </dd>
              </div>
              <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                <dt className="text-black/55">Felder</dt>
                <dd className="break-words text-right text-black">{bm25Status?.search_fields?.join(", ") || "-"}</dd>
              </div>
              {bm25Status?.invalid_reason && (
                <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                  <dt className="text-black/55">Grund</dt>
                  <dd className="break-words text-right text-[var(--mannheim-red)]">{bm25Status.invalid_reason}</dd>
                </div>
              )}
            </>
          ) : (
            <>
              <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                <dt className="text-black/55">Ausgewählt</dt>
                <dd className="truncate text-right text-black" title={selectedModel?.display_name ?? selectedModelId}>
                  {selectedModel?.display_name ?? status?.model_display_name ?? selectedModelId}
                </dd>
              </div>
              <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                <dt className="text-black/55">Letzter Aufbau</dt>
                <dd className="truncate text-right text-black">
                  {status?.last_created_at ? new Date(status.last_created_at).toLocaleString() : "Nie"}
                </dd>
              </div>
              <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                <dt className="text-black/55">Gerät</dt>
                <dd className="text-right text-black">{status?.device ?? "unbekannt"}</dd>
              </div>
              <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                <dt className="text-black/55">Dimension</dt>
                <dd className="text-right text-black">{status?.embedding_dim ?? "-"}</dd>
              </div>
              {status?.invalid_reason && (
                <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3">
                  <dt className="text-black/55">Grund</dt>
                  <dd className="break-words text-right text-[var(--mannheim-red)]">{status.invalid_reason}</dd>
                </div>
              )}
            </>
          )}
        </dl>
      )}

      <section className="mt-5 border-t border-[var(--mannheim-border)] pt-4">
        <div className="flex items-center justify-between gap-3">
          <h3 className="mannheim-label">Datenquellen</h3>
          {sourceCounts.length > 0 && (
            <div className="flex gap-2 text-xs font-semibold">
              <button type="button" onClick={onSelectAllSources} className="text-black/60 hover:text-black">
                Alle
              </button>
              <span className="text-black/25">/</span>
              <button type="button" onClick={onClearSources} className="text-black/60 hover:text-black">
                Keine
              </button>
            </div>
          )}
        </div>
        {sourcesLoading ? (
          <p className="mt-3 text-sm leading-5 text-black/55">Datenquellen werden geladen.</p>
        ) : sourceCounts.length > 0 ? (
          <ul className="mt-3 grid gap-2 text-sm">
            {sourceCounts.map((source) => (
              <li key={source.source_key} className="min-w-0">
                <label className="flex min-w-0 cursor-pointer items-center gap-3 rounded border border-transparent px-1 py-1 hover:border-[var(--mannheim-border)] hover:bg-[var(--mannheim-gray-10)]">
                  <input
                    type="checkbox"
                    checked={selectedSources.includes(source.source_key)}
                    onChange={() => onSourceToggle(source.source_key)}
                    className="h-4 w-4 flex-none accent-[var(--mannheim-red)]"
                  />
                  <span className="min-w-0 flex-1 truncate text-black/75" title={source.label}>
                    {source.label}
                  </span>
                  <span className="flex-none font-medium tabular-nums text-black">{formatNumber(source.count)}</span>
                </label>
              </li>
            ))}
          </ul>
        ) : (
          <p className="mt-3 text-sm leading-5 text-black/55">
            Datenquellen werden nach einer Suche oder aus den Metadaten angezeigt.
          </p>
        )}
      </section>
    </section>
  );
}
