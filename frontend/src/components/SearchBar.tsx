import { ImageIcon, Search, SlidersHorizontal, X } from "lucide-react";
import { useState } from "react";

import { imageUrl } from "../api";
import { getSourceLabel, metadataText } from "../metadata";
import type { RetrievalMethod, SearchMode, SearchResponse, SearchResult } from "../types";

interface SearchBarProps {
  query: string;
  topK: number;
  retrievalMethod: RetrievalMethod;
  searchMode: SearchMode;
  response: SearchResponse | null;
  referenceResult: SearchResult | null;
  excludeReferenceImage: boolean;
  loading: boolean;
  disabled?: boolean;
  onQueryChange: (query: string) => void;
  onTopKChange: (topK: number) => void;
  onSearchModeChange: (mode: SearchMode) => void;
  onReferenceClear: () => void;
  onExcludeReferenceImageChange: (exclude: boolean) => void;
  onSearch: () => void;
}

const TOP_K_OPTIONS = [5, 10, 15, 20, 30, 50];

function compactRunId(runId: string): string {
  if (runId.length <= 14) {
    return runId;
  }
  return `${runId.slice(0, 7)}...${runId.slice(-5)}`;
}

function resultTitle(result: SearchResult | null): string {
  if (!result) return "";
  return metadataText(result.metadata, "title") || metadataText(result.metadata, "short_description") || result.filename;
}

export default function SearchBar({
  query,
  topK,
  retrievalMethod,
  searchMode,
  response,
  referenceResult,
  excludeReferenceImage,
  loading,
  disabled = false,
  onQueryChange,
  onTopKChange,
  onSearchModeChange,
  onReferenceClear,
  onExcludeReferenceImageChange,
  onSearch,
}: SearchBarProps) {
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const isBm25 = retrievalMethod === "metadata_keyword_baseline";
  const responseIsBm25 = response?.retrieval_method === "metadata_keyword_baseline";
  const bm25Parameters = response?.retrieval_parameters?.bm25_parameters as Record<string, unknown> | undefined;
  const effectiveTextMode = isBm25 || searchMode === "text_to_image";
  const hasReference = Boolean(referenceResult);
  const searchDisabled = disabled || loading || (effectiveTextMode ? query.trim().length === 0 : !hasReference);

  return (
    <form
      className="grid gap-4"
      onSubmit={(event) => {
        event.preventDefault();
        onSearch();
      }}
    >
      {!isBm25 && (
        <div className="inline-flex w-fit rounded border border-[var(--mannheim-border)] bg-[var(--mannheim-gray-10)] p-1">
          {[
            ["text_to_image", "Text-zu-Bild"],
            ["image_to_image", "Bild-zu-Bild"],
          ].map(([value, label]) => (
            <button
              key={value}
              type="button"
              onClick={() => onSearchModeChange(value as SearchMode)}
              className={`rounded-sm px-3 py-1.5 text-sm font-semibold transition ${
                searchMode === value
                  ? "bg-white text-[var(--mannheim-red)] shadow-sm"
                  : "text-black/65 hover:text-black"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      )}

      {effectiveTextMode ? (
        <div className="grid gap-3 md:grid-cols-[minmax(0,1fr)_150px]">
          <label className="block min-w-0">
            <span className="mannheim-label mb-2 block">Suchanfrage</span>
            <input
              value={query}
              onChange={(event) => onQueryChange(event.target.value)}
              disabled={disabled || loading}
              className="mannheim-field h-14 px-4 text-lg disabled:bg-[var(--mannheim-gray-10)]"
              placeholder="portrait of a woman"
              aria-label="Suchanfrage"
            />
          </label>

          <button
            type="submit"
            disabled={searchDisabled}
            className="mannheim-button-primary mt-auto h-14 text-base"
          >
            <Search className="h-4 w-4" />
            {loading ? "Suche läuft" : "Suchen"}
          </button>
        </div>
      ) : (
        <div className="grid gap-3 md:grid-cols-[minmax(0,1fr)_150px]">
          <div className="min-w-0">
            <span className="mannheim-label mb-2 block">Referenzbild</span>
            {referenceResult ? (
              <div className="flex min-w-0 gap-3 rounded border border-[var(--mannheim-border)] bg-white p-3">
                <div className="h-20 w-24 flex-none rounded bg-[var(--mannheim-gray-10)]">
                  <img
                    src={imageUrl(referenceResult.preview_url)}
                    alt={resultTitle(referenceResult)}
                    className="h-full w-full object-contain p-1"
                  />
                </div>
                <div className="min-w-0 flex-1">
                  <p className="clamp-2 font-semibold text-black" title={resultTitle(referenceResult)}>
                    {resultTitle(referenceResult)}
                  </p>
                  <p className="mt-1 truncate text-sm text-black/60">
                    {getSourceLabel(referenceResult.metadata, referenceResult.filename)}
                  </p>
                  <p className="mt-1 truncate text-xs text-black/45">{referenceResult.image_id}</p>
                </div>
                <button
                  type="button"
                  onClick={onReferenceClear}
                  className="mannheim-button-secondary h-9 w-9 flex-none px-0"
                  title="Referenzbild entfernen"
                  aria-label="Referenzbild entfernen"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            ) : (
              <div className="flex items-center gap-3 rounded border border-dashed border-[var(--mannheim-border)] bg-[var(--mannheim-gray-10)] p-4 text-sm text-black/65">
                <ImageIcon className="h-5 w-5 flex-none text-black/45" />
                <span>Wählen Sie ein Bild aus den Suchergebnissen als Referenzbild aus.</span>
              </div>
            )}
          </div>

          <button
            type="submit"
            disabled={searchDisabled}
            className="mannheim-button-primary mt-auto h-14 text-base"
          >
            <Search className="h-4 w-4" />
            {loading ? "Suche läuft" : "Suchen"}
          </button>
        </div>
      )}

      <div className="border-t border-[var(--mannheim-border)] pt-3">
        <button
          type="button"
          onClick={() => setAdvancedOpen((value) => !value)}
          className="inline-flex items-center gap-2 text-sm font-semibold text-black/70 transition hover:text-black"
          aria-expanded={advancedOpen}
        >
          <SlidersHorizontal className="h-4 w-4" />
          {advancedOpen ? "Erweiterte Suche ausblenden" : "Erweiterte Suche anzeigen"}
        </button>

        {advancedOpen && (
          <div className="mt-3 grid gap-4">
            <div className="grid gap-3 md:grid-cols-[140px_minmax(0,1fr)]">
              <label className="block min-w-0">
                <span className="mannheim-label mb-2 block">Top-K</span>
                <select
                  value={topK}
                  onChange={(event) => onTopKChange(Number(event.target.value))}
                  disabled={disabled || loading}
                  className="mannheim-field h-11 px-3 disabled:bg-[var(--mannheim-gray-10)]"
                >
                  {TOP_K_OPTIONS.map((option) => (
                    <option key={option} value={option}>
                      {option}
                    </option>
                  ))}
                </select>
              </label>

              {!effectiveTextMode ? (
                <label className="flex items-center gap-2 self-end text-sm text-black/70">
                  <input
                    type="checkbox"
                    checked={excludeReferenceImage}
                    onChange={(event) => onExcludeReferenceImageChange(event.target.checked)}
                    className="h-4 w-4 accent-[var(--mannheim-red)]"
                  />
                  Referenzbild aus Treffern ausschließen
                </label>
              ) : isBm25 ? (
                <p className="self-end text-sm leading-5 text-black/55">
                  BM25 durchsucht nur die freigegebenen Metadatenfelder.
                </p>
              ) : null}
            </div>

            {response && (
              <dl className="grid gap-2 border-t border-[var(--mannheim-border)] pt-3 text-sm text-black/70 md:grid-cols-2">
                <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                  <dt>Run-ID</dt>
                  <dd className="truncate font-medium text-black" title={response.run_id}>
                    {compactRunId(response.run_id)}
                  </dd>
                </div>
                <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                  <dt>Suchmodus</dt>
                  <dd className="font-medium text-black">
                    {response.search_mode === "image_to_image" ? "Bild-zu-Bild" : "Text-zu-Bild"}
                  </dd>
                </div>
                <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                  <dt>{responseIsBm25 ? "Kompatibilitäts-ID" : "Modell-ID"}</dt>
                  <dd className="truncate font-medium text-black" title={response.model_id}>
                    {response.model_id}
                  </dd>
                </div>
                <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                  <dt>{responseIsBm25 ? "Verfahrensfamilie" : "Modellfamilie"}</dt>
                  <dd className="font-medium text-black">{response.model_family}</dd>
                </div>
                {responseIsBm25 && (
                  <>
                    <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                      <dt>Retrieval-Methode</dt>
                      <dd className="font-medium text-black">{response.retrieval_method}</dd>
                    </div>
                    <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                      <dt>Baseline-ID</dt>
                      <dd className="font-medium text-black">{response.baseline_id ?? "-"}</dd>
                    </div>
                    <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                      <dt>Score-Typ</dt>
                      <dd className="font-medium text-black">{response.score_type}</dd>
                    </div>
                    <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                      <dt>BM25-Parameter</dt>
                      <dd className="font-medium text-black">
                        k1={String(bm25Parameters?.k1 ?? "-")} · b={String(bm25Parameters?.b ?? "-")} · eps=
                        {String(bm25Parameters?.epsilon ?? "-")}
                      </dd>
                    </div>
                    <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                      <dt>Tokenizer</dt>
                      <dd className="truncate font-medium text-black">
                        {String(response.retrieval_parameters?.tokenizer_version ?? "-")}
                      </dd>
                    </div>
                    <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                      <dt>Fingerprint</dt>
                      <dd
                        className="truncate font-medium text-black"
                        title={String(response.retrieval_parameters?.corpus_fingerprint ?? "")}
                      >
                        {String(response.retrieval_parameters?.corpus_fingerprint ?? "-").slice(0, 16)}
                        {response.retrieval_parameters?.corpus_fingerprint ? "..." : ""}
                      </dd>
                    </div>
                  </>
                )}
                {response.search_mode === "image_to_image" && (
                  <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                    <dt>Referenzbild</dt>
                    <dd
                      className="truncate font-medium text-black"
                      title={response.reference_image_id ?? response.reference_filename ?? ""}
                    >
                      {response.reference_image_id ?? response.reference_filename}
                    </dd>
                  </div>
                )}
                <div className="grid grid-cols-[150px_minmax(0,1fr)] gap-3">
                  <dt>Indexdatum</dt>
                  <dd className="truncate font-medium text-black">
                    {response.index_created_at ? new Date(response.index_created_at).toLocaleString() : "-"}
                  </dd>
                </div>
              </dl>
            )}
          </div>
        )}
      </div>
    </form>
  );
}
