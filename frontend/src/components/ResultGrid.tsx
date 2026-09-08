import { useEffect, useState } from "react";

import { imageUrl } from "../api";
import { getSourceLabel, metadataText } from "../metadata";
import type { SearchResponse, SearchResult } from "../types";
import ResultCard from "./ResultCard";

interface ResultGridProps {
  response: SearchResponse | null;
  loading: boolean;
  onOpenImage: (result: SearchResult) => void;
  onUseAsReference?: (result: SearchResult) => void;
}

const INITIAL_VISIBLE_COUNT = 10;
const LOAD_STEP = 10;
const EMPTY_RESULTS: SearchResult[] = [];


function referenceTitle(response: SearchResponse): string {
  return (
    metadataText(response.reference_metadata, "title") ||
    metadataText(response.reference_metadata, "short_description") ||
    response.reference_filename ||
    response.reference_image_id ||
    "Referenzbild"
  );
}

export default function ResultGrid({
  response,
  loading,
  onOpenImage,
  onUseAsReference,
}: ResultGridProps) {
  const [visibleCount, setVisibleCount] = useState(INITIAL_VISIBLE_COUNT);

  useEffect(() => {
    setVisibleCount(INITIAL_VISIBLE_COUNT);
  }, [response?.run_id, response?.query, response?.model_id]);

  const responseResults = response?.results ?? EMPTY_RESULTS;
  const totalResults = responseResults.length;
  const boundedVisibleCount = Math.min(visibleCount, totalResults);
  const visibleResults = responseResults.slice(0, boundedVisibleCount);
  const hasMore = boundedVisibleCount < totalResults;
  const nextVisibleCount = Math.min(boundedVisibleCount + LOAD_STEP, totalResults);

  if (loading) {
    return (
      <section className="grid min-w-0 gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {Array.from({ length: 6 }).map((_, index) => (
          <div key={index} className="mannheim-card h-80 animate-pulse overflow-hidden">
            <div className="h-44 bg-[var(--mannheim-gray-20)]" />
            <div className="space-y-3 p-4">
              <div className="h-4 w-2/3 bg-[var(--mannheim-gray-20)]" />
              <div className="h-3 w-1/2 bg-[var(--mannheim-gray-20)]" />
              <div className="h-10 bg-[var(--mannheim-gray-10)]" />
            </div>
          </div>
        ))}
      </section>
    );
  }

  if (!response) {
    return (
      <section className="mannheim-panel min-w-0 border-dashed p-10 text-center text-sm text-black/60">
        Noch keine Treffer vorhanden.
      </section>
    );
  }

  const isImageSearch = response.search_mode === "image_to_image";
  const isBm25 = response.retrieval_method === "metadata_keyword_baseline";

  return (
    <section className="grid min-w-0 gap-4">
      {isImageSearch && response.reference_preview_url && (
        <div className="mannheim-panel flex min-w-0 gap-3 p-3">
          <div className="h-20 w-24 flex-none rounded bg-white">
            <img
              src={imageUrl(response.reference_preview_url)}
              alt={referenceTitle(response)}
              className="h-full w-full object-contain p-1"
            />
          </div>
          <div className="min-w-0">
            <p className="mannheim-label">Bild-zu-Bild-Suche auf Basis des Referenzbildes</p>
            <p className="mt-1 clamp-2 font-semibold text-black" title={referenceTitle(response)}>
              {referenceTitle(response)}
            </p>
            <p className="mt-1 text-sm text-black/60">
              {getSourceLabel(response.reference_metadata, response.reference_filename ?? "")}
            </p>
          </div>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {visibleResults.map((result) => (
          <ResultCard
            key={`${result.rank}-${result.image_id}-${result.filename}`}
            result={result}
            onOpenImage={onOpenImage}
            onUseAsReference={isBm25 ? undefined : onUseAsReference}
          />
        ))}
      </div>

      {(hasMore || boundedVisibleCount > INITIAL_VISIBLE_COUNT) && (
        <div className="flex flex-wrap justify-center gap-2">
          {hasMore && (
            <button
              type="button"
              onClick={() => setVisibleCount(nextVisibleCount)}
              className="mannheim-button-secondary h-10 text-sm"
            >
              Weitere Treffer laden
            </button>
          )}
          {boundedVisibleCount > INITIAL_VISIBLE_COUNT && (
            <button
              type="button"
              onClick={() => setVisibleCount(INITIAL_VISIBLE_COUNT)}
              className="mannheim-button-secondary h-10 text-sm"
            >
              Weniger anzeigen
            </button>
          )}
        </div>
      )}
    </section>
  );
}
