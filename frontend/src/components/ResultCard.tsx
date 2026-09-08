import { ImagePlus, Maximize2 } from "lucide-react";

import { imageUrl } from "../api";
import { getSourceLabel } from "../metadata";
import type { SearchResult } from "../types";

interface ResultCardProps {
  result: SearchResult;
  onOpenImage: (result: SearchResult) => void;
  onUseAsReference?: (result: SearchResult) => void;
}

function cleanValue(value: unknown): string {
  if (value === null || value === undefined) {
    return "";
  }
  return String(value).trim();
}

function firstMetadataValue(result: SearchResult, keys: string[]): string {
  for (const key of keys) {
    const value = cleanValue(result.metadata[key]);
    if (value) {
      return value;
    }
  }
  return "";
}

export default function ResultCard({
  result,
  onOpenImage,
  onUseAsReference,
}: ResultCardProps) {
  const sourceLabel = getSourceLabel(result.metadata, result.filename);
  const title = firstMetadataValue(result, ["title", "short_description"]);
  const artist = firstMetadataValue(result, ["artist"]);
  const objectType = firstMetadataValue(result, ["object_name", "classification", "object_type", "category"]);
  const altText = title || result.filename;

  return (
    <article className="mannheim-card group flex h-full flex-col overflow-hidden transition hover:border-[var(--mannheim-gray-30)] hover:bg-white">
      <div className="relative aspect-[4/3] bg-[var(--mannheim-gray-10)]">
        <button
          type="button"
          onClick={() => onOpenImage(result)}
          className="h-full w-full bg-[var(--mannheim-gray-10)]"
          title="Große Vorschau öffnen"
        >
          <img
            src={imageUrl(result.preview_url)}
            alt={altText}
            className="h-full w-full object-contain p-2 transition group-hover:scale-[1.01]"
            loading="lazy"
          />
        </button>
        <div className="absolute left-3 top-3 rounded-sm bg-[var(--mannheim-red)] px-2 py-1 text-xs font-semibold text-white">
          #{result.rank}
        </div>
        <div className="absolute right-3 top-3 rounded-sm border border-[var(--mannheim-border)] bg-white/95 p-1.5 text-black">
          <Maximize2 className="h-3.5 w-3.5" />
        </div>
      </div>

      <div className="flex h-[15rem] flex-col p-4">
        <div className="grid gap-2">
          <h3 className="clamp-2 min-h-[2.75rem] text-base font-semibold leading-snug text-black" title={title || undefined}>
            {title || "Ohne Titel"}
          </h3>
          {artist && (
            <p className="clamp-2 text-sm leading-5 text-black/70" title={artist}>
              <span className="text-black/45">Künstler: </span>{artist}
            </p>
          )}
          {objectType && (
            <p className="clamp-1 text-sm text-black/70" title={objectType}>
              <span className="text-black/45">Objekt: </span>{objectType}
            </p>
          )}
          <p className="clamp-2 text-xs text-black/60" title={sourceLabel}>
            <span className="text-black/45">Datenquelle: </span>
            <span className="font-medium text-black/75">{sourceLabel}</span>
          </p>
        </div>
        {onUseAsReference && (
          <button
            type="button"
            onClick={() => onUseAsReference(result)}
            className="mannheim-button-secondary mt-auto h-9 self-start text-sm"
          >
            <ImagePlus className="h-4 w-4" />
            Als Referenzbild verwenden
          </button>
        )}
      </div>
    </article>
  );
}
