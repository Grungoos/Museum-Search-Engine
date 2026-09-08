import type { Metadata } from "./types";

const SOURCE_PREFIXES: Array<[string, string, string]> = [
  ["kunsthalle_mannheim/", "kunsthalle_mannheim", "Kunsthalle Mannheim"],
  ["kunsthalle_mannheim_", "kunsthalle_mannheim", "Kunsthalle Mannheim"],
  ["reiss_engelhorn_museen/", "reiss_engelhorn_museen", "Reiss-Engelhorn-Museen Mannheim"],
  ["reiss_engelhorn_museen_", "reiss_engelhorn_museen", "Reiss-Engelhorn-Museen Mannheim"],
  ["artic_", "artic", "Art Institute of Chicago"],
  ["met_", "met", "The Met"],
  ["cleveland_", "cleveland", "Cleveland Museum of Art"],
  ["cooperhewitt_", "cooperhewitt", "Cooper Hewitt"],
  ["smithsonian_", "smithsonian", "Smithsonian"],
  ["mannheim_", "local", "Museum Mannheim / lokaler Import"],
  ["local_", "local", "Lokaler Import"],
];

function cleanValue(value: unknown): string {
  if (value === null || value === undefined) {
    return "";
  }
  return String(value).trim();
}

function normalizeSourceInfo(value: string): { source_key: string; label: string } {
  const lower = value.toLowerCase().replace(/_/g, " ");
  if (lower.includes("kunsthalle")) {
    return { source_key: "kunsthalle_mannheim", label: "Kunsthalle Mannheim" };
  }
  if (
    lower.includes("reiss-engelhorn") ||
    lower.includes("reiss engelhorn") ||
    lower.includes("reiss-engelhorn-museen") ||
    lower.includes("reiss engelhorn museen") ||
    lower === "rem" ||
    lower.includes(" rem ")
  ) {
    return { source_key: "reiss_engelhorn_museen", label: "Reiss-Engelhorn-Museen Mannheim" };
  }
  if (lower.includes("art institute") || lower.includes("artic")) {
    return { source_key: "artic", label: "Art Institute of Chicago" };
  }
  if (lower.includes("metropolitan") || lower.includes("the met") || lower.includes("met open access")) {
    return { source_key: "met", label: "The Met" };
  }
  if (lower.includes("cleveland")) {
    return { source_key: "cleveland", label: "Cleveland Museum of Art" };
  }
  if (lower.includes("cooper")) {
    return { source_key: "cooperhewitt", label: "Cooper Hewitt" };
  }
  if (lower.includes("smithsonian")) {
    return { source_key: "smithsonian", label: "Smithsonian" };
  }
  if (lower.includes("mannheim")) {
    return { source_key: "local", label: "Museum Mannheim / lokaler Import" };
  }
  const sourceKey = lower.replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
  return { source_key: sourceKey || "unknown", label: value };
}

export function metadataText(metadata: Metadata, key: string): string {
  return cleanValue(metadata[key]);
}

export function getSourceLabel(metadata: Metadata, filename: string): string {
  return getSourceInfo(metadata, filename).label;
}

export function getSourceInfo(metadata: Metadata, filename: string): { source_key: string; label: string } {
  const directSource =
    cleanValue(metadata.source) ||
    cleanValue(metadata.institution) ||
    cleanValue(metadata.download_source);
  if (directSource) {
    return normalizeSourceInfo(directSource);
  }

  const lowerFilename = filename.toLowerCase().replace(/\\/g, "/").replace(/^\/+/, "");
  const basename = lowerFilename.split("/").pop() ?? lowerFilename;
  const prefixMatch = SOURCE_PREFIXES.find(([prefix]) => lowerFilename.startsWith(prefix) || basename.startsWith(prefix));
  return prefixMatch
    ? { source_key: prefixMatch[1], label: prefixMatch[2] }
    : { source_key: "unknown", label: "Unbekannt" };
}
