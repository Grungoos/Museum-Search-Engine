from __future__ import annotations

from typing import Any


SOURCE_PREFIXES: tuple[tuple[str, str, str], ...] = (
    ("kunsthalle_mannheim/", "kunsthalle_mannheim", "Kunsthalle Mannheim"),
    ("kunsthalle_mannheim_", "kunsthalle_mannheim", "Kunsthalle Mannheim"),
    ("reiss_engelhorn_museen/", "reiss_engelhorn_museen", "Reiss-Engelhorn-Museen Mannheim"),
    ("reiss_engelhorn_museen_", "reiss_engelhorn_museen", "Reiss-Engelhorn-Museen Mannheim"),
    ("artic_", "artic", "Art Institute of Chicago"),
    ("met_", "met", "The Met"),
    ("cleveland_", "cleveland", "Cleveland Museum of Art"),
    ("cooperhewitt_", "cooperhewitt", "Cooper Hewitt"),
    ("smithsonian_", "smithsonian", "Smithsonian"),
    ("mannheim_", "local", "Museum Mannheim / lokaler Import"),
    ("local_", "local", "Lokaler Import"),
)


SOURCE_ALIASES: tuple[tuple[str, str, str], ...] = (
    ("kunsthalle mannheim", "kunsthalle_mannheim", "Kunsthalle Mannheim"),
    ("kunsthalle", "kunsthalle_mannheim", "Kunsthalle Mannheim"),
    ("reiss-engelhorn-museen", "reiss_engelhorn_museen", "Reiss-Engelhorn-Museen Mannheim"),
    ("reiss engelhorn museen", "reiss_engelhorn_museen", "Reiss-Engelhorn-Museen Mannheim"),
    ("reiss-engelhorn", "reiss_engelhorn_museen", "Reiss-Engelhorn-Museen Mannheim"),
    ("reiss engelhorn", "reiss_engelhorn_museen", "Reiss-Engelhorn-Museen Mannheim"),
    ("rem", "reiss_engelhorn_museen", "Reiss-Engelhorn-Museen Mannheim"),
    ("art institute of chicago", "artic", "Art Institute of Chicago"),
    ("artic", "artic", "Art Institute of Chicago"),
    ("metropolitan museum of art", "met", "The Met"),
    ("the met", "met", "The Met"),
    ("met open access", "met", "The Met"),
    ("cleveland museum of art", "cleveland", "Cleveland Museum of Art"),
    ("cleveland", "cleveland", "Cleveland Museum of Art"),
    ("cooper hewitt", "cooperhewitt", "Cooper Hewitt"),
    ("cooperhewitt", "cooperhewitt", "Cooper Hewitt"),
    ("smithsonian", "smithsonian", "Smithsonian"),
    ("museum mannheim", "local", "Museum Mannheim / lokaler Import"),
    ("lokaler import", "local", "Lokaler Import"),
    ("local", "local", "Lokaler Import"),
)


def clean_source_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def source_from_value(value: Any) -> tuple[str, str] | None:
    text = clean_source_value(value)
    if not text:
        return None
    normalized = text.lower().replace("_", " ")
    for needle, key, label in SOURCE_ALIASES:
        if needle in normalized:
            return key, label
    return stable_unknown_source(text)


def source_from_filename(filename: str) -> tuple[str, str] | None:
    normalized = filename.replace("\\", "/").lower().lstrip("/")
    basename = normalized.rsplit("/", 1)[-1]
    for prefix, key, label in SOURCE_PREFIXES:
        if normalized.startswith(prefix) or basename.startswith(prefix):
            return key, label
    if filename:
        return "local", "Lokaler Import"
    return None


def stable_unknown_source(label: str) -> tuple[str, str]:
    cleaned = " ".join(label.split())
    key = "".join(char.lower() if char.isalnum() else "_" for char in cleaned)
    key = "_".join(part for part in key.split("_") if part)
    return key or "unknown", cleaned or "Unbekannt"


def source_info_from_metadata(metadata: dict[str, Any] | None, filename: str = "") -> tuple[str, str]:
    metadata = metadata or {}
    for field in ("source", "institution", "download_source"):
        detected = source_from_value(metadata.get(field))
        if detected is not None:
            return detected
    detected = source_from_filename(filename)
    if detected is not None:
        return detected
    return "unknown", "Unbekannt"
