from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image, ImageOps

from .config import (
    IMAGES_DIR,
    PREVIEW_JPEG_QUALITY,
    PREVIEW_MAX_EDGE,
    PREVIEWS_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    ensure_directories,
)


class PreviewService:
    def get_preview_path(self, filename: str) -> Path:
        source_path = self._resolve_image_path(filename)
        preview_path = self._cache_path(source_path)

        if preview_path.exists():
            return preview_path

        ensure_directories()
        with Image.open(source_path) as image:
            preview = ImageOps.exif_transpose(image).convert("RGB")
            preview.thumbnail((PREVIEW_MAX_EDGE, PREVIEW_MAX_EDGE), Image.Resampling.LANCZOS)
            preview.save(
                preview_path,
                format="JPEG",
                quality=PREVIEW_JPEG_QUALITY,
                optimize=True,
            )
        return preview_path

    @staticmethod
    def _resolve_image_path(filename: str) -> Path:
        try:
            image_path = (IMAGES_DIR / filename).resolve()
            image_path.relative_to(IMAGES_DIR.resolve())
        except Exception as exc:
            raise FileNotFoundError("Image not found.") from exc

        if not image_path.is_file() or image_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise FileNotFoundError("Image not found.")
        return image_path

    @staticmethod
    def _cache_path(source_path: Path) -> Path:
        relative_name = source_path.relative_to(IMAGES_DIR).as_posix()
        stat = source_path.stat()
        cache_key = (
            f"preview-v2|{relative_name}|{stat.st_mtime_ns}|{stat.st_size}|"
            f"{PREVIEW_MAX_EDGE}|{PREVIEW_JPEG_QUALITY}"
        )
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:24]
        safe_stem = hashlib.sha256(relative_name.encode("utf-8")).hexdigest()[:12]
        return PREVIEWS_DIR / f"{safe_stem}_{digest}.jpg"
