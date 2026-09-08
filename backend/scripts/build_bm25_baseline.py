from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.bm25_baseline_service import BM25BaselineService


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the MUSE BM25 metadata baseline index.")
    parser.add_argument("--force", action="store_true", help="Rebuild the index even when a valid index exists.")
    args = parser.parse_args()

    service = BM25BaselineService()
    response = service.build_index(force_rebuild=args.force)

    print(f"Status: {response.status}")
    print(f"Message: {response.message}")
    print(f"Baseline-ID: {response.baseline_id}")
    print(f"Dokumente: {response.document_count}")
    print(f"Quellenverteilung: {response.source_distribution}")
    print(f"Corpus-Versionen: {response.corpus_versions}")
    print(f"Feldliste: {', '.join(response.search_fields)}")
    print(f"BM25-Parameter: {response.bm25_parameters}")
    print(f"Tokenizer-Version: {response.tokenizer_version}")
    print(f"Corpus-Fingerprint: {response.corpus_fingerprint}")
    print(f"metadata.csv SHA-256: {response.metadata_sha256}")
    print(f"Indexartefakt: {response.index_path}")
    if response.warnings:
        print("Warnungen:")
        for warning in response.warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
