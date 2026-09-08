from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.bm25_baseline_service import BM25BaselineService
from app.corpus_fingerprint import compute_dataset_fingerprint
from app.experiment_manifest import ExperimentManifestValidator
from app.index_service import IndexService
from app.model_registry import MAIN_EVALUATION_VLM_MODEL_IDS
from app.services.model_factory import ModelFactory

REPORT_PATH = BACKEND_DIR / "outputs" / "main_evaluation" / "index_build_report.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or verify the three evaluation MUSE VLM indexes.")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--build-missing", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--model-id", choices=MAIN_EVALUATION_VLM_MODEL_IDS)
    parser.add_argument("--strict", action="store_true", default=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    factory = ModelFactory()
    if args.device != "auto":
        factory.device = args.device
    index_service = IndexService(factory)
    bm25_service = BM25BaselineService()
    validator = ExperimentManifestValidator(index_service=index_service, bm25_service=bm25_service)
    started = datetime.now(timezone.utc)
    dataset = compute_dataset_fingerprint()
    initial_status = validator.status()
    model_ids = [args.model_id] if args.model_id else list(MAIN_EVALUATION_VLM_MODEL_IDS)
    build_enabled = args.build_missing or args.force_rebuild
    verify_only = args.verify_only or not build_enabled
    report: dict[str, object] = {
        "started_at": started.isoformat(),
        "ended_at": None,
        "manifest_digest": initial_status["manifest"]["digest"],
        "dataset_fingerprints": {
            "corpus_fingerprint": dataset.corpus_fingerprint,
            "metadata_sha256": dataset.metadata_sha256,
            "image_manifest_sha256": dataset.image_manifest_sha256,
            "ordered_image_ids_sha256": dataset.ordered_image_ids_sha256,
        },
        "verify_only": verify_only,
        "strict": args.strict,
        "models": [],
        "errors": [],
        "final_ready": False,
    }
    if initial_status["manifest"]["valid"] is not True:
        report["errors"].append("Manifest ist nicht valide; Indexbau wird nicht gestartet.")
        write_report(report)
        print("Manifest is not valid. See report.")
        return 1

    for model_id in model_ids:
        item: dict[str, object] = {"model_id": model_id, "status": "pending", "duration_seconds": 0.0}
        start = time.perf_counter()
        try:
            before = index_service.validate_evaluation_index(model_id, dataset=dataset)
            item["before_valid"] = before["index_valid"]
            item["before_blockers"] = before["blockers"]
            if verify_only:
                item["status"] = "valid" if before["index_valid"] else "missing_or_invalid"
            elif args.force_rebuild or (args.build_missing and not before["index_valid"]):
                response = index_service.build_index(
                    model_id=model_id,
                    force_rebuild=args.force_rebuild,
                    strict_mode=args.strict,
                )
                item["build_response"] = response.model_dump()
                factory.unload_all_models()
                after = index_service.validate_evaluation_index(model_id, dataset=dataset)
                item["after_valid"] = after["index_valid"]
                item["after_blockers"] = after["blockers"]
                item["status"] = "built" if after["index_valid"] else "built_but_invalid"
            else:
                item["status"] = "skipped_existing_valid"
            after_status = index_service.get_status(model_id)
            item["observed_dimension"] = after_status.observed_embedding_dim or after_status.embedding_dim
            item["image_count"] = after_status.image_count
        except Exception as exc:
            item["status"] = "failed"
            item["error"] = str(exc)
            report["errors"].append(f"{model_id}: {exc}")
            factory.unload_all_models()
            if not args.continue_on_error:
                item["duration_seconds"] = round(time.perf_counter() - start, 3)
                report["models"].append(item)
                break
        item["duration_seconds"] = round(time.perf_counter() - start, 3)
        report["models"].append(item)
        factory.unload_all_models()

    final_status = validator.status()
    report["final_ready"] = bool(final_status["ready"])
    report["final_blockers"] = final_status["blockers"]
    report["ended_at"] = datetime.now(timezone.utc).isoformat()
    write_report(report)
    print(f"Wrote {REPORT_PATH}")
    return 0 if not report["errors"] else 1


def write_report(report: dict[str, object]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
