from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sqlite3
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import quote


RELEVANCE_VALUES = (0, 1, 2, 3)
SECONDARY_SAMPLE_VERSION = "secondary_task_image_v1"
EVALUATION_VLM_MODEL_IDS = (
    "openai_clip_vit_b_16",
    "openclip_vit_b_16_laion2b_s34b_b88k",
    "siglip2_base_patch16_224",
)
EVALUATION_BM25_MODEL_ID = "bm25_metadata_baseline_v1"
EVALUATION_VLM_RETRIEVAL_METHOD = "vlm_embedding"
EVALUATION_BM25_RETRIEVAL_METHOD = "metadata_keyword_baseline"
EXPECTED_TEXT_TASKS = 30
EXPECTED_IMAGE_TASKS = 16
EXPECTED_TEXT_RUNS = 120
EXPECTED_IMAGE_RUNS = 48
EXPECTED_TOTAL_RUNS = 168
EXPECTED_HITS_PER_RUN = 10


class ExperimentStore:
    """SQLite persistence for the isolated evaluation-evaluation workflow.

    The schema is deliberately migration-safe: an existing experiment database is
    never recreated by this class and all additional columns are installed only
    after checking the current table definition.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    experiment_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    search_mode TEXT NOT NULL,
                    query_id TEXT,
                    query_text TEXT,
                    query_type TEXT,
                    reference_id TEXT,
                    reference_image_id TEXT,
                    reference_filename TEXT,
                    information_need TEXT,
                    relevance_criteria TEXT,
                    PRIMARY KEY (experiment_id, task_id)
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    retrieval_method TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_family TEXT NOT NULL,
                    model_display_name TEXT NOT NULL,
                    search_mode TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hits (
                    run_id TEXT NOT NULL,
                    image_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    rank INTEGER NOT NULL,
                    score REAL,
                    source_key TEXT,
                    PRIMARY KEY (run_id, image_id)
                );
                CREATE TABLE IF NOT EXISTS pool_entries (
                    experiment_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    image_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    source_key TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (experiment_id, task_id, image_id)
                );
                CREATE TABLE IF NOT EXISTS raters (
                    rater_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL DEFAULT 'primary',
                    created_at TEXT NOT NULL,
                    display_name TEXT,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS assignments (
                    assignment_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    image_id TEXT NOT NULL,
                    rater_id TEXT NOT NULL,
                    display_order INTEGER NOT NULL,
                    randomization_key TEXT NOT NULL,
                    completed_at TEXT,
                    UNIQUE (experiment_id, task_id, image_id, rater_id)
                );
                CREATE TABLE IF NOT EXISTS judgments (
                    judgment_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    image_id TEXT NOT NULL,
                    rater_id TEXT NOT NULL,
                    relevance INTEGER NOT NULL,
                    error_type TEXT,
                    comment TEXT,
                    saved_at TEXT NOT NULL,
                    UNIQUE (experiment_id, task_id, image_id, rater_id)
                );
                CREATE TABLE IF NOT EXISTS step_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    step_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS assignment_batches (
                    batch_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    rater_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    sample_version TEXT NOT NULL,
                    sampling_unit TEXT NOT NULL,
                    sampling_fraction_target REAL NOT NULL,
                    sampling_seed INTEGER NOT NULL,
                    pool_digest TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    manifest_digest TEXT NOT NULL,
                    UNIQUE (experiment_id, rater_id, sample_version)
                );
                CREATE TABLE IF NOT EXISTS pool_freezes (
                    experiment_id TEXT PRIMARY KEY,
                    pool_digest TEXT NOT NULL,
                    frozen_at TEXT NOT NULL,
                    manifest_digest TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agreement_reports (
                    report_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    primary_rater_id TEXT NOT NULL,
                    secondary_rater_id TEXT NOT NULL,
                    manifest_digest TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    report_json TEXT NOT NULL
                );
                """
            )
            self._ensure_column(connection, "tasks", "reference_group", "TEXT")
            self._ensure_column(connection, "assignments", "batch_id", "TEXT")
            self._ensure_column(connection, "assignments", "sampling_stratum", "TEXT")
            self._ensure_column(connection, "assignments", "is_secondary_sample", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(connection, "raters", "display_name", "TEXT")
            self._ensure_column(connection, "raters", "updated_at", "TEXT")

    @staticmethod
    def _ensure_column(connection: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        columns = {str(row["name"]) for row in connection.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in columns:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def upsert_experiment(self, manifest: dict[str, Any]) -> None:
        experiment_id = str(manifest["experiment_id"])
        title = str(manifest.get("title") or experiment_id)
        created_at = datetime.now(timezone.utc).isoformat()
        serialized = json.dumps(manifest, ensure_ascii=False, sort_keys=True)
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT manifest_json FROM experiments WHERE experiment_id = ?", (experiment_id,)
            ).fetchone()
            if existing and str(existing["manifest_json"]) != serialized and self._has_experiment_activity(connection, experiment_id):
                raise ValueError("Das Manifest darf nach evaluationen Runs, Pooling, Assignments oder Bewertungen nicht geändert werden.")
            connection.execute(
                """
                INSERT INTO experiments (experiment_id, title, manifest_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(experiment_id) DO UPDATE SET
                    title=excluded.title,
                    manifest_json=excluded.manifest_json
                """,
                (experiment_id, title, serialized, created_at),
            )

    @staticmethod
    def _has_experiment_activity(connection: sqlite3.Connection, experiment_id: str) -> bool:
        for table in ("runs", "pool_entries", "assignments", "judgments"):
            row = connection.execute(f"SELECT COUNT(*) AS value FROM {table} WHERE experiment_id = ?", (experiment_id,)).fetchone()
            if int(row["value"]):
                return True
        return False

    def evaluation_data_status(self, experiment_id: str) -> dict[str, int]:
        with self._connect() as connection:
            return {
                table: int(connection.execute(f"SELECT COUNT(*) AS value FROM {table} WHERE experiment_id = ?", (experiment_id,)).fetchone()["value"])
                for table in ("runs", "pool_entries", "assignments", "judgments")
            }

    def ensure_rater_profiles(self, raters: dict[str, str]) -> None:
        """Create the manifest-defined technical profiles without inventing names."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            for rater_id, role in raters.items():
                self._ensure_rater(connection, rater_id=rater_id, role=role)
                connection.execute(
                    "UPDATE raters SET updated_at = COALESCE(updated_at, ?) WHERE rater_id = ?",
                    (now, rater_id),
                )

    def create_rater_profile(self, *, role: str, display_name: str) -> dict[str, str]:
        if role not in {"primary", "secondary"}:
            raise ValueError("Rater-Rolle muss primary oder secondary sein.")
        prefix = "full" if role == "primary" else "sample"
        rater_id = f"rater_{prefix}_{uuid.uuid4().hex[:12]}"
        return self.upsert_rater_profile(rater_id=rater_id, role=role, display_name=display_name)

    def upsert_rater_profile(self, *, rater_id: str, role: str, display_name: str) -> dict[str, str]:
        name = display_name.strip()
        if not name:
            raise ValueError("Der Name der bewertenden Person darf nicht leer sein.")
        if len(name) > 120:
            raise ValueError("Der Name der bewertenden Person darf höchstens 120 Zeichen lang sein.")
        if role not in {"primary", "secondary"}:
            raise ValueError("Rater-Rolle muss primary oder secondary sein.")
        updated_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            self._ensure_rater(connection, rater_id=rater_id, role=role)
            connection.execute(
                "UPDATE raters SET display_name = ?, updated_at = ? WHERE rater_id = ?",
                (name, updated_at, rater_id),
            )
        return {"rater_id": rater_id, "role": role, "display_name": name, "updated_at": updated_at}

    def rater_role(self, rater_id: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT role FROM raters WHERE rater_id = ?",
                (rater_id,),
            ).fetchone()
        return str(row["role"]) if row else None

    def add_task(self, experiment_id: str, task: dict[str, Any]) -> None:
        values = {
            "experiment_id": experiment_id,
            "task_id": str(task["task_id"]),
            "search_mode": str(task.get("search_mode", "text_to_image")),
            "query_id": str(task.get("query_id", "")),
            "query_text": str(task.get("query_text", "")),
            "query_type": str(task.get("query_type", "")),
            "reference_id": str(task.get("reference_id", "")),
            "reference_image_id": str(task.get("reference_image_id", "")),
            "reference_filename": str(task.get("reference_filename", "")),
            "reference_group": str(task.get("reference_group", "")),
            "information_need": str(task.get("information_need", "")),
            "relevance_criteria": self._serialize_task_field(task.get("relevance_criteria", "")),
        }
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT * FROM tasks WHERE experiment_id = ? AND task_id = ?",
                (experiment_id, values["task_id"]),
            ).fetchone()
            if existing:
                mismatches = [
                    key for key, value in values.items()
                    if str(existing[key] or "") != value
                ]
                if mismatches:
                    raise ValueError(
                        f"Die bestehende auswertungsbezogene Suchaufgabe {values['task_id']} widerspricht dem "
                        f"eingefrorenen Katalog ({', '.join(mismatches)}); sie wird nicht überschrieben."
                    )
                return
            connection.execute(
                """
                INSERT INTO tasks (
                    experiment_id, task_id, search_mode, query_id, query_text, query_type,
                    reference_id, reference_image_id, reference_filename, reference_group,
                    information_need, relevance_criteria
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    values["experiment_id"], values["task_id"], values["search_mode"],
                    values["query_id"], values["query_text"], values["query_type"],
                    values["reference_id"], values["reference_image_id"], values["reference_filename"],
                    values["reference_group"], values["information_need"], values["relevance_criteria"],
                ),
            )

    def add_run_results(
        self,
        *,
        experiment_id: str,
        task_id: str,
        run_id: str,
        retrieval_method: str,
        model_id: str,
        model_family: str,
        model_display_name: str,
        search_mode: str,
        results: Iterable[dict[str, Any]],
    ) -> None:
        materialized_results = list(results)
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            if connection.execute("SELECT 1 FROM pool_freezes WHERE experiment_id = ?", (experiment_id,)).fetchone():
                raise ValueError("Der Pool ist eingefroren; neue Run-Ergebnisse dürfen nicht mehr hinzugefügt werden.")
            existing_signature = connection.execute(
                """
                SELECT run_id FROM runs WHERE experiment_id = ? AND task_id = ?
                    AND retrieval_method = ? AND model_id = ?
                """,
                (experiment_id, task_id, retrieval_method, model_id),
            ).fetchone()
            if existing_signature:
                existing_run_id = str(existing_signature["run_id"])
                hit_count = int(connection.execute(
                    "SELECT COUNT(*) AS value FROM hits WHERE run_id = ?", (existing_run_id,)
                ).fetchone()["value"])
                if existing_run_id == run_id and hit_count == EXPECTED_HITS_PER_RUN:
                    return
                raise ValueError(
                    f"Für {task_id}, {retrieval_method}, {model_id} existiert bereits ein auswertungsbezogener Run "
                    f"mit {hit_count} Treffern; ein Überschreiben ist nicht zulässig."
                )
            if connection.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone():
                raise ValueError("Die run_id gehört bereits zu einer anderen evaluationen Run-Kombination.")
            connection.execute(
                """
                INSERT INTO runs (
                    run_id, experiment_id, task_id, retrieval_method, model_id,
                    model_family, model_display_name, search_mode, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, experiment_id, task_id, retrieval_method, model_id, model_family, model_display_name, search_mode, created_at),
            )
            for result in materialized_results:
                image_id = str(result["image_id"])
                filename = str(result["filename"])
                metadata = result.get("metadata") or {}
                source_key = str(result.get("source_key") or metadata.get("download_source") or metadata.get("source") or "")
                connection.execute(
                    "INSERT INTO hits (run_id, image_id, filename, rank, score, source_key) VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, image_id, filename, int(result["rank"]), float(result.get("score", 0.0)), source_key),
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO pool_entries (
                        experiment_id, task_id, image_id, filename, candidate_id, source_key, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        experiment_id, task_id, image_id, filename,
                        self.candidate_id(experiment_id, task_id, image_id), source_key,
                        json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                    ),
                )

    def evaluation_runs_status(self, experiment_id: str) -> dict[str, Any]:
        """Return a fail-closed completeness check without starting any search."""
        with self._connect() as connection:
            tasks = connection.execute(
                "SELECT task_id, search_mode FROM tasks WHERE experiment_id = ?", (experiment_id,)
            ).fetchall()
            runs = connection.execute(
                """
                SELECT run_id, task_id, search_mode, retrieval_method, model_id
                FROM runs WHERE experiment_id = ?
                """,
                (experiment_id,),
            ).fetchall()
            hit_counts = {
                str(row["run_id"]): int(row["value"])
                for row in connection.execute("SELECT run_id, COUNT(*) AS value FROM hits GROUP BY run_id").fetchall()
            }
        text_tasks = [str(row["task_id"]) for row in tasks if row["search_mode"] == "text_to_image"]
        image_tasks = [str(row["task_id"]) for row in tasks if row["search_mode"] == "image_to_image"]
        text_runs = [run for run in runs if run["search_mode"] == "text_to_image"]
        image_runs = [run for run in runs if run["search_mode"] == "image_to_image"]
        runs_by_task: dict[str, list[sqlite3.Row]] = {}
        for run in runs:
            runs_by_task.setdefault(str(run["task_id"]), []).append(run)
        blockers: list[str] = []
        if len(text_runs) != EXPECTED_TEXT_RUNS or len(image_runs) != EXPECTED_IMAGE_RUNS:
            blockers.append(
                "Die 30 Suchanfragen und 16 Referenzbilder sind vollständig vorhanden. Vor der Zuweisung "
                "müssen jedoch ihre evaluationen Trefferlisten erzeugt werden. "
                f"Vorhanden: {len(text_runs)} von {EXPECTED_TEXT_RUNS} Text-zu-Bild-Runs und "
                f"{len(image_runs)} von {EXPECTED_IMAGE_RUNS} Bild-zu-Bild-Runs."
            )
        if len(text_tasks) != EXPECTED_TEXT_TASKS or len(image_tasks) != EXPECTED_IMAGE_TASKS:
            blockers.append(
                "Die gespeicherten Run-Datensätze enthalten noch nicht die erwarteten "
                f"{EXPECTED_TEXT_TASKS} Text- und {EXPECTED_IMAGE_TASKS} Bild-Suchaufgaben."
            )
        for task_id in text_tasks:
            signatures = {
                (str(run["retrieval_method"]), str(run["model_id"]))
                for run in runs_by_task.get(task_id, [])
            }
            expected = {(EVALUATION_VLM_RETRIEVAL_METHOD, model_id) for model_id in EVALUATION_VLM_MODEL_IDS}
            expected.add((EVALUATION_BM25_RETRIEVAL_METHOD, EVALUATION_BM25_MODEL_ID))
            if signatures != expected:
                blockers.append(f"Suchaufgabe {task_id} benötigt genau drei VLM-Runs und einen BM25-Run.")
        for task_id in image_tasks:
            signatures = {
                (str(run["retrieval_method"]), str(run["model_id"]))
                for run in runs_by_task.get(task_id, [])
            }
            expected = {(EVALUATION_VLM_RETRIEVAL_METHOD, model_id) for model_id in EVALUATION_VLM_MODEL_IDS}
            if signatures != expected:
                blockers.append(f"Suchaufgabe {task_id} benötigt genau drei Bild-zu-Bild-VLM-Runs.")
        incomplete_runs = sorted(
            str(run["run_id"])
            for run in runs
            if hit_counts.get(str(run["run_id"]), 0) != EXPECTED_HITS_PER_RUN
        )
        if incomplete_runs:
            blockers.append("Jeder auswertungsbezogene Run muss exakt zehn Treffer enthalten.")
        return {
            "complete": not blockers,
            "expected_text_tasks": EXPECTED_TEXT_TASKS,
            "stored_text_tasks": len(text_tasks),
            "expected_image_tasks": EXPECTED_IMAGE_TASKS,
            "stored_image_tasks": len(image_tasks),
            "expected_text_runs": EXPECTED_TEXT_RUNS,
            "stored_text_runs": len(text_runs),
            "expected_image_runs": EXPECTED_IMAGE_RUNS,
            "stored_image_runs": len(image_runs),
            "expected_total_runs": EXPECTED_TOTAL_RUNS,
            "stored_total_runs": len(runs),
            "expected_hits_per_run": EXPECTED_HITS_PER_RUN,
            "incomplete_run_count": len(incomplete_runs),
            "incomplete_run_ids": incomplete_runs,
            "blockers": blockers,
        }

    def evaluation_run_signature_status(
        self, *, experiment_id: str, task_id: str, retrieval_method: str, model_id: str
    ) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT run_id, search_mode FROM runs WHERE experiment_id = ? AND task_id = ?
                  AND retrieval_method = ? AND model_id = ?
                """,
                (experiment_id, task_id, retrieval_method, model_id),
            ).fetchone()
            if not row:
                return {"exists": False, "complete": False, "run_id": None, "hit_count": 0}
            run_id = str(row["run_id"])
            hit_count = int(connection.execute(
                "SELECT COUNT(*) AS value FROM hits WHERE run_id = ?", (run_id,)
            ).fetchone()["value"])
            search_mode = str(row["search_mode"])
        return {
            "exists": True,
            "complete": hit_count == EXPECTED_HITS_PER_RUN,
            "run_id": run_id,
            "hit_count": hit_count,
            "search_mode": search_mode,
        }

    def evaluation_run_inventory(self, experiment_id: str) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT run_id, task_id, retrieval_method, model_id, search_mode
                FROM runs WHERE experiment_id = ? ORDER BY task_id, retrieval_method, model_id
                """,
                (experiment_id,),
            ).fetchall()
        return [{key: str(row[key]) for key in row.keys()} for row in rows]

    def evaluation_execution_guards(self, experiment_id: str) -> dict[str, bool]:
        with self._connect() as connection:
            return {
                "pool_frozen": connection.execute(
                    "SELECT 1 FROM pool_freezes WHERE experiment_id = ?", (experiment_id,)
                ).fetchone() is not None,
                "has_assignments": connection.execute(
                    "SELECT 1 FROM assignments WHERE experiment_id = ? LIMIT 1", (experiment_id,)
                ).fetchone() is not None,
                "has_judgments": connection.execute(
                    "SELECT 1 FROM judgments WHERE experiment_id = ? LIMIT 1", (experiment_id,)
                ).fetchone() is not None,
            }

    def freeze_pool(self, *, experiment_id: str, manifest_digest: str) -> str:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT task_id, image_id, candidate_id FROM pool_entries WHERE experiment_id = ? ORDER BY task_id, image_id",
                (experiment_id,),
            ).fetchall()
            if not rows:
                raise ValueError("Der Pool ist leer und kann nicht eingefroren werden.")
            digest = self.pool_digest([(str(row["task_id"]), str(row["image_id"]), str(row["candidate_id"])) for row in rows])
            existing = connection.execute("SELECT pool_digest FROM pool_freezes WHERE experiment_id = ?", (experiment_id,)).fetchone()
            if existing:
                if str(existing["pool_digest"]) != digest:
                    raise ValueError("Die Poolzusammensetzung hat sich nach dem Freeze geändert. Bewertungen bleiben blockiert.")
                return digest
            connection.execute(
                "INSERT INTO pool_freezes (experiment_id, pool_digest, frozen_at, manifest_digest) VALUES (?, ?, ?, ?)",
                (experiment_id, digest, datetime.now(timezone.utc).isoformat(), manifest_digest),
            )
            return digest

    def assert_pool_unchanged(self, experiment_id: str) -> str:
        with self._connect() as connection:
            frozen = connection.execute("SELECT pool_digest FROM pool_freezes WHERE experiment_id = ?", (experiment_id,)).fetchone()
            if not frozen:
                raise ValueError("Der Pool ist noch nicht eingefroren.")
            rows = connection.execute(
                "SELECT task_id, image_id, candidate_id FROM pool_entries WHERE experiment_id = ? ORDER BY task_id, image_id",
                (experiment_id,),
            ).fetchall()
            current = self.pool_digest([(str(row["task_id"]), str(row["image_id"]), str(row["candidate_id"])) for row in rows])
            if current != str(frozen["pool_digest"]):
                raise ValueError("Die Poolzusammensetzung weicht vom eingefrorenen Pool ab. Bewertungen bleiben blockiert.")
            return current

    def create_primary_assignments(
        self,
        *,
        experiment_id: str,
        rater_id: str,
        manifest_digest: str,
        seed: int = 42,
        sample_version: str = "primary_full_pool_v1",
    ) -> dict[str, Any]:
        pool_digest = self.assert_pool_unchanged(experiment_id)
        return self._create_assignments(
            experiment_id=experiment_id,
            rater_id=rater_id,
            role="primary",
            manifest_digest=manifest_digest,
            pool_digest=pool_digest,
            sample_version=sample_version,
            sampling_unit="task_image_pair",
            sampling_fraction_target=1.0,
            sampling_seed=seed,
            selected_by_task=self._pool_images_by_task(experiment_id),
            is_secondary_sample=False,
        )

    def create_secondary_sample_assignments(
        self,
        *,
        experiment_id: str,
        rater_id: str,
        manifest_digest: str,
        fraction: float = 0.25,
        seed: int = 42,
        sample_version: str = SECONDARY_SAMPLE_VERSION,
    ) -> dict[str, Any]:
        if fraction < 0.25:
            raise ValueError("Die Stichprobe für die Stichprobenbewertung darf nicht kleiner als 25 Prozent sein.")
        pool_digest = self.assert_pool_unchanged(experiment_id)
        pool = self._pool_images_by_task(experiment_id)
        selected: dict[str, list[str]] = {}
        for task_id, image_ids in pool.items():
            count = math.ceil(len(image_ids) * fraction)
            ordered = sorted(
                image_ids,
                key=lambda image_id: self.secondary_sampling_key(experiment_id, task_id, image_id, seed),
            )
            selected[task_id] = ordered[:count]
        result = self._create_assignments(
            experiment_id=experiment_id,
            rater_id=rater_id,
            role="secondary",
            manifest_digest=manifest_digest,
            pool_digest=pool_digest,
            sample_version=sample_version,
            sampling_unit="task_image_pair",
            sampling_fraction_target=fraction,
            sampling_seed=seed,
            selected_by_task=selected,
            is_secondary_sample=True,
        )
        result["sample_summary"] = self.secondary_sample_summary(experiment_id, rater_id)
        return result

    def _pool_images_by_task(self, experiment_id: str) -> dict[str, list[str]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT task_id, image_id FROM pool_entries WHERE experiment_id = ? ORDER BY task_id, image_id", (experiment_id,)
            ).fetchall()
        result: dict[str, list[str]] = {}
        for row in rows:
            result.setdefault(str(row["task_id"]), []).append(str(row["image_id"]))
        return result

    def _create_assignments(
        self,
        *,
        experiment_id: str,
        rater_id: str,
        role: str,
        manifest_digest: str,
        pool_digest: str,
        sample_version: str,
        sampling_unit: str,
        sampling_fraction_target: float,
        sampling_seed: int,
        selected_by_task: dict[str, list[str]],
        is_secondary_sample: bool,
    ) -> dict[str, Any]:
        if role not in {"primary", "secondary"}:
            raise ValueError("Rater-Rolle muss primary oder secondary sein.")
        selected_count = sum(len(values) for values in selected_by_task.values())
        with self._connect() as connection:
            self._ensure_rater(connection, rater_id=rater_id, role=role)
            existing_batch = connection.execute(
                "SELECT * FROM assignment_batches WHERE experiment_id = ? AND rater_id = ? AND sample_version = ?",
                (experiment_id, rater_id, sample_version),
            ).fetchone()
            if existing_batch:
                expected = {
                    "role": role,
                    "sampling_unit": sampling_unit,
                    "sampling_fraction_target": float(sampling_fraction_target),
                    "sampling_seed": int(sampling_seed),
                    "pool_digest": pool_digest,
                    "manifest_digest": manifest_digest,
                }
                for field, value in expected.items():
                    if existing_batch[field] != value:
                        raise ValueError("Eine bestehende Assignment-Stichprobe darf nicht stillschweigend verändert werden.")
                count = int(connection.execute("SELECT COUNT(*) AS value FROM assignments WHERE batch_id = ?", (existing_batch["batch_id"],)).fetchone()["value"])
                return {"batch_id": str(existing_batch["batch_id"]), "created": 0, "assignment_count": count, "idempotent": True}
            existing_assignments = int(connection.execute(
                "SELECT COUNT(*) AS value FROM assignments WHERE experiment_id = ? AND rater_id = ?", (experiment_id, rater_id)
            ).fetchone()["value"])
            if existing_assignments:
                raise ValueError("Für diese bewertende Person existieren bereits Assignments; eine neue Stichprobe wird nicht erzeugt.")
            batch_id = f"batch_{uuid.uuid4().hex}"
            connection.execute(
                """
                INSERT INTO assignment_batches (
                    batch_id, experiment_id, rater_id, role, sample_version, sampling_unit,
                    sampling_fraction_target, sampling_seed, pool_digest, created_at, manifest_digest
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id, experiment_id, rater_id, role, sample_version, sampling_unit,
                    sampling_fraction_target, sampling_seed, pool_digest, datetime.now(timezone.utc).isoformat(), manifest_digest,
                ),
            )
            selected_pairs = [(task_id, image_id) for task_id, image_ids in selected_by_task.items() for image_id in image_ids]
            ordered_pairs = sorted(
                selected_pairs,
                key=lambda pair: self.randomization_key(experiment_id, pair[0], rater_id, pair[1], sampling_seed),
            )
            for display_order, (task_id, image_id) in enumerate(ordered_pairs, start=1):
                connection.execute(
                    """
                    INSERT INTO assignments (
                        assignment_id, experiment_id, task_id, image_id, rater_id, display_order,
                        randomization_key, batch_id, sampling_stratum, is_secondary_sample
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.assignment_id(experiment_id, task_id, rater_id, image_id), experiment_id, task_id,
                        image_id, rater_id, display_order,
                        self.randomization_key(experiment_id, task_id, rater_id, image_id, sampling_seed),
                        batch_id, task_id, 1 if is_secondary_sample else 0,
                    ),
                )
        return {"batch_id": batch_id, "created": selected_count, "assignment_count": selected_count, "idempotent": False}

    def _ensure_rater(self, connection: sqlite3.Connection, *, rater_id: str, role: str) -> None:
        existing = connection.execute("SELECT role FROM raters WHERE rater_id = ?", (rater_id,)).fetchone()
        if existing and str(existing["role"]) != role:
            judgment_count = int(connection.execute("SELECT COUNT(*) AS value FROM judgments WHERE rater_id = ?", (rater_id,)).fetchone()["value"])
            if judgment_count:
                raise ValueError("Die Rolle einer bewertenden Person darf nach Beginn der Bewertungen nicht geändert werden.")
            raise ValueError("Die pseudonymisierte Rater-ID ist bereits einer anderen Rolle zugeordnet.")
        if not existing:
            now = datetime.now(timezone.utc).isoformat()
            connection.execute(
                "INSERT INTO raters (rater_id, role, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (rater_id, role, now, now),
            )

    def create_assignments(self, *, experiment_id: str, task_id: str, rater_id: str, role: str, seed: int) -> int:
        """Compatibility helper used only by legacy tests and non-evaluation fixtures."""
        with self._connect() as connection:
            self._ensure_rater(connection, rater_id=rater_id, role=role)
            rows = connection.execute(
                "SELECT image_id FROM pool_entries WHERE experiment_id = ? AND task_id = ?", (experiment_id, task_id)
            ).fetchall()
            ordered = sorted([str(row["image_id"]) for row in rows], key=lambda image_id: self.randomization_key(experiment_id, task_id, rater_id, image_id, seed))
            for display_order, image_id in enumerate(ordered, start=1):
                connection.execute(
                    """
                    INSERT OR IGNORE INTO assignments (
                        assignment_id, experiment_id, task_id, image_id, rater_id, display_order,
                        randomization_key, sampling_stratum, is_secondary_sample
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (self.assignment_id(experiment_id, task_id, rater_id, image_id), experiment_id, task_id, image_id, rater_id,
                     display_order, self.randomization_key(experiment_id, task_id, rater_id, image_id, seed), task_id),
                )
        return len(ordered)

    def blinded_queue(self, *, experiment_id: str, rater_id: str, limit: int = 50) -> list[dict[str, Any]]:
        self.assert_pool_unchanged(experiment_id)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT a.assignment_id, a.display_order, a.task_id, p.candidate_id, t.search_mode, t.query_text,
                       t.information_need, t.relevance_criteria, t.reference_filename
                FROM assignments a
                JOIN pool_entries p ON p.experiment_id = a.experiment_id AND p.task_id = a.task_id AND p.image_id = a.image_id
                JOIN tasks t ON t.experiment_id = a.experiment_id AND t.task_id = a.task_id
                LEFT JOIN judgments j ON j.experiment_id = a.experiment_id AND j.task_id = a.task_id
                    AND j.image_id = a.image_id AND j.rater_id = a.rater_id
                WHERE a.experiment_id = ? AND a.rater_id = ? AND j.judgment_id IS NULL
                ORDER BY a.display_order ASC LIMIT ?
                """,
                (experiment_id, rater_id, max(1, min(int(limit), 50))),
            ).fetchall()
            total = int(connection.execute("SELECT COUNT(*) AS value FROM assignments WHERE experiment_id = ? AND rater_id = ?", (experiment_id, rater_id)).fetchone()["value"])
            completed = int(connection.execute("SELECT COUNT(*) AS value FROM judgments WHERE experiment_id = ? AND rater_id = ?", (experiment_id, rater_id)).fetchone()["value"])
        encoded_rater = quote(rater_id, safe="")
        items: list[dict[str, Any]] = []
        for index, row in enumerate(rows, start=completed + 1):
            assignment_id = str(row["assignment_id"])
            items.append(
                {
                    "experiment_id": experiment_id,
                    "_task_id": str(row["task_id"]),
                    "assignment_id": assignment_id,
                    "candidate_id": str(row["candidate_id"]),
                    "task_type": str(row["search_mode"]),
                    "prompt_text": str(row["query_text"] or "") or None,
                    "information_need": str(row["information_need"] or ""),
                    "relevance_criteria": self._deserialize_task_field(row["relevance_criteria"]),
                    "opaque_preview_url": f"/api/experiments/{quote(experiment_id, safe='')}/blind-preview/{assignment_id}?rater_id={encoded_rater}",
                    "opaque_reference_preview_url": (
                        f"/api/experiments/{quote(experiment_id, safe='')}/blind-reference-preview/{assignment_id}?rater_id={encoded_rater}"
                        if str(row["reference_filename"] or "") else None
                    ),
                    "progress_index": index,
                    "progress_total": total,
                }
            )
        return items

    def preview_filename_for_assignment(
        self, *, experiment_id: str, assignment_id: str, rater_id: str, reference: bool = False
    ) -> str:
        field = "t.reference_filename" if reference else "p.filename"
        with self._connect() as connection:
            row = connection.execute(
                f"""
                SELECT {field} AS filename FROM assignments a
                JOIN pool_entries p ON p.experiment_id = a.experiment_id AND p.task_id = a.task_id AND p.image_id = a.image_id
                JOIN tasks t ON t.experiment_id = a.experiment_id AND t.task_id = a.task_id
                WHERE a.experiment_id = ? AND a.assignment_id = ? AND a.rater_id = ?
                """,
                (experiment_id, assignment_id, rater_id),
            ).fetchone()
        if not row or not str(row["filename"] or ""):
            raise ValueError("Die angeforderte verblindete Vorschau gehört nicht zu dieser bewertenden Person.")
        return str(row["filename"])

    def save_judgment_for_assignment(
        self,
        *,
        experiment_id: str,
        assignment_id: str,
        rater_id: str,
        relevance: int,
        error_type: str | None = None,
        comment: str | None = None,
    ) -> str:
        self._validate_relevance(relevance)
        normalized_error_type = str(error_type or "")
        normalized_comment = str(comment or "")
        with self._connect() as connection:
            # Serialize evaluation writes. Together with the append-only check below,
            # this makes identical retries idempotent and prevents a double click
            # from replacing an already stored judgment or its timestamp.
            connection.execute("BEGIN IMMEDIATE")
            assignment = connection.execute(
                """
                SELECT task_id, image_id, is_secondary_sample FROM assignments
                WHERE experiment_id = ? AND assignment_id = ? AND rater_id = ?
                """,
                (experiment_id, assignment_id, rater_id),
            ).fetchone()
            if not assignment:
                raise ValueError("Das Assignment existiert nicht oder gehört nicht zu dieser bewertenden Person.")
            role = connection.execute("SELECT role FROM raters WHERE rater_id = ?", (rater_id,)).fetchone()
            if not role:
                raise ValueError("Die bewertende Person ist nicht für das Experiment registriert.")
            if str(role["role"]) == "secondary" and int(assignment["is_secondary_sample"] or 0) != 1:
                raise ValueError("Die Stichprobenbewertung darf nur die festgelegte Stichprobe bewerten.")
            task_id, image_id = str(assignment["task_id"]), str(assignment["image_id"])
            saved_at = datetime.now(timezone.utc).isoformat()
            existing = connection.execute(
                """
                SELECT judgment_id, relevance, error_type, comment FROM judgments
                WHERE experiment_id = ? AND task_id = ? AND image_id = ? AND rater_id = ?
                """,
                (experiment_id, task_id, image_id, rater_id),
            ).fetchone()
            if existing:
                if (
                    int(existing["relevance"]) == relevance
                    and str(existing["error_type"] or "") == normalized_error_type
                    and str(existing["comment"] or "") == normalized_comment
                ):
                    return str(existing["judgment_id"])
                raise ValueError("Für dieses Assignment ist bereits eine Bewertung gespeichert; vorhandene Bewertungen werden nicht überschrieben.")
            judgment_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO judgments (judgment_id, experiment_id, task_id, image_id, rater_id, relevance, error_type, comment, saved_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (judgment_id, experiment_id, task_id, image_id, rater_id, relevance, normalized_error_type, normalized_comment, saved_at),
            )
            connection.execute(
                "UPDATE assignments SET completed_at = ? WHERE assignment_id = ?", (saved_at, assignment_id)
            )
        return judgment_id

    def save_judgment(
        self, *, experiment_id: str, task_id: str, image_id: str, rater_id: str, relevance: int,
        error_type: str | None = None, comment: str | None = None,
    ) -> str:
        """Legacy/internal method; evaluation API calls use save_judgment_for_assignment."""
        self._validate_relevance(relevance)
        saved_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT judgment_id FROM judgments WHERE experiment_id = ? AND task_id = ? AND image_id = ? AND rater_id = ?",
                (experiment_id, task_id, image_id, rater_id),
            ).fetchone()
            judgment_id = str(existing["judgment_id"]) if existing else str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO judgments (judgment_id, experiment_id, task_id, image_id, rater_id, relevance, error_type, comment, saved_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id, task_id, image_id, rater_id) DO UPDATE SET
                    relevance=excluded.relevance, error_type=excluded.error_type, comment=excluded.comment, saved_at=excluded.saved_at
                """,
                (judgment_id, experiment_id, task_id, image_id, rater_id, relevance, error_type or "", comment or "", saved_at),
            )
        return judgment_id

    def rater_status(
        self,
        *,
        experiment_id: str,
        raters: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        pool_count = self._pool_count(experiment_id)
        rows: list[dict[str, Any]] = []
        with self._connect() as connection:
            if raters is None:
                profiles = connection.execute(
                    """
                    SELECT r.rater_id, r.role, r.display_name, r.updated_at, r.created_at
                    FROM raters r
                    WHERE TRIM(COALESCE(r.display_name, '')) <> ''
                       OR EXISTS (
                           SELECT 1 FROM assignments a
                           WHERE a.experiment_id = ? AND a.rater_id = r.rater_id
                       )
                    ORDER BY r.created_at ASC, r.rater_id ASC
                    """,
                    (experiment_id,),
                ).fetchall()
            else:
                profiles = []
                for rater_id, expected_role in raters.items():
                    profile = connection.execute(
                        """
                        SELECT rater_id, role, display_name, updated_at, created_at
                        FROM raters WHERE rater_id = ?
                        """,
                        (rater_id,),
                    ).fetchone()
                    if profile is None:
                        profiles.append({
                            "rater_id": rater_id,
                            "role": expected_role,
                            "display_name": "",
                            "updated_at": None,
                            "created_at": "",
                        })
                    else:
                        profiles.append(profile)

            for profile in profiles:
                rater_id = str(profile["rater_id"])
                role = str(profile["role"])
                assignment_count = int(connection.execute(
                    "SELECT COUNT(*) AS value FROM assignments WHERE experiment_id = ? AND rater_id = ?",
                    (experiment_id, rater_id),
                ).fetchone()["value"])
                completed_count = int(connection.execute(
                    "SELECT COUNT(*) AS value FROM judgments WHERE experiment_id = ? AND rater_id = ?",
                    (experiment_id, rater_id),
                ).fetchone()["value"])
                rows.append({
                    "rater_id": rater_id,
                    "role": role,
                    "display_name": str(profile["display_name"] or ""),
                    "updated_at": str(profile["updated_at"] or "") or None,
                    "assignment_count": assignment_count,
                    "completed_count": completed_count,
                    "remaining_count": max(assignment_count - completed_count, 0),
                    "completion_rate": completed_count / assignment_count if assignment_count else 0.0,
                    "sample_fraction": assignment_count / pool_count if pool_count else 0.0,
                    "ready": assignment_count > 0,
                })
        return rows


    def experiment_export_metadata(self, experiment_id: str) -> dict[str, str]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT e.experiment_id, pf.manifest_digest, pf.pool_digest
                FROM experiments e
                LEFT JOIN pool_freezes pf ON pf.experiment_id = e.experiment_id
                WHERE e.experiment_id = ?
                """,
                (experiment_id,),
            ).fetchone()
        if not row:
            raise ValueError("Das Experiment ist in der Experimentdatenbank nicht vorhanden.")
        if not str(row["manifest_digest"] or "") or not str(row["pool_digest"] or ""):
            raise ValueError("Manifest- oder Pool-Digest fehlt; bereiten Sie zuerst die Assignments vor, damit der Ergebnispool eingefroren wird.")
        return {
            "experiment_id": str(row["experiment_id"]),
            "manifest_digest": str(row["manifest_digest"]),
            "pool_digest": str(row["pool_digest"]),
        }

    def judgment_export_rows(self, experiment_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    j.experiment_id,
                    pf.manifest_digest,
                    pf.pool_digest,
                    j.judgment_id,
                    a.assignment_id,
                    j.rater_id,
                    COALESCE(r.display_name, '') AS rater_name,
                    r.role AS rater_role,
                    j.task_id,
                    t.search_mode,
                    t.query_id,
                    t.query_text,
                    t.query_type,
                    t.reference_id,
                    t.reference_image_id,
                    t.reference_filename,
                    p.candidate_id,
                    j.image_id,
                    p.filename,
                    p.source_key,
                    j.relevance,
                    j.error_type,
                    j.comment,
                    j.saved_at,
                    a.display_order
                FROM judgments j
                JOIN assignments a
                    ON a.experiment_id = j.experiment_id
                    AND a.task_id = j.task_id
                    AND a.image_id = j.image_id
                    AND a.rater_id = j.rater_id
                JOIN raters r ON r.rater_id = j.rater_id
                JOIN tasks t ON t.experiment_id = j.experiment_id AND t.task_id = j.task_id
                JOIN pool_entries p
                    ON p.experiment_id = j.experiment_id
                    AND p.task_id = j.task_id
                    AND p.image_id = j.image_id
                JOIN pool_freezes pf ON pf.experiment_id = j.experiment_id
                WHERE j.experiment_id = ?
                ORDER BY j.rater_id, a.display_order, j.saved_at, j.judgment_id
                """,
                (experiment_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def judgment_provenance_rows(self, experiment_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    j.judgment_id,
                    a.assignment_id,
                    j.rater_id,
                    j.task_id,
                    j.image_id,
                    runs.run_id,
                    runs.retrieval_method,
                    runs.model_id,
                    runs.model_display_name,
                    hits.rank,
                    hits.score
                FROM judgments j
                JOIN assignments a
                    ON a.experiment_id = j.experiment_id
                    AND a.task_id = j.task_id
                    AND a.image_id = j.image_id
                    AND a.rater_id = j.rater_id
                JOIN runs ON runs.experiment_id = j.experiment_id AND runs.task_id = j.task_id
                JOIN hits ON hits.run_id = runs.run_id AND hits.image_id = j.image_id
                WHERE j.experiment_id = ?
                ORDER BY j.rater_id, a.display_order, runs.model_id, runs.retrieval_method, hits.rank, runs.run_id
                """,
                (experiment_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def primary_evaluation_complete(self, *, experiment_id: str, primary_rater_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS assignment_count,
                    SUM(CASE WHEN j.judgment_id IS NOT NULL THEN 1 ELSE 0 END) AS completed_count
                FROM assignments a
                LEFT JOIN judgments j
                    ON j.experiment_id = a.experiment_id
                    AND j.task_id = a.task_id
                    AND j.image_id = a.image_id
                    AND j.rater_id = a.rater_id
                WHERE a.experiment_id = ? AND a.rater_id = ?
                """,
                (experiment_id, primary_rater_id),
            ).fetchone()
        assignments = int(row["assignment_count"] or 0) if row else 0
        completed = int(row["completed_count"] or 0) if row else 0
        return assignments > 0 and completed == assignments

    def secondary_sample_summary(self, experiment_id: str, secondary_rater_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            total_pool = int(connection.execute("SELECT COUNT(*) AS value FROM pool_entries WHERE experiment_id = ?", (experiment_id,)).fetchone()["value"])
            rows = connection.execute(
                """
                SELECT a.task_id, t.search_mode, t.query_type, t.reference_group, COUNT(*) AS value
                FROM assignments a JOIN tasks t ON t.experiment_id = a.experiment_id AND t.task_id = a.task_id
                WHERE a.experiment_id = ? AND a.rater_id = ? AND a.is_secondary_sample = 1
                GROUP BY a.task_id, t.search_mode, t.query_type, t.reference_group ORDER BY a.task_id
                """,
                (experiment_id, secondary_rater_id),
            ).fetchall()
        by_task = {str(row["task_id"]): int(row["value"]) for row in rows}
        by_scenario: dict[str, int] = {}
        by_query_or_reference_group: dict[str, int] = {}
        for row in rows:
            scenario = str(row["search_mode"])
            by_scenario[scenario] = by_scenario.get(scenario, 0) + int(row["value"])
            label = str(
                (row["query_type"] if scenario == "text_to_image" else row["reference_group"])
                or "unspecified"
            )
            by_query_or_reference_group[label] = by_query_or_reference_group.get(label, 0) + int(row["value"])
        assigned = sum(by_task.values())
        return {
            "sampling_unit": "task_image_pair",
            "pool_unit_count": total_pool,
            "secondary_assignment_count": assigned,
            "actual_fraction": assigned / total_pool if total_pool else 0.0,
            "by_task_id": by_task,
            "by_scenario": by_scenario,
            "by_query_type_or_reference_group": by_query_or_reference_group,
        }

    @staticmethod
    def weighted_cohen_kappa(pairs: list[tuple[int, int]], weighting: str = "linear") -> dict[str, Any]:
        if weighting not in {"linear", "quadratic"}:
            raise ValueError("weighting must be linear or quadratic")
        matrix = [[0 for _ in RELEVANCE_VALUES] for _ in RELEVANCE_VALUES]
        for primary, secondary in pairs:
            ExperimentStore._validate_relevance(primary)
            ExperimentStore._validate_relevance(secondary)
            matrix[primary][secondary] += 1
        total = sum(sum(row) for row in matrix)
        marginal_primary = {str(label): sum(matrix[label]) for label in RELEVANCE_VALUES}
        marginal_secondary = {str(label): sum(matrix[row][label] for row in RELEVANCE_VALUES) for label in RELEVANCE_VALUES}
        difference_counts = {str(distance): 0 for distance in RELEVANCE_VALUES}
        for primary in RELEVANCE_VALUES:
            for secondary in RELEVANCE_VALUES:
                difference_counts[str(abs(primary - secondary))] += matrix[primary][secondary]
        if not total:
            return {
                "weighting": weighting, "n_common": 0, "confusion_matrix": matrix,
                "marginals": {"primary": marginal_primary, "secondary": marginal_secondary},
                "absolute_difference_counts": difference_counts, "exact_agreement_count": 0,
                "exact_agreement_rate": 0.0, "exact_agreement_percent": 0.0,
                "within_one_category_count": 0, "within_one_category_rate": 0.0, "within_one_category_percent": 0.0,
                "observed_weighted_disagreement": None, "expected_weighted_disagreement": None,
                "observed_agreement": 0.0, "kappa": None, "status": "undefined", "reason": "no_common_judgments",
            }
        observed_weighted = 0.0
        expected_weighted = 0.0
        row_totals = [sum(row) for row in matrix]
        col_totals = [sum(matrix[row][col] for row in RELEVANCE_VALUES) for col in RELEVANCE_VALUES]
        for primary in RELEVANCE_VALUES:
            for secondary in RELEVANCE_VALUES:
                base = abs(primary - secondary) / 3
                weight = base if weighting == "linear" else base**2
                observed_weighted += weight * matrix[primary][secondary] / total
                expected_weighted += weight * (row_totals[primary] * col_totals[secondary]) / (total * total)
        exact_count = difference_counts["0"]
        within_one = difference_counts["0"] + difference_counts["1"]
        result = {
            "weighting": weighting, "n_common": total, "confusion_matrix": matrix,
            "marginals": {"primary": marginal_primary, "secondary": marginal_secondary},
            "absolute_difference_counts": difference_counts,
            "exact_agreement_count": exact_count, "exact_agreement_rate": exact_count / total,
            "exact_agreement_percent": (exact_count / total) * 100,
            "within_one_category_count": within_one, "within_one_category_rate": within_one / total,
            "within_one_category_percent": (within_one / total) * 100,
            "observed_weighted_disagreement": observed_weighted,
            "expected_weighted_disagreement": expected_weighted,
            "observed_agreement": exact_count / total,
        }
        if expected_weighted == 0:
            return {**result, "kappa": None, "status": "undefined", "reason": "zero_expected_disagreement"}
        return {**result, "kappa": 1 - (observed_weighted / expected_weighted), "status": "defined", "reason": None}

    def agreement_report(
        self,
        *,
        experiment_id: str,
        primary_rater_id: str,
        secondary_rater_id: str,
        weighting: str = "linear",
        bootstrap_repetitions: int = 10_000,
        bootstrap_seed: int = 42,
        confidence_level: float = 0.95,
    ) -> dict[str, Any]:
        if weighting != "linear":
            raise ValueError("Die Auswertung akzeptiert ausschließlich linear gewichtetes Cohen-Kappa.")
        if bootstrap_repetitions <= 0:
            raise ValueError("bootstrap_repetitions muss positiv sein.")
        with self._connect() as connection:
            expected_secondary = int(connection.execute(
                "SELECT COUNT(*) AS value FROM assignments WHERE experiment_id = ? AND rater_id = ? AND is_secondary_sample = 1",
                (experiment_id, secondary_rater_id),
            ).fetchone()["value"])
            secondary_completed = int(connection.execute(
                "SELECT COUNT(*) AS value FROM judgments WHERE experiment_id = ? AND rater_id = ?", (experiment_id, secondary_rater_id)
            ).fetchone()["value"])
            rows = connection.execute(
                """
                SELECT p.task_id, p.image_id, p.relevance AS primary_relevance, s.relevance AS secondary_relevance,
                       pe.candidate_id
                FROM judgments p JOIN judgments s ON s.experiment_id = p.experiment_id AND s.task_id = p.task_id
                    AND s.image_id = p.image_id
                JOIN pool_entries pe ON pe.experiment_id = p.experiment_id AND pe.task_id = p.task_id AND pe.image_id = p.image_id
                WHERE p.experiment_id = ? AND p.rater_id = ? AND s.rater_id = ?
                ORDER BY p.task_id, p.image_id
                """,
                (experiment_id, primary_rater_id, secondary_rater_id),
            ).fetchall()
            experiment = connection.execute("SELECT manifest_json FROM experiments WHERE experiment_id = ?", (experiment_id,)).fetchone()
            freeze = connection.execute("SELECT pool_digest FROM pool_freezes WHERE experiment_id = ?", (experiment_id,)).fetchone()
            batch = connection.execute(
                "SELECT sample_version, sampling_fraction_target, sampling_seed, sampling_unit FROM assignment_batches WHERE experiment_id = ? AND rater_id = ? AND role = 'secondary'",
                (experiment_id, secondary_rater_id),
            ).fetchone()
        pairs = [(int(row["primary_relevance"]), int(row["secondary_relevance"])) for row in rows]
        kappa = self.weighted_cohen_kappa(pairs, weighting)
        paired_by_task: dict[str, list[tuple[int, int]]] = {}
        for row in rows:
            paired_by_task.setdefault(str(row["task_id"]), []).append((int(row["primary_relevance"]), int(row["secondary_relevance"])))
        ci, ci_warnings = self._bootstrap_ci(
            paired_by_task, repetitions=bootstrap_repetitions, seed=bootstrap_seed, confidence_level=confidence_level
        )
        manifest = json.loads(str(experiment["manifest_json"])) if experiment else {}
        manifest_digest = hashlib.sha256(json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest() if manifest else None
        common = len(rows)
        warnings = list(ci_warnings)
        if expected_secondary == 0:
            warnings.append("Es wurden noch keine Secondary-Assignments erzeugt.")
        if expected_secondary and common < expected_secondary:
            warnings.append("Der Reliabilitätsbericht ist vorläufig, weil nicht alle Secondary-Assignments gemeinsam bewertet wurden.")
        if kappa["status"] == "undefined":
            warnings.append(f"Linear gewichtetes Kappa ist undefiniert: {kappa['reason']}.")
        return {
            "complete": expected_secondary > 0 and secondary_completed == expected_secondary and common == expected_secondary,
            "experiment_id": experiment_id,
            "primary_rater_id": primary_rater_id,
            "secondary_rater_id": secondary_rater_id,
            "expected_secondary_judgments": expected_secondary,
            "secondary_completed_judgments": secondary_completed,
            "common_judgments": common,
            "missing_secondary_judgments": max(expected_secondary - common, 0),
            "manifest_digest": manifest_digest,
            "pool_digest": str(freeze["pool_digest"]) if freeze else None,
            "sample_version": str(batch["sample_version"]) if batch else None,
            "secondary_sample": {
                "unit": str(batch["sampling_unit"]) if batch else "task_image_pair",
                "fraction_target": float(batch["sampling_fraction_target"]) if batch else 0.25,
                "seed": int(batch["sampling_seed"]) if batch else 42,
                **self.secondary_sample_summary(experiment_id, secondary_rater_id),
            },
            "linear_weighted_kappa": kappa,
            "confidence_interval": ci,
            "warnings": warnings,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "software_versions": {"python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version},
            "_pairs": [
                {
                    "task_id": str(row["task_id"]), "candidate_id": str(row["candidate_id"]),
                    "primary_relevance": int(row["primary_relevance"]), "secondary_relevance": int(row["secondary_relevance"]),
                    "absolute_difference": abs(int(row["primary_relevance"]) - int(row["secondary_relevance"])),
                }
                for row in rows
            ],
        }

    @staticmethod
    def _bootstrap_ci(
        paired_by_task: dict[str, list[tuple[int, int]]], *, repetitions: int, seed: int, confidence_level: float
    ) -> tuple[dict[str, Any], list[str]]:
        values: list[float] = []
        invalid = 0
        generator = random.Random(seed)
        task_ids = sorted(paired_by_task)
        if not task_ids:
            return ({
                "ci_level": confidence_level, "ci_method": "stratified_paired_percentile_bootstrap",
                "ci_lower": None, "ci_upper": None, "bootstrap_repetitions_requested": repetitions,
                "bootstrap_repetitions_valid": 0, "bootstrap_repetitions_invalid": 0, "bootstrap_seed": seed,
            }, ["Kein Bootstrap-Konfidenzintervall ohne gemeinsame Bewertungen."])
        for _ in range(repetitions):
            sample: list[tuple[int, int]] = []
            for task_id in task_ids:
                stratum = paired_by_task[task_id]
                sample.extend(stratum[generator.randrange(len(stratum))] for _ in range(len(stratum)))
            result = ExperimentStore.weighted_cohen_kappa(sample, "linear")
            if result["kappa"] is None:
                invalid += 1
            else:
                values.append(float(result["kappa"]))
        ci = {
            "ci_level": confidence_level,
            "ci_method": "stratified_paired_percentile_bootstrap",
            "ci_lower": None,
            "ci_upper": None,
            "bootstrap_repetitions_requested": repetitions,
            "bootstrap_repetitions_valid": len(values),
            "bootstrap_repetitions_invalid": invalid,
            "bootstrap_seed": seed,
        }
        warnings: list[str] = []
        if len(values) < 2:
            warnings.append("Zu wenige definierte Bootstrap-Wiederholungen für ein Konfidenzintervall.")
            return ci, warnings
        alpha = (1 - confidence_level) / 2
        ci["ci_lower"] = ExperimentStore._percentile(values, alpha * 100)
        ci["ci_upper"] = ExperimentStore._percentile(values, (1 - alpha) * 100)
        if invalid:
            warnings.append(f"{invalid} Bootstrap-Wiederholungen waren wegen fehlender Kategorienvariation undefiniert.")
        return ci, warnings

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float:
        ordered = sorted(values)
        if len(ordered) == 1:
            return ordered[0]
        position = (len(ordered) - 1) * percentile / 100
        lower, upper = math.floor(position), math.ceil(position)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    def retrieval_metrics(self, *, experiment_id: str, primary_rater_id: str) -> dict[str, Any]:
        """Compute pooled retrieval metrics from primary ratings only."""
        with self._connect() as connection:
            pool_judgments = connection.execute(
                "SELECT task_id, image_id, relevance FROM judgments WHERE experiment_id = ? AND rater_id = ?",
                (experiment_id, primary_rater_id),
            ).fetchall()
            judgment_map = {(str(row["task_id"]), str(row["image_id"])): int(row["relevance"]) for row in pool_judgments}
            task_rows = connection.execute("SELECT * FROM tasks WHERE experiment_id = ? ORDER BY task_id", (experiment_id,)).fetchall()
            run_rows = connection.execute("SELECT * FROM runs WHERE experiment_id = ? ORDER BY task_id, run_id", (experiment_id,)).fetchall()
            hits_by_run: dict[str, list[sqlite3.Row]] = {}
            for row in connection.execute(
                "SELECT h.* FROM hits h JOIN runs r ON r.run_id = h.run_id WHERE r.experiment_id = ? ORDER BY h.run_id, h.rank", (experiment_id,)
            ).fetchall():
                hits_by_run.setdefault(str(row["run_id"]), []).append(row)
        pool_by_task: dict[str, list[int]] = {}
        for (task_id, _image_id), relevance in judgment_map.items():
            pool_by_task.setdefault(task_id, []).append(relevance)
        task_by_id = {str(row["task_id"]): row for row in task_rows}
        metrics: list[dict[str, Any]] = []
        incomplete_reasons: list[str] = []
        for run in run_rows:
            task_id = str(run["task_id"])
            hits = [hit for hit in hits_by_run.get(str(run["run_id"]), []) if 1 <= int(hit["rank"]) <= 10]
            ranked: list[int] = []
            missing = False
            for hit in hits:
                relevance = judgment_map.get((task_id, str(hit["image_id"])))
                if relevance is None:
                    missing = True
                else:
                    ranked.append(relevance)
            complete = len(hits) == 10 and not missing
            if not complete:
                incomplete_reasons.append(f"Run {run['run_id']} hat nicht vollständig vorliegende Primary-Bewertungen.")
            values = ranked + [0] * max(0, 10 - len(ranked))
            task = task_by_id.get(task_id)
            metrics.append({
                "task_id": task_id,
                "search_mode": str(run["search_mode"]),
                "query_type": str(task["query_type"] or "") if task else "",
                "reference_group": str(task["reference_group"] or "") if task else "",
                "run_id": str(run["run_id"]), "retrieval_method": str(run["retrieval_method"]),
                "model_id": str(run["model_id"]), "model_family": str(run["model_family"]),
                "model_display_name": str(run["model_display_name"]), "complete": complete,
                "precision_at_1": sum(value >= 2 for value in values[:1]) / 1,
                "precision_at_5": sum(value >= 2 for value in values[:5]) / 5,
                "precision_at_10": sum(value >= 2 for value in values[:10]) / 10,
                "ndcg_at_10": self.ndcg_with_pooled_idcg(values, pool_by_task.get(task_id, [])),
                "mrr_at_10": self.mrr_at_10(values),
                "average_relevance_at_10": sum(values[:10]) / 10,
            })
        return {"pooled_metrics": metrics, "complete": bool(metrics) and all(row["complete"] for row in metrics), "incomplete_reasons": self._dedupe(incomplete_reasons)}

    def persist_agreement_report(self, report: dict[str, Any]) -> str:
        cleaned = {key: value for key, value in report.items() if key != "_pairs"}
        report_id = f"agr_{uuid.uuid4().hex}"
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO agreement_reports (report_id, experiment_id, primary_rater_id, secondary_rater_id, manifest_digest, created_at, report_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (report_id, report["experiment_id"], report["primary_rater_id"], report["secondary_rater_id"], report.get("manifest_digest") or "",
                 datetime.now(timezone.utc).isoformat(), json.dumps(cleaned, ensure_ascii=False, sort_keys=True)),
            )
        return report_id

    def write_agreement_reports(self, report: dict[str, Any]) -> dict[str, str]:
        reports_dir = self.db_path.parent / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        public_report = {key: value for key, value in report.items() if key != "_pairs"}
        json_path = reports_dir / "agreement_report.json"
        json_path.write_text(json.dumps(self._round_for_output(public_report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pairs_path = reports_dir / "agreement_pairs.csv"
        self._write_csv(pairs_path, report.get("_pairs", []), ["task_id", "candidate_id", "primary_relevance", "secondary_relevance", "absolute_difference"])
        matrix_path = reports_dir / "agreement_confusion_matrix.csv"
        matrix_rows = []
        matrix = report["linear_weighted_kappa"]["confusion_matrix"]
        for primary, row in enumerate(matrix):
            matrix_rows.append({"primary_relevance": primary, **{f"secondary_{index}": value for index, value in enumerate(row)}})
        self._write_csv(matrix_path, matrix_rows, ["primary_relevance", "secondary_0", "secondary_1", "secondary_2", "secondary_3"])
        sample_path = reports_dir / "secondary_sample.csv"
        sample = report["secondary_sample"]
        self._write_csv(sample_path, [{"task_id": key, "secondary_assignment_count": value} for key, value in sample["by_task_id"].items()], ["task_id", "secondary_assignment_count"])
        progress_path = reports_dir / "rater_progress.csv"
        statuses = self.rater_status(experiment_id=report["experiment_id"])
        self._write_csv(progress_path, statuses, ["rater_id", "role", "assignment_count", "completed_count", "remaining_count", "completion_rate", "sample_fraction", "ready"])
        return {"agreement_report": str(json_path), "agreement_pairs": str(pairs_path), "agreement_confusion_matrix": str(matrix_path), "secondary_sample": str(sample_path), "rater_progress": str(progress_path)}

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows([{field: row.get(field, "") for field in fields} for row in rows])

    def export_table_csv(self, table_name: str, output_path: Path) -> Path:
        allowed_tables = {"experiments", "tasks", "runs", "hits", "pool_entries", "raters", "assignments", "judgments", "step_log", "assignment_batches", "agreement_reports", "pool_freezes"}
        if table_name not in allowed_tables:
            raise ValueError(f"Unsupported export table: {table_name}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            rows = connection.execute(f"SELECT * FROM {table_name}").fetchall()
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys() if rows else [])
            if rows:
                writer.writeheader()
                writer.writerows([dict(row) for row in rows])
        return output_path

    @staticmethod
    def candidate_id(experiment_id: str, task_id: str, image_id: str) -> str:
        return f"cand_{hashlib.sha256(f'{experiment_id}|{task_id}|{image_id}'.encode('utf-8')).hexdigest()[:12]}"

    @staticmethod
    def assignment_id(experiment_id: str, task_id: str, rater_id: str, image_id: str) -> str:
        return f"asg_{hashlib.sha256(f'{experiment_id}|{task_id}|{rater_id}|{image_id}'.encode('utf-8')).hexdigest()[:16]}"

    @staticmethod
    def randomization_key(experiment_id: str, task_id: str, rater_id: str, image_id: str, seed: int) -> str:
        return hashlib.sha256(f"{seed}|{experiment_id}|{task_id}|{rater_id}|{image_id}".encode("utf-8")).hexdigest()

    @staticmethod
    def secondary_sampling_key(experiment_id: str, task_id: str, image_id: str, seed: int) -> str:
        return hashlib.sha256(f"{seed}|{experiment_id}|{task_id}|{image_id}".encode("utf-8")).hexdigest()

    @staticmethod
    def pool_digest(entries: Iterable[tuple[str, str, str]]) -> str:
        canonical = json.dumps(sorted(entries), ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def pooled_idcg_at_10(pooled_relevances: Iterable[int]) -> float:
        return ExperimentStore.dcg_at_10(sorted([int(value) for value in pooled_relevances], reverse=True)[:10])

    @staticmethod
    def dcg_at_10(relevances: Iterable[int]) -> float:
        return sum((2**int(rel) - 1) / math.log2(position + 2) for position, rel in enumerate(list(relevances)[:10]))

    @staticmethod
    def mrr_at_10(relevances: Iterable[int], threshold: int = 2) -> float:
        for index, relevance in enumerate(list(relevances)[:10], start=1):
            if int(relevance) >= threshold:
                return 1 / index
        return 0.0

    @staticmethod
    def ndcg_with_pooled_idcg(ranked_relevances: Iterable[int], pooled_relevances: Iterable[int]) -> float:
        idcg = ExperimentStore.pooled_idcg_at_10(pooled_relevances)
        return 0.0 if idcg <= 0 else ExperimentStore.dcg_at_10(ranked_relevances) / idcg

    @staticmethod
    def _validate_relevance(value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value not in RELEVANCE_VALUES:
            raise ValueError("Relevanzwerte müssen ganze Werte der Skala 0 bis 3 sein.")

    def _pool_count(self, experiment_id: str) -> int:
        with self._connect() as connection:
            return int(connection.execute("SELECT COUNT(*) AS value FROM pool_entries WHERE experiment_id = ?", (experiment_id,)).fetchone()["value"])

    @staticmethod
    def _serialize_task_field(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else str(value or "")

    @staticmethod
    def _deserialize_task_field(value: Any) -> Any:
        text = str(value or "").strip()
        if not text or text[0] not in "[{":
            return text
        try:
            return json.loads(text)
        except Exception:
            return text

    @staticmethod
    def _round_for_output(value: Any) -> Any:
        if isinstance(value, float):
            return round(value, 6)
        if isinstance(value, dict):
            return {key: ExperimentStore._round_for_output(item) for key, item in value.items()}
        if isinstance(value, list):
            return [ExperimentStore._round_for_output(item) for item in value]
        return value

    @staticmethod
    def _dedupe(values: list[str]) -> list[str]:
        return list(dict.fromkeys(values))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
