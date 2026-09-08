import { AlertCircle, RefreshCw, RotateCcw, X, ZoomIn, ZoomOut } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import {
  experimentFullJudgmentExportUrl,
  experimentJudgmentsExportUrl,
  getMainEvaluationQueries,
  getMainEvaluationReferences,
  imageUrl,
} from "../api";
import type {
  BlindedEvaluationItem,
  ExperimentStatus,
  EvaluationRunsStatus,
  MainEvaluationModelStatus,
  MainEvaluationQuery,
  MainEvaluationReference,
  RaterStatus,
} from "../types";

interface MainEvaluationPanelProps {
  status: ExperimentStatus | null;
  queue: BlindedEvaluationItem[];
  loading: boolean;
  actionLoading: boolean;
  error: string | null;
  raters: RaterStatus[];
  evaluationRunsStatus: EvaluationRunsStatus | null;
  evaluationRunsExecuting: boolean;
  selectedRaterId: string;
  onRefresh: () => void;
  onInitialize: () => void;
  onPrepareAssignments: () => void;
  onExecuteEvaluationRuns: () => void;
  onAddRater: (role: "primary" | "secondary", displayName: string) => Promise<void>;
  onSelectRater: (raterId: string) => void;
  onLoadQueue: () => void;
  onSaveJudgment: (item: BlindedEvaluationItem, relevance: number, errorType: string, comment: string) => Promise<void>;
}

export const ERROR_TYPE_OPTIONS_DE = [
  "Motivfehler",
  "Attributfehler",
  "Relationsfehler",
] as const;

const queryTypeOrder = ["single_concept", "simple_specification", "compositional"] as const;
const queryTypeLabels: Record<string, string> = {
  single_concept: "Einzelkonzept",
  simple_specification: "Einfache Spezifikation",
  compositional: "Kompositionale Anfrage",
};
const referenceGroupOrder = [
  "person_figure",
  "object_artifact",
  "landscape_nature",
  "architecture_interior",
  "sculpture_3d",
  "scene_action",
  "material_decorative",
  "manuscript_page",
];
const referenceGroupLabels: Record<string, string> = {
  person_figure: "Person / Figur",
  object_artifact: "Objekt / Artefakt",
  landscape_nature: "Landschaft / Natur",
  architecture_interior: "Architektur / Innenraum",
  sculpture_3d: "Skulptur / 3D",
  scene_action: "Szene / Handlung",
  material_decorative: "Material / Dekor",
  manuscript_page: "Manuskript / Buchseite",
};

function shortHash(value: unknown): string {
  const text = String(value ?? "");
  return text.length > 18 ? `${text.slice(0, 14)}...` : text || "-";
}

function formatDate(value: string | null | undefined): string {
  return value ? new Date(value).toLocaleString() : "nie";
}

function sourceLabel(source: string): string {
  return source === "met" ? "The Met" : source === "cleveland" ? "Cleveland" : source;
}

function raterRoleLabel(role: string): string {
  return role === "secondary" ? "Stichprobenbewertung" : "Vollwertige Bewertung";
}

function evaluationRunsLabel(status: EvaluationRunsStatus | null, executing: boolean): string {
  if (executing) return "wird erstellt";
  if (!status || status.stored_total_runs === 0) return "noch nicht erstellt";
  if (status.complete) return "vollständig";
  if (status.incomplete_run_count > 0) return "Fehler";
  return "unvollständig";
}


export default function MainEvaluationPanel({
  status,
  queue,
  loading,
  actionLoading,
  error,
  raters,
  evaluationRunsStatus,
  evaluationRunsExecuting,
  selectedRaterId,
  onRefresh,
  onInitialize,
  onPrepareAssignments,
  onExecuteEvaluationRuns,
  onAddRater,
  onSelectRater,
  onLoadQueue,
  onSaveJudgment,
}: MainEvaluationPanelProps) {
  const [referencesOpen, setReferencesOpen] = useState(false);
  const [references, setReferences] = useState<MainEvaluationReference[]>([]);
  const [referencesLoading, setReferencesLoading] = useState(false);
  const [referencesError, setReferencesError] = useState<string | null>(null);
  const [queriesOpen, setQueriesOpen] = useState(false);
  const [queries, setQueries] = useState<MainEvaluationQuery[]>([]);
  const [queriesLoading, setQueriesLoading] = useState(false);
  const [queriesError, setQueriesError] = useState<string | null>(null);
  const [newRaterRole, setNewRaterRole] = useState<"primary" | "secondary">("primary");
  const [newRaterName, setNewRaterName] = useState("");
  const [nameError, setNameError] = useState<string | null>(null);
  const [errorType, setErrorType] = useState("");
  const [comment, setComment] = useState("");
  const [imageLightboxOpen, setImageLightboxOpen] = useState(false);
  const [imageZoom, setImageZoom] = useState(1);
  const [formError, setFormError] = useState<string | null>(null);
  const [savingJudgment, setSavingJudgment] = useState(false);
  const saveInFlight = useRef(false);
  const ready = Boolean(status?.full_experiment_ready);
  const blockers = status?.blockers ?? [];
  const visibleBlockers = blockers.filter(
    (reason) =>
      !reason.startsWith("Die 30 Suchanfragen und 16 Referenzbilder sind vollständig vorhanden.")
      && !reason.startsWith("Die gespeicherten Run-Datensätze enthalten noch nicht die erwarteten"),
  );
  const warnings = status?.warnings ?? [];
  const queryCatalog = status?.query_catalog;
  const referenceCatalog = status?.reference_catalog;
  const referenceGroups = useMemo(
    () =>
      referenceGroupOrder.map((group) => ({
        group,
        label: referenceGroupLabels[group] ?? group,
        items: references.filter((reference) => reference.reference_group === group),
      })),
    [references],
  );
  const selectedRater = raters.find((rater) => rater.rater_id === selectedRaterId) ?? null;
  const assignmentsExist = raters.some((rater) => rater.assignment_count > 0);
  const ratersWithoutAssignments = raters.filter((rater) => rater.assignment_count === 0);
  const canExecuteRuns = Boolean(
    ready && evaluationRunsStatus && !evaluationRunsStatus.complete && !evaluationRunsStatus.pool_frozen
    && !evaluationRunsStatus.has_assignments && !evaluationRunsStatus.has_judgments && !assignmentsExist,
  );
  const canPrepareAssignments = Boolean(
    evaluationRunsStatus?.complete && raters.length > 0 && ratersWithoutAssignments.length > 0 && !actionLoading,
  );
  const canOpenEvaluation = Boolean(selectedRater?.display_name.trim() && selectedRater?.ready && selectedRater.assignment_count > 0);
  const activeItem = queue[0] ?? null;
  const experimentId = status?.manifest.experiment_id ?? null;
  const primaryEvaluationComplete = raters.some(
    (rater) =>
      rater.role === "primary"
      && rater.assignment_count > 0
      && rater.completed_count === rater.assignment_count,
  );

  useEffect(() => {
    if (!referencesOpen || !referenceCatalog?.valid || references.length > 0) {
      if (!referenceCatalog?.valid) setReferences([]);
      return;
    }
    const controller = new AbortController();
    let active = true;
    setReferencesLoading(true);
    setReferencesError(null);
    getMainEvaluationReferences(controller.signal)
      .then((payload) => {
        if (active) setReferences(payload);
      })
      .catch((err) => {
        if (active && !(err instanceof DOMException && err.name === "AbortError")) {
          setReferencesError(err instanceof Error ? err.message : "Referenzbilder konnten nicht geladen werden.");
        }
      })
      .finally(() => {
        if (active) setReferencesLoading(false);
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [referencesOpen, referenceCatalog?.valid, referenceCatalog?.catalog_sha256, references.length]);

  useEffect(() => {
    if (!queryCatalog?.valid) {
      setQueries([]);
    }
  }, [queryCatalog?.valid, queryCatalog?.catalog_sha256]);

  useEffect(() => {
    if (!referenceCatalog?.valid) {
      setReferences([]);
    }
  }, [referenceCatalog?.valid, referenceCatalog?.catalog_sha256]);

  useEffect(() => {
    if (!queriesOpen || !queryCatalog?.valid || queries.length > 0) return;
    const controller = new AbortController();
    let active = true;
    setQueriesLoading(true);
    setQueriesError(null);
    getMainEvaluationQueries(controller.signal)
      .then((payload) => {
        if (active) setQueries(payload);
      })
      .catch((err) => {
        if (active && !(err instanceof DOMException && err.name === "AbortError")) {
          setQueriesError(err instanceof Error ? err.message : "Suchanfragen konnten nicht geladen werden.");
        }
      })
      .finally(() => {
        if (active) setQueriesLoading(false);
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [queriesOpen, queryCatalog?.valid, queryCatalog?.catalog_sha256, queries.length]);

  useEffect(() => {
    setErrorType("");
    setComment("");
    setFormError(null);
    setImageLightboxOpen(false);
    setImageZoom(1);
  }, [activeItem?.assignment_id]);

  useEffect(() => {
    if (!imageLightboxOpen) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") setImageLightboxOpen(false);
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [imageLightboxOpen]);

  async function submitJudgment(relevance: number): Promise<void> {
    if (!activeItem || saveInFlight.current || actionLoading) return;
    const storedErrorType = errorType;
    saveInFlight.current = true;
    setSavingJudgment(true);
    setFormError(null);
    try {
      await onSaveJudgment(activeItem, relevance, storedErrorType, comment);
      setErrorType("");
      setComment("");
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Bewertung konnte nicht gespeichert werden.");
    } finally {
      saveInFlight.current = false;
      setSavingJudgment(false);
    }
  }

  if (activeItem) {
    return (
      <section className="mx-auto grid w-full max-w-7xl gap-4">
        <div className="mannheim-panel p-4">
          <p className="mannheim-label">Verblindete Relevanzbewertung</p>
          <p className="mt-1 text-sm text-black/65">
            {selectedRater?.display_name || "Name nicht gespeichert"} · {raterRoleLabel(selectedRater?.role ?? "primary")} · Fall {activeItem.progress_index}/{activeItem.progress_total}
          </p>
        </div>
        <article key={activeItem.assignment_id} className="mannheim-card overflow-hidden">
          <div className="grid gap-6 p-5 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)]">
            <div className="grid gap-3">
              <div className="relative aspect-[4/3] rounded bg-[var(--mannheim-gray-10)]">
                <img src={imageUrl(activeItem.opaque_preview_url)} alt="Zu bewertendes Bild" loading="eager" decoding="async" className="h-full w-full object-contain p-2" />
                <button
                  type="button"
                  onClick={() => {
                    setImageZoom(1);
                    setImageLightboxOpen(true);
                  }}
                  aria-label="Bild vergrößern"
                  className="absolute right-3 top-3 inline-flex h-10 w-10 items-center justify-center rounded border border-[var(--mannheim-border)] bg-white text-black shadow-sm transition hover:border-[var(--mannheim-red)] hover:text-[var(--mannheim-red)]"
                >
                  <ZoomIn className="h-5 w-5" />
                </button>
              </div>
              {activeItem.opaque_reference_preview_url && (
                <div className="rounded border border-[var(--mannheim-border)] bg-[var(--mannheim-gray-10)] p-2">
                  <p className="mb-2 text-xs font-semibold uppercase text-black/55">Referenzbild</p>
                  <img src={imageUrl(activeItem.opaque_reference_preview_url)} alt="Referenzbild" loading="eager" decoding="async" className="max-h-52 w-full object-contain" />
                </div>
              )}
            </div>
            <div className="grid content-start gap-4">
              {activeItem.prompt_text && <p className="text-base font-medium text-black">{activeItem.prompt_text}</p>}
              <div>
                <p className="mannheim-label">Informationsbedürfnis</p>
                <p className="mt-1 text-sm leading-6 text-black/70">{activeItem.information_need}</p>
              </div>
              <label className="grid gap-1 text-sm text-black/70">
                Optionaler Fehlertyp
                <select
                  value={errorType}
                  onChange={(event) => {
                    setErrorType(event.target.value);
                    setFormError(null);
                  }}
                  className="rounded border border-[var(--mannheim-border)] bg-white px-3 py-2"
                >
                  <option value="">Keine Auswahl</option>
                  {ERROR_TYPE_OPTIONS_DE.map((option) => <option key={option} value={option}>{option}</option>)}
                </select>
              </label>
              <label className="grid gap-1 text-sm text-black/70">
                Optionaler Kommentar
                <textarea value={comment} onChange={(event) => setComment(event.target.value)} maxLength={1000} className="min-h-20 rounded border border-[var(--mannheim-border)] px-3 py-2" />
              </label>
              {formError && <p role="alert" className="text-sm text-[var(--mannheim-red)]">{formError}</p>}
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                {[0, 1, 2, 3].map((relevance) => (
                  <button
                    key={relevance}
                    type="button"
                    disabled={actionLoading || savingJudgment}
                    onClick={() => void submitJudgment(relevance)}
                    className="mannheim-button-primary h-auto min-h-16 flex-col gap-1 px-5 text-sm disabled:opacity-50"
                  >
                    <span className="text-lg">{relevance}</span>
                    <span className="flex min-h-10 items-start justify-center text-center leading-5">{["nicht passend", "schwach passend", "passend", "gut passend"][relevance]}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        </article>

        {imageLightboxOpen && (
          <div
            className="fixed inset-0 z-50 grid place-items-center bg-black/80 p-4"
            role="dialog"
            aria-modal="true"
            aria-label="Vergrößerte Bildansicht"
            onMouseDown={(event) => {
              if (event.target === event.currentTarget) setImageLightboxOpen(false);
            }}
          >
            <div className="mannheim-panel flex h-[92vh] w-full max-w-[1500px] flex-col overflow-hidden p-3">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
                <span className="text-sm font-semibold text-black">Bildansicht · {Math.round(imageZoom * 100)} %</span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setImageZoom((value) => Math.max(1, value - 0.5))}
                    disabled={imageZoom <= 1}
                    aria-label="Verkleinern"
                    className="mannheim-button-secondary h-9 w-10 p-0"
                  >
                    <ZoomOut className="h-4 w-4" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setImageZoom((value) => Math.min(4, value + 0.5))}
                    disabled={imageZoom >= 4}
                    aria-label="Vergrößern"
                    className="mannheim-button-secondary h-9 w-10 p-0"
                  >
                    <ZoomIn className="h-4 w-4" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setImageZoom(1)}
                    aria-label="Zoom zurücksetzen"
                    className="mannheim-button-secondary h-9 w-10 p-0"
                  >
                    <RotateCcw className="h-4 w-4" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setImageLightboxOpen(false)}
                    aria-label="Bildansicht schließen"
                    className="mannheim-button-secondary h-9 w-10 p-0"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              </div>
              <div className="min-h-0 flex-1 overflow-auto rounded bg-[var(--mannheim-gray-10)]">
                <div
                  className="flex min-h-full min-w-full items-center justify-center p-4"
                  style={{ width: `${imageZoom * 100}%`, height: `${imageZoom * 100}%` }}
                >
                  <img
                    src={imageUrl(activeItem.opaque_preview_url)}
                    alt="Zu bewertendes Bild vergrößert"
                    className="max-h-full max-w-full object-contain"
                  />
                </div>
              </div>
            </div>
          </div>
        )}
      </section>
    );
  }

  return (
    <section className="grid gap-4">
      <div className="mannheim-panel p-5">
        <div className="flex flex-wrap justify-end gap-3">
          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={onRefresh} disabled={loading} className="mannheim-button-secondary h-9 text-sm">
              <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
              Status prüfen
            </button>
            <button
              type="button"
              onClick={onInitialize}
              disabled={!ready || actionLoading}
              className="mannheim-button-primary h-9 text-sm disabled:cursor-not-allowed disabled:opacity-50"
            >
              Auswertung vorbereiten
            </button>
          </div>
        </div>

        <div className="mt-3 grid gap-3 md:grid-cols-2">
          <div className="rounded border border-[var(--mannheim-border)] bg-white p-3">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-xs font-semibold uppercase text-black/55">Text-zu-Bild</p>
                <p className={`mt-1 font-semibold ${status?.text_to_image_ready ? "text-black" : "text-[var(--mannheim-red)]"}`}>
                  {status?.text_to_image_ready ? "vorbereitet" : "blockiert"}
                </p>
              </div>
              <span className={`text-xs font-semibold ${queryCatalog?.valid ? "text-black" : "text-[var(--mannheim-red)]"}`}>
                Querykatalog {queryCatalog?.valid ? "gültig" : "fehlt/blockiert"}
              </span>
            </div>
            <dl className="mt-3 grid gap-1 text-xs text-black/65">
              <div className="flex justify-between gap-3">
                <dt>Queries</dt>
                <dd>{queryCatalog?.query_count ?? 0}/30</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt>SHA</dt>
                <dd title={queryCatalog?.catalog_sha256 ?? ""}>{shortHash(queryCatalog?.catalog_sha256)}</dd>
              </div>
            </dl>
          </div>

          <div className="rounded border border-[var(--mannheim-border)] bg-white p-3">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-xs font-semibold uppercase text-black/55">Bild-zu-Bild</p>
                <p className={`mt-1 font-semibold ${status?.image_to_image_ready ? "text-black" : "text-[var(--mannheim-red)]"}`}>
                  {status?.image_to_image_ready ? "vorbereitet" : "blockiert"}
                </p>
              </div>
              <span className={`text-xs font-semibold ${referenceCatalog?.valid ? "text-black" : "text-[var(--mannheim-red)]"}`}>
                Referenzbildkatalog {referenceCatalog?.valid ? "gültig" : "noch auszuwählen"}
              </span>
            </div>
            <dl className="mt-3 grid gap-1 text-xs text-black/65">
              <div className="flex justify-between gap-3">
                <dt>Referenzbilder</dt>
                <dd>{referenceCatalog?.reference_count ?? 0}/16</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt>SHA</dt>
                <dd title={referenceCatalog?.catalog_sha256 ?? ""}>{shortHash(referenceCatalog?.catalog_sha256)}</dd>
              </div>
            </dl>
          </div>
        </div>

        {error && (
          <div className="mt-4 flex items-start gap-3 rounded border border-[var(--mannheim-red)] bg-white px-4 py-3 text-sm text-black">
            <AlertCircle className="mt-0.5 h-4 w-4 flex-none text-[var(--mannheim-red)]" />
            <p>{error}</p>
          </div>
        )}
      </div>

      <div className="mannheim-panel grid min-w-0 gap-5 p-5">
        <div className="grid min-w-0 gap-4 lg:grid-cols-2">
          <div className="grid min-w-0 gap-4">
            <div className="grid gap-3">
              <h2 className="text-base font-semibold text-black">Bewertende Person hinzufügen</h2>
              <label className="grid gap-1 text-sm text-black/70">
                Bewertungsrolle
                <select
                  value={newRaterRole}
                  onChange={(event) => {
                    setNewRaterRole(event.target.value as "primary" | "secondary");
                    setNameError(null);
                  }}
                  className="rounded border border-[var(--mannheim-border)] bg-white px-3 py-2"
                >
                  <option value="primary">Vollwertige Bewertung</option>
                  <option value="secondary">Stichprobenbewertung</option>
                </select>
              </label>
              <label className="grid gap-1 text-sm text-black/70">
                Name der bewertenden Person
                <input
                  value={newRaterName}
                  onChange={(event) => {
                    setNewRaterName(event.target.value);
                    setNameError(null);
                  }}
                  maxLength={120}
                  autoComplete="name"
                  className="rounded border border-[var(--mannheim-border)] bg-white px-3 py-2"
                />
              </label>
              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  disabled={!newRaterName.trim() || actionLoading}
                  onClick={() => {
                    setNameError(null);
                    void onAddRater(newRaterRole, newRaterName)
                      .then(() => setNewRaterName(""))
                      .catch((err) => setNameError(err instanceof Error ? err.message : "Die Person konnte nicht hinzugefügt werden."));
                  }}
                  className="mannheim-button-secondary h-9 text-sm"
                >
                  Person hinzufügen
                </button>
                {nameError && <span className="text-sm text-[var(--mannheim-red)]">{nameError}</span>}
              </div>
            </div>

            {raters.length > 0 && (
              <div className="grid gap-2 border-t border-[var(--mannheim-border)] pt-4">
                <label className="grid gap-1 text-sm text-black/70">
                  Bewertung öffnen für
                  <select
                    value={selectedRaterId}
                    onChange={(event) => onSelectRater(event.target.value)}
                    className="rounded border border-[var(--mannheim-border)] bg-white px-3 py-2"
                  >
                    {raters.map((rater) => (
                      <option key={rater.rater_id} value={rater.rater_id}>
                        {rater.display_name} · {raterRoleLabel(rater.role)}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
            )}
          </div>

          <div className="grid content-start gap-3 rounded border border-[var(--mannheim-border)] bg-[var(--mannheim-gray-10)] p-4 text-sm">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-semibold text-black">Auswertungsbezogene Trefferlisten</h2>
              <span className="font-medium text-black/65">{evaluationRunsLabel(evaluationRunsStatus, evaluationRunsExecuting)}</span>
            </div>
            <dl className="grid gap-1 text-black/70 tabular-nums">
              <div className="flex justify-between gap-3"><dt>Text-zu-Bild</dt><dd>{evaluationRunsStatus?.stored_text_runs ?? 0}/{evaluationRunsStatus?.expected_text_runs ?? 120}</dd></div>
              <div className="flex justify-between gap-3"><dt>Bild-zu-Bild</dt><dd>{evaluationRunsStatus?.stored_image_runs ?? 0}/{evaluationRunsStatus?.expected_image_runs ?? 48}</dd></div>
              <div className="flex justify-between gap-3 font-semibold text-black"><dt>Gesamt</dt><dd>{evaluationRunsStatus?.stored_total_runs ?? 0}/{evaluationRunsStatus?.expected_total_runs ?? 168}</dd></div>
            </dl>
          </div>
        </div>

        <div className="flex flex-wrap gap-2 border-t border-[var(--mannheim-border)] pt-4">
          <button type="button" onClick={onExecuteEvaluationRuns} disabled={!canExecuteRuns || actionLoading} className="mannheim-button-secondary h-9 text-sm">Auswertungsbezogene Suchläufe erstellen</button>
          <button type="button" onClick={onPrepareAssignments} disabled={!canPrepareAssignments} className="mannheim-button-secondary h-9 text-sm">Assignments vorbereiten</button>
          <button type="button" onClick={onLoadQueue} disabled={!canOpenEvaluation || loading || actionLoading} className="mannheim-button-primary h-9 text-sm">Bewertung öffnen</button>
        </div>

        <div className="grid gap-2 border-t border-[var(--mannheim-border)] pt-4">
          <div className="flex flex-wrap gap-2">
            {experimentId && evaluationRunsStatus?.pool_frozen && evaluationRunsStatus?.has_assignments ? (
              <a href={experimentJudgmentsExportUrl(experimentId, "json")} className="mannheim-button-secondary h-9 text-sm">
                Zwischenstand sichern
              </a>
            ) : (
              <button type="button" disabled title="Erst nach dem Vorbereiten der Assignments verfügbar." className="mannheim-button-secondary h-9 text-sm opacity-50">Zwischenstand sichern</button>
            )}
            {experimentId && primaryEvaluationComplete ? (
              <a href={experimentFullJudgmentExportUrl(experimentId)} className="mannheim-button-secondary h-9 text-sm">
                Vollständigen Bewertungsdatensatz exportieren
              </a>
            ) : (
              <button type="button" disabled className="mannheim-button-secondary h-9 text-sm opacity-50">
                Vollständigen Bewertungsdatensatz exportieren
              </button>
            )}
          </div>
        </div>
      </div>

      <div className="grid gap-3 lg:grid-cols-3">
        {(status?.models ?? []).map((model) => (
          <article key={model.model_id} className="mannheim-card grid min-w-0 gap-3 overflow-hidden p-4">
            <div className="min-w-0 overflow-hidden">
              <h3 className="break-anywhere mt-1 min-w-0 text-base font-semibold text-black">{model.display_name}</h3>
            </div>
            <dl className="grid min-w-0 gap-2 text-sm">
              <div className="model-value-row">
                <dt className="text-black/55">Indexstatus</dt>
                <dd className={`break-anywhere min-w-0 max-w-full text-right font-semibold ${model.index_valid ? "text-black" : "text-[var(--mannheim-red)]"}`}>
                  {model.index_valid ? "gültig" : model.index_exists ? "blockiert" : "fehlt"}
                </dd>
              </div>
              <div className="model-value-row">
                <dt className="text-black/55">Bilder</dt>
                <dd className="min-w-0 max-w-full text-right font-medium text-black tabular-nums">{model.image_count.toLocaleString("de-DE")}</dd>
              </div>
              <div className="model-value-row">
                <dt className="text-black/55">Aufbau</dt>
                <dd className="break-anywhere min-w-0 max-w-full text-right text-black tabular-nums" title={model.created_at ?? ""}>{formatDate(model.created_at)}</dd>
              </div>
            </dl>
          </article>
        ))}
      </div>

      {queryCatalog?.valid && (
        <div className="mannheim-panel p-5">
          <button
            type="button"
            onClick={() => setQueriesOpen((value) => !value)}
            className="text-left text-sm font-semibold text-black/70 hover:text-black"
            aria-expanded={queriesOpen}
          >
            Suchanfragen anzeigen
          </button>
          {queriesOpen && (
            <div className="mt-4 grid gap-5">
              {queriesLoading && <p className="text-sm text-black/60">Suchanfragen werden geladen.</p>}
              {queriesError && <p className="text-sm text-[var(--mannheim-red)]">{queriesError}</p>}
              {!queriesLoading && !queriesError && queries.length === 0 && (
                <p className="text-sm text-black/60">Der auswertungsbezogene Querykatalog enthält keine anzeigbaren Suchanfragen.</p>
              )}
              {queryTypeOrder.map((queryType) => {
                const items = queries.filter((query) => query.query_type === queryType);
                return (
                  <section key={queryType} className="grid gap-3">
                    <div className="flex items-center justify-between gap-3 border-b border-[var(--mannheim-border)] pb-2">
                      <h3 className="text-sm font-semibold text-black">{queryTypeLabels[queryType]}</h3>
                      <span className="text-xs text-black/55">{items.length}/10</span>
                    </div>
                    <div className="grid gap-2">
                      {items.map((query) => (
                        <article key={query.query_id} className="grid min-w-0 gap-2 rounded border border-[var(--mannheim-border)] bg-white p-3">
                          <div className="grid min-w-0 gap-1 sm:grid-cols-[auto_minmax(0,1fr)_auto] sm:items-baseline sm:gap-3">
                            <span className="font-semibold text-black tabular-nums">{query.query_id}</span>
                            <span className="break-anywhere min-w-0 font-medium text-black">{query.query_text}</span>
                            <span className="text-xs text-black/55">{queryTypeLabels[query.query_type] ?? query.query_type}</span>
                          </div>
                          <p className="text-sm leading-5 text-black/65">{query.information_need}</p>
                        </article>
                      ))}
                    </div>
                  </section>
                );
              })}
            </div>
          )}
        </div>
      )}

      {referenceCatalog?.valid && (
        <div className="mannheim-panel p-5">
          <button
            type="button"
            onClick={() => setReferencesOpen((value) => !value)}
            className="text-left text-sm font-semibold text-black/70 hover:text-black"
            aria-expanded={referencesOpen}
          >
            Referenzbilder anzeigen
          </button>
          {referencesOpen && (
            <div className="mt-4 grid gap-5">
              {referencesLoading && <p className="text-sm text-black/60">Referenzbilder werden geladen.</p>}
              {referencesError && <p className="text-sm text-[var(--mannheim-red)]">{referencesError}</p>}
              {referenceGroups.map(({ group, label, items }) => (
                <section key={group} className="grid gap-3">
                  <div className="flex items-center justify-between gap-3 border-b border-[var(--mannheim-border)] pb-2">
                    <h3 className="text-sm font-semibold text-black">{label}</h3>
                    <span className="text-xs text-black/55">{items.length}/2</span>
                  </div>
                  <div className="grid gap-3 md:grid-cols-2">
                    {items.map((reference) => (
                      <article key={reference.reference_id} className="grid gap-3 rounded border border-[var(--mannheim-border)] bg-white p-3">
                        <div className="aspect-[4/3] rounded bg-[var(--mannheim-gray-10)]">
                          <img
                            src={imageUrl(reference.preview_url)}
                            alt={reference.title || reference.image_id}
                            loading="lazy"
                            decoding="async"
                            className="h-full w-full object-contain p-2"
                          />
                        </div>
                        <div className="grid gap-1 text-sm">
                          <p className="clamp-2 font-semibold text-black">{reference.title || reference.image_id}</p>
                          <p className="text-xs font-medium text-black/55">
                            {sourceLabel(reference.source)}
                          </p>
                          <p className="text-sm leading-5 text-black/65">{reference.primary_similarity_dimension}</p>
                        </div>
                      </article>
                    ))}
                  </div>
                </section>
              ))}
            </div>
          )}
        </div>
      )}

      {visibleBlockers.length > 0 && (
        <div className="rounded border border-[var(--mannheim-red)] bg-white p-4">
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-4 w-4 flex-none text-[var(--mannheim-red)]" />
            <div>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-sm leading-5 text-black/70">
                {visibleBlockers.map((reason) => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}

      {warnings.length > 0 && (
        <div className="rounded border border-[var(--mannheim-border)] bg-[var(--mannheim-gray-10)] p-4">
          <h3 className="font-semibold text-black">Hinweise</h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm leading-5 text-black/65">
            {warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

    </section>
  );
}
