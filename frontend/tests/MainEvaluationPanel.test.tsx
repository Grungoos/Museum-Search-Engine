import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import MainEvaluationPanel, { ERROR_TYPE_OPTIONS_DE } from "../src/components/MainEvaluationPanel";
import type { BlindedEvaluationItem, ExperimentStatus, RaterStatus } from "../src/types";


const activeItem: BlindedEvaluationItem = {
  experiment_id: "evaluation_test",
  assignment_id: "assignment_1",
  candidate_id: "candidate_1",
  task_type: "text_to_image",
  prompt_text: "sculpture of a head",
  information_need: "Finde eine Skulptur eines menschlichen Kopfes.",
  relevance_criteria: { "3": "Sehr passend", "2": "Passend", "1": "Schwach passend", "0": "Nicht passend" },
  opaque_preview_url: "/preview.jpg",
  opaque_reference_preview_url: null,
  progress_index: 22,
  progress_total: 1132,
};

const rater: RaterStatus = {
  rater_id: "rater_primary_01",
  role: "primary",
  display_name: "Testperson",
  updated_at: null,
  assignment_count: 1132,
  completed_count: 21,
  remaining_count: 1111,
  completion_rate: 21 / 1132,
  sample_fraction: 1,
  ready: true,
};

function renderActive(onSaveJudgment = vi.fn().mockResolvedValue(undefined)) {
  render(
    <MainEvaluationPanel
      status={null}
      queue={[activeItem]}
      loading={false}
      actionLoading={false}
      error={null}
      raters={[rater]}
      evaluationRunsStatus={null}
      evaluationRunsExecuting={false}
      selectedRaterId={rater.rater_id}
      onRefresh={vi.fn()}
      onInitialize={vi.fn()}
      onPrepareAssignments={vi.fn()}
      onExecuteEvaluationRuns={vi.fn()}
      onAddRater={vi.fn().mockResolvedValue(undefined)}
      onSelectRater={vi.fn()}
      onLoadQueue={vi.fn()}
      onSaveJudgment={onSaveJudgment}
    />,
  );
  return onSaveJudgment;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("auswertungsbezogene Relevanzbewertung", () => {
  it("zeigt nur die drei vorgesehenen Fehlertypen plus Keine Auswahl", () => {
    renderActive();
    const options = screen.getAllByRole("option").map((option) => option.textContent);
    expect(options).toEqual(["Keine Auswahl", ...ERROR_TYPE_OPTIONS_DE]);
    expect(options).toEqual(["Keine Auswahl", "Motivfehler", "Attributfehler", "Relationsfehler"]);
  });

  it("behält Fehlertyp und Kommentar bei einem Backendfehler", async () => {
    const user = userEvent.setup();
    const onSave = vi.fn().mockRejectedValue(new Error("Backendfehler"));
    renderActive(onSave);
    await user.selectOptions(screen.getByLabelText("Optionaler Fehlertyp"), "Motivfehler");
    await user.type(screen.getByLabelText("Optionaler Kommentar"), "Kommentar mit Umlaut: ähnlich");
    await user.click(screen.getByRole("button", { name: /3 gut passend/ }));
    expect((await screen.findByRole("alert")).textContent).toContain("Backendfehler");
    expect((screen.getByLabelText("Optionaler Fehlertyp") as HTMLSelectElement).value).toBe("Motivfehler");
    expect((screen.getByLabelText("Optionaler Kommentar") as HTMLTextAreaElement).value).toBe("Kommentar mit Umlaut: ähnlich");
  });

  it("entfernt Queue-Aktualisierung und öffnet die vergrößerbare Bildansicht", async () => {
    const user = userEvent.setup();
    renderActive();
    expect(screen.queryByRole("button", { name: "Queue aktualisieren" })).toBeNull();
    await user.click(screen.getByRole("button", { name: "Bild vergrößern" }));
    expect(screen.getByRole("dialog", { name: "Vergrößerte Bildansicht" })).not.toBeNull();
    await user.click(screen.getByRole("button", { name: "Vergrößern" }));
    expect(screen.getByText(/150 %/)).not.toBeNull();
    await user.click(screen.getByRole("button", { name: "Bildansicht schließen" }));
    expect(screen.queryByRole("dialog", { name: "Vergrößerte Bildansicht" })).toBeNull();
  });

  it("setzt die Felder erst nach erfolgreicher Speicherung zurück", async () => {
    const user = userEvent.setup();
    const onSave = renderActive();
    await user.selectOptions(screen.getByLabelText("Optionaler Fehlertyp"), "Attributfehler");
    await user.type(screen.getByLabelText("Optionaler Kommentar"), "Testkommentar");
    await user.click(screen.getByRole("button", { name: /1 schwach passend/ }));
    await waitFor(() => expect(onSave).toHaveBeenCalledWith(activeItem, 1, "Attributfehler", "Testkommentar"));
    expect((screen.getByLabelText("Optionaler Fehlertyp") as HTMLSelectElement).value).toBe("");
    expect((screen.getByLabelText("Optionaler Kommentar") as HTMLTextAreaElement).value).toBe("");
  });

  it("ignoriert einen zweiten Klick während derselben Speicherung", async () => {
    let resolveSave: (() => void) | undefined;
    const onSave = vi.fn(() => new Promise<void>((resolve) => { resolveSave = resolve; }));
    renderActive(onSave);
    const button = screen.getByRole("button", { name: /0 nicht passend/ });
    fireEvent.click(button);
    fireEvent.click(button);
    expect(onSave).toHaveBeenCalledTimes(1);
    expect((button as HTMLButtonElement).disabled).toBe(true);
    resolveSave?.();
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false));
  });

  it("erlaubt Assignments ab einer Person und das Hinzufügen weiterer Personen", async () => {
    const user = userEvent.setup();
    const onAddRater = vi.fn().mockResolvedValue(undefined);
    const overviewStatus = {
      ready: true,
      blocked: false,
      text_to_image_ready: true,
      image_to_image_ready: true,
      full_experiment_ready: true,
      text_to_image_blockers: [],
      image_to_image_blockers: [],
      execution_policy: { require_full_experiment_freeze_before_any_run: true },
      manifest: { exists: true, valid: true, experiment_id: "evaluation_test", digest: "digest", path: "manifest.json" },
      corpus: { image_count: 2000, valid: true, source_distribution: {}, corpus_versions: {}, blockers: [] },
      query_catalog: { exists: true, valid: true, path: "queries.json", query_type_counts: {}, type_counts: {}, reference_group_counts: {}, source_counts: {}, role_counts: {}, catalog_sha256: "q" },
      reference_catalog: { exists: true, valid: true, path: "references.json", query_type_counts: {}, type_counts: {}, reference_group_counts: {}, source_counts: {}, role_counts: {}, catalog_sha256: "r" },
      models: [],
      bm25: { required_for_text_to_image: true, valid: true, index_exists: true, document_count: 2000, blockers: [] },
      blockers: [],
      warnings: [],
      validation: null,
    } as unknown as ExperimentStatus;
    const oneRater = {
      ...rater,
      assignment_count: 0,
      completed_count: 0,
      remaining_count: 0,
      completion_rate: 0,
      sample_fraction: 0,
      ready: false,
    };
    const completeRuns = {
      complete: true,
      expected_text_tasks: 30,
      stored_text_tasks: 30,
      expected_image_tasks: 16,
      stored_image_tasks: 16,
      expected_text_runs: 120,
      stored_text_runs: 120,
      expected_image_runs: 48,
      stored_image_runs: 48,
      expected_total_runs: 168,
      stored_total_runs: 168,
      expected_hits_per_run: 10,
      incomplete_run_count: 0,
      incomplete_run_ids: [],
      blockers: [],
      pool_frozen: false,
      has_assignments: false,
      has_judgments: false,
    };
    render(
      <MainEvaluationPanel
        status={overviewStatus}
        queue={[]}
        loading={false}
        actionLoading={false}
        error={null}
        raters={[oneRater]}
        evaluationRunsStatus={completeRuns}
        evaluationRunsExecuting={false}
        selectedRaterId={oneRater.rater_id}
        onRefresh={vi.fn()}
        onInitialize={vi.fn()}
        onPrepareAssignments={vi.fn()}
        onExecuteEvaluationRuns={vi.fn()}
        onAddRater={onAddRater}
        onSelectRater={vi.fn()}
        onLoadQueue={vi.fn()}
        onSaveJudgment={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    expect((screen.getByRole("button", { name: "Assignments vorbereiten" }) as HTMLButtonElement).disabled).toBe(false);
    await user.selectOptions(screen.getByLabelText("Bewertungsrolle"), "secondary");
    await user.type(screen.getByLabelText("Name der bewertenden Person"), "Zweite Person");
    await user.click(screen.getByRole("button", { name: "Person hinzufügen" }));
    await waitFor(() => expect(onAddRater).toHaveBeenCalledWith("secondary", "Zweite Person"));
  });

  it("lädt Referenzdaten erst nach dem Öffnen des eingeklappten Bereichs", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      statusText: "OK",
      json: async () => [],
    });
    vi.stubGlobal("fetch", fetchMock);
    const overviewStatus = {
      ready: true,
      blocked: false,
      text_to_image_ready: true,
      image_to_image_ready: true,
      full_experiment_ready: true,
      text_to_image_blockers: [],
      image_to_image_blockers: [],
      execution_policy: { require_full_experiment_freeze_before_any_run: true },
      manifest: { exists: true, valid: true, experiment_id: "evaluation_test", digest: "digest", path: "manifest.json" },
      corpus: { image_count: 2000, valid: true, source_distribution: {}, corpus_versions: {}, blockers: [] },
      query_catalog: { exists: true, valid: true, path: "queries.json", query_type_counts: {}, type_counts: {}, reference_group_counts: {}, source_counts: {}, role_counts: {}, catalog_sha256: "q" },
      reference_catalog: { exists: true, valid: true, path: "references.json", query_type_counts: {}, type_counts: {}, reference_group_counts: {}, source_counts: {}, role_counts: {}, catalog_sha256: "r" },
      models: [],
      bm25: { required_for_text_to_image: true, valid: true, index_exists: true, document_count: 2000, blockers: [] },
      blockers: [],
      warnings: [],
      validation: null,
    } as unknown as ExperimentStatus;
    render(
      <MainEvaluationPanel
        status={overviewStatus}
        queue={[]}
        loading={false}
        actionLoading={false}
        error={null}
        raters={[]}
        evaluationRunsStatus={null}
        evaluationRunsExecuting={false}
        selectedRaterId=""
        onRefresh={vi.fn()}
        onInitialize={vi.fn()}
        onPrepareAssignments={vi.fn()}
        onExecuteEvaluationRuns={vi.fn()}
        onAddRater={vi.fn().mockResolvedValue(undefined)}
        onSelectRater={vi.fn()}
        onLoadQueue={vi.fn()}
        onSaveJudgment={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    expect(fetchMock).not.toHaveBeenCalled();
    await userEvent.click(screen.getByRole("button", { name: "Referenzbilder anzeigen" }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    expect(String(fetchMock.mock.calls[0][0])).toContain("/main-evaluation/references");
  });
});
