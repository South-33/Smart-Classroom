import { type Dispatch, type SetStateAction, useEffect, useMemo, useState } from "react";

type StressPreset = { id: string; label: string; description: string };
type BenchmarkView = {
  id: string;
  event_id: string;
  label: string;
  camera_role: string;
  expected_direction: string;
  source_kind: "real" | "synthetic";
  source_view_id: string | null;
  stress_preset_id: string | null;
  video_url: string;
};

type BenchmarkEvent = {
  id: string;
  title: string;
  notes: string;
  views: BenchmarkView[];
};

type BenchmarkCase = {
  id: string;
  event_id: string;
  event_title: string;
  view_id: string;
  view_label: string;
  camera_role: string;
  expected_direction: string;
  source_kind: string;
  stress_preset_id: string | null;
  preset_id: string;
  preset_label: string;
  status: string;
  job_id: string | null;
  error: string | null;
  result: {
    output_video_url: string | null;
    analysis: {
      threshold: number | null;
      event_count: number;
      event_directions: string[];
      tracks: Array<{
        track_id: number;
        final_label: string | null;
        final_is_known: boolean;
        usable_samples: number;
        best_candidate_label: string | null;
        best_candidate_score: number | null;
        first_threshold_timestamp_ms: number | null;
      }>;
    } | null;
  } | null;
  review: {
    identity_correct: boolean | null;
    direction_correct: boolean | null;
    usable_for_prod: boolean | null;
    notes: string;
  };
};

type BenchmarkSuite = {
  id: string;
  name: string;
  status: string;
  event_ids: string[];
  preset_ids: string[];
  stress_preset_ids: string[];
  progress: {
    total_cases: number;
    completed_cases: number;
    failed_cases: number;
  };
  cases: BenchmarkCase[];
};

type PresetOption = { id: string; label: string; available: boolean; reason: string | null };

type UploadDraft = { file: File | null; label: string; cameraRole: string; expectedDirection: string };
type ReviewDraft = { identityCorrect: string; directionCorrect: string; usableForProd: string; notes: string };

export function BenchmarkLab({ apiBase, presets }: { apiBase: string; presets: PresetOption[] }) {
  const [events, setEvents] = useState<BenchmarkEvent[]>([]);
  const [suites, setSuites] = useState<BenchmarkSuite[]>([]);
  const [stressPresets, setStressPresets] = useState<StressPreset[]>([]);
  const [eventTitle, setEventTitle] = useState("");
  const [eventNotes, setEventNotes] = useState("");
  const [suiteName, setSuiteName] = useState("Doorway benchmark");
  const [selectedEventIds, setSelectedEventIds] = useState<string[]>([]);
  const [selectedPresetIds, setSelectedPresetIds] = useState<string[]>([]);
  const [selectedStressIds, setSelectedStressIds] = useState<string[]>([]);
  const [uploadDrafts, setUploadDrafts] = useState<Record<string, UploadDraft>>({});
  const [reviewDrafts, setReviewDrafts] = useState<Record<string, ReviewDraft>>({});
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const availablePresets = useMemo(() => presets.filter((preset) => preset.available), [presets]);
  const hasRunningSuite = suites.some((suite) => suite.status === "queued" || suite.status === "running");

  async function refreshBenchmarkData() {
    const [eventsResponse, suitesResponse, stressResponse] = await Promise.all([
      fetch(`${apiBase}/api/benchmark/events`),
      fetch(`${apiBase}/api/benchmark/suites`),
      fetch(`${apiBase}/api/benchmark/stress-presets`)
    ]);

    if (!eventsResponse.ok || !suitesResponse.ok || !stressResponse.ok) {
      throw new Error("Unable to refresh benchmark data.");
    }

    const eventsPayload = (await eventsResponse.json()) as { events: BenchmarkEvent[] };
    const suitesPayload = (await suitesResponse.json()) as { suites: BenchmarkSuite[] };
    const stressPayload = (await stressResponse.json()) as { stress_presets: StressPreset[] };

    setEvents(eventsPayload.events ?? []);
    setSuites(suitesPayload.suites ?? []);
    setStressPresets(stressPayload.stress_presets ?? []);
  }

  useEffect(() => {
    refreshBenchmarkData().catch((error) => setErrorMessage(error instanceof Error ? error.message : "Unable to load benchmark data."));
  }, []);

  useEffect(() => {
    if (!hasRunningSuite) return;
    const interval = window.setInterval(() => {
      refreshBenchmarkData().catch(() => undefined);
    }, 1200);
    return () => window.clearInterval(interval);
  }, [hasRunningSuite]);

  useEffect(() => {
    setReviewDrafts((previous) => {
      const next = { ...previous };
      for (const suite of suites) {
        for (const benchmarkCase of suite.cases) {
          if (!next[benchmarkCase.id]) {
            next[benchmarkCase.id] = {
              identityCorrect: formatReviewValue(benchmarkCase.review.identity_correct),
              directionCorrect: formatReviewValue(benchmarkCase.review.direction_correct),
              usableForProd: formatReviewValue(benchmarkCase.review.usable_for_prod),
              notes: benchmarkCase.review.notes ?? ""
            };
          }
        }
      }
      return next;
    });
  }, [suites]);

  async function createEvent() {
    if (!eventTitle.trim()) {
      setErrorMessage("Enter an event title first.");
      return;
    }

    setLoading(true);
    const formData = new FormData();
    formData.append("title", eventTitle);
    formData.append("notes", eventNotes);
    const response = await fetch(`${apiBase}/api/benchmark/events`, { method: "POST", body: formData });
    setLoading(false);
    if (!response.ok) {
      setErrorMessage(`Unable to create benchmark event (${response.status}).`);
      return;
    }

    setEventTitle("");
    setEventNotes("");
    setErrorMessage(null);
    await refreshBenchmarkData();
  }

  async function uploadView(eventId: string) {
    const draft = uploadDrafts[eventId];
    if (!draft?.file) {
      setErrorMessage("Choose a video for that event first.");
      return;
    }
    if (!draft.label.trim() || !draft.cameraRole.trim() || !draft.expectedDirection.trim()) {
      setErrorMessage("Fill in the label, camera role, and expected direction before uploading.");
      return;
    }

    setLoading(true);
    const formData = new FormData();
    formData.append("video", draft.file);
    formData.append("label", draft.label);
    formData.append("camera_role", draft.cameraRole);
    formData.append("expected_direction", draft.expectedDirection);
    const response = await fetch(`${apiBase}/api/benchmark/events/${eventId}/views`, { method: "POST", body: formData });
    setLoading(false);
    if (!response.ok) {
      setErrorMessage(`Unable to upload benchmark view (${response.status}).`);
      return;
    }

    setUploadDrafts((previous) => ({ ...previous, [eventId]: { file: null, label: "", cameraRole: "inside_cam", expectedDirection: "entry" } }));
    setErrorMessage(null);
    await refreshBenchmarkData();
  }

  async function createSuite() {
    if (!suiteName.trim()) {
      setErrorMessage("Enter a benchmark suite name first.");
      return;
    }
    if (!selectedEventIds.length) {
      setErrorMessage("Select at least one benchmark event.");
      return;
    }
    if (!selectedPresetIds.length) {
      setErrorMessage("Select at least one preset.");
      return;
    }

    setLoading(true);
    const formData = new FormData();
    formData.append("name", suiteName);
    formData.append("event_ids_json", JSON.stringify(selectedEventIds));
    formData.append("preset_ids_json", JSON.stringify(selectedPresetIds));
    formData.append("stress_presets_json", JSON.stringify(selectedStressIds));
    const response = await fetch(`${apiBase}/api/benchmark/suites`, { method: "POST", body: formData });
    setLoading(false);
    if (!response.ok) {
      setErrorMessage(`Unable to create benchmark suite (${response.status}).`);
      return;
    }

    setErrorMessage(null);
    await refreshBenchmarkData();
  }

  async function saveReview(benchmarkCase: BenchmarkCase) {
    const draft = reviewDrafts[benchmarkCase.id];
    if (!draft) return;

    const formData = new FormData();
    formData.append("identity_correct", draft.identityCorrect);
    formData.append("direction_correct", draft.directionCorrect);
    formData.append("usable_for_prod", draft.usableForProd);
    formData.append("notes", draft.notes);
    const response = await fetch(`${apiBase}/api/benchmark/cases/${benchmarkCase.id}/review`, { method: "POST", body: formData });
    if (!response.ok) {
      setErrorMessage(`Unable to save review for ${benchmarkCase.id} (${response.status}).`);
      return;
    }

    setErrorMessage(null);
    await refreshBenchmarkData();
  }

  return (
    <section className="panel benchmark-panel">
      <div className="panel-head">
        <div>
          <p className="panel-kicker">Benchmark Lab</p>
        </div>
        <span className="badge">{suites.length} suites</span>
      </div>

      <div className="benchmark-grid">
        <section className="benchmark-column">
          <div className="benchmark-card">
            <h3>Create Event Bundle</h3>
            <p>One real doorway event can contain inside and outside camera views for the same crossing.</p>
            <input className="track-input" type="text" value={eventTitle} placeholder="Event title" onChange={(event) => setEventTitle(event.target.value)} />
            <textarea className="track-input benchmark-notes" value={eventNotes} placeholder="Notes" onChange={(event) => setEventNotes(event.target.value)} />
            <button className="button subtle" onClick={createEvent} disabled={loading}>Create event</button>
          </div>

          <div className="benchmark-card">
            <h3>Launch Batch Matrix</h3>
            <p>Run all selected presets against all selected event views and optional stress variants.</p>
            <input className="track-input" type="text" value={suiteName} placeholder="Suite name" onChange={(event) => setSuiteName(event.target.value)} />

            <div className="benchmark-picker">
              <strong>Events</strong>
              {events.length ? events.map((event) => (
                <label key={event.id} className="benchmark-check">
                  <input
                    type="checkbox"
                    checked={selectedEventIds.includes(event.id)}
                    onChange={() => toggleListSelection(event.id, selectedEventIds, setSelectedEventIds)}
                  />
                  <span>{event.title}</span>
                </label>
              )) : <span className="benchmark-empty">Create an event bundle first.</span>}
            </div>

            <div className="benchmark-picker">
              <strong>Presets</strong>
              {availablePresets.length ? availablePresets.map((preset) => (
                <label key={preset.id} className="benchmark-check">
                  <input
                    type="checkbox"
                    checked={selectedPresetIds.includes(preset.id)}
                    onChange={() => toggleListSelection(preset.id, selectedPresetIds, setSelectedPresetIds)}
                  />
                  <span>{preset.label}</span>
                </label>
              )) : <span className="benchmark-empty">No available presets.</span>}
            </div>

            <div className="benchmark-picker">
              <strong>Stress presets</strong>
              {stressPresets.map((stressPreset) => (
                <label key={stressPreset.id} className="benchmark-check">
                  <input
                    type="checkbox"
                    checked={selectedStressIds.includes(stressPreset.id)}
                    onChange={() => toggleListSelection(stressPreset.id, selectedStressIds, setSelectedStressIds)}
                  />
                  <span>{stressPreset.label}</span>
                </label>
              ))}
            </div>

            <button className="button launch" onClick={createSuite} disabled={loading}>Launch benchmark</button>
          </div>
        </section>

        <section className="benchmark-column">
          <div className="benchmark-card">
            <h3>Event Bundles</h3>
            <div className="benchmark-list">
              {events.length ? events.map((event) => {
                const draft = uploadDrafts[event.id] ?? { file: null, label: "", cameraRole: "inside_cam", expectedDirection: "entry" };
                return (
                  <article key={event.id} className="benchmark-item">
                    <div className="benchmark-item-head">
                      <strong>{event.title}</strong>
                      <span>{event.views.length} views</span>
                    </div>
                    {event.notes ? <p className="benchmark-copy">{event.notes}</p> : null}
                    <div className="benchmark-view-list">
                      {event.views.map((view) => (
                        <div key={view.id} className="benchmark-view-chip">
                          <strong>{view.label}</strong>
                          <span>{view.camera_role} · {view.expected_direction}</span>
                          <span>{view.source_kind}{view.stress_preset_id ? ` · ${view.stress_preset_id}` : ""}</span>
                          <a href={`${apiBase}${view.video_url}`} target="_blank" rel="noreferrer">Open video</a>
                        </div>
                      ))}
                    </div>
                    <div className="benchmark-upload-grid">
                      <input className="track-input" type="text" value={draft.label} placeholder="View label" onChange={(eventInput) => updateUploadDraft(event.id, "label", eventInput.target.value, setUploadDrafts)} />
                      <select className="track-input" value={draft.cameraRole} onChange={(eventInput) => updateUploadDraft(event.id, "cameraRole", eventInput.target.value, setUploadDrafts)}>
                        <option value="inside_cam">inside_cam</option>
                        <option value="outside_cam">outside_cam</option>
                      </select>
                      <select className="track-input" value={draft.expectedDirection} onChange={(eventInput) => updateUploadDraft(event.id, "expectedDirection", eventInput.target.value, setUploadDrafts)}>
                        <option value="entry">entry</option>
                        <option value="exit">exit</option>
                      </select>
                      <input type="file" accept="video/*" onChange={(eventInput) => updateUploadFile(event.id, eventInput.target.files?.[0] ?? null, setUploadDrafts)} />
                    </div>
                    <button className="button subtle" onClick={() => uploadView(event.id)} disabled={loading}>Upload view</button>
                  </article>
                );
              }) : <div className="empty-state">No event bundles yet.</div>}
            </div>
          </div>
        </section>
      </div>

      <div className="benchmark-card benchmark-results">
        <h3>Benchmark Suites</h3>
        <div className="benchmark-list">
          {suites.length ? suites.map((suite) => (
            <article key={suite.id} className="benchmark-item">
              <div className="benchmark-item-head">
                <strong>{suite.name}</strong>
                <span>{suite.status}</span>
              </div>
              <p className="benchmark-copy">
                {suite.progress.completed_cases}/{suite.progress.total_cases} completed
                {suite.progress.failed_cases ? ` · ${suite.progress.failed_cases} failed` : ""}
              </p>
              <div className="benchmark-case-list">
                {suite.cases.map((benchmarkCase) => {
                  const summary = summarizeBenchmarkCase(benchmarkCase);
                  const draft = reviewDrafts[benchmarkCase.id] ?? {
                    identityCorrect: "",
                    directionCorrect: "",
                    usableForProd: "",
                    notes: ""
                  };
                  return (
                    <div key={benchmarkCase.id} className="benchmark-case">
                      <div className="benchmark-item-head">
                        <strong>{benchmarkCase.preset_label}</strong>
                        <span>{benchmarkCase.status}</span>
                      </div>
                      <p className="benchmark-copy">
                        {benchmarkCase.event_title} · {benchmarkCase.view_label} · {benchmarkCase.camera_role} · {benchmarkCase.expected_direction}
                        {benchmarkCase.stress_preset_id ? ` · ${benchmarkCase.stress_preset_id}` : ""}
                      </p>
                      <div className="benchmark-metrics">
                        <span>best score {summary.bestScore}</span>
                        <span>usable {summary.usableSamples}</span>
                        <span>events {summary.eventCount}</span>
                      </div>
                      {benchmarkCase.result?.output_video_url ? <a href={`${apiBase}${benchmarkCase.result.output_video_url}`} target="_blank" rel="noreferrer">Open annotated output</a> : null}
                      {benchmarkCase.error ? <div className="error-box">{benchmarkCase.error}</div> : null}
                      <div className="benchmark-review-grid">
                        <select className="track-input" value={draft.identityCorrect} onChange={(eventInput) => updateReviewDraft(benchmarkCase.id, "identityCorrect", eventInput.target.value, setReviewDrafts)}>
                          <option value="">identity ?</option>
                          <option value="true">identity correct</option>
                          <option value="false">identity wrong</option>
                        </select>
                        <select className="track-input" value={draft.directionCorrect} onChange={(eventInput) => updateReviewDraft(benchmarkCase.id, "directionCorrect", eventInput.target.value, setReviewDrafts)}>
                          <option value="">direction ?</option>
                          <option value="true">direction correct</option>
                          <option value="false">direction wrong</option>
                        </select>
                        <select className="track-input" value={draft.usableForProd} onChange={(eventInput) => updateReviewDraft(benchmarkCase.id, "usableForProd", eventInput.target.value, setReviewDrafts)}>
                          <option value="">prod ?</option>
                          <option value="true">usable for prod</option>
                          <option value="false">not usable</option>
                        </select>
                        <input className="track-input" type="text" value={draft.notes} placeholder="review notes" onChange={(eventInput) => updateReviewDraft(benchmarkCase.id, "notes", eventInput.target.value, setReviewDrafts)} />
                        <button className="button subtle" onClick={() => saveReview(benchmarkCase)}>Save review</button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </article>
          )) : <div className="empty-state">No benchmark suites yet.</div>}
        </div>
      </div>

      {errorMessage ? <div className="error-box">{errorMessage}</div> : null}
    </section>
  );
}

function toggleListSelection(id: string, current: string[], setter: (value: string[]) => void) {
  setter(current.includes(id) ? current.filter((entry) => entry !== id) : [...current, id]);
}

function updateUploadDraft(
  eventId: string,
  key: keyof Omit<UploadDraft, "file">,
  value: string,
  setter: Dispatch<SetStateAction<Record<string, UploadDraft>>>
) {
  setter((previous) => ({
    ...previous,
    [eventId]: { ...(previous[eventId] ?? { file: null, label: "", cameraRole: "inside_cam", expectedDirection: "entry" }), [key]: value }
  }));
}

function updateUploadFile(
  eventId: string,
  file: File | null,
  setter: Dispatch<SetStateAction<Record<string, UploadDraft>>>
) {
  setter((previous) => ({
    ...previous,
    [eventId]: { ...(previous[eventId] ?? { file: null, label: "", cameraRole: "inside_cam", expectedDirection: "entry" }), file }
  }));
}

function updateReviewDraft(
  caseId: string,
  key: keyof ReviewDraft,
  value: string,
  setter: Dispatch<SetStateAction<Record<string, ReviewDraft>>>
) {
  setter((previous) => ({
    ...previous,
    [caseId]: { ...(previous[caseId] ?? { identityCorrect: "", directionCorrect: "", usableForProd: "", notes: "" }), [key]: value }
  }));
}

function summarizeBenchmarkCase(benchmarkCase: BenchmarkCase) {
  const tracks = benchmarkCase.result?.analysis?.tracks ?? [];
  const bestScore = tracks.reduce<number | null>((current, track) => {
    if (track.best_candidate_score === null || track.best_candidate_score === undefined) return current;
    if (current === null || track.best_candidate_score > current) return track.best_candidate_score;
    return current;
  }, null);
  const usableSamples = tracks.reduce((total, track) => total + (track.usable_samples ?? 0), 0);
  return {
    bestScore: bestScore === null ? "--" : bestScore.toFixed(2),
    usableSamples,
    eventCount: benchmarkCase.result?.analysis?.event_count ?? 0
  };
}

function formatReviewValue(value: boolean | null) {
  if (value === true) return "true";
  if (value === false) return "false";
  return "";
}
