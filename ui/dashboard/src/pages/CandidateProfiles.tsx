import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiGet, getFaceGalleryCaptureImage, sendControl, setFaceGalleryReviewAction } from "../api";
import { Picker } from "../components/Controls";
import { number, record, text } from "../lib/data";
import { useRemoteQuery } from "../lib/useRemoteQuery";
import type { FaceGalleryCapture, FaceGalleryReviewPayload, SmartCampusStatus } from "../types";

function FaceImage({ capture }: { capture: FaceGalleryCapture }) {
  const [source, setSource] = useState("");
  const [failed, setFailed] = useState(false);
  const captureId = text(capture.capture_id);
  useEffect(() => {
    let active = true;
    setSource("");
    setFailed(false);
    void getFaceGalleryCaptureImage(captureId)
      .then((value) => { if (active) setSource(value); })
      .catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [captureId]);
  if (!source) return <div className="candidate-face unavailable">{failed ? "Unavailable" : "Loading…"}</div>;
  return <img className="candidate-face" src={source} alt="Saved candidate face" />;
}

function seenAt(value: number | undefined): string {
  return value ? new Date(value * 1000).toLocaleString() : "Unknown time";
}

function lifecycleStateLabel(state: string | undefined): string {
  if (state === "locked") return "Locked half identity";
  if (state === "mature") return "Mature half identity";
  return "Provisional half identity";
}

export function CandidateProfilesPage({ active, status, initialSource = "lifecycle" }: { active: boolean; status?: SmartCampusStatus | null; initialSource?: "review" | "lifecycle" }) {
  const reportCache = useRef<FaceGalleryReviewPayload | null>(null);
  const fetchProfiles = useCallback(async () => {
    const cached = reportCache.current;
    const query = cached?.revision
      ? `?revision=${encodeURIComponent(cached.revision)}`
      : "";
    const report = await apiGet<FaceGalleryReviewPayload>(`/api/v1/face-gallery/review${query}`);
    if (report.error) throw new Error(report.error);
    if (report.unchanged && cached) {
      if (report.revision) cached.revision = report.revision;
      return cached;
    }
    reportCache.current = report;
    return report;
  }, []);
  const { data: report, error, retry: refresh } = useRemoteQuery("profiles", fetchProfiles, {
    active, intervalMs: 10000, cacheSize: 1,
  });
  const [message, setMessage] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedSource, setSelectedSource] = useState<"lifecycle" | "review" | null>(null);
  const [snapshot, setSnapshot] = useState<FaceGalleryReviewPayload | null>(null);
  const [combineId, setCombineId] = useState("");
  const [lastSeparation, setLastSeparation] = useState<[string, string] | null>(null);
  const [excluded, setExcluded] = useState<string[]>([]);
  const [name, setName] = useState("");
  const [working, setWorking] = useState(false);
  const [page, setPage] = useState(0);
  const [showExcluded, setShowExcluded] = useState(false);
  const [profileSource, setProfileSource] = useState<"lifecycle" | "review">(initialSource);
  const [lifecycleFilter, setLifecycleFilter] = useState<"all" | "locked" | "provisional">("all");

  const lifecycle = record(report?.lifecycle);
  const lifecycleHalfProfiles = number(lifecycle.half_profiles);
  const lifecycleLockedProfiles = number(lifecycle.locked_half_profiles);
  const lifecycleFullProfiles = number(lifecycle.full_profiles_loaded);
  const lifecyclePersisted = lifecycle.persisted === true;
  const usingLifecycle = lifecyclePersisted && profileSource === "lifecycle";
  const allProfiles = usingLifecycle ? (report?.lifecycle_profiles ?? []) : (report?.profiles ?? []);
  const lockedCount = usingLifecycle ? allProfiles.filter((profile) => profile.lifecycle_state === "locked").length : 0;
  const provisionalCount = usingLifecycle ? allProfiles.length - lockedCount : 0;
  const excludedProfiles = usingLifecycle ? 0 : allProfiles.filter((profile) => !profile.current_crop_contract || !profile.usable_capture_count).length;
  const profiles = usingLifecycle
    ? allProfiles.filter((profile) => {
      if (lifecycleFilter === "locked") return profile.lifecycle_state === "locked";
      if (lifecycleFilter === "provisional") return profile.lifecycle_state !== "locked";
      return true;
    })
    : allProfiles.filter((profile) => showExcluded || (profile.current_crop_contract && profile.usable_capture_count > 0));
  const encounters = report?.encounters ?? [];
  const captures = useMemo(() => new Map([...encounters, ...(snapshot?.encounters ?? [])].flatMap((encounter) =>
    (encounter.captures ?? []).map((capture) => [text(capture.capture_id), capture] as const),
  )), [report, snapshot]);
  const selected = snapshot?.profiles?.find((profile) => profile.profile_id === selectedId);
  const selectedFromLifecycle = selectedSource === "lifecycle";
  const members = snapshot?.encounters ?? [];
  const included = selectedFromLifecycle ? members : members.filter((encounter) => !excluded.includes(text(encounter.encounter_id)));
  const sourceIds = included.flatMap((encounter) => (encounter.captures ?? []).filter((capture) => capture.eligible === true).map((capture) => text(capture.capture_id)));
  const distinctSources = new Set(included.flatMap((encounter) =>
    (encounter.captures ?? []).filter((capture) => capture.eligible === true).map((capture) => text(capture.face_sha256, text(capture.capture_id))),
  )).size;
  const lastPage = Math.max(0, Math.ceil(profiles.length / 24) - 1);
  const currentPage = Math.min(page, lastPage);
  const capacity = number(record(record(status?.health).face_gallery).max_captures);

  function switchProfileSource(source: "lifecycle" | "review") {
    setProfileSource(source);
    setLifecycleFilter("all");
    setSelectedId(null);
    setSelectedSource(null);
    setSnapshot(null);
    setCombineId("");
    setExcluded([]);
    setName("");
    setPage(0);
    setShowExcluded(false);
  }

  function select(profileId: string) {
    const profile = profiles.find((item) => item.profile_id === profileId);
    if (!profile) return;
    const byEncounter = new Map(encounters.map((encounter) => [text(encounter.encounter_id), encounter]));
    const profileEncounters = profile.encounter_ids
      .map((encounterId) => byEncounter.get(encounterId))
      .filter((encounter) => encounter !== undefined);
    setSelectedId(profileId);
    setSelectedSource(usingLifecycle ? "lifecycle" : "review");
    setSnapshot({ profiles: [profile], encounters: profileEncounters });
    setCombineId("");
    setExcluded([]);
    setName("");
    setMessage(null);
  }

  async function nameProfile(event: React.FormEvent) {
    event.preventDefault();
    if (!selected || !selected.current_crop_contract || !name.trim() || distinctSources < 2) return;
    setWorking(true);
    setMessage(null);
    try {
      const params: Record<string, unknown> = {
        encounter_id: selectedFromLifecycle ? selected.encounter_id : text(included[0]?.encounter_id),
        label: name.trim(),
        confirmed_encounter_ids: included.map((encounter) => text(encounter.encounter_id)),
        capture_ids: sourceIds,
      };
      if (selectedFromLifecycle) params.lifecycle_profile_id = selected.profile_id;
      const result = await sendControl("face_gallery.promote", params);
      if (result.ok === false) throw new Error(text(result.error, "Enrollment failed"));
      setMessage(result.already_enrolled ? `Confirmed sightings for ${name.trim()}.` : `Enrolled as ${name.trim()}.`);
      setSelectedId(null);
      setSelectedSource(null);
      setSnapshot(null);
      setName("");
      refresh();
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  async function separate(encounterId: string) {
    if (!selected) return;
    setWorking(true);
    try {
      await setFaceGalleryReviewAction("separate", selected.encounter_id, encounterId);
      setLastSeparation([selected.encounter_id, encounterId]);
      setSelectedId(null);
      setSelectedSource(null);
      setSnapshot(null);
      setExcluded([]);
      refresh();
      setMessage("Kept these encounters separate.");
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  async function remove(encounterId: string) {
    if (!window.confirm("Permanently delete this encounter’s saved faces?")) return;
    setWorking(true);
    try {
      await setFaceGalleryReviewAction("delete", encounterId);
      setSelectedId(null);
      setSelectedSource(null);
      setSnapshot(null);
      refresh();
      setMessage("Encounter evidence deleted.");
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  async function removeLifecycleProfile() {
    if (!selected || !selectedFromLifecycle || !selected.encounter_ids.length) return;
    if (!window.confirm(`Permanently delete all saved faces for ${selected.display_name}?`)) return;
    setWorking(true);
    try {
      await setFaceGalleryReviewAction("delete", selected.encounter_id, undefined, selected.encounter_ids);
      setSelectedId(null);
      setSelectedSource(null);
      setSnapshot(null);
      refresh();
      setMessage("Automatic profile evidence deleted.");
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  async function correctGroup(action: "link" | "allow_link") {
    const other = profiles.find((profile) => profile.profile_id === combineId);
    const pair = action === "allow_link" ? lastSeparation : selected && other ? [selected.encounter_id, other.encounter_id] : null;
    if (!pair) return;
    setWorking(true);
    try {
      if (action === "link" && selected && other) {
        await setFaceGalleryReviewAction(action, pair[0], pair[1], [...selected.encounter_ids, ...other.encounter_ids]);
      } else {
        await setFaceGalleryReviewAction(action, pair[0], pair[1]);
      }
      setSelectedId(null);
      setSelectedSource(null);
      setSnapshot(null);
      setLastSeparation(null);
      refresh();
      setMessage(action === "link" ? "Confirmed these profiles belong to the same person." : "Cleared the different-person constraint.");
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  return <div className="page candidate-profiles-page">
    <header className="candidate-profiles-heading">
      <div><h2>Profiles</h2><p>{usingLifecycle ? "Automatic anonymous identities collected across visits. Inspect the exact source faces before adding a name." : "Operator review groups for correcting or naming collected face evidence."}</p></div>
      <span>{profiles.length} profile{profiles.length === 1 ? "" : "s"}</span>
    </header>
    {error && <div className="row row--note is-warn" role="alert"><span>{error}</span></div>}
    {message && <div className="row row--note" role="status"><span>{message}</span></div>}
    {report?.lifecycle && <div className="row row--note" role="status"><span>
      Automatic lifecycle {lifecyclePersisted ? "state" : "preview"}: {lifecycleHalfProfiles} half profile{lifecycleHalfProfiles === 1 ? "" : "s"}, {lifecycleLockedProfiles} locked, {lifecycleFullProfiles} full enrollment{lifecycleFullProfiles === 1 ? "" : "s"} competing. {lifecyclePersisted ? "Persisted automatic profiles can be named from their exact source evidence; " : "Not yet persisted; automatic profiles are read-only; "}review groups remain operator-controlled and do not route identities.
    </span></div>}
    <div className="candidate-profile-tools">
    {lifecyclePersisted && <>
      <button className={usingLifecycle ? "btn" : "btn btn--ghost"} disabled={working} onClick={() => switchProfileSource("lifecycle")}>Automatic profiles</button>
      <button className={!usingLifecycle ? "btn" : "btn btn--ghost"} disabled={working} onClick={() => switchProfileSource("review")}>Review groups</button>
    </>}
    {usingLifecycle && <>
      <button className={lifecycleFilter === "all" ? "btn btn--sm" : "btn btn--ghost btn--sm"} disabled={working} onClick={() => { setLifecycleFilter("all"); setPage(0); }}>All ({allProfiles.length})</button>
      <button className={lifecycleFilter === "locked" ? "btn btn--sm" : "btn btn--ghost btn--sm"} disabled={working} onClick={() => { setLifecycleFilter("locked"); setPage(0); }}>Locked ({lockedCount})</button>
      <button className={lifecycleFilter === "provisional" ? "btn btn--sm" : "btn btn--ghost btn--sm"} disabled={working} onClick={() => { setLifecycleFilter("provisional"); setPage(0); }}>Provisional ({provisionalCount})</button>
    </>}
    {!usingLifecycle && excludedProfiles > 0 && <button className="btn btn--ghost" onClick={() => setShowExcluded((value) => !value)}>
      {showExcluded ? "Hide excluded profiles" : `Show excluded profiles (${excludedProfiles})`}
    </button>}
    {!usingLifecycle && lastSeparation && <button className="btn btn--ghost" disabled={working} onClick={() => void correctGroup("allow_link")}>Clear last separation</button>}
    </div>
    {capacity > 0 && number(report?.review_store?.captures) >= capacity &&
      <div className="row row--note is-warn" role="status"><span>Capture storage is full. Name or delete reviewed profiles to make room.</span></div>}
    <div className="candidate-profile-workspace">
      <section aria-label="Profile list" className="candidate-profile-browser card">
        <header className="card-h"><b>{usingLifecycle ? "Automatic profiles" : "Review groups"}</b><span className="card-m">{profiles.length} reviewable</span></header>
        <div className="candidate-profile-grid">
          {profiles.slice(currentPage * 24, currentPage * 24 + 24).map((profile) => {
            const cover = captures.get(profile.selected_capture_ids[0]);
            return <button type="button" className="candidate-profile-card" key={profile.profile_id}
              aria-pressed={selectedId === profile.profile_id} onClick={() => select(profile.profile_id)}>
              {cover && <FaceImage capture={cover} />}
              <strong>{profile.display_name}</strong>
              <span>{usingLifecycle && profile.lifecycle_state ? lifecycleStateLabel(profile.lifecycle_state) : !profile.current_crop_contract ? "Needs new capture" : !profile.usable_capture_count ? "Needs clearer faces" : profile.coverage_complete ? "View set filled" : profile.ready_to_review ? "Ready for review" : "Collecting"}</span>
              <span>{profile.encounter_ids.length} capture set{profile.encounter_ids.length === 1 ? "" : "s"}</span>
            </button>;
          })}
        </div>
        {!profiles.length && <div className="empty-detail"><h3>Waiting for clear faces</h3><p>Usable faces will appear here as the cameras observe normal visits.</p></div>}
        {lastPage > 0 && <div className="candidate-profile-pagination">
          <button disabled={currentPage === 0} onClick={() => setPage(currentPage - 1)}>Previous</button>
          <span>{currentPage + 1} / {lastPage + 1}</span>
          <button disabled={currentPage === lastPage} onClick={() => setPage(currentPage + 1)}>Next</button>
        </div>}
      </section>
      <section className="candidate-profile-detail card" aria-label="Selected unnamed profile">
        {selected ? <>
          <header className="candidate-profile-detail-head card-h"><div><h2>{selected.display_name}</h2><p>First saved {seenAt(selected.created_at)} · Last saved {seenAt(selected.last_seen_at)}</p></div><div><span className="card-m">{members.length} set{members.length === 1 ? "" : "s"}</span>{selectedFromLifecycle && <button type="button" className="btn btn--ghost btn--sm" disabled={working} onClick={() => void removeLifecycleProfile()}>Delete profile</button>}</div></header>
          {selectedFromLifecycle ? <p className="candidate-profile-notice">This is the persisted automatic half identity. Naming binds a label to this exact source snapshot; it does not increase biometric confidence.</p> : selected.suggested_group && <p className="candidate-profile-notice">These encounters are a suggested group. Confirm the included faces belong to one person before naming.</p>}
          {!selected.current_crop_contract && <p className="candidate-profile-notice">These earlier images are incomplete. Fresh face captures are needed before enrollment.</p>}
          <div className="candidate-profile-slots" aria-label="Observed face views">
            {selected.slots.map((slot) => {
              const capture = slot.capture_id ? captures.get(slot.capture_id) : null;
              return <div key={slot.view} className="candidate-profile-slot">
                {capture ? <FaceImage capture={capture} /> : <div className="candidate-face unavailable">No usable capture</div>}
                <strong>{slot.label}</strong>
                <span>{slot.selection_score == null ? "Waiting for a clearer view" : `Selection rank ${Math.round(slot.selection_score * 100)}/100`}</span>
              </div>;
            })}
          </div>
          <p className="candidate-profile-note">Views are approximate. Only faces that pass capture quality checks can be enrolled. Rank orders those samples; it does not confirm identity.</p>
          <form className="candidate-profile-name" onSubmit={(event) => void nameProfile(event)}>
            <label htmlFor="candidate-profile-name">{selectedFromLifecycle ? "Name for this automatic half profile" : "Name for the included faces"}</label>
            <div><input className="field" id="candidate-profile-name" value={name} onChange={(event) => setName(event.target.value)} disabled={working} autoComplete="off" />
              <button className="btn" type="submit" disabled={working || !selected.current_crop_contract || !name.trim() || distinctSources < 2}>Name and enroll</button></div>
            {distinctSources < 2 && <span>Waiting for two distinct faces that pass quality checks.</span>}
          </form>
          <div className="candidate-profile-encounters" aria-label="Profile source encounters">
            {members.map((encounter) => {
              const encounterId = text(encounter.encounter_id);
              return <section key={encounterId} className="candidate-profile-encounter">
                <header>{selectedFromLifecycle ? <span>Included face set · {seenAt(encounter.created_at)}</span> : <>
                  <label><input type="checkbox" checked={!excluded.includes(encounterId)} disabled={working}
                    onChange={() => setExcluded((current) => current.includes(encounterId) ? current.filter((value) => value !== encounterId) : [...current, encounterId])} />
                    Include face set · {seenAt(encounter.created_at)}</label>
                  <div>{encounterId !== selected.encounter_id && <button className="btn btn--ghost btn--sm" disabled={working} onClick={() => void separate(encounterId)}>Separate person</button>}
                    <button className="btn btn--ghost btn--sm" disabled={working} onClick={() => void remove(encounterId)}>Delete</button></div>
                </>}</header>
                <div className="candidate-source-faces">{(encounter.captures ?? []).map((capture) => <figure key={capture.capture_id}>
                  <FaceImage capture={capture} />
                  <figcaption>{number(capture.native_face_side_px)} native px · {capture.eligible ? `rank ${Math.round(number(capture.selection_score) * 100)}` : "Excluded from enrollment"}
                    <span>{(capture.defects ?? []).join(" · ")}</span></figcaption>
                </figure>)}</div>
              </section>;
            })}
          </div>
          {!selectedFromLifecycle && <details className="candidate-profile-correction"><summary className="disclosure"><span className="label">Combine a duplicate profile</span><span className="muted">Advanced <i className="chev">›</i></span></summary>
            <label>Another profile of this person<Picker
              className="pick--field"
              value={combineId}
              disabled={working}
              ariaLabel="Another profile of this person"
              options={[
                { value: "", label: "Select a profile" },
                ...profiles
                  .filter((profile) => profile.profile_id !== selected.profile_id && profile.current_crop_contract)
                  .map((profile) => ({ value: profile.profile_id, label: profile.display_name })),
              ]}
              onChange={setCombineId}
            /></label>
            {combineId && (() => {
              const other = profiles.find((profile) => profile.profile_id === combineId);
              const sources = encounters.filter((encounter) => other?.encounter_ids.includes(text(encounter.encounter_id)))
                .flatMap((encounter) => encounter.captures ?? []);
              return <div><p>Check every face in both profiles before combining.</p>
                <div className="candidate-source-faces">{sources.map((capture) => <FaceImage key={capture.capture_id} capture={capture} />)}</div>
                <button className="btn" disabled={working || !selected.current_crop_contract} onClick={() => void correctGroup("link")}>Same person</button></div>;
            })()}
          </details>}
        </> : <div className="empty-detail"><h2>Select a profile</h2><p>Inspect its saved face images and capture quality before adding a name.</p></div>}
      </section>
    </div>
  </div>;
}
