import { useEffect, useMemo, useState } from "react";
import { apiGet, getFaceGalleryCaptureImage, sendControl, setFaceGalleryReviewAction } from "../api";
import { number, record, text } from "../lib/data";
import { startSerialPoll } from "../lib/serialPoll";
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

export function CandidateProfilesPage({ active, status }: { active: boolean; status?: SmartCampusStatus | null }) {
  const [report, setReport] = useState<FaceGalleryReviewPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<FaceGalleryReviewPayload | null>(null);
  const [combineId, setCombineId] = useState("");
  const [lastSeparation, setLastSeparation] = useState<[string, string] | null>(null);
  const [excluded, setExcluded] = useState<string[]>([]);
  const [name, setName] = useState("");
  const [working, setWorking] = useState(false);
  const [page, setPage] = useState(0);

  async function refresh() {
    const next = await apiGet<FaceGalleryReviewPayload>("/api/v1/face-gallery/review");
    if (next.error) throw new Error(next.error);
    setReport(next);
    setError(null);
  }
  useEffect(() => {
    if (!active) return;
    return startSerialPoll(async (isCurrent) => {
      try {
        const next = await apiGet<FaceGalleryReviewPayload>("/api/v1/face-gallery/review");
        if (!isCurrent()) return;
        if (next.error) throw new Error(next.error);
        setReport(next);
        setError(null);
      } catch (reason) {
        if (isCurrent()) setError(reason instanceof Error ? reason.message : String(reason));
      }
    }, 10000);
  }, [active]);

  const profiles = report?.profiles ?? [];
  const encounters = report?.encounters ?? [];
  const captures = useMemo(() => new Map([...encounters, ...(snapshot?.encounters ?? [])].flatMap((encounter) =>
    (encounter.captures ?? []).map((capture) => [text(capture.capture_id), capture] as const),
  )), [report, snapshot]);
  const selected = snapshot?.profiles?.find((profile) => profile.profile_id === selectedId);
  const members = snapshot?.encounters ?? [];
  const included = members.filter((encounter) => !excluded.includes(text(encounter.encounter_id)));
  const sourceIds = included.flatMap((encounter) => (encounter.captures ?? []).map((capture) => text(capture.capture_id)));
  const distinctSources = new Set(included.flatMap((encounter) =>
    (encounter.captures ?? []).map((capture) => text(capture.face_sha256, text(capture.capture_id))),
  )).size;
  const lastPage = Math.max(0, Math.ceil(profiles.length / 24) - 1);
  const currentPage = Math.min(page, lastPage);
  const capacity = number(record(record(status?.health).face_gallery).max_captures);

  function select(profileId: string) {
    const profile = profiles.find((item) => item.profile_id === profileId);
    if (!profile) return;
    setSelectedId(profileId);
    setSnapshot({ profiles: [profile], encounters: encounters.filter((encounter) => profile.encounter_ids.includes(text(encounter.encounter_id))) });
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
      const result = await sendControl("face_gallery.promote", {
        encounter_id: text(included[0]?.encounter_id),
        label: name.trim(),
        confirmed_encounter_ids: included.map((encounter) => text(encounter.encounter_id)),
        capture_ids: sourceIds,
      });
      if (result.ok === false) throw new Error(text(result.error, "Enrollment failed"));
      setMessage(`Enrolled as ${name.trim()}.`);
      setSelectedId(null);
      setSnapshot(null);
      setName("");
      await refresh();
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
      setSnapshot(null);
      setExcluded([]);
      await refresh();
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
      setSnapshot(null);
      await refresh();
      setMessage("Encounter evidence deleted.");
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
      setSnapshot(null);
      setLastSeparation(null);
      await refresh();
      setMessage(action === "link" ? "Confirmed these profiles belong to the same person." : "Cleared the different-person constraint.");
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  return <div className="page candidate-profiles-page">
    <header className="candidate-profiles-heading">
      <div><h2>Unnamed profiles</h2><p>Faces collected during normal visits, including people already enrolled. Review a profile before adding a name.</p></div>
      <span>{profiles.length} profile{profiles.length === 1 ? "" : "s"}</span>
    </header>
    {error && <div className="inline-message" role="alert">{error}</div>}
    {message && <div className="inline-message" role="status">{message}</div>}
    {lastSeparation && <button className="secondary-button" disabled={working} onClick={() => void correctGroup("allow_link")}>Clear last separation</button>}
    {capacity > 0 && number(report?.review_store?.captures) >= capacity &&
      <div className="inline-message" role="status">Capture storage is full. Name or delete reviewed profiles to make room.</div>}
    <div className="candidate-profile-workspace">
      <section aria-label="Unnamed profile list" className="candidate-profile-browser">
        <div className="candidate-profile-grid">
          {profiles.slice(currentPage * 24, currentPage * 24 + 24).map((profile) => {
            const cover = captures.get(profile.selected_capture_ids[0]);
            return <button type="button" className="candidate-profile-card" key={profile.profile_id}
              aria-pressed={selectedId === profile.profile_id} onClick={() => select(profile.profile_id)}>
              {cover && <FaceImage capture={cover} />}
              <strong>{profile.display_name}</strong>
              <span>{!profile.current_crop_contract ? "Needs new capture" : profile.coverage_complete ? "View set filled" : profile.ready_to_review ? "Ready for review" : "Collecting"}</span>
              <span>{profile.encounter_ids.length} capture set{profile.encounter_ids.length === 1 ? "" : "s"}</span>
            </button>;
          })}
        </div>
        {!profiles.length && <div className="empty-detail"><h3>No profiles yet</h3><p>Clear faces will appear here as the cameras observe normal visits.</p></div>}
        {lastPage > 0 && <div className="candidate-profile-pagination">
          <button disabled={currentPage === 0} onClick={() => setPage(currentPage - 1)}>Previous</button>
          <span>{currentPage + 1} / {lastPage + 1}</span>
          <button disabled={currentPage === lastPage} onClick={() => setPage(currentPage + 1)}>Next</button>
        </div>}
      </section>
      <section className="candidate-profile-detail" aria-label="Selected unnamed profile">
        {selected ? <>
          <header><h2>{selected.display_name}</h2><p>First saved {seenAt(selected.created_at)} · Last saved {seenAt(selected.last_seen_at)}</p></header>
          {selected.suggested_group && <p className="candidate-profile-notice">These encounters are a suggested group. Confirm the included faces belong to one person before naming.</p>}
          {!selected.current_crop_contract && <p className="candidate-profile-notice">These earlier images are incomplete. Fresh face captures are needed before enrollment.</p>}
          <div className="candidate-profile-slots" aria-label="Observed face views">
            {selected.slots.map((slot) => {
              const capture = slot.capture_id ? captures.get(slot.capture_id) : null;
              return <div key={slot.view} className="candidate-profile-slot">
                {capture ? <FaceImage capture={capture} /> : <div className="candidate-face unavailable">Not captured</div>}
                <strong>{slot.label}</strong>
                <span>{slot.selection_score == null ? "Missing" : `Image quality ${Math.round(slot.selection_score * 100)}/100`}</span>
              </div>;
            })}
          </div>
          <p className="candidate-profile-note">Views are approximate. Higher image-quality scores favor clearer samples; they do not confirm who a person is.</p>
          <form className="candidate-profile-name" onSubmit={(event) => void nameProfile(event)}>
            <label htmlFor="candidate-profile-name">Name for the included faces</label>
            <div><input id="candidate-profile-name" value={name} onChange={(event) => setName(event.target.value)} disabled={working} autoComplete="off" />
              <button className="primary-button" type="submit" disabled={working || !selected.current_crop_contract || !name.trim() || distinctSources < 2}>Name and enroll</button></div>
            {distinctSources < 2 && <span>Waiting for a second distinct source face.</span>}
          </form>
          <div className="candidate-profile-encounters" aria-label="Profile source encounters">
            {members.map((encounter) => {
              const encounterId = text(encounter.encounter_id);
              return <section key={encounterId} className="candidate-profile-encounter">
                <header><label><input type="checkbox" checked={!excluded.includes(encounterId)} disabled={working}
                  onChange={() => setExcluded((current) => current.includes(encounterId) ? current.filter((value) => value !== encounterId) : [...current, encounterId])} />
                  Include face set · {seenAt(encounter.created_at)}</label>
                  <div>{encounterId !== selected.encounter_id && <button disabled={working} onClick={() => void separate(encounterId)}>Separate person</button>}
                    <button disabled={working} onClick={() => void remove(encounterId)}>Delete</button></div>
                </header>
                <div className="candidate-source-faces">{(encounter.captures ?? []).map((capture) => <figure key={capture.capture_id}>
                  <FaceImage capture={capture} />
                  <figcaption>{number(capture.native_face_side_px)} native px · score {Math.round(number(capture.selection_score) * 100)}
                    <span>{(capture.defects ?? []).join(" · ")}</span></figcaption>
                </figure>)}</div>
              </section>;
            })}
          </div>
          <details className="candidate-profile-correction"><summary>Combine a duplicate profile</summary>
            <label>Another profile of this person<select value={combineId} disabled={working} onChange={(event) => setCombineId(event.target.value)}>
              <option value="">Select a profile</option>
              {profiles.filter((profile) => profile.profile_id !== selected.profile_id && profile.current_crop_contract).map((profile) => <option key={profile.profile_id} value={profile.profile_id}>{profile.display_name}</option>)}
            </select></label>
            {combineId && (() => {
              const other = profiles.find((profile) => profile.profile_id === combineId);
              const sources = encounters.filter((encounter) => other?.encounter_ids.includes(text(encounter.encounter_id)))
                .flatMap((encounter) => encounter.captures ?? []);
              return <div><p>Check every face in both profiles before combining.</p>
                <div className="candidate-source-faces">{sources.map((capture) => <FaceImage key={capture.capture_id} capture={capture} />)}</div>
                <button disabled={working || !selected.current_crop_contract} onClick={() => void correctGroup("link")}>Same person</button></div>;
            })()}
          </details>
        </> : <div className="empty-detail"><h2>Select a profile</h2><p>Inspect its saved face images and capture quality before adding a name.</p></div>}
      </section>
    </div>
  </div>;
}
