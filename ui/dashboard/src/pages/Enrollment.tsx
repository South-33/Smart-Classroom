import { useEffect, useMemo, useRef, useState } from "react";
import {
  apiGet,
  getFaceGalleryCaptureImage,
  sendControl,
  setFaceGalleryReviewAction,
  type FaceGalleryReviewAction,
} from "../api";
import { Switch } from "../components/Controls";
import { number, record, text } from "../lib/data";
import { IDENTITY_ROLES, identityRoleLabels, type IdentityRole } from "../lib/identityRoles";
import { startSerialPoll } from "../lib/serialPoll";
import type {
  FaceGalleryCapture,
  FaceGalleryReviewPayload,
  SmartCampusStatus,
  UnknownRecord,
} from "../types";

interface IdentityRow {
  label: string;
  enabled: boolean;
  roles: IdentityRole[];
}

function identityRoles(value: unknown, legacyRole?: unknown): IdentityRole[] {
  const raw = Array.isArray(value) ? value : legacyRole ? [legacyRole] : [];
  return IDENTITY_ROLES.filter((role) => raw.includes(role));
}

function sameRoles(a: IdentityRole[], b: IdentityRole[]): boolean {
  return a.length === b.length && a.every((role, index) => role === b[index]);
}

function identitiesFrom(status: SmartCampusStatus | null): IdentityRow[] {
  const enrollment = record(status?.enrollment);
  if (Array.isArray(enrollment.identity_states)) {
    return enrollment.identity_states
      .map((item) => record(item))
      .map((item) => ({ label: text(item.label).trim(), enabled: item.enabled !== false, roles: identityRoles(item.roles, item.role) }))
      .filter((item) => item.label);
  }
  return (Array.isArray(enrollment.identities) ? enrollment.identities : [])
    .map((item) => ({ label: text(item).trim(), enabled: true, roles: [] }))
    .filter((item) => item.label);
}

function GalleryCaptureImage({ capture }: { capture: FaceGalleryCapture }) {
  const captureId = text(capture.capture_id).trim();
  const [source, setSource] = useState("");
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    setSource("");
    setFailed(false);
    if (!captureId) return () => { active = false; };
    void getFaceGalleryCaptureImage(captureId)
      .then((value) => { if (active) setSource(value); })
      .catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [captureId]);

  if (failed) return <div className="candidate-face unavailable">Image unavailable</div>;
  if (!source) return <div className="candidate-face loading">Loading face...</div>;
  return <img className="candidate-face" src={source} alt="Saved candidate face" />;
}

export function EnrollmentPage({
  status,
  pageActive,
}: {
  status: SmartCampusStatus | null;
  pageActive: boolean;
}) {
  const serverRows = useMemo(() => identitiesFrom(status), [status]);
  const [rows, setRows] = useState<IdentityRow[]>(serverRows);
  const [selected, setSelected] = useState<string | null>(null);
  const [filter, setFilter] = useState<"all" | "active" | "inactive">("all");
  const [search, setSearch] = useState("");
  const [nameDraft, setNameDraft] = useState("");
  const [recoveryId, setRecoveryId] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [working, setWorking] = useState(false);
  const [galleryReview, setGalleryReview] = useState<FaceGalleryReviewPayload | null>(null);
  const [galleryError, setGalleryError] = useState<string | null>(null);
  const [gallerySelection, setGallerySelection] = useState<string[]>([]);
  const [galleryLabelDraft, setGalleryLabelDraft] = useState("");
  const [galleryWorking, setGalleryWorking] = useState(false);
  const [galleryMessage, setGalleryMessage] = useState<string | null>(null);
  const pendingIdentityState = useRef(new Map<string, boolean>());
  const pendingIdentityRoles = useRef(new Map<string, IdentityRole[]>());

  useEffect(() => {
    setRows((current) => serverRows.map((serverRow) => {
      const expected = pendingIdentityState.current.get(serverRow.label);
      const expectedRoles = pendingIdentityRoles.current.get(serverRow.label);
      if (expected != null && serverRow.enabled === expected) {
        pendingIdentityState.current.delete(serverRow.label);
      }
      if (expectedRoles != null && sameRoles(serverRow.roles, expectedRoles)) pendingIdentityRoles.current.delete(serverRow.label);
      const local = current.find((row) => row.label === serverRow.label);
      return {
        ...serverRow,
        enabled: expected == null || serverRow.enabled === expected ? serverRow.enabled : local?.enabled ?? expected,
        roles: expectedRoles == null || sameRoles(serverRow.roles, expectedRoles) ? serverRow.roles : local?.roles ?? expectedRoles,
      };
    }));
    if (selected && !serverRows.some((row) => row.label === selected)) setSelected(null);
  }, [selected, serverRows]);

  useEffect(() => {
    setNameDraft(selected ?? "");
  }, [selected]);

  async function refreshGalleryReview() {
    const next = await apiGet<FaceGalleryReviewPayload>("/api/v1/face-gallery/review");
    setGalleryReview(next);
    setGalleryError(null);
    setGallerySelection((current) => current.filter((encounterId) => (
      next.encounters?.some((encounter) => encounter.encounter_id === encounterId)
    )));
  }

  useEffect(() => {
    if (!pageActive) return;
    const stop = startSerialPoll(async (isCurrent) => {
      try {
        const next = await apiGet<FaceGalleryReviewPayload>("/api/v1/face-gallery/review");
        if (!isCurrent()) return;
        setGalleryReview(next);
        setGalleryError(null);
        setGallerySelection((current) => current.filter((encounterId) => (
          next.encounters?.some((encounter) => encounter.encounter_id === encounterId)
        )));
      } catch (reason) {
        if (!isCurrent()) return;
        setGalleryError(reason instanceof Error ? reason.message : String(reason));
      }
    }, 30000);
    return stop;
  }, [pageActive]);

  const enrollment = record(status?.enrollment);
  const count = number(enrollment.identity_count, rows.length);
  const active = rows.filter((row) => row.enabled).length;
  const inactive = Math.max(0, count - active);

  const visible = rows
    .filter((row) => {
      if (filter === "active") return row.enabled;
      if (filter === "inactive") return !row.enabled;
      return true;
    })
    .filter((row) => row.label.toLowerCase().includes(search.toLowerCase()));

  const selectedRow = rows.find((row) => row.label === selected) ?? null;
  const allProvisionalEncounters = Array.isArray(galleryReview?.encounters)
    ? galleryReview.encounters
    : [];
  const focusedEncounter = gallerySelection.length
    ? allProvisionalEncounters.find((item) => item.encounter_id === gallerySelection[0])
    : null;
  const focusedIds = new Set([
    ...gallerySelection,
    ...(focusedEncounter?.candidate_encounter_ids ?? []),
  ]);
  const provisionalEncounters = focusedIds.size
    ? [
        ...allProvisionalEncounters.filter((item) => focusedIds.has(text(item.encounter_id))),
        ...allProvisionalEncounters.filter((item) => !focusedIds.has(text(item.encounter_id))),
      ].slice(0, 12)
    : allProvisionalEncounters.slice(0, 12);
  const promotionReady = (
    gallerySelection.length === 1
    && number(focusedEncounter?.profile_size, 0) >= 2
    && Boolean(galleryLabelDraft.trim())
  );

  function toggleGallerySelection(encounterId: string) {
    setGallerySelection((current) => {
      if (current.includes(encounterId)) return current.filter((value) => value !== encounterId);
      if (current.length >= 2) return [current[1], encounterId];
      return [...current, encounterId];
    });
  }

  async function runGalleryAction(action: FaceGalleryReviewAction) {
    const [first, second] = gallerySelection;
    const pairAction = action === "link" || action === "cannot_link" || action === "allow_link";
    if (!first || (pairAction && !second)) return;
    if (action === "delete" && !window.confirm(
      "Delete this provisional biometric evidence? The current encounter will be tombstoned so it cannot silently recreate itself.",
    )) return;
    setGalleryWorking(true);
    setGalleryMessage(null);
    try {
      await setFaceGalleryReviewAction(action, first, pairAction ? second : undefined);
      setGallerySelection([]);
      await refreshGalleryReview();
      const message: Record<FaceGalleryReviewAction, string> = {
        link: "Marked same person. The two reviewed profiles are now linked.",
        split: "Encounter split back into its own provisional profile.",
        cannot_link: "Marked different people. This pair will stay separate.",
        allow_link: "Different-person constraint cleared.",
        delete: "Provisional evidence deleted and tombstoned.",
      };
      setGalleryMessage(message[action]);
    } catch (reason) {
      setGalleryMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setGalleryWorking(false);
    }
  }

  async function promoteGalleryProfile() {
    const encounterId = gallerySelection.length === 1 ? gallerySelection[0] : "";
    const label = galleryLabelDraft.trim();
    if (!encounterId || !label) return;
    setGalleryWorking(true);
    setGalleryMessage(null);
    try {
      const result = await sendControl("face_gallery.promote", {
        encounter_id: encounterId,
        label,
      });
      if (result.ok === false) throw new Error(text(result.error) || "Candidate promotion failed");
      setGallerySelection([]);
      setGalleryLabelDraft("");
      await refreshGalleryReview();
      setGalleryMessage(`Promoted reviewed candidate to enrollment as ${label}.`);
    } catch (reason) {
      setGalleryMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setGalleryWorking(false);
    }
  }

  async function toggleIdentity(label: string, enabled: boolean) {
    pendingIdentityState.current.set(label, enabled);
    setRows((current) => current.map((row) => row.label === label ? { ...row, enabled } : row));
    setWorking(true);
    try {
      await sendControl("identity.set_enabled", { label, enabled });
    } catch (reason) {
      pendingIdentityState.current.delete(label);
      setRows((current) => current.map((row) => row.label === label ? { ...row, enabled: !enabled } : row));
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  async function setRoles(label: string, roles: IdentityRole[]) {
    const previous = rows.find((row) => row.label === label)?.roles ?? [];
    pendingIdentityRoles.current.set(label, roles);
    setRows((current) => current.map((row) => row.label === label ? { ...row, roles } : row));
    setWorking(true);
    try {
      await sendControl("identity.set_roles", { label, roles });
    } catch (reason) {
      pendingIdentityRoles.current.delete(label);
      setRows((current) => current.map((row) => row.label === label ? { ...row, roles: previous } : row));
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  function toggleRole(label: string, role: IdentityRole) {
    const current = rows.find((row) => row.label === label)?.roles ?? [];
    const next = current.includes(role)
      ? current.filter((value) => value !== role)
      : IDENTITY_ROLES.filter((value) => value === role || current.includes(value));
    void setRoles(label, next);
  }

  async function rename() {
    if (!selected || !nameDraft.trim() || nameDraft.trim() === selected) return;
    setWorking(true);
    try {
      const next = nameDraft.trim();
      await sendControl("identity.rename", { old_label: selected, new_label: next });
      setRows((current) => current.map((row) => row.label === selected ? { ...row, label: next } : row));
      setSelected(next);
      setMessage(`Renamed ${selected} to ${next}.`);
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  async function remove() {
    if (!selected) return;
    if (!window.confirm(`Delete ${selected} from enrollment? This removes the person completely.`)) return;
    setWorking(true);
    try {
      await sendControl("identity.delete", { label: selected });
      setRows((current) => current.filter((row) => row.label !== selected));
      setMessage(`${selected} deleted.`);
      setSelected(null);
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  async function retry() {
    if (!recoveryId.trim()) return;
    setWorking(true);
    try {
      const result = await sendControl<UnknownRecord>("enrollment.retry", { session_id: recoveryId.trim() });
      setMessage(result.queued === false ? text(result.reason, "Enrollment retry was not queued.") : "Enrollment retry queued on the Jetson.");
      if (result.queued !== false) setRecoveryId("");
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  return (
    <div className="page enrollment-page compact-page">


      {message && <div className="inline-message" role="status">{message}<button onClick={() => setMessage(null)} aria-label="Dismiss">x</button></div>}

      <div className="enrollment-workspace">
        <aside className="enrollment-browser">
          <div className="enrollment-tools">
            <input
              type="search"
              placeholder="Search enrolled people..."
              aria-label="Search enrolled people"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
            <div className="segmented">
              <button className={filter === "all" ? "active" : ""} onClick={() => setFilter("all")}>All ({count})</button>
              <button className={filter === "active" ? "active" : ""} onClick={() => setFilter("active")}>Active ({active})</button>
              <button className={filter === "inactive" ? "active" : ""} onClick={() => setFilter("inactive")}>Inactive ({inactive})</button>
            </div>
          </div>
          <div className="identity-list">
            {visible.map((row) => (
              <div
                key={row.label}
                className={`identity-row-item ${selected === row.label ? "selected" : ""}`}
                onClick={() => setSelected(row.label)}
                role="button"
                tabIndex={0}
                onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") setSelected(row.label); }}
              >
                <span className="identity-name">{row.label}<small>{row.roles.length ? row.roles.map((role) => identityRoleLabels[role]).join(" · ") : "Unassigned"}</small></span>
                <div className="identity-switch-wrap" onClick={(event) => event.stopPropagation()}>
                  <Switch
                    checked={row.enabled}
                    onChange={(enabled) => void toggleIdentity(row.label, enabled)}
                    disabled={working}
                    ariaLabel={`${row.label} active`}
                  />
                </div>
              </div>
            ))}
            {!visible.length && <div className="empty-state">No matching enrolled people.</div>}
          </div>
        </aside>

        <main className="enrollment-detail">
          {selectedRow ? (
            <>
              <h2>{selectedRow.label}</h2>
              <div className="identity-setting-row">
                <div><strong>Status</strong></div>
                <Switch
                  checked={selectedRow.enabled}
                  onChange={(enabled) => void toggleIdentity(selectedRow.label, enabled)}
                  disabled={working}
                  label={selectedRow.enabled ? "Active" : "Inactive"}
                />
              </div>

              <div className="identity-setting-row identity-roles-setting">
                <div><strong>Roles</strong><small>Student counts in attendance. Access roles can be combined.</small></div>
                <div className="identity-role-pills" aria-label="Identity roles">
                  {IDENTITY_ROLES.map((role) => (
                    <button
                      type="button"
                      key={role}
                      disabled={working}
                      className={selectedRow.roles.includes(role) ? "selected" : ""}
                      aria-pressed={selectedRow.roles.includes(role)}
                      onClick={() => toggleRole(selectedRow.label, role)}
                    >
                      {identityRoleLabels[role]}
                    </button>
                  ))}
                </div>
              </div>

              <div className="compact-section-title">Rename</div>
              <form
                className="rename-row"
                onSubmit={(event) => {
                  event.preventDefault();
                  void rename();
                }}
              >
                <input
                  value={nameDraft}
                  onChange={(event) => setNameDraft(event.target.value)}
                  placeholder="Enter new name"
                />
                <button
                  type="submit"
                  className="secondary-button"
                  disabled={working || !nameDraft.trim() || nameDraft.trim() === selectedRow.label}
                >
                  Rename
                </button>
              </form>

              <div className="danger-zone">
                <div><strong>Delete Person</strong></div>
                <button className="danger-text-button" onClick={() => void remove()} disabled={working}>Delete</button>
              </div>
            </>
          ) : (
            <div className="empty-detail">
              <h2>Select a person</h2>
              <p>Click on any person from the list to rename or delete their enrollment.</p>
            </div>
          )}
        </main>
      </div>

      <section className="provisional-review" aria-label="Provisional face review">
        <header className="provisional-review-head">
          <div>
            <strong>Candidate face review</strong>
            <span>These are the exact aligned faces used for AdaFace. Similarity only decides what to show next.</span>
          </div>
          <span className="provisional-review-mode">Review only</span>
        </header>
        {galleryMessage ? <div className="provisional-review-message">{galleryMessage}</div> : null}
        <div className="provisional-review-toolbar" aria-label="Provisional review actions">
          <span>{gallerySelection.length ? `${gallerySelection.length} selected` : "Select up to two reviewed encounters"}</span>
          <div>
            <button type="button" disabled={galleryWorking || gallerySelection.length !== 1} onClick={() => void runGalleryAction("split")}>Split profile</button>
            <button type="button" disabled={galleryWorking || gallerySelection.length !== 2} onClick={() => void runGalleryAction("link")}>Same person</button>
            <button type="button" disabled={galleryWorking || gallerySelection.length !== 2} onClick={() => void runGalleryAction("cannot_link")}>Different people</button>
            <button type="button" disabled={galleryWorking || gallerySelection.length !== 2} onClick={() => void runGalleryAction("allow_link")}>Clear different</button>
            <button
              type="button"
              disabled={galleryWorking || gallerySelection.length === 0}
              onClick={() => {
                setGallerySelection([]);
                setGalleryMessage("Left indeterminate. No identity relationship was recorded.");
              }}
            >
              Indeterminate
            </button>
            <button type="button" className="danger-text-button" disabled={galleryWorking || gallerySelection.length !== 1} onClick={() => void runGalleryAction("delete")}>Delete evidence</button>
          </div>
        </div>
        <div className="provisional-review-promote">
          <input
            value={galleryLabelDraft}
            onChange={(event) => setGalleryLabelDraft(event.target.value)}
            placeholder="Name for reviewed linked profile"
            disabled={galleryWorking}
          />
          <button
            type="button"
            className="primary-button"
            disabled={galleryWorking || !promotionReady}
            onClick={() => void promoteGalleryProfile()}
          >
            Promote to enrollment
          </button>
          <span>
            Promotion requires one selected profile with at least two encounters explicitly marked Same person.
          </span>
        </div>
        {galleryError ? (
          <div className="provisional-review-empty"><strong>Review feed unavailable</strong><span>{galleryError}</span></div>
        ) : provisionalEncounters.length ? (
          <div className="provisional-review-list">
            {provisionalEncounters.map((encounter) => {
              const encounterId = text(encounter.encounter_id).trim();
              const selectedForReview = gallerySelection.includes(encounterId);
              const profileId = text(encounter.profile_id).trim();
              const profileSize = number(encounter.profile_size, 0);
              const cannotLinkCount = number(encounter.cannot_link_count, 0);
              const captures = Array.isArray(encounter.captures) ? encounter.captures : [];
              const rankedCandidate = Boolean(
                focusedEncounter
                && focusedEncounter.encounter_id !== encounterId
                && focusedEncounter.candidate_encounter_ids?.includes(encounterId),
              );
              return (
                <div className={`provisional-review-row ${selectedForReview ? "selected" : ""}`} key={encounterId}>
                  <button
                    type="button"
                    className="provisional-review-select"
                    aria-pressed={selectedForReview}
                    onClick={() => toggleGallerySelection(encounterId)}
                  >
                    {selectedForReview ? "Selected" : "Select"}
                  </button>
                  <div className="candidate-face-strip" aria-label={"Saved faces for " + encounterId}>
                    {captures.map((capture) => (
                      <GalleryCaptureImage key={text(capture.capture_id)} capture={capture} />
                    ))}
                  </div>
                  <div className="provisional-review-copy">
                    <strong>Encounter {encounterId || "unknown"}</strong>
                    <span>
                      {number(encounter.capture_count, captures.length)} exact face{captures.length === 1 ? "" : "s"}
                      {rankedCandidate ? " | retrieval candidate" : ""}
                      {profileId ? " | " + (profileSize > 1 ? profileSize + " linked encounters" : "unlinked") : ""}
                      {cannotLinkCount > 0 ? " | " + cannotLinkCount + " known-different" : ""}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="provisional-review-empty">
            <strong>No reviewable native encounters yet</strong>
            <span>{galleryReview?.reason || "No clear live-PAD unknown face has been retained yet."}</span>
          </div>
        )}
        <footer className="provisional-review-note">
          Same/different decisions come from these saved face images. Embeddings are retrieval only; nothing links automatically.
        </footer>
      </section>

      <details className="advanced-section">
        <summary>Enrollment recovery</summary>
        <div className="advanced-body">
          <div><strong>Retry failed hosted enrollment</strong><p>Use this only when a web enrollment finished capture but the Jetson did not finish processing it.</p></div>
          <div className="recovery-row"><input placeholder="Convex enrollment session ID" value={recoveryId} onChange={(event) => setRecoveryId(event.target.value)} /><button className="secondary-button" onClick={() => void retry()} disabled={working || !recoveryId.trim()}>Retry</button></div>
        </div>
      </details>
    </div>
  );
}
