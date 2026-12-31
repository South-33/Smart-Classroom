import { lazy, Suspense, useMemo, useRef, useState } from "react";
import { sendControl } from "../api";
import { CaptureImage } from "../components/CaptureImage";
import { IDENTITY_ROLES, identityRoleLabels } from "../lib/identityRoles";
import { useReviewSources } from "../lib/profileReview";
import type { FaceGalleryProfile as Profile, FaceGalleryEncounter as Encounter, FaceGalleryReviewPayload } from "../types";
import { captureTime, message, roster, useSnapshot, type Status } from "../common";

const ReviewGroups = lazy(async () => ({default:(await import("./CandidateProfiles")).CandidateProfilesPage}));

type Review = { profile: Profile; encounters: Encounter[] };
const shortName = (p: Profile) => "Profile " + p.profile_id.split(":").at(-1)!.slice(-6);

function Naming({
  snapshot,
  status,
  done,
  busy,
  working,
}: {
  snapshot: Review;
  status: Status;
  done: (result: string) => void;
  busy: boolean;
  working: (v: boolean) => void;
}) {
  const { profile, encounters } = snapshot;
  const [existing, match] = useState(false);
  const [name, setName] = useState("");
  const [role, setRole] = useState("");
  const [error, setError] = useState("");
  const [confirming, confirm] = useState(false);
  const people = roster(status);
  const label = name.trim();
  const chosen = people.find((p) => p.label === label && p.enrolled);
  const duplicate = !existing && people.some((p) => p.label.toLowerCase() === label.toLowerCase());
  const { captureIds, blocked, onAvailability } = useReviewSources(profile, encounters, true);
  const valid =
    !blocked &&
    status &&
    label &&
    (existing ? !!chosen : !!role && !duplicate);
  async function submit() {
    if (!valid || busy) return;
    if (!confirming) {
      confirm(true);
      return;
    }
    working(true);
    setError("");
    try {
      const params: Record<string, unknown> = {
        lifecycle_profile_id: profile.profile_id,
        encounter_id: profile.encounter_id,
        confirmed_encounter_ids: encounters.map((e) => e.encounter_id),
        capture_ids: captureIds,
        label,
      };
      if (!existing && role) params.roles = [role];
      const result = await sendControl("face_gallery.promote", params);
      if (result.ok === false) throw new Error(String(result.error || "Could not save profile"));
      if (result.role_error) {
        done(label + " was enrolled. Set the role in Enrollment because the role update failed.");
        return;
      }
      done(result.already_enrolled ? "Confirmed sightings for " + label : "Enrolled " + label);
    } catch (e) {
      setError(message(e));
      confirm(false);
    } finally {
      working(false);
    }
  }
  return (
    <article className="review-pane">
      <h2>{shortName(profile)}</h2>
      <p>
        {captureTime(profile.last_seen_at)} ·{" "}
        {encounters.length} capture {encounters.length === 1 ? "set" : "sets"}
      </p>
      <div className="evidence">
        {captureIds.map((id) => (
          <CaptureImage className="photo" key={id} id={id} onAvailability={onAvailability} />
        ))}
      </div>
      {blocked ? (
        <p>{blocked}</p>
      ) : (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          <fieldset disabled={busy || confirming}>
            <div className="seg">
              {["New enrollment", "Existing person"].map((item, i) => (
                <button
                  type="button"
                  key={item}
                  aria-pressed={existing === !!i}
                  onClick={() => {
                    match(!!i);
                    setName("");
                    setError("");
                  }}
                >
                  {item}
                </button>
              ))}
            </div>
            {existing ? (
              <>
                <label>
                  Enrolled person
                  <select value={name} onChange={(e) => setName(e.target.value)}>
                    <option value="">Choose a person</option>
                    {people
                      .filter((p) => p.enrolled)
                      .map((p) => (
                        <option key={p.label}>{p.label}</option>
                      ))}
                  </select>
                </label>
                {chosen && <p>Existing roles and face references stay unchanged.</p>}
              </>
            ) : (
              <>
                <label>
                  Full name
                  <input autoComplete="off" value={name} onChange={(e) => setName(e.target.value)} />
                </label>
                {duplicate && <p role="alert">Already enrolled. Choose Existing person.</p>}
                <label>
                  Role
                  <select value={role} onChange={(e) => setRole(e.target.value)}>
                    <option value="">Choose role</option>
                    {IDENTITY_ROLES.map((r) => (
                      <option key={r} value={r}>
                        {identityRoleLabels[r]}
                      </option>
                    ))}
                  </select>
                </label>
              </>
            )}
          </fieldset>
          {error && <p role="alert">{error}</p>}
          {confirming && (
            <p>
              Do all {captureIds.length} captures belong to <b>{label}</b>? Leave the group unnamed if any image shows another person.
            </p>
          )}
          <footer>
            {confirming && (
              <button type="button" disabled={busy} onClick={() => confirm(false)}>
                Back
              </button>
            )}
            <button className="btn" disabled={!valid || busy}>
              {busy ? "Saving…" : confirming ? (existing ? "Confirm sightings" : "Name and enroll") : "Review"}
            </button>
          </footer>
        </form>
      )}
    </article>
  );
}

interface ProfileProps {
  status: Status;
  visible: boolean;
  notify: (s:string)=>void;
}

export function Profiles({ active = true, ...props }: ProfileProps & { active?: boolean }) {
  const [manage, setManage] = useState(false);
  const gallery = useSnapshot<FaceGalleryReviewPayload>("/api/v1/face-gallery/review?view=lifecycle", props.visible && !manage, 15000, false);
  if (!active) return null;
  if(manage) return <div className="sheet">
    <button className="btn btn--ghost" style={{alignSelf:"flex-start"}} onClick={()=>setManage(false)}>← Back to profiles</button>
    <Suspense fallback={<p>Loading review groups…</p>}><ReviewGroups initialSource="review" active={props.visible} status={props.status} /></Suspense>
  </div>;
  return <CaptureGroups gallery={gallery} {...props} manage={()=>setManage(true)}/>;
}

function CaptureGroups({status, notify, manage, gallery}: ProfileProps & {
  manage: () => void;
  gallery: ReturnType<typeof useSnapshot<FaceGalleryReviewPayload>>;
}) {
  const { data, loading, error, retry } = gallery;
  const [filter, choose] = useState<"Locked" | "Provisional" | "All">("Locked");
  const [snapshot, review] = useState<Review>();
  const origin = useRef<HTMLButtonElement>(null);
  const back = useRef<HTMLButtonElement>(null);
  const [page, turn] = useState(0);
  const [busy, working] = useState(false);
  const [notice, report] = useState("");
  const byId = useMemo(() => new Map(data?.encounters?.map((e) => [e.encounter_id, e])), [data]);
  const allGroups = data?.lifecycle_profiles ?? [];
  const lockedCount = useMemo(() => allGroups.filter((p) => p.lifecycle_state === "locked").length, [allGroups]);
  const provisionalCount = allGroups.length - lockedCount;
  const profiles = useMemo(() => {
    if (filter !== "All") return allGroups.filter((p) => (filter === "Locked") === (p.lifecycle_state === "locked"));
    return [...allGroups].sort((a, b) => Number(b.lifecycle_state === "locked") - Number(a.lifecycle_state === "locked"));
  }, [allGroups, filter]);
  const size = 12;
  const last = Math.max(0, Math.ceil(profiles.length / size) - 1);
  const current = Math.min(last, page);
  const items = profiles.slice(current * size, current * size + size);
  const persisted = data?.lifecycle?.persisted === true;
  return (
    <div className="sheet profiles">
      <header>
        <h2>
          {loading || error ? "Capture groups" : profiles.length + (profiles.length === 1 ? " capture group" : " capture groups")}
        </h2>
        <div className="seg">
          {([
            ["Locked", lockedCount],
            ["Provisional", provisionalCount],
            ["All", allGroups.length],
          ] as const).map(([f, count]) => (
            <button
              key={f}
              disabled={busy}
              aria-pressed={filter === f}
              onClick={() => {
                choose(f);
                turn(0);
                review(undefined);
              }}
            >
              {loading || error ? f : `${f} (${count})`}
            </button>
          ))}
        </div>
        <button className="btn btn--ghost" disabled={busy} onClick={manage}>Review groups</button>
      </header>
      {notice && <div role="status">{notice}</div>}
      {error ? (
        <div role="alert">{error} <button onClick={retry}>Retry</button></div>
      ) : loading ? (
        <div className="review-grid" aria-label="Loading captures" aria-busy="true">
          <div className="contacts">{Array.from({ length: size }, (_, i) => <i key={i} />)}</div>
        </div>
      ) : !persisted ? (
        <p>Automatic profiles are being prepared. Review is unavailable until they are saved.</p>
      ) : (
        <div className="review-grid" data-detail={!!snapshot}>
          <section>
            <div className="contacts">
              {items.map((p) => (
                <button
                  key={p.profile_id}
                  disabled={busy}
                  aria-pressed={snapshot?.profile === p || snapshot?.profile.profile_id === p.profile_id}
                  onClick={(event) => {
                    origin.current = event.currentTarget;
                    requestAnimationFrame(() => back.current?.focus());
                    report("");
                    review({
                      profile: p,
                      encounters: p.encounter_ids.map((id) => byId.get(id)).filter((e): e is Encounter => !!e),
                    });
                  }}
                >
                  {p.selected_capture_ids[0] ? (
                    <CaptureImage className="photo" id={p.selected_capture_ids[0]} />
                  ) : (
                    <span className="photo">No image</span>
                  )}
                  <small>{p.lifecycle_state === "locked" ? "Locked" : "Provisional"}</small>
                </button>
              ))}
            </div>
            {items.length ? (
              <footer>
                <button disabled={current === 0 || busy} onClick={() => turn(current - 1)}>
                  ← Previous
                </button>
                {current + 1} / {last + 1}
                <button disabled={current >= last || busy} onClick={() => turn(current + 1)}>
                  Next →
                </button>
              </footer>
            ) : (
              <p>No matching profiles.</p>
            )}
          </section>
          {snapshot ? <>
            <button className="capture-back" ref={back} disabled={busy} onClick={() => {
              review(undefined);
              requestAnimationFrame(() => origin.current?.focus());
            }}>← All captures</button>
            <Naming
              key={snapshot.profile.profile_id}
              {...{ snapshot, status, busy, working }}
              done={(s) => {
                review(undefined);
                notify(s);
                report(s);
                retry();
              }}
            />
          </> : (
            <article className="review-pane guide">
              <h2>Select a capture</h2>
              <p>Review the images before enrolling someone or linking them to an existing profile.</p>
            </article>
          )}
        </div>
      )}
    </div>
  );
}
