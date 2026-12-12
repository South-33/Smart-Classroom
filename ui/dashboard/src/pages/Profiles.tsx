import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { getFaceGalleryCaptureImage, sendControl } from "../api";
import { IDENTITY_ROLES, identityRoleLabels } from "../lib/identityRoles";
import { siteDayKey } from "../lib/siteTime";
import { formatDayValue } from "../components/MonthNavigator";
import type { FaceGalleryReviewPayload } from "../types";
import { clock, message, roster, useSnapshot, type Status } from "../common";

const ReviewGroups = lazy(async () => ({default:(await import("./CandidateProfiles")).CandidateProfilesPage}));

type Profile = NonNullable<FaceGalleryReviewPayload["lifecycle_profiles"]>[number];
type Encounter = NonNullable<FaceGalleryReviewPayload["encounters"]>[number];
type Review = { profile: Profile; encounters: Encounter[] };
const shortName = (p: Profile) => "Profile " + p.profile_id.split(":").at(-1)!.slice(-6);

function Face({ id, onReady }: { id: string; onReady?: () => void }) {
  const [src, load] = useState("");
  const [failed, fail] = useState(false);
  useEffect(() => {
    let active = true;
    load("");
    fail(false);
    getFaceGalleryCaptureImage(id).then(
      (url) => {
        if (active) load(url);
      },
      () => {
        if (active) fail(true);
      },
    );
    return () => {
      active = false;
    };
  }, [id]);
  return src && !failed ? (
    <img className="photo" alt="Captured face" src={src} onLoad={onReady} onError={() => fail(true)} />
  ) : (
    <span className="photo">{failed ? "Unavailable" : "…"}</span>
  );
}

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
  const [loaded, markLoaded] = useState<Set<string>>(() => new Set());
  const people = roster(status);
  const label = name.trim();
  const chosen = people.find((p) => p.label === label && p.enrolled);
  const duplicate = !existing && people.some((p) => p.label.toLowerCase() === label.toLowerCase());
  const faces = encounters.flatMap((e) => e.captures ?? []).filter((c) => c.eligible && c.capture_id);
  const unique = new Set(faces.map((f) => f.face_sha256 || f.capture_id)).size;
  const ready = profile.current_crop_contract && unique >= 2 && encounters.length === profile.encounter_ids.length;
  const valid =
    ready &&
    faces.every((f) => loaded.has(f.capture_id!)) &&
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
      const result = await sendControl("face_gallery.promote", {
        lifecycle_profile_id: profile.profile_id,
        encounter_id: profile.encounter_id,
        confirmed_encounter_ids: encounters.map((e) => e.encounter_id),
        capture_ids: faces.map((f) => f.capture_id),
        label,
      });
      if (result.ok === false) throw new Error(String(result.error || "Could not save profile"));
      if (!existing && !result.already_enrolled) {
        try {
          await sendControl("identity.set_roles", { label: result.label || label, roles: [role] });
        } catch {
          done(label + " was enrolled. Set the role in Enrollment because the role update failed.");
          return;
        }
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
        {formatDayValue(siteDayKey(profile.last_seen_at))} · {clock.format(profile.last_seen_at * 1000)} ·{" "}
        {encounters.length} capture {encounters.length === 1 ? "set" : "sets"}
      </p>
      <div className="evidence">
        {faces.map((f) => (
          <Face
            key={f.capture_id}
            id={f.capture_id!}
            onReady={() => markLoaded((ids) => new Set(ids).add(f.capture_id!))}
          />
        ))}
      </div>
      {!ready ? (
        <p>Needs at least two distinct, eligible captures from a complete profile.</p>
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
              Do all {faces.length} captures belong to <b>{label}</b>?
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

export function Profiles(props:ProfileProps) {
  const [manage, setManage] = useState(false);
  if(manage) return <div className="sheet">
    <button className="btn btn--ghost" style={{alignSelf:"flex-start"}} onClick={()=>setManage(false)}>← Back to profiles</button>
    <Suspense fallback={<p>Loading review groups…</p>}><ReviewGroups initialSource="review" active={props.visible} status={props.status} /></Suspense>
  </div>;
  return <CaptureGroups {...props} manage={()=>setManage(true)}/>;
}

function CaptureGroups({status,visible,notify,manage}: ProfileProps & {manage:()=>void}) {
  const { data, loading, error, retry } = useSnapshot<FaceGalleryReviewPayload>(
    "/api/v1/face-gallery/review",
    visible,
    15000,
  );
  const [filter, choose] = useState("All");
  const [snapshot, review] = useState<Review>();
  const [page, turn] = useState(0);
  const [busy, working] = useState(false);
  const [notice, report] = useState("");
  const byId = useMemo(() => new Map(data?.encounters?.map((e) => [e.encounter_id, e])), [data]);
  const profiles = (data?.lifecycle_profiles ?? []).filter(
    (p) => filter === "All" || (filter === "Locked") === (p.lifecycle_state === "locked"),
  );
  const size = 12;
  const last = Math.max(0, Math.ceil(profiles.length / size) - 1);
  const current = Math.min(last, page);
  const items = profiles.slice(current * size, current * size + size);
  const persisted = data?.lifecycle?.persisted === true;
  return (
    <div className="sheet profiles">
      <header>
        <h2>
          {profiles.length} {profiles.length === 1 ? "capture group" : "capture groups"}
        </h2>
        <div className="seg">
          {["All", "Locked", "Provisional"].map((f) => (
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
              {f}
            </button>
          ))}
        </div>
        <button className="btn btn--ghost" disabled={busy} onClick={manage}>Review groups</button>
      </header>
      {notice && <div role="status">{notice}</div>}
      {error ? (
        <div role="alert">{error}</div>
      ) : loading ? (
        <p>Loading captures…</p>
      ) : !persisted ? (
        <p>Automatic profiles are being prepared. Review is unavailable until they are saved.</p>
      ) : (
        <div className="review-grid">
          <section>
            <div className="contacts">
              {items.map((p) => (
                <button
                  key={p.profile_id}
                  disabled={busy}
                  aria-pressed={snapshot?.profile === p || snapshot?.profile.profile_id === p.profile_id}
                  onClick={() => {
                    report("");
                    review({
                      profile: p,
                      encounters: p.encounter_ids.map((id) => byId.get(id)).filter((e): e is Encounter => !!e),
                    });
                  }}
                >
                  {p.selected_capture_ids[0] ? (
                    <Face id={p.selected_capture_ids[0]} />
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
          {snapshot ? (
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
          ) : (
            <article className="review-pane guide">
              <h2>Review a profile</h2>
              <p>
                Select a face to check the saved captures. Add a name and role, or confirm the sightings for
                someone already enrolled.
              </p>
            </article>
          )}
        </div>
      )}
    </div>
  );
}
