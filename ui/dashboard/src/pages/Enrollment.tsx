import { useEffect, useMemo, useRef, useState } from "react";
import { sendControl } from "../api";
import { Switch } from "../components/Controls";
import { number, record, text } from "../lib/data";
import { IDENTITY_ROLES, identityRoleLabels, type IdentityRole } from "../lib/identityRoles";
import type {
  SmartCampusStatus,
  UnknownRecord,
} from "../types";

interface IdentityRow {
  label: string;
  enabled: boolean;
  roles: IdentityRole[];
  templates: number;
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
      .map((item) => ({
        label: text(item.label).trim(),
        enabled: item.enabled !== false,
        roles: identityRoles(item.roles, item.role),
        templates: number(item.embedding_count),
      }))
      .filter((item) => item.label);
  }
  return (Array.isArray(enrollment.identities) ? enrollment.identities : [])
    .map((item) => ({ label: text(item).trim(), enabled: true, roles: [], templates: 0 }))
    .filter((item) => item.label);
}

export function EnrollmentPage({
  status,
}: {
  status: SmartCampusStatus | null;
}) {
  const serverRows = useMemo(() => identitiesFrom(status), [status]);
  const [rows, setRows] = useState<IdentityRow[]>(serverRows);
  const [selected, setSelected] = useState<string | null>(null);
  const [filter, setFilter] = useState<"all" | "active" | "inactive">("all");
  const [search, setSearch] = useState("");
  const [nameDraft, setNameDraft] = useState("");
  const [recoveryId, setRecoveryId] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [working, setWorking] = useState(false);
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

  useEffect(() => {
    if (!confirmDelete) return;
    const timer = window.setTimeout(() => setConfirmDelete(null), 4000);
    return () => window.clearTimeout(timer);
  }, [confirmDelete]);

  const enrollment = record(status?.enrollment);
  const loading = status == null;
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

  async function remove(label = selected) {
    if (!label) return;
    setWorking(true);
    try {
      await sendControl("identity.delete", { label });
      setRows((current) => current.filter((row) => row.label !== label));
      setMessage(`${label} deleted.`);
      setConfirmDelete(null);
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
    <div className="roster enrollment-view">
      {message ? <div className="row row--note" role="status"><span>{message}</span><button className="icon-btn" type="button" onClick={() => setMessage(null)} aria-label="Dismiss">×</button></div> : null}
      <section className="card">
        <header className="card-h">
          <b>Enrolled · {count}</b>
          <span className="card-m">
            <span className="tools enrollment-tools">
              <div className="seg enrollment-filter" role="group" aria-label="Enrollment filter">
                <button type="button" aria-pressed={filter === "all"} onClick={() => setFilter("all")}>All</button>
                <button type="button" aria-pressed={filter === "active"} onClick={() => setFilter("active")}>Active {active}</button>
                <button type="button" aria-pressed={filter === "inactive"} onClick={() => setFilter("inactive")}>Inactive {inactive}</button>
              </div>
              <input className="field" type="search" placeholder="Search" aria-label="Search enrolled people" value={search} onChange={(event) => setSearch(event.target.value)} />
            </span>
          </span>
        </header>

        <div className="roster-row roster-head legend">
          <span>Name</span><span>Roles</span><span className="tmpl">Templates</span><span>Active</span><span />
        </div>

        {loading ? [0, 1, 2, 3].map((index) => (
          <div className="roster-row" key={`loading-${index}`}><i className="skel" /></div>
        )) : visible.map((row) => {
          const editing = selected === row.label;
          return (
            <div className={`roster-row ${row.enabled ? "" : "is-inactive"}`} key={row.label}>
              <div className="person">
                <span className="avatar">{row.label.slice(0, 1).toUpperCase()}</span>
                {editing ? (
                  <input
                    className="rename"
                    value={nameDraft}
                    aria-label={`Rename ${row.label}`}
                    autoFocus
                    onChange={(event) => setNameDraft(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") void rename();
                      if (event.key === "Escape") setSelected(null);
                    }}
                  />
                ) : (
                  <>
                    <button
                      className="person-name"
                      type="button"
                      onDoubleClick={() => setSelected(row.label)}
                      onKeyDown={(event) => { if (event.key === "Enter") setSelected(row.label); }}
                      title="Double-click to rename"
                    >
                      {row.label}
                    </button>
                    <button className="icon-btn edit-btn" type="button" onClick={() => setSelected(row.label)} aria-label={`Rename ${row.label}`}>
                      <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M3 11.5V13h1.5l7.2-7.2-1.5-1.5L3 11.5Zm8-8 1.2-1.2a1 1 0 0 1 1.4 0l.1.1a1 1 0 0 1 0 1.4L12.5 5" fill="none" stroke="currentColor" strokeWidth="1.3" /></svg>
                    </button>
                  </>
                )}
                {editing ? <button className="btn btn--sm" type="button" disabled={working || !nameDraft.trim() || nameDraft.trim() === row.label} onClick={() => void rename()}>Save</button> : null}
              </div>

              <details className="role-picker">
                <summary className="pick pick--roles" aria-label={`Roles for ${row.label}`}>
                  <span className="role-tags">
                    {row.roles.length ? row.roles.map((role) => <span className="role-tag" key={role}>{identityRoleLabels[role]}</span>) : <span className="muted">No roles</span>}
                  </span>
                  <span className="chev" aria-hidden="true">⌄</span>
                </summary>
                <div className="role-menu">
                  {IDENTITY_ROLES.map((role) => (
                    <button className="opt" type="button" key={role} disabled={working} aria-selected={row.roles.includes(role)} onClick={() => toggleRole(row.label, role)}>
                      <span>{identityRoleLabels[role]}</span><span aria-hidden="true">{row.roles.includes(role) ? "✓" : ""}</span>
                    </button>
                  ))}
                </div>
              </details>

              <span className="mono muted tmpl">{row.templates || "—"}</span>
              <span className="r-active">
                <Switch checked={row.enabled} onChange={(enabled) => void toggleIdentity(row.label, enabled)} disabled={working} ariaLabel={`${row.label} active`} />
              </span>
              <span className="r-del">
                {confirmDelete === row.label ? (
                  <button className="btn btn--danger btn--sm" type="button" disabled={working} onClick={() => void remove(row.label)}>Delete?</button>
                ) : (
                  <button className="icon-btn" type="button" disabled={working} aria-label={`Delete ${row.label}`} title="Delete" onClick={() => setConfirmDelete(row.label)}>
                    <svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5" fill="none" stroke="currentColor" strokeWidth="1.3" /></svg>
                  </button>
                )}
              </span>
            </div>
          );
        })}
        {!loading && !visible.length ? <div className="empty">No matching enrolled people.</div> : null}
      </section>

      <details className="card enrollment-recovery">
        <summary className="disclosure"><span className="label">Enrollment recovery</span><span className="muted">Advanced <i className="chev">⌄</i></span></summary>
        <div className="hl-body">
          <div className="row row--note"><span>Retry a hosted enrollment only when web capture finished but Jetson processing did not.</span></div>
          <div className="row">
            <span className="label">Session ID</span>
            <span style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <input className="field recovery-id" placeholder="Convex enrollment session ID" value={recoveryId} onChange={(event) => setRecoveryId(event.target.value)} />
              <button className="btn" type="button" onClick={() => void retry()} disabled={working || !recoveryId.trim()}>Retry</button>
            </span>
          </div>
        </div>
      </details>
    </div>
  );
}
