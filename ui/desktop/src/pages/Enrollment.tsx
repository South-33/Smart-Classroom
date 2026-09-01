import { useEffect, useMemo, useRef, useState } from "react";
import { sendControl } from "../api";
import { Switch } from "../components/Controls";
import { number, record, text } from "../lib/data";
import type { SmartCampusStatus, UnknownRecord } from "../types";

interface IdentityRow {
  label: string;
  enabled: boolean;
  roles: IdentityRole[];
}

type IdentityRole = "student" | "teacher" | "admin" | "cleaner";

const roleLabels: Record<IdentityRole, string> = {
  student: "Student",
  teacher: "Teacher",
  admin: "Admin",
  cleaner: "Cleaner",
};

function identityRoles(value: unknown, legacyRole?: unknown): IdentityRole[] {
  const raw = Array.isArray(value) ? value : legacyRole ? [legacyRole] : [];
  return (Object.keys(roleLabels) as IdentityRole[]).filter((role) => raw.includes(role));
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

export function EnrollmentPage({ status }: { status: SmartCampusStatus | null }) {
  const serverRows = useMemo(() => identitiesFrom(status), [status]);
  const [rows, setRows] = useState<IdentityRow[]>(serverRows);
  const [selected, setSelected] = useState<string | null>(null);
  const [filter, setFilter] = useState<"all" | "active" | "inactive">("all");
  const [search, setSearch] = useState("");
  const [nameDraft, setNameDraft] = useState("");
  const [recoveryId, setRecoveryId] = useState("");
  const [message, setMessage] = useState<string | null>(null);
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
      : (Object.keys(roleLabels) as IdentityRole[]).filter((value) => value === role || current.includes(value));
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
      <section className="enrollment-summary enrollment-summary-3col">
        <div><span>Enrolled</span><strong>{count}</strong></div>
        <div><span>Active</span><strong>{active}</strong></div>
        <div><span>Inactive</span><strong>{inactive}</strong></div>
      </section>

      {message && <div className="inline-message" role="status">{message}<button onClick={() => setMessage(null)} aria-label="Dismiss">x</button></div>}

      <div className="enrollment-workspace">
        <aside className="enrollment-browser">
          <div className="enrollment-tools">
            <input
              type="search"
              placeholder="Search enrolled people..."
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
                <span className="identity-name">{row.label}<small>{row.roles.length ? row.roles.map((role) => roleLabels[role]).join(" · ") : "Unassigned"}</small></span>
                <div className="identity-switch-wrap" onClick={(event) => event.stopPropagation()}>
                  <Switch
                    checked={row.enabled}
                    onChange={(enabled) => void toggleIdentity(row.label, enabled)}
                    disabled={working}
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

              <div className="identity-setting-row">
                <div><strong>Roles</strong><small>Student counts in attendance. Access roles can be combined.</small></div>
                <div className="identity-role-pills" aria-label="Identity roles">
                  {(Object.keys(roleLabels) as IdentityRole[]).map((role) => (
                    <button
                      type="button"
                      key={role}
                      disabled={working}
                      className={selectedRow.roles.includes(role) ? "selected" : ""}
                      aria-pressed={selectedRow.roles.includes(role)}
                      onClick={() => toggleRole(selectedRow.label, role)}
                    >
                      {roleLabels[role]}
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
