import { useEffect, useState, useId } from "react";
import { sendControl } from "../api";
import { Switch } from "../components/Controls";
import { IDENTITY_ROLES, identityRoleLabels } from "../lib/identityRoles";
import { Icon, message, roster, type Status } from "../common";

type Person = ReturnType<typeof roster>[number];
type Command = (action: string, params: Record<string, unknown>) => Promise<boolean>;

function PersonRow({ row, busy, command }: { row: Person; busy: boolean; command: Command }) {
  const { label, enabled, roles } = row;
  const [draft, edit] = useState<string>();
  const [deleting, confirm] = useState(false);
  const [active, setActive] = useState(enabled);
  const [selected, choose] = useState(roles);
  const menu = useId();
  const key = roles.join();
  useEffect(() => {
    setActive(enabled);
  }, [enabled]);
  useEffect(() => {
    choose(roles);
  }, [key]);
  useEffect(() => {
    if (!deleting) return;
    const id = setTimeout(() => confirm(false), 4000);
    return () => clearTimeout(id);
  }, [deleting]);
  async function toggle(enabled: boolean) {
    setActive(enabled);
    if (!(await command("identity.set_enabled", { label, enabled }))) setActive(!enabled);
  }
  async function role(value: string) {
    const next = IDENTITY_ROLES.filter((r) => (r === value ? !selected.includes(r) : selected.includes(r)));
    choose(next);
    if (!(await command("identity.set_roles", { label, roles: next }))) choose(selected);
  }
  return (
    <div className={"roster-row" + (active ? "" : " is-inactive")}>
      <div className="person">
        <span className="avatar" aria-hidden="true">
          {label
            .split(/\s+/)
            .slice(0, 2)
            .map((s) => s[0])
            .join("")
            .toUpperCase()}
        </span>
        {draft == null ? (
          <button
            className="person-name"
            title="Double-click or press Enter to rename"
            onDoubleClick={() => edit(label)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === "F2") {
                e.preventDefault();
                edit(label);
              }
            }}
            onClick={(e) => {
              if (e.detail === 0 || matchMedia("(pointer:coarse)").matches) edit(label);
            }}
          >
            {label}
          </button>
        ) : (
          <form
            onBlur={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node | null)) edit(undefined);
            }}
            onSubmit={async (e) => {
              e.preventDefault();
              const next = draft.trim();
              if (
                !busy &&
                next &&
                next !== label &&
                (await command("identity.rename", { old_label: label, new_label: next }))
              )
                edit(undefined);
            }}
          >
            <input
              className="rename"
              aria-label={"Rename " + label}
              autoFocus
              value={draft}
              onFocus={(e) => e.currentTarget.select()}
              onChange={(e) => edit(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") edit(undefined);
              }}
            />
            <button
              type="submit"
              className="btn"
              onMouseDown={(e) => e.preventDefault()}
              disabled={busy || !draft.trim() || draft.trim() === label}
            >
              Save
            </button>
          </form>
        )}
      </div>
      <div className="role-picker">
        <button
          type="button"
          className="pick pick--roles"
          popoverTarget={menu}
          aria-label={"Roles for " + label}
          onClick={(e) => {
            if (CSS.supports("position-area:bottom") && CSS.supports("width:anchor-size(width)")) return;
            const rect = e.currentTarget.parentElement!.getBoundingClientRect();
            const options = document.getElementById(menu)!;
            const above = rect.bottom + 196 > window.innerHeight && rect.top > 196;
            Object.assign(options.style, {
              top: above ? "auto" : rect.bottom + 4 + "px",
              bottom: above ? window.innerHeight - rect.top + 4 + "px" : "auto",
              left: Math.max(6, Math.min(rect.left, window.innerWidth - rect.width - 6)) + "px",
              width: rect.width + "px",
            });
          }}
        >
          <span className="role-tags">
            {IDENTITY_ROLES.filter((r) => selected.includes(r))
              .map((r) => identityRoleLabels[r])
              .join(", ") || "No roles"}
          </span>
          <Icon name="down" size={14} />
        </button>
        <div id={menu} popover="auto" className="role-menu">
          {IDENTITY_ROLES.map((r) => (
            <button
              key={r}
              className="opt"
              aria-pressed={selected.includes(r)}
              disabled={busy}
              onClick={() => role(r)}
            >
              {identityRoleLabels[r]}
              <span>{selected.includes(r) ? "✓" : ""}</span>
            </button>
          ))}
        </div>
      </div>
      <span className="tmpl">{row.templates}</span>
      <span className="r-active">
        <Switch checked={active} disabled={busy} ariaLabel={label + " active"} onChange={toggle} />
      </span>
      <span className="r-del">
        {deleting ? (
          <button
            className="btn btn--danger btn--sm"
            disabled={busy}
            onClick={() => command("identity.delete", { label })}
          >
            Delete?
          </button>
        ) : (
          <button
            className="icon-btn"
            aria-label={"Delete " + label}
            title="Delete"
            disabled={busy}
            onClick={() => confirm(true)}
          >
            <Icon name="trash" />
          </button>
        )}
      </span>
    </div>
  );
}

export function Enrollment({ status, notify }: { status: Status; notify: (message: string) => void }) {
  const [busy, working] = useState(false);
  const [filter, select] = useState("All");
  const [query, search] = useState("");
  const [session, set] = useState("");
  const [expanded, expand] = useState(false);
  const rows = roster(status, true);
  const ready = Array.isArray(status?.enrollment?.identity_states);
  const active = rows.filter((r) => r.enabled).length;
  const visible = rows.filter(
    (r) =>
      (filter === "All" || r.enabled === (filter === "Active")) &&
      r.label.toLowerCase().includes(query.trim().toLowerCase()),
  );
  const command: Command = async (action, params) => {
    if (busy) return false;
    working(true);
    try {
      const result = await sendControl(action, params);
      if (action === "enrollment.retry") {
        if (result.queued === false) throw new Error(String(result.reason || "Unable to retry enrollment."));
        notify("Retry queued");
        set("");
      }
      return true;
    } catch (e) {
      notify(message(e));
      return false;
    } finally {
      working(false);
    }
  };
  return (
    <div className="sheet enrollment-view">
      <header className="tools enrollment-tools">
        <div className="seg enrollment-filter" role="group" aria-label="Enrollment filter">
          {["All", "Active", "Inactive"].map((label, i) => (
            <button key={label} aria-pressed={filter === label} onClick={() => select(label)}>
              {label} {ready ? [rows.length, active, rows.length - active][i] : "—"}
            </button>
          ))}
        </div>
        <input
          type="search"
          className="field"
          placeholder="Find a person"
          aria-label="Search enrolled people"
          value={query}
          onChange={(e) => search(e.target.value)}
        />
      </header>
      <section className="card">
        <div className="roster-row roster-head">
          <span>Name</span>
          <span>Roles</span>
          <span className="tmpl">Templates</span>
          <span className="r-active">Active</span>
          <span />
        </div>
        {visible.map((row) => (
          <PersonRow key={row.label} row={row} busy={busy} command={command} />
        ))}
        {!visible.length && <p className="empty">{!ready ? "Checking enrollment…" : query.trim() ? "No matching names." : "No people in this group."}</p>}
      </section>
      <section className="enrollment-recovery">
        <button className="disclosure" aria-expanded={expanded} onClick={() => expand(!expanded)}>
          Enrollment recovery
          <Icon name="down" />
        </button>
        <div className="retry-panel" inert={!expanded}>
          <div>
            <p>Retry a completed web capture if processing stopped on the Jetson.</p>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (session.trim()) command("enrollment.retry", { session_id: session.trim() });
              }}
            >
              <input
                className="field"
                value={session}
                placeholder="Enrollment session ID"
                aria-label="Enrollment session ID"
                onChange={(e) => set(e.target.value)}
              />
              <button className="btn" disabled={busy || !session.trim()}>
                Retry
              </button>
            </form>
          </div>
        </div>
      </section>
    </div>
  );
}
