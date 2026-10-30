import type { FormEvent } from "react";

interface ViewerGateProps {
  loading: boolean;
  code: string;
  error: string | null;
  working: boolean;
  onCodeChange: (code: string) => void;
  onUnlock: (event: FormEvent<HTMLFormElement>) => void;
}

/** A minimal public entry point; the real dashboard is not mounted until access is granted. */
export function ViewerGate({ loading, code, error, working, onCodeChange, onUnlock }: ViewerGateProps) {
  return (
    <main className="viewer-gate">
      <div className="viewer-gate-brand" aria-label="SmartCampus">
        <span className="viewer-gate-brand-icon" aria-hidden="true">S</span>
        <span>SmartCampus</span>
      </div>

      <section className="viewer-gate-card" aria-labelledby="viewer-gate-title">
        <div className="viewer-gate-eyebrow"><span aria-hidden="true" /> PUBLIC VIEWER</div>
        <h1 id="viewer-gate-title">{loading ? "Connecting to SmartCampus" : "Enter viewing code"}</h1>
        {loading ? (
          <p role="status">{error || "Checking the dashboard connection..."}</p>
        ) : (
          <>
            <p>Use your four-digit code to view the live cameras, Health, Attendance, and Recordings.</p>
            <form onSubmit={onUnlock}>
              <label htmlFor="viewer-access-code">4-digit viewing code</label>
              <input
                id="viewer-access-code"
                type="password"
                inputMode="numeric"
                pattern="[0-9]{4}"
                maxLength={4}
                minLength={4}
                autoComplete="off"
                autoFocus
                spellCheck={false}
                placeholder="••••"
                value={code}
                onChange={(event) => onCodeChange(event.target.value.replace(/\D/g, "").slice(0, 4))}
                required
              />
              {error && <p className="viewer-gate-error" role="alert">{error}</p>}
              <button type="submit" disabled={working || code.length !== 4}>
                {working ? "Checking code..." : "Open dashboard"}
              </button>
            </form>
          </>
        )}
      </section>

      <p className="viewer-gate-footer">Read-only access · Sessions expire after 12 hours</p>
    </main>
  );
}
