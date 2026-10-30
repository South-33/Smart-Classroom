import { useEffect, useRef, type FormEvent } from "react";

interface ViewerGateProps {
  loading: boolean;
  code: string;
  error: string | null;
  working: boolean;
  onCodeChange: (code: string) => void;
  onUnlock: (event: FormEvent<HTMLFormElement>) => void;
}

/** One real input handles paste, mobile keyboards, and accessibility. */
export function ViewerGate({ loading, code, error, working, onCodeChange, onUnlock }: ViewerGateProps) {
  const formRef = useRef<HTMLFormElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const submittedCode = useRef("");

  useEffect(() => {
    if (!loading && !working) inputRef.current?.focus();
  }, [loading, working]);

  useEffect(() => {
    if (code.length !== 4) {
      submittedCode.current = "";
      return;
    }
    if (loading || working || error || submittedCode.current === code) return;
    submittedCode.current = code;
    formRef.current?.requestSubmit();
  }, [code, error, loading, working]);

  return (
    <main className="viewer-gate">
      <form
        ref={formRef}
        className="viewer-pin-form"
        onSubmit={onUnlock}
        aria-label="Enter your four-digit viewing PIN"
      >
        <label className="viewer-visually-hidden" htmlFor="viewer-access-code">4-digit viewing code</label>
        <div className="viewer-pin">
          {Array.from({ length: 4 }, (_, index) => (
            <span
              className={`viewer-pin-cell${code.length === index && !loading ? " is-current" : ""}`}
              key={index}
              aria-hidden="true"
            >
              {index < code.length ? "●" : ""}
            </span>
          ))}
          <input
            ref={inputRef}
            id="viewer-access-code"
            type="password"
            inputMode="numeric"
            pattern="[0-9]{4}"
            maxLength={4}
            minLength={4}
            autoComplete="one-time-code"
            autoFocus
            spellCheck={false}
            disabled={loading || working}
            value={code}
            onChange={(event) => onCodeChange(event.target.value.replace(/\D/g, "").slice(0, 4))}
            required
          />
        </div>
        {error && !loading && <p className="viewer-pin-error" role="alert">{error}</p>}
        {loading && <span className="viewer-visually-hidden" role="status">Connecting to the dashboard</span>}
        {working && <span className="viewer-visually-hidden" role="status">Checking PIN</span>}
      </form>
    </main>
  );
}
