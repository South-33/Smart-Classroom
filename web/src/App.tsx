import { useEffect, useMemo, useState } from "react";

type CoverageBucket = {
  bucket: string;
  accepted: number;
  target: number;
  completed: boolean;
};

type StudentEnrollmentSession = {
  session_id: string;
  label: string;
  status: string;
  created_at: string;
  updated_at: string;
  source_name: string | null;
  device_label: string | null;
  video_bytes: number;
  accepted_count: number;
  target_count: number;
  saved_embedding_count: number;
  template_embedding_count: number;
  quality_score: number | null;
  latest_rejection_reason: string | null;
  error: string | null;
  coverage: CoverageBucket[];
};

type HealthState = "checking" | "ready" | "offline";
type ClientConfig = { recommended_api_base?: string; api_bases?: string[] };

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "http://127.0.0.1:8000";

function formatBucket(bucket: string): string {
  if (bucket === "frontal") return "Frontal";
  if (bucket === "left") return "Left";
  if (bucket === "right") return "Right";
  if (bucket === "vertical") return "Tilt";
  if (bucket === "depth") return "Depth";
  return bucket;
}

function formatBytes(bytes: number): string {
  if (!bytes) return "--";
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "--";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function statusLabel(status: string): string {
  return status.replaceAll("_", " ");
}

function getStatusCopy(session: StudentEnrollmentSession): string {
  if (session.status === "waiting_for_video") return "Phone connected. Waiting for the guided clip.";
  if (session.status === "processing") return "Laptop is running face detection, PAD, pose checks, and AdaFace embedding.";
  if (session.status === "completed") return `${session.saved_embedding_count} embeddings saved for this student.`;
  if (session.status === "failed") return session.error ?? session.latest_rejection_reason ?? "Enrollment failed.";
  return session.source_name ?? "Session active.";
}

export default function App() {
  const [health, setHealth] = useState<HealthState>("checking");
  const [sessions, setSessions] = useState<StudentEnrollmentSession[]>([]);
  const [lastRefresh, setLastRefresh] = useState<string | null>(null);
  const [phoneApiBase, setPhoneApiBase] = useState("Detecting laptop IP...");

  const activeSession = useMemo(
    () => sessions.find((session) => ["processing", "waiting_for_video"].includes(session.status)) ?? sessions[0] ?? null,
    [sessions]
  );

  async function refresh() {
    try {
      const [healthResponse, sessionsResponse, configResponse] = await Promise.all([
        fetch(`${API_BASE}/api/health`),
        fetch(`${API_BASE}/api/student-enrollment/sessions`),
        fetch(`${API_BASE}/api/student-enrollment/client-config`)
      ]);
      setHealth(healthResponse.ok ? "ready" : "offline");
      if (configResponse.ok) {
        const config = (await configResponse.json()) as ClientConfig;
        setPhoneApiBase(config.recommended_api_base ?? "http://YOUR_LAPTOP_IP:8000");
      }
      if (sessionsResponse.ok) {
        const payload = (await sessionsResponse.json()) as { sessions?: StudentEnrollmentSession[] };
        setSessions(payload.sessions ?? []);
      }
      setLastRefresh(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
    } catch {
      setHealth("offline");
    }
  }

  useEffect(() => {
    void refresh();
    const interval = window.setInterval(() => {
      void refresh();
    }, 1200);
    return () => window.clearInterval(interval);
  }, []);

  return (
    <main className="station-shell">
      <header className="station-header">
        <div>
          <p>SmartCampus ID</p>
          <h1>Student Enrollment Station</h1>
        </div>
        <div className={`health-pill ${health}`}>
          <span />
          {health === "ready" ? "Backend ready" : health === "checking" ? "Checking" : "Backend offline"}
        </div>
      </header>

      <section className="hero-panel">
        <div>
          <span className="eyebrow">Phone app target</span>
          <strong>{phoneApiBase}</strong>
          <p>Put this exact Laptop API into the Expo phone app. Do not use 127.0.0.1 on the phone because that points back to the phone, not this laptop.</p>
        </div>
        <button className="refresh-button" onClick={() => void refresh()}>Refresh</button>
      </section>

      {activeSession ? (
        <section className={`active-session ${activeSession.status}`}>
          <div className="session-main">
            <div className="session-title-row">
              <div>
                <span>Current session</span>
                <h2>{activeSession.label}</h2>
              </div>
              <em>{statusLabel(activeSession.status)}</em>
            </div>
            <p>{getStatusCopy(activeSession)}</p>
            <div className="coverage-row">
              {activeSession.coverage.length ? (
                activeSession.coverage.map((bucket) => (
                  <div key={bucket.bucket} className={bucket.completed ? "coverage complete" : "coverage"}>
                    <span>{formatBucket(bucket.bucket)}</span>
                    <strong>{bucket.accepted}/{bucket.target}</strong>
                  </div>
                ))
              ) : (
                <div className="coverage pending">
                  <span>Coverage</span>
                  <strong>Waiting</strong>
                </div>
              )}
            </div>
          </div>
          <div className="metric-stack">
            <Metric label="Accepted" value={`${activeSession.accepted_count}/${activeSession.target_count}`} />
            <Metric label="Saved" value={String(activeSession.saved_embedding_count)} />
            <Metric label="Quality" value={activeSession.quality_score === null ? "--" : String(activeSession.quality_score)} />
            <Metric label="Video" value={formatBytes(activeSession.video_bytes)} />
          </div>
        </section>
      ) : (
        <section className="empty-panel">
          <h2>Waiting for a phone</h2>
          <p>Start registration in the Expo student app. The session will appear here as soon as the phone connects.</p>
        </section>
      )}

      <section className="session-list">
        <div className="section-head">
          <h2>Recent Sessions</h2>
          <span>{lastRefresh ? `Updated ${lastRefresh}` : "Not refreshed yet"}</span>
        </div>
        {sessions.length ? (
          <div className="session-grid">
            {sessions.map((session) => (
              <article key={session.session_id} className={`session-card ${session.status}`}>
                <div className="card-head">
                  <div>
                    <span>{session.session_id}</span>
                    <strong>{session.label}</strong>
                  </div>
                  <em>{statusLabel(session.status)}</em>
                </div>
                <div className="card-metrics">
                  <Metric label="Accepted" value={`${session.accepted_count}/${session.target_count}`} />
                  <Metric label="Saved" value={String(session.saved_embedding_count)} />
                  <Metric label="Video" value={formatBytes(session.video_bytes)} />
                </div>
                <p>{session.error ?? session.latest_rejection_reason ?? `${session.source_name ?? "phone"} ${session.device_label ?? ""}`}</p>
                <footer>
                  <span>Created {formatTime(session.created_at)}</span>
                  <span>Updated {formatTime(session.updated_at)}</span>
                </footer>
              </article>
            ))}
          </div>
        ) : (
          <div className="empty-list">No enrollment sessions yet.</div>
        )}
      </section>
    </main>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
