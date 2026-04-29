import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";

type CaptureStep = {
  bucket: string;
  title: string;
  instruction: string;
  durationMs: number;
};

type CoverageBucket = {
  bucket: string;
  accepted: number;
  target: number;
  candidate_count: number;
  completed: boolean;
  instruction: string;
};

type StudentEnrollmentResult = {
  ok: boolean;
  status: string;
  registered_label: string;
  accepted_count: number;
  target_count: number;
  saved_embedding_count: number;
  template_embedding_count: number;
  quality_score: number | null;
  coverage: CoverageBucket[];
  latest_rejection_reason: string | null;
  rejection_counts: Record<string, number>;
};

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)
  ?? `${window.location.protocol}//${window.location.hostname}:8000`;

const CAPTURE_STEPS: CaptureStep[] = [
  { bucket: "frontal", title: "Center your face", instruction: "Look forward and hold steady", durationMs: 2600 },
  { bucket: "left", title: "Turn left", instruction: "Move your head slowly to the left", durationMs: 2600 },
  { bucket: "right", title: "Turn right", instruction: "Move your head slowly to the right", durationMs: 2600 },
  { bucket: "vertical", title: "Tilt slightly", instruction: "Tilt up or down, then hold", durationMs: 1900 },
  { bucket: "depth", title: "Change distance", instruction: "Move a little closer or farther", durationMs: 1900 }
];

function formatBucket(bucket: string): string {
  if (bucket === "frontal") return "Frontal";
  if (bucket === "left") return "Left";
  if (bucket === "right") return "Right";
  if (bucket === "vertical") return "Tilt";
  if (bucket === "depth") return "Depth";
  return bucket;
}

function buildTimeline(): Array<{ bucket: string; start_ms: number; end_ms: number }> {
  let cursor = 0;
  return CAPTURE_STEPS.map((step) => {
    const startMs = cursor;
    cursor += step.durationMs;
    return {
      bucket: step.bucket,
      start_ms: startMs,
      end_ms: cursor
    };
  });
}

export function StudentEnroll() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const tickTimerRef = useRef<number | null>(null);
  const startedAtRef = useRef<number | null>(null);
  const timelineRef = useRef<Array<{ bucket: string; start_ms: number; end_ms: number }>>([]);

  const [studentId, setStudentId] = useState("demo-student");
  const [cameraReady, setCameraReady] = useState(false);
  const [permissionError, setPermissionError] = useState<string | null>(null);
  const [recording, setRecording] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [result, setResult] = useState<StudentEnrollmentResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const totalDurationMs = useMemo(
    () => CAPTURE_STEPS.reduce((total, step) => total + step.durationMs, 0),
    []
  );

  const activeStep = useMemo(() => {
    let cursor = 0;
    for (const step of CAPTURE_STEPS) {
      const next = cursor + step.durationMs;
      if (elapsedMs <= next) {
        return { step, startMs: cursor, endMs: next };
      }
      cursor = next;
    }
    const last = CAPTURE_STEPS[CAPTURE_STEPS.length - 1];
    return { step: last, startMs: totalDurationMs - last.durationMs, endMs: totalDurationMs };
  }, [elapsedMs, totalDurationMs]);

  const progress = Math.min(1, elapsedMs / totalDurationMs);
  const stepProgress = Math.min(1, Math.max(0, (elapsedMs - activeStep.startMs) / activeStep.step.durationMs));

  useEffect(() => {
    void startCamera();
    return () => {
      stopTicker();
      recorderRef.current?.stop();
      streamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  async function startCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30, min: 15 }
        },
        audio: false
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraReady(true);
      setPermissionError(null);
    } catch (exc) {
      setCameraReady(false);
      setPermissionError(exc instanceof Error ? exc.message : "Camera permission failed");
    }
  }

  function startTicker() {
    stopTicker();
    tickTimerRef.current = window.setInterval(() => {
      const startedAt = startedAtRef.current;
      if (startedAt === null) return;
      const nextElapsed = performance.now() - startedAt;
      setElapsedMs(nextElapsed);
      if (nextElapsed >= totalDurationMs + 400) {
        stopRecording();
      }
    }, 80);
  }

  function stopTicker() {
    if (tickTimerRef.current !== null) {
      window.clearInterval(tickTimerRef.current);
      tickTimerRef.current = null;
    }
  }

  function startRecording() {
    const stream = streamRef.current;
    if (!stream || recording || uploading) return;
    chunksRef.current = [];
    setResult(null);
    setError(null);
    setElapsedMs(0);
    const mimeType = [
      "video/mp4;codecs=h264",
      "video/webm;codecs=vp8",
      "video/webm"
    ].find((candidate) => MediaRecorder.isTypeSupported(candidate)) ?? "";
    const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunksRef.current.push(event.data);
    };
    recorder.onstop = () => {
      stopTicker();
      setRecording(false);
      const blob = new Blob(chunksRef.current, { type: mimeType });
      void uploadEnrollment(blob);
    };
    recorderRef.current = recorder;
    startedAtRef.current = performance.now();
    timelineRef.current = buildTimeline();
    recorder.start(250);
    setRecording(true);
    startTicker();
  }

  function stopRecording() {
    const recorder = recorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      recorder.stop();
    }
    stopTicker();
  }

  async function uploadEnrollment(blob: Blob) {
    if (!blob.size) {
      setError("No enrollment video was recorded");
      return;
    }
    setUploading(true);
    setError(null);
    const form = new FormData();
    form.append("label", studentId.trim() || "demo-student");
    form.append("challenge_timeline_json", JSON.stringify(timelineRef.current));
    const extension = blob.type.includes("mp4") ? "mp4" : "webm";
    form.append("video", blob, `${studentId.trim() || "student"}-enrollment.${extension}`);
    try {
      const response = await fetch(`${API_BASE}/api/student-enrollment/video`, {
        method: "POST",
        body: form
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail ?? "Enrollment upload failed");
      }
      setResult(payload as StudentEnrollmentResult);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "Enrollment upload failed");
    } finally {
      setUploading(false);
    }
  }

  const ringStyle = {
    background: `conic-gradient(#6dff8d ${Math.round(progress * 360)}deg, rgba(255,255,255,0.22) 0deg)`
  };

  return (
    <main className="student-enroll-shell">
      <section className="student-camera">
        <video ref={videoRef} className="student-video" playsInline muted autoPlay />
        <div className="student-mask" />
        <div className="student-topbar">
          <button type="button" onClick={() => window.history.back()} className="student-link">Cancel</button>
          <span>SmartCampus ID</span>
        </div>
        <div className="face-guide" style={ringStyle}>
          <div className={`face-guide-inner ${recording ? "recording" : ""}`}>
            <div className="face-sheen" />
          </div>
          <div className="ring-ticks">
            {Array.from({ length: 64 }).map((_, index) => (
              <i
                key={index}
                className={index / 64 <= progress ? "active" : ""}
                style={{ "--tick-rotation": `${index * 5.625}deg` } as CSSProperties}
              />
            ))}
          </div>
        </div>
        <div className="student-instruction">
          <strong>{uploading ? "Verifying enrollment" : result ? (result.ok ? "Enrollment complete" : "Try again") : activeStep.step.title}</strong>
          <span>
            {uploading
              ? "Your laptop is checking pose, liveness, and AdaFace templates"
              : result
                ? result.ok
                  ? `${result.saved_embedding_count} templates saved for ${result.registered_label}`
                  : result.latest_rejection_reason ?? "The server could not collect enough accepted samples"
                : activeStep.step.instruction}
          </span>
          {recording ? (
            <div className="student-step-progress">
              <div style={{ width: `${Math.round(stepProgress * 100)}%` }} />
            </div>
          ) : null}
        </div>
      </section>

      <section className="student-control-sheet">
        <label className="student-field">
          <span>Student ID</span>
          <input value={studentId} onChange={(event) => setStudentId(event.target.value)} disabled={recording || uploading} />
        </label>

        <div className="student-buckets">
          {CAPTURE_STEPS.map((step) => (
            <div key={step.bucket} className={activeStep.step.bucket === step.bucket && recording ? "student-bucket active" : "student-bucket"}>
              <span>{formatBucket(step.bucket)}</span>
            </div>
          ))}
        </div>

        {permissionError ? <div className="student-alert">{permissionError}</div> : null}
        {error ? <div className="student-alert">{error}</div> : null}

        {result ? (
          <div className={result.ok ? "student-result ok" : "student-result failed"}>
            <div>
              <strong>{result.accepted_count}/{result.target_count}</strong>
              <span>accepted samples</span>
            </div>
            <div>
              <strong>{result.quality_score ?? "--"}</strong>
              <span>quality score</span>
            </div>
            <div>
              <strong>{result.template_embedding_count}</strong>
              <span>template vectors</span>
            </div>
            <div className="student-coverage">
              {result.coverage.map((bucket) => (
                <span key={bucket.bucket} className={bucket.completed ? "done" : ""}>
                  {formatBucket(bucket.bucket)} {bucket.accepted}/{bucket.target}
                </span>
              ))}
            </div>
          </div>
        ) : null}

        <button
          type="button"
          className="student-primary"
          onClick={recording ? stopRecording : startRecording}
          disabled={!cameraReady || uploading}
        >
          {recording ? "Finish capture" : uploading ? "Uploading" : "Start registration"}
        </button>
      </section>
    </main>
  );
}
