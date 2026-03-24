import { startTransition, useDeferredValue, useEffect, useRef, useState, useTransition } from "react";
import { BenchmarkLab } from "./BenchmarkLab";

type JobStatus = "idle" | "queued" | "running" | "completed" | "failed";
type SourceMode = "video" | "camera";
type Axis = "x" | "y";
type MatchStatus = "accepted" | "below_threshold" | "no_enrollment" | "incompatible_backend" | "no_sample";
type DecisionStatus = "accepted" | "hold" | "unknown";
type EnrollmentSessionStatus = "collecting" | "completed" | "failed" | "canceled";
type CameraRole = "standalone" | "inside_cam" | "outside_cam";

type SessionEvent = {
  track_id: number;
  label: string;
  direction: "entry" | "exit";
  occupancy: number;
  frame_index: number;
  timestamp_ms: number;
};

type RegisteredIdentity = { label: string; embedding_count: number };
type RuntimeInfo = { torch_cuda_available: boolean; torch_cuda_device: string | null; torch_version_cuda: string | null; error?: string };
type CameraDevice = { deviceId: string; label: string };
type BackendCameraDevice = { index: number; width: number; height: number; fps: number | null };
type EnrollmentCoverageBucket = {
  bucket: string;
  accepted: number;
  target: number;
  completed: boolean;
  active: boolean;
  instruction: string;
};

type EnrollmentSession = {
  track_id: number;
  label: string;
  embedding_backend: string;
  status: EnrollmentSessionStatus;
  accepted_count: number;
  target_count: number;
  quality_score: number | null;
  saved_embedding_count: number;
  template_embedding_count: number;
  coverage: EnrollmentCoverageBucket[];
  latest_rejection_reason: string | null;
  instruction: string;
  pose_target_bucket: string | null;
  pose_bucket: string | null;
  pose_verified: boolean;
  pose_yaw_deg: number | null;
  pose_pitch_deg: number | null;
  pose_roll_deg: number | null;
  pose_face_size: number | null;
  pose_reason: string | null;
  pose_streak_count: number;
  persisted: boolean;
  time_remaining_seconds: number;
};

type TrackDisplaySnapshot = {
  track_id: number;
  confidence: number;
  label: string;
  is_known: boolean;
  candidate_label: string | null;
  candidate_score: number | null;
  second_candidate_label: string | null;
  second_candidate_score: number | null;
  candidate_margin: number | null;
  decision_status: DecisionStatus;
  decision_label: string | null;
  decision_score: number | null;
  decision_reason: string;
  face_confidence: number;
  face_match_score: number | null;
  face_brightness_score: number;
  face_match_status: MatchStatus;
  face_rejection_reason: string | null;
  pose_bucket: string | null;
  pose_verified: boolean;
  pose_yaw_deg: number | null;
  pose_pitch_deg: number | null;
  pose_roll_deg: number | null;
  pose_face_size: number | null;
  pose_reason: string | null;
  face_hits: number;
  face_checks: number;
  face_checks_limit: number | null;
  face_checks_exhausted: boolean;
  registerable: boolean;
  sample_state: "none" | "live" | "stale";
  sample_age_frames: number | null;
  face_bbox: [number, number, number, number] | null;
  embedding_backend: string | null;
};

type TrackSnapshot = TrackDisplaySnapshot & {
  enrollment_session: EnrollmentSession | null;
};

type FrameTrackSnapshot = TrackDisplaySnapshot;

type FrameRecord = {
  frame_index: number;
  timestamp_ms: number;
  track_count: number;
  event_count: number;
  tracks: FrameTrackSnapshot[];
  events: SessionEvent[];
};

type RunConfig = {
  model: {
    preset_id: string;
    preset_label: string;
    yolo_model: string;
    tracker: string;
    person_confidence: number;
    face_backend: "insightface" | "opencv_sface";
    face_det_size: [number, number];
    face_providers: string[];
    opencv_face_detector: string | null;
    opencv_face_recognizer: string | null;
  };
  doorway: { axis: Axis; outside_max: number; inside_min: number; stable_frames: number };
  face: {
    min_face_size: number;
    min_det_score: number;
    min_blur_score: number;
    hold_threshold: number;
    match_threshold: number;
    match_margin: number;
    min_track_face_hits: number;
    max_face_checks_per_track: number | null;
    face_check_interval: number;
    enrollment_pose: {
      enabled: boolean;
      frontal_yaw_max_deg: number;
      frontal_pitch_max_deg: number;
      frontal_roll_max_deg: number;
      side_yaw_min_deg: number;
      side_pitch_max_deg: number;
      side_roll_max_deg: number;
      vertical_pitch_min_deg: number;
      vertical_roll_max_deg: number;
      depth_face_size_delta_ratio: number;
      pose_stability_frames: number;
    };
  };
  camera: {
    room_id: string;
    camera_role: CameraRole;
    camera_name: string;
    calibration_profile: string;
  };
};

type JobResponse = {
  job_id: string;
  status: JobStatus;
  error: string | null;
  input_video_name: string;
  frame_count: number;
  events: SessionEvent[];
  output_video_url: string | null;
  frame_url: string | null;
  frame_history_url: string | null;
  tracks: TrackSnapshot[];
  config?: RunConfig;
  source_kind: SourceMode;
};

type ModelPreset = {
  id: string;
  label: string;
  description: string;
  available: boolean;
  reason: string | null;
  config: RunConfig;
};

type RecentRun = {
  jobId: string;
  status: JobStatus;
  presetLabel: string;
  sourceName: string;
  eventsCount: number;
  knownTracks: number;
  guestTracks: number;
  faceHits: number;
  faceChecks: number;
};

type EnrollmentResponse = {
  identities?: RegisteredIdentity[];
  embedding_backend?: string | null;
};

type EnrollmentCommitResponse = EnrollmentResponse & {
  session: EnrollmentSession;
  registered_label: string;
  saved_embeddings: number;
};

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "http://127.0.0.1:8000";
const LEGACY_INSIGHTFACE_BACKEND = "insightface-buffalo_l";
const PREVIEW_UPLOAD_MAX_WIDTH = 1280;
const PREVIEW_CAPTURE_CONSTRAINTS = {
  width: { ideal: 1280, max: 1280 },
  height: { ideal: 720, max: 720 },
  frameRate: { ideal: 30, min: 15, max: 30 }
} satisfies MediaTrackConstraints;

function formatMs(value: number): string {
  const totalSeconds = Math.floor(value / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

function formatScore(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "--";
  return value.toFixed(2);
}

function backendIdForFaceBackend(faceBackend: RunConfig["model"]["face_backend"]): string {
  return faceBackend === "opencv_sface" ? "opencv-yunet-sface" : LEGACY_INSIGHTFACE_BACKEND;
}

function getBackendCameraLabel(device: BackendCameraDevice, browserCamera?: CameraDevice): string {
  const base = `Index ${device.index}`;
  const browserLabel = browserCamera?.label?.trim();
  const dimensions = device.width && device.height ? `reported ${device.width}x${device.height}` : "reported stream";
  if (browserLabel) {
    return `${base} · ${browserLabel} · ${dimensions}`;
  }
  return `${base} · ${dimensions}`;
}

function parseEnrollmentJson(text: string): { identities: RegisteredIdentity[]; embedding_backend: string | null } {
  const payload = JSON.parse(text) as {
    embedding_backend?: string | null;
    identities?: Array<{ label?: string; embeddings?: unknown[] }>;
  };
  const identities = (payload.identities ?? [])
    .map((entry) => ({
      label: entry.label?.trim() ?? "",
      embedding_count: Array.isArray(entry.embeddings) ? entry.embeddings.length : 0
    }))
    .filter((entry) => entry.label.length > 0);
  return {
    identities,
    embedding_backend: payload.embedding_backend ?? (identities.length ? LEGACY_INSIGHTFACE_BACKEND : null)
  };
}

function getMatchValue(track: TrackDisplaySnapshot): string {
  if (track.face_match_status === "no_enrollment") return "No enroll";
  if (track.face_match_status === "incompatible_backend") return "Wrong set";
  if (track.face_match_status === "no_sample" || !track.registerable) return "--";
  if (track.candidate_label && track.face_match_score !== null) {
    return `${track.candidate_label} ${track.face_match_score.toFixed(2)}${track.face_match_status === "below_threshold" ? " rej" : ""}`;
  }
  return formatScore(track.face_match_score);
}

function getDecisionTone(track: TrackDisplaySnapshot): "known" | "hold" | "guest" {
  if (track.decision_status === "accepted" || track.is_known) return "known";
  if (track.decision_status === "hold") return "hold";
  return "guest";
}

function getDecisionBadge(track: TrackDisplaySnapshot): string {
  if (track.decision_status === "accepted" || track.is_known) return "accepted";
  if (track.decision_status === "hold") return "hold";
  return "unknown";
}

function getFreshFaceValue(track: TrackDisplaySnapshot, faceCheckInterval: number): string {
  if (!track.registerable) return "none";
  if (track.sample_state === "live") return "live";
  if (track.sample_age_frames !== null && track.sample_age_frames < faceCheckInterval) return "recent";
  if (track.face_checks_exhausted) return "paused";
  return "stale";
}

function formatSampleState(track: TrackDisplaySnapshot, faceCheckInterval: number): string {
  if (!track.registerable) return "No usable face sample yet";
  if (track.sample_state === "live") return "Live usable face sample";
  if (track.sample_age_frames === null) return "Usable face sample available";
  const freshness = track.sample_age_frames < faceCheckInterval ? "recent cached face sample" : "stale cached face sample";
  const ageLabel = track.sample_age_frames === 1 ? "1 frame" : `${track.sample_age_frames} frames`;
  return `${freshness} from ${ageLabel} ago`;
}

function formatTrackReadiness(track: TrackDisplaySnapshot, faceCheckInterval: number): string {
  const freshFace = getFreshFaceValue(track, faceCheckInterval);
  if (track.embedding_backend === null) return "No embedding backend on this track yet";
  if (!track.registerable) return "Waiting for the first usable face sample";
  if (freshFace === "live" || freshFace === "recent") return "Usable face sample ready for enrollment";
  if (freshFace === "paused") return "Sampling paused by track cap";
  return "Waiting for a fresh face sample";
}

function formatDecisionHeadline(track: TrackDisplaySnapshot): string {
  const label = track.decision_label ?? (track.is_known ? track.label : null);
  if (track.decision_status === "accepted" || track.is_known) {
    return label ? `${label} accepted` : "Accepted";
  }
  if (track.decision_status === "hold") {
    return label ? `${label} on hold` : "Holding for more evidence";
  }
  return "Unknown until evidence improves";
}

function summarizeRun(jobId: string, config: RunConfig, sourceName: string, status: JobStatus, events: SessionEvent[], tracks: TrackSnapshot[]): RecentRun {
  return {
    jobId,
    status,
    presetLabel: config.model.preset_label,
    sourceName,
    eventsCount: events.length,
    knownTracks: tracks.filter((track) => track.is_known).length,
    guestTracks: tracks.filter((track) => !track.is_known).length,
    faceHits: tracks.reduce((total, track) => total + track.face_hits, 0),
    faceChecks: tracks.reduce((total, track) => total + track.face_checks, 0)
  };
}

function getSessionStateLabel(session: EnrollmentSession): string {
  if (session.persisted) return "saved";
  if (session.status === "completed") return "ready to save";
  if (session.status === "failed") return "needs restart";
  if (session.status === "canceled") return "canceled";
  return "collecting";
}

function getSessionProgress(session: EnrollmentSession): number {
  if (!session.target_count) return 0;
  return Math.min(100, (session.accepted_count / session.target_count) * 100);
}

function formatCoverageLabel(bucket: string): string {
  if (bucket === "frontal") return "Frontal";
  if (bucket === "left") return "Left";
  if (bucket === "right") return "Right";
  if (bucket === "vertical") return "Tilt";
  if (bucket === "depth") return "Depth";
  return bucket;
}

function formatPoseBucket(bucket: string | null | undefined): string {
  if (!bucket) return "--";
  if (bucket === "frontal") return "Frontal";
  if (bucket === "left") return "Left";
  if (bucket === "right") return "Right";
  if (bucket === "vertical") return "Tilt";
  if (bucket === "depth") return "Depth";
  if (bucket === "unknown") return "Unknown";
  return bucket;
}

function formatPoseSummary(track: TrackDisplaySnapshot): string {
  const bucket = formatPoseBucket(track.pose_bucket);
  if (!track.pose_bucket && track.pose_yaw_deg === null && track.pose_pitch_deg === null && track.pose_roll_deg === null) {
    return "--";
  }
  if (track.pose_verified) {
    return `${bucket} ok`;
  }
  return `${bucket} hold`;
}

function formatEnrollmentPoseSummary(session: EnrollmentSession): string {
  const target = formatPoseBucket(session.pose_target_bucket);
  const current = formatPoseBucket(session.pose_bucket);
  if (!session.pose_target_bucket && !session.pose_bucket && !session.pose_reason) {
    return "Pose waiting";
  }
  return `target ${target} · current ${current} · ${session.pose_verified ? "verified" : "not verified"}`;
}

function findClosestFrameIndex(frames: FrameRecord[], timestampMs: number): number {
  if (!frames.length) return 0;
  let low = 0;
  let high = frames.length - 1;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (frames[mid].timestamp_ms < timestampMs) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  if (low === 0) return 0;
  const previous = frames[low - 1];
  const current = frames[low];
  return Math.abs(current.timestamp_ms - timestampMs) < Math.abs(previous.timestamp_ms - timestampMs) ? low : low - 1;
}

function formatFrameSummary(frame: FrameRecord | null): string {
  if (!frame) return "No frame selected";
  return `Frame ${frame.frame_index} · ${formatMs(frame.timestamp_ms)} · ${frame.track_count} tracks`;
}

function getEnrollmentQualityLabel(score: number | null): string {
  if (score === null) return "Not scored";
  if (score >= 0.82) return "Strong";
  if (score >= 0.68) return "Good";
  if (score >= 0.52) return "Usable";
  return "Weak";
}

function getEnrollmentQualityTone(score: number | null): "strong" | "good" | "weak" {
  if (score === null) return "weak";
  if (score >= 0.82) return "strong";
  if (score >= 0.68) return "good";
  return "weak";
}

function inferBackendIndexForPreview(
  previewDeviceId: string,
  browserDevices: CameraDevice[],
  backendDevices: BackendCameraDevice[]
): number | null {
  if (!previewDeviceId) return null;
  const previewOrdinal = browserDevices.findIndex((device) => device.deviceId === previewDeviceId);
  if (previewOrdinal < 0) return null;
  return backendDevices[previewOrdinal]?.index ?? previewOrdinal;
}

function buildPreviewConstraints(previewDeviceId: string): MediaTrackConstraints {
  return previewDeviceId
    ? { deviceId: { exact: previewDeviceId }, ...PREVIEW_CAPTURE_CONSTRAINTS }
    : { ...PREVIEW_CAPTURE_CONSTRAINTS };
}

export default function App() {
  const [sourceMode, setSourceMode] = useState<SourceMode>("video");
  const [axis, setAxis] = useState<Axis>("x");
  const [outsideMax, setOutsideMax] = useState(0.4);
  const [insideMin, setInsideMin] = useState(0.6);
  const [stableFrames, setStableFrames] = useState(3);
  const [personConfidence, setPersonConfidence] = useState(0.3);
  const [holdThreshold, setHoldThreshold] = useState(0.42);
  const [matchThreshold, setMatchThreshold] = useState(0.5);
  const [matchMargin, setMatchMargin] = useState(0.06);
  const [minFaceSize, setMinFaceSize] = useState(70);
  const [faceCheckInterval, setFaceCheckInterval] = useState(3);
  const [roomId, setRoomId] = useState("");
  const [cameraRole, setCameraRole] = useState<CameraRole>("standalone");
  const [cameraName, setCameraName] = useState("");
  const [calibrationProfile, setCalibrationProfile] = useState("");
  const [cameraIndex, setCameraIndex] = useState(0);
  const [cameraDevices, setCameraDevices] = useState<CameraDevice[]>([]);
  const [backendCameraDevices, setBackendCameraDevices] = useState<BackendCameraDevice[]>([]);
  const [previewDeviceId, setPreviewDeviceId] = useState("");
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoName, setVideoName] = useState("No source loaded");
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [outputVideoUrl, setOutputVideoUrl] = useState<string | null>(null);
  const [liveFrameUrl, setLiveFrameUrl] = useState<string | null>(null);
  const [liveFrameReady, setLiveFrameReady] = useState(false);
  const [stageAspectRatio, setStageAspectRatio] = useState("16 / 9");
  const [events, setEvents] = useState<SessionEvent[]>([]);
  const [tracks, setTracks] = useState<TrackSnapshot[]>([]);
  const [registeredIdentities, setRegisteredIdentities] = useState<RegisteredIdentity[]>([]);
  const [enrollmentBackend, setEnrollmentBackend] = useState<string | null>(null);
  const [trackDrafts, setTrackDrafts] = useState<Record<number, string>>({});
  const [trackLabels, setTrackLabels] = useState<Record<number, string>>({});
  const [renameDrafts, setRenameDrafts] = useState<Record<string, string>>({});
  const [enrollmentFile, setEnrollmentFile] = useState<File | null>(null);
  const [enrollmentName, setEnrollmentName] = useState("No enrollment file selected");
  const [loadedEnrollmentBackend, setLoadedEnrollmentBackend] = useState<string | null>(null);
  const [loadedEnrollmentCount, setLoadedEnrollmentCount] = useState(0);
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<JobStatus>("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [backendReady, setBackendReady] = useState(false);
  const [runtime, setRuntime] = useState<RuntimeInfo | null>(null);
  const [presets, setPresets] = useState<ModelPreset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState("");
  const [recentRuns, setRecentRuns] = useState<RecentRun[]>([]);
  const [activeRunConfig, setActiveRunConfig] = useState<RunConfig | null>(null);
  const [openTooltipId, setOpenTooltipId] = useState<string | null>(null);
  const [frameHistory, setFrameHistory] = useState<FrameRecord[]>([]);
  const [frameHistoryLoading, setFrameHistoryLoading] = useState(false);
  const [frameHistoryError, setFrameHistoryError] = useState<string | null>(null);
  const [selectedFrameIndex, setSelectedFrameIndex] = useState(0);
  const [processedFrameReady, setProcessedFrameReady] = useState(false);
  const [isPending, startUiTransition] = useTransition();
  const liveVideoRef = useRef<HTMLVideoElement | null>(null);
  const reviewVideoRef = useRef<HTMLVideoElement | null>(null);
  const previewUploadVideoRef = useRef<HTMLVideoElement | null>(null);
  const previewStreamRef = useRef<MediaStream | null>(null);
  const previewUploadIntervalRef = useRef<number | null>(null);
  const previewUploadCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const previewUploadInFlightRef = useRef(false);
  const deferredEvents = useDeferredValue(events);

  const selectedPreset = presets.find((preset) => preset.id === selectedPresetId) ?? null;
  const selectedBackendId = selectedPreset ? backendIdForFaceBackend(selectedPreset.config.model.face_backend) : null;
  const activeRunBackendId = activeRunConfig ? backendIdForFaceBackend(activeRunConfig.model.face_backend) : null;
  const enrollmentTargetBackendId = activeRunBackendId ?? selectedBackendId;
  const isRunning = jobStatus === "running" || jobStatus === "queued";
  const activePreview = sourceMode === "video" ? videoUrl : outputVideoUrl ?? videoUrl;
  const activeLivePreview = sourceMode === "camera" ? liveFrameUrl : null;
  const activeFaceInterval = activeRunConfig?.face.face_check_interval ?? faceCheckInterval;
  const selectedFrame = frameHistory[selectedFrameIndex] ?? null;
  const selectedProcessedFrameUrl =
    sourceMode === "video" && jobId && selectedFrame
      ? `${API_BASE}/api/jobs/${jobId}/frames/${selectedFrame.frame_index}/image?t=${selectedFrame.frame_index}`
      : null;
  const loadedEnrollmentMismatch = Boolean(loadedEnrollmentBackend && selectedBackendId && loadedEnrollmentBackend !== selectedBackendId);
  const runBlockReason = !backendReady
    ? "Backend is not reachable."
    : !selectedPreset
      ? "Choose a model preset first."
      : !selectedPreset.available
        ? selectedPreset.reason ?? "Selected preset is unavailable."
        : sourceMode === "video" && !videoFile
          ? "Load a source video or switch to live camera."
          : null;

  function applyPreviewDevice(nextPreviewDeviceId: string, browserDevices = cameraDevices, backendDevices = backendCameraDevices) {
    setPreviewDeviceId(nextPreviewDeviceId);
    const inferredIndex = inferBackendIndexForPreview(nextPreviewDeviceId, browserDevices, backendDevices);
    if (inferredIndex !== null) {
      setCameraIndex(inferredIndex);
    }
  }

  function applyBackendIndex(nextCameraIndex: number, browserDevices = cameraDevices, backendDevices = backendCameraDevices) {
    setCameraIndex(nextCameraIndex);
    const backendOrdinal = backendDevices.findIndex((device) => device.index === nextCameraIndex);
    const previewOrdinal = backendOrdinal >= 0 ? backendOrdinal : nextCameraIndex;
    const mappedPreview = browserDevices[previewOrdinal];
    if (mappedPreview?.deviceId && mappedPreview.deviceId !== previewDeviceId) {
      setPreviewDeviceId(mappedPreview.deviceId);
    }
  }

  function syncPreviewStreamTargets(mediaStream: MediaStream | null) {
    if (liveVideoRef.current) {
      liveVideoRef.current.srcObject = mediaStream;
      if (mediaStream) {
        void liveVideoRef.current.play().catch(() => undefined);
      }
    }
    if (previewUploadVideoRef.current) {
      previewUploadVideoRef.current.srcObject = mediaStream;
      if (mediaStream) {
        void previewUploadVideoRef.current.play().catch(() => undefined);
      }
    }
  }

  function stopPreviewUpload() {
    if (previewUploadIntervalRef.current !== null) {
      window.clearInterval(previewUploadIntervalRef.current);
      previewUploadIntervalRef.current = null;
    }
    previewUploadInFlightRef.current = false;
  }

  function resetLiveRunView() {
    stopPreviewUpload();
    setLiveFrameUrl(null);
    setLiveFrameReady(false);
  }

  async function startPreviewUpload(nextJobId: string) {
    const stream = previewStreamRef.current;
    const video = previewUploadVideoRef.current;
    if (!stream || !video) {
      throw new Error("Browser preview stream is not ready yet.");
    }

    stopPreviewUpload();
    const canvas = previewUploadCanvasRef.current ?? document.createElement("canvas");
    previewUploadCanvasRef.current = canvas;

    const uploadFrame = async () => {
      if (previewUploadInFlightRef.current || !previewStreamRef.current) {
        return;
      }

      previewUploadInFlightRef.current = true;
      try {
        const context = canvas.getContext("2d");
        if (!context) {
          return;
        }

        const activeVideo = previewUploadVideoRef.current;
        if (
          !activeVideo
          || activeVideo.readyState < HTMLMediaElement.HAVE_CURRENT_DATA
          || !activeVideo.videoWidth
          || !activeVideo.videoHeight
        ) {
          return;
        }

        const scale = activeVideo.videoWidth > PREVIEW_UPLOAD_MAX_WIDTH
          ? PREVIEW_UPLOAD_MAX_WIDTH / activeVideo.videoWidth
          : 1;
        canvas.width = Math.max(1, Math.round(activeVideo.videoWidth * scale));
        canvas.height = Math.max(1, Math.round(activeVideo.videoHeight * scale));
        context.drawImage(activeVideo, 0, 0, canvas.width, canvas.height);

        const blob = await new Promise<Blob | null>((resolve) => {
          canvas.toBlob(resolve, "image/jpeg", 0.95);
        });
        if (!blob) {
          return;
        }

        const formData = new FormData();
        formData.append("frame", blob, "preview.jpg");
        formData.append("timestamp_ms", String(Date.now()));
        const response = await fetch(`${API_BASE}/api/jobs/${nextJobId}/preview-frame`, {
          method: "POST",
          body: formData
        });
        if (!response.ok) {
          throw new Error(`Preview upload failed (${response.status}).`);
        }
      } finally {
        previewUploadInFlightRef.current = false;
      }
    };

    await uploadFrame();
    previewUploadIntervalRef.current = window.setInterval(() => {
      void uploadFrame().catch((error) => {
        stopPreviewUpload();
        setErrorMessage(error instanceof Error ? error.message : "Preview upload failed.");
      });
    }, 80);
  }

  const configObject: RunConfig = selectedPreset
    ? {
        model: { ...selectedPreset.config.model, person_confidence: personConfidence },
        doorway: {
          axis,
          outside_max: Number(outsideMax.toFixed(2)),
          inside_min: Number(insideMin.toFixed(2)),
          stable_frames: stableFrames
        },
        face: {
          ...selectedPreset.config.face,
          min_face_size: minFaceSize,
          hold_threshold: holdThreshold,
          match_threshold: matchThreshold,
          match_margin: matchMargin,
          face_check_interval: faceCheckInterval
        },
        camera: {
          ...selectedPreset.config.camera,
          room_id: roomId,
          camera_role: cameraRole,
          camera_name: cameraName,
          calibration_profile: calibrationProfile
        }
      }
    : {
        model: {
          preset_id: "none",
          preset_label: "No preset",
          yolo_model: "yolo11n.pt",
          tracker: "bytetrack.yaml",
          person_confidence: personConfidence,
          face_backend: "insightface",
          face_det_size: [640, 640],
          face_providers: ["CUDAExecutionProvider", "CPUExecutionProvider"],
          opencv_face_detector: null,
          opencv_face_recognizer: null
        },
        doorway: { axis, outside_max: outsideMax, inside_min: insideMin, stable_frames: stableFrames },
          face: {
            min_face_size: minFaceSize,
            min_det_score: 0.6,
            min_blur_score: 20,
            hold_threshold: holdThreshold,
            match_threshold: matchThreshold,
            match_margin: matchMargin,
            min_track_face_hits: 2,
            max_face_checks_per_track: null,
            face_check_interval: faceCheckInterval,
            enrollment_pose: {
              enabled: true,
              frontal_yaw_max_deg: 12,
              frontal_pitch_max_deg: 10,
              frontal_roll_max_deg: 12,
              side_yaw_min_deg: 18,
              side_pitch_max_deg: 14,
              side_roll_max_deg: 15,
              vertical_pitch_min_deg: 12,
              vertical_roll_max_deg: 16,
              depth_face_size_delta_ratio: 0.12,
              pose_stability_frames: 2
            }
          },
        camera: {
          room_id: roomId,
          camera_role: cameraRole,
          camera_name: cameraName,
          calibration_profile: calibrationProfile
        }
      };

  const configPreview = JSON.stringify(configObject, null, 2);

  function applyPresetDraft(preset: ModelPreset) {
    setSelectedPresetId(preset.id);
    setPersonConfidence(preset.config.model.person_confidence);
    setHoldThreshold(preset.config.face.hold_threshold);
    setMatchThreshold(preset.config.face.match_threshold);
    setMatchMargin(preset.config.face.match_margin);
    setMinFaceSize(preset.config.face.min_face_size);
    setFaceCheckInterval(preset.config.face.face_check_interval);
    setRoomId(preset.config.camera.room_id);
    setCameraRole(preset.config.camera.camera_role);
    setCameraName(preset.config.camera.camera_name);
    setCalibrationProfile(preset.config.camera.calibration_profile);
  }

  function updateTrackSession(trackId: number, session: EnrollmentSession | null) {
    startTransition(() => {
      setTracks((previous) =>
        previous.map((track) => (track.track_id === trackId ? { ...track, enrollment_session: session } : track))
      );
    });
  }

  async function refreshBackendState(backendId?: string | null) {
    const [healthResponse, runtimeResponse] = await Promise.allSettled([
      fetch(`${API_BASE}/api/health`),
      fetch(`${API_BASE}/api/runtime`)
    ]);

    setBackendReady(healthResponse.status === "fulfilled" && healthResponse.value.ok);

    if (runtimeResponse.status === "fulfilled" && runtimeResponse.value.ok) {
      const payload = (await runtimeResponse.value.json()) as RuntimeInfo;
      setRuntime(payload);
    }

    if (!backendId) {
      return;
    }

    const enrollmentResponse = await fetch(
      `${API_BASE}/api/enrollment?embedding_backend=${encodeURIComponent(backendId)}`
    );
    if (!enrollmentResponse.ok) {
      throw new Error(`Unable to load backend enrollment (${enrollmentResponse.status}).`);
    }

    const payload = (await enrollmentResponse.json()) as EnrollmentResponse;
    startTransition(() => {
      setRegisteredIdentities(payload.identities ?? []);
      setEnrollmentBackend(payload.embedding_backend ?? backendId);
    });
  }

  async function refreshPresets() {
    const response = await fetch(`${API_BASE}/api/model-presets`);
    if (!response.ok) throw new Error(`Unable to load model presets (${response.status}).`);
    const payload = (await response.json()) as { presets: ModelPreset[] };
    startTransition(() => {
      setPresets(payload.presets ?? []);
      if (!selectedPresetId && payload.presets?.length) {
        applyPresetDraft(payload.presets.find((preset) => preset.available) ?? payload.presets[0]);
      }
    });
  }

  async function refreshBrowserDevices() {
    const cameras = navigator.mediaDevices?.enumerateDevices
      ? await navigator.mediaDevices.enumerateDevices().then((devices) =>
          devices
            .filter((device) => device.kind === "videoinput")
            .map((device, index) => ({ deviceId: device.deviceId, label: device.label || `Camera ${index}` }))
        )
      : [];

    setCameraDevices(cameras);
    if (!previewDeviceId && cameras.length) {
      applyPreviewDevice(cameras[0].deviceId, cameras, backendCameraDevices);
    }
  }

  async function refreshBackendCameraDevices() {
    const response = await fetch(`${API_BASE}/api/runtime/cameras?max_index=8`);
    if (!response.ok) throw new Error(`Unable to load backend cameras (${response.status}).`);
    const payload = (await response.json()) as { cameras?: BackendCameraDevice[] };
    const backendCameras = payload.cameras ?? [];
    setBackendCameraDevices(backendCameras);
    const inferredIndex = inferBackendIndexForPreview(previewDeviceId, cameraDevices, backendCameras);
    if (inferredIndex !== null) {
      setCameraIndex(inferredIndex);
    } else if (backendCameras.length && !backendCameras.some((device) => device.index === cameraIndex)) {
      setCameraIndex(backendCameras[0].index);
    }
  }

  async function refreshCameraDevices() {
    await refreshBrowserDevices();
  }

  useEffect(() => {
    refreshPresets().catch((error) => setErrorMessage(error instanceof Error ? error.message : "Unable to load model presets."));
    refreshBackendState().catch(() => setBackendReady(false));
    refreshBrowserDevices().catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!selectedBackendId) return;
    refreshBackendState(selectedBackendId).catch((error) => {
      setErrorMessage(error instanceof Error ? error.message : "Unable to refresh backend state.");
    });
  }, [selectedBackendId]);

  useEffect(() => {
    if (sourceMode !== "camera" || outputVideoUrl) return;
    navigator.mediaDevices
      .getUserMedia({ video: buildPreviewConstraints(previewDeviceId), audio: false })
      .then((mediaStream) => {
        previewStreamRef.current = mediaStream;
        syncPreviewStreamTargets(mediaStream);
        const [videoTrack] = mediaStream.getVideoTracks();
        const settings = videoTrack?.getSettings?.();
        if (settings?.width && settings?.height) {
          updateStageAspectRatio(settings.width, settings.height);
        }
      })
      .catch(() => setErrorMessage("Unable to access webcam preview in the browser."));

    return () => {
      stopPreviewUpload();
      stopPreviewStream();
      syncPreviewStreamTargets(null);
    };
  }, [outputVideoUrl, previewDeviceId, sourceMode]);

  useEffect(() => {
    if (!jobId || !isRunning || !activeRunConfig) return;
    const interval = window.setInterval(async () => {
      const response = await fetch(`${API_BASE}/api/jobs/${jobId}`);
      if (!response.ok) return;
      const payload = (await response.json()) as JobResponse;
      startTransition(() => {
        setJobStatus(payload.status);
        setErrorMessage(payload.error);
        setVideoName(payload.input_video_name);
        setEvents(payload.events);
        setTracks(payload.tracks ?? []);
        if (payload.config) setActiveRunConfig(payload.config);
        if (payload.output_video_url) setOutputVideoUrl(`${API_BASE}${payload.output_video_url}`);
        if (payload.frame_url) setLiveFrameUrl(`${API_BASE}${payload.frame_url}?t=${Date.now()}`);
        setRecentRuns((previous) =>
          [
            summarizeRun(
              payload.job_id,
              payload.config ?? activeRunConfig,
              payload.input_video_name,
              payload.status,
              payload.events,
              payload.tracks ?? []
            ),
            ...previous.filter((run) => run.jobId !== payload.job_id)
          ].slice(0, 6)
        );
      });
    }, 900);
    return () => window.clearInterval(interval);
  }, [activeRunConfig, isRunning, jobId]);

  useEffect(() => {
    if (!jobId || !isRunning) return;
    const interval = window.setInterval(async () => {
      const response = await fetch(`${API_BASE}/api/jobs/${jobId}/tracks`);
      if (!response.ok) return;
      const payload = (await response.json()) as { tracks: TrackSnapshot[] };
      startTransition(() => setTracks(payload.tracks ?? []));
    }, 250);
    return () => window.clearInterval(interval);
  }, [jobId, isRunning]);

  useEffect(() => {
    if (sourceMode !== "video" || !jobId || jobStatus !== "completed") {
      return;
    }

    const controller = new AbortController();
    setFrameHistoryLoading(true);
    setFrameHistoryError(null);

    fetch(`${API_BASE}/api/jobs/${jobId}/frames?start=0&limit=5000`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) {
          throw new Error(`Unable to load frame history (${response.status}).`);
        }
        return response.json() as Promise<{ frames?: FrameRecord[]; frame_count?: number }>;
      })
      .then((payload) => {
        const frames = (payload.frames ?? []).slice().sort((left, right) => left.frame_index - right.frame_index);
        const currentTimeMs = reviewVideoRef.current ? reviewVideoRef.current.currentTime * 1000 : 0;
        const initialIndex = frames.length ? findClosestFrameIndex(frames, currentTimeMs) : 0;
        startTransition(() => {
          setFrameHistory(frames);
          setSelectedFrameIndex(initialIndex);
          setFrameHistoryLoading(false);
        });
      })
      .catch((error) => {
        if ((error as { name?: string }).name === "AbortError") {
          return;
        }
        setFrameHistoryLoading(false);
        setFrameHistoryError(error instanceof Error ? error.message : "Unable to load frame history.");
      });

    return () => controller.abort();
  }, [jobId, jobStatus, sourceMode]);

  useEffect(() => {
    setProcessedFrameReady(false);
  }, [selectedProcessedFrameUrl]);

  useEffect(() => {
    if (!jobId || sourceMode !== "camera" || !isRunning) return;
    const interval = window.setInterval(() => {
      setLiveFrameUrl(`${API_BASE}/api/jobs/${jobId}/frame?t=${Date.now()}`);
    }, 120);
    return () => window.clearInterval(interval);
  }, [jobId, sourceMode, isRunning]);

  useEffect(() => {
    if (!isRunning) {
      resetLiveRunView();
    }
  }, [isRunning]);

  useEffect(() => {
    setTrackDrafts((previous) => {
      const next: Record<number, string> = {};
      for (const track of tracks) {
        const sessionLabel = track.enrollment_session?.label;
        next[track.track_id] = previous[track.track_id] ?? sessionLabel ?? (track.is_known ? track.label : "");
      }
      return next;
    });

    setTrackLabels((previous) => {
      const next: Record<number, string> = {};
      for (const track of tracks) {
        const override = previous[track.track_id];
        if (override && (track.is_known || track.label === override || track.enrollment_session?.persisted)) {
          next[track.track_id] = override;
        } else if (track.is_known) {
          next[track.track_id] = track.label;
        }
      }
      return next;
    });
  }, [tracks]);

  useEffect(() => {
    setRenameDrafts((previous) => {
      const next: Record<string, string> = {};
      for (const identity of registeredIdentities) {
        next[identity.label] = previous[identity.label] ?? identity.label;
      }
      return next;
    });
  }, [registeredIdentities]);

  function stopPreviewStream() {
    const stream = previewStreamRef.current;
    if (!stream) return;
    for (const track of stream.getTracks()) track.stop();
    previewStreamRef.current = null;
    syncPreviewStreamTargets(null);
  }

  function updateStageAspectRatio(width: number, height: number) {
    if (!width || !height) return;
    setStageAspectRatio(`${width} / ${height}`);
  }

  function syncFrameSelectionFromVideoTime(videoElement: HTMLVideoElement) {
    if (!frameHistory.length) return;
    const nextIndex = findClosestFrameIndex(frameHistory, videoElement.currentTime * 1000);
    setSelectedFrameIndex((previous) => (previous === nextIndex ? previous : nextIndex));
  }

  function seekToFrameIndex(nextIndex: number) {
    if (!frameHistory.length) return;
    const clampedIndex = Math.min(frameHistory.length - 1, Math.max(0, nextIndex));
    setSelectedFrameIndex(clampedIndex);
    const frame = frameHistory[clampedIndex];
    const videoElement = reviewVideoRef.current;
    if (videoElement && frame) {
      videoElement.currentTime = Math.max(0, frame.timestamp_ms / 1000);
    }
  }

  function loadVideo(file: File) {
    startTransition(() => {
      setSourceMode("video");
      setVideoFile(file);
      setVideoName(file.name);
      setOutputVideoUrl(null);
      setLiveFrameUrl(null);
      setJobStatus("idle");
      setStageAspectRatio("16 / 9");
      setErrorMessage(null);
      setEvents([]);
      setTracks([]);
      setFrameHistory([]);
      setFrameHistoryLoading(false);
      setFrameHistoryError(null);
      setSelectedFrameIndex(0);
      setProcessedFrameReady(false);
      setVideoUrl((previous) => {
        if (previous) URL.revokeObjectURL(previous);
        return URL.createObjectURL(file);
      });
    });
  }

  function handleVideoChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file) loadVideo(file);
  }

  function handleEnrollmentChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;

    file
      .text()
      .then((text) => {
        const parsed = parseEnrollmentJson(text);
        startTransition(() => {
          setEnrollmentFile(file);
          setEnrollmentName(file.name);
          setLoadedEnrollmentBackend(parsed.embedding_backend);
          setLoadedEnrollmentCount(parsed.identities.length);
          setErrorMessage(null);
        });
      })
      .catch(() => setErrorMessage("Unable to read enrollment JSON."));
  }

  async function saveEnrollmentToBackend() {
    if (!enrollmentFile) {
      setErrorMessage("Choose an enrollment JSON first.");
      return;
    }

    const targetBackend = loadedEnrollmentBackend ?? selectedBackendId;
    if (!targetBackend) {
      setErrorMessage("Choose a model preset before loading enrollment memory.");
      return;
    }
    if (loadedEnrollmentBackend && selectedBackendId && loadedEnrollmentBackend !== selectedBackendId) {
      setErrorMessage(`Enrollment file backend '${loadedEnrollmentBackend}' does not match selected backend '${selectedBackendId}'.`);
      return;
    }

    const formData = new FormData();
    formData.append("enrollment", enrollmentFile);
    formData.append("embedding_backend", targetBackend);

    const response = await fetch(`${API_BASE}/api/enrollment`, { method: "POST", body: formData });
    if (!response.ok) {
      setErrorMessage(`Unable to store enrollment in backend memory (${response.status}).`);
      return;
    }

    const payload = (await response.json()) as EnrollmentResponse;
    startTransition(() => {
      setRegisteredIdentities(payload.identities ?? []);
      setEnrollmentBackend(payload.embedding_backend ?? targetBackend);
      setErrorMessage(null);
    });
  }

  async function clearRegistered() {
    const targetBackend = selectedBackendId ?? enrollmentBackend;
    if (!targetBackend) {
      setErrorMessage("Choose a model preset before clearing backend enrollment.");
      return;
    }

    const formData = new FormData();
    formData.append("embedding_backend", targetBackend);

    const response = await fetch(`${API_BASE}/api/enrollment/clear`, { method: "POST", body: formData });
    if (!response.ok) {
      setErrorMessage(`Unable to clear enrollment (${response.status}).`);
      return;
    }

    const payload = (await response.json()) as EnrollmentResponse;
    startTransition(() => {
      setRegisteredIdentities(payload.identities ?? []);
      setEnrollmentBackend(payload.embedding_backend ?? targetBackend);
      setErrorMessage(null);
    });
  }

  async function renameRegistered(label: string) {
    const targetBackend = selectedBackendId ?? enrollmentBackend;
    const nextLabel = renameDrafts[label]?.trim();
    if (!targetBackend || !nextLabel || nextLabel === label) return;

    const formData = new FormData();
    formData.append("old_label", label);
    formData.append("new_label", nextLabel);
    formData.append("embedding_backend", targetBackend);

    const response = await fetch(`${API_BASE}/api/enrollment/rename`, { method: "POST", body: formData });
    if (!response.ok) {
      setErrorMessage(`Unable to rename ${label} (${response.status}).`);
      return;
    }

    const payload = (await response.json()) as EnrollmentResponse;
    startTransition(() => {
      setRegisteredIdentities(payload.identities ?? []);
      setEnrollmentBackend(payload.embedding_backend ?? targetBackend);
      setErrorMessage(null);
    });
  }

  async function deleteRegistered(label: string) {
    const targetBackend = selectedBackendId ?? enrollmentBackend;
    if (!targetBackend) return;

    const formData = new FormData();
    formData.append("label", label);
    formData.append("embedding_backend", targetBackend);

    const response = await fetch(`${API_BASE}/api/enrollment/delete`, { method: "POST", body: formData });
    if (!response.ok) {
      setErrorMessage(`Unable to delete ${label} (${response.status}).`);
      return;
    }

    const payload = (await response.json()) as EnrollmentResponse;
    startTransition(() => {
      setRegisteredIdentities(payload.identities ?? []);
      setEnrollmentBackend(payload.embedding_backend ?? targetBackend);
      setErrorMessage(null);
    });
  }

  async function startEnrollment(track: TrackSnapshot) {
    const label = trackDrafts[track.track_id]?.trim();
    if (!label) {
      setErrorMessage("Enter a name for that track before starting enrollment.");
      return;
    }
    if (!jobId) {
      setErrorMessage("Start a run before enrolling tracks.");
      return;
    }
    if (!enrollmentTargetBackendId) {
      setErrorMessage("No face backend is active for this run yet.");
      return;
    }
    if (track.embedding_backend && track.embedding_backend !== enrollmentTargetBackendId) {
      setErrorMessage(`Track backend '${track.embedding_backend}' does not match run backend '${enrollmentTargetBackendId}'.`);
      return;
    }

    const formData = new FormData();
    formData.append("label", label);

    const response = await fetch(
      `${API_BASE}/api/jobs/${jobId}/tracks/${track.track_id}/enrollment/start`,
      { method: "POST", body: formData }
    );
    if (!response.ok) {
      setErrorMessage(`Unable to start enrollment for track ${track.track_id} (${response.status}).`);
      return;
    }

    const payload = (await response.json()) as { session: EnrollmentSession };
    startTransition(() => {
      setErrorMessage(null);
      setTrackDrafts((previous) => ({ ...previous, [track.track_id]: label }));
    });
    updateTrackSession(track.track_id, payload.session);
  }

  async function cancelEnrollment(track: TrackSnapshot) {
    if (!jobId) return;

    const response = await fetch(
      `${API_BASE}/api/jobs/${jobId}/tracks/${track.track_id}/enrollment/cancel`,
      { method: "POST" }
    );
    if (!response.ok) {
      setErrorMessage(`Unable to cancel enrollment for track ${track.track_id} (${response.status}).`);
      return;
    }

    const payload = (await response.json()) as { session: EnrollmentSession };
    setErrorMessage(null);
    updateTrackSession(track.track_id, payload.session);
  }

  async function commitEnrollment(track: TrackSnapshot) {
    if (!jobId) {
      setErrorMessage("Start a run before saving enrollment.");
      return;
    }

    const response = await fetch(
      `${API_BASE}/api/jobs/${jobId}/tracks/${track.track_id}/enrollment/commit`,
      { method: "POST" }
    );
    if (!response.ok) {
      setErrorMessage(`Unable to save enrollment for track ${track.track_id} (${response.status}).`);
      return;
    }

    const payload = (await response.json()) as EnrollmentCommitResponse;
    startTransition(() => {
      setRegisteredIdentities(payload.identities ?? []);
      setEnrollmentBackend(payload.embedding_backend ?? null);
      setErrorMessage(null);
      setTrackLabels((previous) => ({ ...previous, [track.track_id]: payload.registered_label }));
      setTrackDrafts((previous) => ({ ...previous, [track.track_id]: payload.registered_label }));
    });
    updateTrackSession(track.track_id, payload.session);
  }

  async function startRun() {
    if (!backendReady) {
      setErrorMessage("Backend is not reachable. Start the FastAPI server first.");
      return;
    }
    if (!selectedPreset) {
      setErrorMessage("Choose a model preset first.");
      return;
    }
    if (!selectedPreset.available) {
      setErrorMessage(selectedPreset.reason ?? "That model preset is unavailable.");
      return;
    }
    if (sourceMode === "video" && !videoFile) {
      setErrorMessage("Load a source video before starting a run.");
      return;
    }

    setErrorMessage(null);
    setJobStatus("queued");
    setOutputVideoUrl(null);
    setLiveFrameUrl(null);
    setLiveFrameReady(false);
    setEvents([]);
    setTracks([]);
    setFrameHistory([]);
    setFrameHistoryLoading(false);
    setFrameHistoryError(null);
    setSelectedFrameIndex(0);
    setProcessedFrameReady(false);
    setActiveRunConfig(configObject);
    setTrackLabels({});

    const formData = new FormData();
    formData.append("config_json", JSON.stringify(configObject));

    let endpoint = `${API_BASE}/api/run`;
    if (sourceMode === "video" && videoFile) {
      formData.append("video", videoFile);
    } else {
      endpoint = `${API_BASE}/api/run-live-preview`;
      formData.append(
        "source_name",
        cameraDevices.find((device) => device.deviceId === previewDeviceId)?.label?.trim() || "browser preview"
      );
    }

    try {
      const response = await fetch(endpoint, { method: "POST", body: formData });
      if (!response.ok) {
        throw new Error((await response.text()) || `Run failed with status ${response.status}`);
      }
      const payload = (await response.json()) as { job_id: string; status: JobStatus };
      if (sourceMode === "camera") {
        try {
          await startPreviewUpload(payload.job_id);
        } catch (error) {
          await fetch(`${API_BASE}/api/jobs/${payload.job_id}/stop`, { method: "POST" });
          throw error;
        }
      }
      startUiTransition(() => {
        setJobId(payload.job_id);
        setJobStatus(payload.status);
        setRecentRuns((previous) =>
          [
            summarizeRun(
              payload.job_id,
              configObject,
              sourceMode === "video"
                ? videoName
                : cameraDevices.find((device) => device.deviceId === previewDeviceId)?.label?.trim() || "browser preview",
              payload.status,
              [],
              []
            ),
            ...previous.filter((run) => run.jobId !== payload.job_id)
          ].slice(0, 6)
        );
      });
    } catch (error) {
      setJobStatus("failed");
      setErrorMessage(error instanceof Error ? error.message : "Unknown error");
    }
  }

  async function stopRun() {
    if (!jobId) return;
    resetLiveRunView();
    setJobStatus("completed");
    setTracks([]);
    setFrameHistory([]);
    setFrameHistoryLoading(false);
    setFrameHistoryError(null);
    setSelectedFrameIndex(0);
    setProcessedFrameReady(false);
    await fetch(`${API_BASE}/api/jobs/${jobId}/stop`, { method: "POST" });
  }

  return (
    <div className="shell">
      <div className="noise" />
      <main className="app-shell">
        <section className="stats-grid">
          <StatCard label="Backend" value={backendReady ? "ready" : "offline"} accent />
          <StatCard label="Runtime" value={runtime?.torch_cuda_available ? "CUDA" : "CPU"} />
          <StatCard label="Preset" value={selectedPreset ? selectedPreset.label : "--"} />
          <StatCard label="Events" value={String(events.length)} />
        </section>

        <section className="workspace">
          <section className="stage panel">
            <div className="panel-head">
              <div>
                <p className="panel-kicker">Source And Execution</p>
              </div>
              <div className="head-actions">
                {sourceMode === "video" ? (
                  <label className="button subtle">
                    Load clip
                    <input type="file" accept="video/*" hidden onChange={handleVideoChange} />
                  </label>
                ) : null}
                <button className={sourceMode === "video" ? "toggle active" : "toggle"} onClick={() => setSourceMode("video")}>
                  Saved video
                </button>
                <button className={sourceMode === "camera" ? "toggle active" : "toggle"} onClick={() => setSourceMode("camera")}>
                  Live camera
                </button>
                <button className="button launch" onClick={startRun} disabled={isRunning || isPending}>
                  {isRunning || isPending ? "Running..." : "Run backend"}
                </button>
                {sourceMode === "camera" && isRunning ? (
                  <button className="button subtle" onClick={stopRun}>
                    Stop
                  </button>
                ) : null}
              </div>
            </div>
            <div className={`run-status-strip ${runBlockReason ? "blocked" : "ready"}`}>
              <strong>{runBlockReason ? "Run blocked" : isRunning ? "Run active" : "Ready to run"}</strong>
              <span>
                {runBlockReason ??
                  (sourceMode === "camera"
                    ? "Live camera will use the selected preview device stream exactly. Backend probe controls are diagnostic only."
                    : "Current source is ready for backend execution.")}
              </span>
            </div>
            {errorMessage ? <div className="error-box prominent">{errorMessage}</div> : null}
            {sourceMode === "camera" ? (
              <>
                <div className="camera-bar">
                  <label className="camera-label">
                    Backend camera
                    <select
                      className="camera-input"
                      value={String(cameraIndex)}
                      onChange={(event) => applyBackendIndex(Number(event.target.value))}
                    >
                      {backendCameraDevices.length ? null : <option value={String(cameraIndex)}>Index {cameraIndex}</option>}
                      {backendCameraDevices.map((device, index) => (
                        <option key={device.index} value={String(device.index)}>
                          {getBackendCameraLabel(device, cameraDevices[index])}
                        </option>
                      ))}
                    </select>
                  </label>
                  <span className="camera-note">
                    Live runs now use the preview device stream exactly. Backend probe entries are only for OpenCV diagnostics and fallback debugging.
                  </span>
                </div>
                <div className="camera-bar secondary">
                  <label className="camera-label">
                    Preview device
                    <select className="camera-input" value={previewDeviceId} onChange={(event) => applyPreviewDevice(event.target.value)}>
                      {cameraDevices.length ? null : <option value="">No cameras found</option>}
                      {cameraDevices.map((device) => (
                        <option key={device.deviceId} value={device.deviceId}>
                          {device.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="camera-label">
                    Manual index
                    <input
                      className="camera-input"
                      type="number"
                      min={0}
                      value={cameraIndex}
                      onChange={(event) => applyBackendIndex(Number(event.target.value))}
                    />
                  </label>
                  <button className="button subtle" onClick={() => refreshCameraDevices().catch(() => undefined)}>
                    Refresh preview
                  </button>
                  <button
                    className="button subtle"
                    onClick={() =>
                      refreshBackendCameraDevices().catch((error) => {
                        setBackendCameraDevices([]);
                        setErrorMessage(error instanceof Error ? error.message : "Unable to probe backend cameras.");
                      })
                    }
                  >
                    Probe backend
                  </button>
                </div>
                <video
                  ref={previewUploadVideoRef}
                  autoPlay
                  muted
                  playsInline
                  aria-hidden="true"
                  style={{
                    position: "absolute",
                    width: 1,
                    height: 1,
                    opacity: 0,
                    pointerEvents: "none"
                  }}
                />
              </>
            ) : (
              <div className="source-strip">
                <div className="source-chip">
                  <span>Loaded clip</span>
                  <strong>{videoName}</strong>
                </div>
                <div className="source-chip">
                  <span>Enrollment file</span>
                  <strong>{enrollmentName}</strong>
                </div>
                <div className="source-chip">
                  <span>Active job</span>
                  <strong>{jobId ?? "none"}</strong>
                </div>
                <div className="source-chip">
                  <span>Processed export</span>
                  {outputVideoUrl ? (
                    <a className="chip-link" href={outputVideoUrl} target="_blank" rel="noreferrer">
                      Open annotated MP4
                    </a>
                  ) : (
                    <strong>Pending</strong>
                  )}
                </div>
              </div>
            )}

            <div className="video-stage plain" style={{ aspectRatio: stageAspectRatio }}>
              {activeLivePreview && liveFrameReady ? (
                <img
                  className="preview-video"
                  src={activeLivePreview}
                  alt="Annotated live inference frame"
                  onLoad={(event) => {
                    setLiveFrameReady(true);
                    updateStageAspectRatio(event.currentTarget.naturalWidth, event.currentTarget.naturalHeight);
                  }}
                  onError={() => setLiveFrameReady(false)}
                />
              ) : activeLivePreview ? (
                <img
                  className="preview-video preview-probe"
                  src={activeLivePreview}
                  alt=""
                  aria-hidden="true"
                  onLoad={(event) => {
                    setLiveFrameReady(true);
                    updateStageAspectRatio(event.currentTarget.naturalWidth, event.currentTarget.naturalHeight);
                  }}
                  onError={() => setLiveFrameReady(false)}
                />
              ) : activePreview ? (
                <video
                  ref={sourceMode === "video" ? reviewVideoRef : undefined}
                  className="preview-video"
                  src={activePreview}
                  controls
                  autoPlay={sourceMode === "camera"}
                  muted={sourceMode === "camera"}
                  onTimeUpdate={(event) => {
                    if (sourceMode === "video") {
                      syncFrameSelectionFromVideoTime(event.currentTarget);
                    }
                  }}
                  onSeeked={(event) => {
                    if (sourceMode === "video") {
                      syncFrameSelectionFromVideoTime(event.currentTarget);
                    }
                  }}
                  onLoadedMetadata={(event) => updateStageAspectRatio(event.currentTarget.videoWidth, event.currentTarget.videoHeight)}
                />
              ) : sourceMode === "camera" && isRunning ? (
                <div className="placeholder simple">
                  <p>Waiting for first annotated frame.</p>
                  <span>The backend has the webcam and is preparing the live inference view.</span>
                </div>
              ) : sourceMode === "camera" ? (
                <video
                  ref={liveVideoRef}
                  className="preview-video"
                  autoPlay
                  muted
                  playsInline
                  onLoadedMetadata={(event) => updateStageAspectRatio(event.currentTarget.videoWidth, event.currentTarget.videoHeight)}
                />
              ) : (
                <div className="placeholder simple">
                  <p>Load a clip and run it through the backend.</p>
                </div>
              )}
            </div>

            {sourceMode === "video" ? (
              <div className="frame-review panel-surface">
                <div className="frame-review-head">
                  <div>
                    <p className="panel-kicker">Frame Review</p>
                    <strong>{formatFrameSummary(selectedFrame)}</strong>
                  </div>
                  <span className="badge">
                    {frameHistory.length ? `${selectedFrameIndex + 1}/${frameHistory.length}` : frameHistoryLoading ? "loading" : "empty"}
                  </span>
                </div>
                {frameHistoryError ? <div className="error-box">{frameHistoryError}</div> : null}
                {frameHistoryLoading ? <div className="empty-state">Loading processed frame timeline...</div> : null}
                {frameHistory.length ? (
                  <>
                    <div className="frame-review-copy">
                      <span>The player above stays on the original clip so browser scrubbing remains reliable.</span>
                      <strong>The backend-rendered annotated frame for the selected timestamp is shown here.</strong>
                    </div>
                    <input
                      className="frame-scrub"
                      type="range"
                      min={0}
                      max={Math.max(0, frameHistory.length - 1)}
                      step={1}
                      value={selectedFrameIndex}
                      onChange={(event) => seekToFrameIndex(Number(event.target.value))}
                    />
                    <div className="frame-review-meta">
                      <div className="frame-summary-chip">
                        <span>time</span>
                        <strong>{selectedFrame ? formatMs(selectedFrame.timestamp_ms) : "--"}</strong>
                      </div>
                      <div className="frame-summary-chip">
                        <span>tracks</span>
                        <strong>{selectedFrame?.track_count ?? 0}</strong>
                      </div>
                      <div className="frame-summary-chip">
                        <span>events</span>
                        <strong>{selectedFrame?.event_count ?? 0}</strong>
                      </div>
                      <div className="frame-summary-chip">
                        <span>frame</span>
                        <strong>{selectedFrame?.frame_index ?? 0}</strong>
                      </div>
                    </div>
                    {selectedFrame ? (
                      <>
                        <div className="processed-frame-stage">
                          {selectedProcessedFrameUrl ? (
                            <>
                              <img
                                className={`processed-frame-image${processedFrameReady ? " ready" : ""}`}
                                src={selectedProcessedFrameUrl}
                                alt={`Annotated frame ${selectedFrame.frame_index}`}
                                onLoad={() => setProcessedFrameReady(true)}
                                onError={() => setProcessedFrameReady(false)}
                              />
                              {!processedFrameReady ? (
                                <div className="processed-frame-placeholder">
                                  <p>Loading annotated frame.</p>
                                  <span>The backend is extracting the selected frame from the processed clip.</span>
                                </div>
                              ) : null}
                            </>
                          ) : (
                            <div className="processed-frame-placeholder">
                              <p>No processed frame selected.</p>
                            </div>
                          )}
                        </div>
                        {selectedFrame.events.length ? (
                          <div className="frame-event-strip">
                            {selectedFrame.events.map((event) => (
                              <span key={`${event.track_id}-${event.frame_index}-${event.direction}`} className={`event-pill ${event.direction}`}>
                                {event.direction} {event.label} · occ {event.occupancy}
                              </span>
                            ))}
                          </div>
                        ) : null}
                        <div className="frame-track-list">
                          {selectedFrame.tracks.map((track) => (
                            <article key={`${selectedFrame.frame_index}-${track.track_id}`} className="frame-track-card">
                              <div className="frame-track-head">
                                <div>
                                  <strong>Track #{track.track_id}</strong>
                                  <span>{track.label} · {track.decision_status}</span>
                                </div>
                                <span className="track-state">{formatPoseSummary(track)}</span>
                              </div>
                              <div className="frame-track-grid">
                                <div className="frame-track-metric">
                                  <span>identity</span>
                                  <strong>{track.decision_label ?? track.candidate_label ?? track.label}</strong>
                                </div>
                                <div className="frame-track-metric">
                                  <span>best match</span>
                                  <strong>{track.candidate_label ? `${track.candidate_label} ${formatScore(track.candidate_score)}` : "--"}</strong>
                                </div>
                                <div className="frame-track-metric">
                                  <span>fresh face</span>
                                  <strong>{getFreshFaceValue(track, activeFaceInterval)}</strong>
                                </div>
                                <div className="frame-track-metric">
                                  <span>usable / checks</span>
                                  <strong>{track.face_checks_limit === null ? `${track.face_hits}/${track.face_checks}` : `${track.face_hits}/${track.face_checks_limit}`}</strong>
                                </div>
                              </div>
                              <div className="frame-track-copy">
                                <span>{track.pose_reason ?? "pose waiting"}</span>
                                <strong>{track.face_rejection_reason ?? track.decision_reason}</strong>
                              </div>
                            </article>
                          ))}
                        </div>
                      </>
                    ) : null}
                  </>
                ) : (
                  <div className="empty-state">
                    {frameHistoryLoading
                      ? "Waiting for processed frame history."
                      : "Run a clip to generate a frame-by-frame review timeline."}
                  </div>
                )}
              </div>
            ) : null}

            <div className="ingest-row">
              <label className="ingest-tile">
                <span>Enrollment JSON</span>
                <strong>{loadedEnrollmentCount ? `${loadedEnrollmentCount} identities in file` : "Optional known identities"}</strong>
                <input type="file" accept=".json" hidden onChange={handleEnrollmentChange} />
              </label>
              <button className="ingest-tile buttonlike" onClick={saveEnrollmentToBackend}>
                <span>Backend memory</span>
                <strong>{registeredIdentities.length ? `${registeredIdentities.length} identities active` : "Keep current enrollment active"}</strong>
              </button>
              <div className="ingest-tile">
                <span>Embedding backend</span>
                <strong>{selectedBackendId ?? enrollmentBackend ?? "none"}</strong>
              </div>
            </div>

            {loadedEnrollmentMismatch ? (
              <div className="warning-box">
                Loaded file uses <strong>{loadedEnrollmentBackend}</strong>, but the selected preset uses <strong>{selectedBackendId}</strong>.
                Save or run against a matching embedding backend.
              </div>
            ) : null}
            {errorMessage ? <div className="error-box">{errorMessage}</div> : null}
          </section>

          <aside className="rail">
            <section className="panel runtime-panel">
              <div className="panel-head">
                <div>
                  <p className="panel-kicker">Runtime Status</p>
                </div>
                <span className="badge">{jobStatus}</span>
              </div>
              <div className="runtime-grid">
                <KeyValue label="CUDA" value={runtime?.torch_cuda_available ? "enabled" : "off"} />
                <KeyValue label="Device" value={runtime?.torch_cuda_device ?? "CPU"} />
                <KeyValue label="Preset" value={selectedPreset?.label ?? "--"} />
                <KeyValue label="Enrollment" value={enrollmentBackend ?? selectedBackendId ?? "none"} />
                <KeyValue label="Source" value={sourceMode} />
                <KeyValue label="Room" value={roomId || "--"} />
                <KeyValue label="Camera role" value={cameraRole} />
              </div>
              {runtime?.error ? <div className="runtime-error">{runtime.error}</div> : null}
            </section>

            <section className="panel tracks-panel">
              <div className="panel-head">
                <div>
                  <p className="panel-kicker">Current Detections</p>
                </div>
                <span className="badge">{tracks.length}</span>
              </div>
              <div className="track-list">
                {tracks.length ? (
                  tracks.map((track) => {
                    const session = track.enrollment_session;
                    const displayLabel =
                      trackLabels[track.track_id] ??
                      track.decision_label ??
                      (track.is_known ? track.label : track.label);
                    const decisionTone = getDecisionTone(track);
                    const backendPending = Boolean(!track.embedding_backend && enrollmentTargetBackendId);
                    const backendCompatible = Boolean(
                      enrollmentTargetBackendId &&
                        (track.embedding_backend === null || track.embedding_backend === enrollmentTargetBackendId)
                    );
                    const canStartEnrollment = Boolean(
                      enrollmentTargetBackendId &&
                        (!track.embedding_backend || track.embedding_backend === enrollmentTargetBackendId) &&
                        (!session || session.status === "failed" || session.status === "canceled" || session.persisted)
                    );
                    const canCancelEnrollment = session?.status === "collecting";
                    const canCommitEnrollment = Boolean(session && session.status === "completed" && !session.persisted);
                    const enrollmentLabel = (trackDrafts[track.track_id] ?? "").trim();
                    const isKnownEnrollmentLabel = Boolean(
                      enrollmentLabel && registeredIdentities.some((identity) => identity.label === enrollmentLabel)
                    );

                    return (
                      <article key={track.track_id} className="track-card">
                        <div className="track-card-head">
                          <div>
                            <strong>Track #{track.track_id}</strong>
                            <span>{formatDecisionHeadline(track)}</span>
                          </div>
                          <span className={`track-state ${decisionTone}`}>
                            {displayLabel}
                          </span>
                        </div>

                        <div className="track-metrics">
                          <Metric
                            id={`track-${track.track_id}-person`}
                            label="person conf"
                            value={formatScore(track.confidence)}
                            helpText="Confidence for the tracked person box from the detector or tracker stack."
                            openTooltipId={openTooltipId}
                            setOpenTooltipId={setOpenTooltipId}
                          />
                          <Metric
                            id={`track-${track.track_id}-fresh`}
                            label="fresh face"
                            value={getFreshFaceValue(track, activeFaceInterval)}
                            helpText="Whether the last usable face sample is live, still recent, stale, paused, or unavailable for this run."
                            openTooltipId={openTooltipId}
                            setOpenTooltipId={setOpenTooltipId}
                          />
                          <Metric
                            id={`track-${track.track_id}-face`}
                            label="face det"
                            value={track.registerable ? formatScore(track.face_confidence) : "--"}
                            helpText="Detection confidence of the last usable face sample that passed size, confidence, and blur gates."
                            openTooltipId={openTooltipId}
                            setOpenTooltipId={setOpenTooltipId}
                          />
                          <Metric
                            id={`track-${track.track_id}-match`}
                            label="best match"
                            value={getMatchValue(track)}
                            helpText="Nearest enrolled identity score from the latest face comparison. Final accept/hold/unknown status is decided separately from this raw nearest score."
                            openTooltipId={openTooltipId}
                            setOpenTooltipId={setOpenTooltipId}
                          />
                            <Metric
                              id={`track-${track.track_id}-light`}
                              label="face light"
                              value={track.registerable ? formatScore(track.face_brightness_score) : "--"}
                              helpText="Approximate brightness of the latest usable face crop. Mid-range values are usually easier to enroll and match than very dark or blown-out samples."
                              openTooltipId={openTooltipId}
                              setOpenTooltipId={setOpenTooltipId}
                            />
                            <Metric
                              id={`track-${track.track_id}-pose`}
                              label="pose"
                              value={formatPoseSummary(track)}
                              helpText="Head-pose estimate from face landmarks. Verified means the face matches the current enrollment bucket."
                              openTooltipId={openTooltipId}
                              setOpenTooltipId={setOpenTooltipId}
                            />
                            <Metric
                              id={`track-${track.track_id}-hits`}
                              label="usable/attempted"
                              value={track.face_checks_limit === null ? `${track.face_hits}/${track.face_checks}` : `${track.face_hits}/${track.face_checks_limit}`}
                              helpText="Usable face samples that passed quality gates over total face-check attempts. This is not a match count."
                            openTooltipId={openTooltipId}
                            setOpenTooltipId={setOpenTooltipId}
                          />
                        </div>
                        <div className={`track-candidate decision-${track.decision_status}`}>
                          <span>identity decision</span>
                          <strong>
                            {track.decision_status === "accepted"
                              ? `${displayLabel} ${formatScore(track.decision_score)}`
                              : track.decision_status === "hold"
                                ? `${track.decision_label ?? "candidate"} ${formatScore(track.decision_score)}`
                                : "unknown"}
                          </strong>
                        </div>
                        {track.candidate_label ? (
                          <div className="track-candidate">
                            <span>{track.face_match_status === "below_threshold" ? "nearest enrolled" : "live candidate"}</span>
                            <strong>
                              {track.candidate_label} {formatScore(track.candidate_score)}
                            </strong>
                          </div>
                        ) : null}
                        {track.second_candidate_label ? (
                          <div className="track-candidate secondary">
                            <span>second-best / margin</span>
                            <strong>
                              {track.second_candidate_label} {formatScore(track.second_candidate_score)} · margin {formatScore(track.candidate_margin)}
                            </strong>
                          </div>
                        ) : null}

                        <div className="track-register">
                          <input
                            className="track-input"
                            type="text"
                            value={trackDrafts[track.track_id] ?? ""}
                            placeholder="Name for registration"
                            onChange={(event) =>
                              setTrackDrafts((previous) => ({ ...previous, [track.track_id]: event.target.value }))
                            }
                          />
                          {canCommitEnrollment ? (
                            <button className="button subtle" onClick={() => commitEnrollment(track)}>
                              Save {session?.accepted_count ?? 0} samples
                            </button>
                          ) : canCancelEnrollment ? (
                            <button className="button subtle" onClick={() => cancelEnrollment(track)}>
                              Cancel
                            </button>
                          ) : (
                            <button className="button subtle" onClick={() => startEnrollment(track)} disabled={!canStartEnrollment}>
                              {isKnownEnrollmentLabel ? "Add samples" : "Start enrollment"}
                            </button>
                          )}
                        </div>

                        <div className={session ? `enrollment-panel ${session.status}${session.persisted ? " persisted" : ""}` : "enrollment-panel"}>
                          <div className="enrollment-panel-head">
                            <strong>{session ? getSessionStateLabel(session) : "guided enrollment"}</strong>
                            <span>{session ? `${session.accepted_count}/${session.target_count} accepted` : "target 8 curated samples per pass"}</span>
                          </div>

                          {session ? (
                            <>
                              <div className="enrollment-status-row">
                                <span className={`enrollment-quality ${getEnrollmentQualityTone(session.quality_score)}`}>
                                  {getEnrollmentQualityLabel(session.quality_score)}
                                  {session.quality_score !== null ? ` ${formatScore(session.quality_score)}` : ""}
                                </span>
                                <span className="enrollment-summary">
                                  {session.persisted
                                    ? `${session.saved_embedding_count} vectors saved${session.template_embedding_count ? ` incl ${session.template_embedding_count} template` : ""}`
                                    : `${formatEnrollmentPoseSummary(session)} · Curated save will prune duplicates and add a template`}
                                </span>
                              </div>
                              <div className="enrollment-coverage-grid">
                                {session.coverage.map((bucket) => (
                                  <div
                                    key={bucket.bucket}
                                    className={`coverage-chip${bucket.completed ? " complete" : ""}${bucket.active ? " active" : ""}`}
                                  >
                                    <span>{formatCoverageLabel(bucket.bucket)}</span>
                                    <strong>
                                      {bucket.accepted}/{bucket.target}
                                    </strong>
                                  </div>
                                ))}
                              </div>
                              <div className="enrollment-progress">
                                <div className="enrollment-progress-bar">
                                  <div
                                    className="enrollment-progress-fill"
                                    style={{ width: `${getSessionProgress(session)}%` }}
                                  />
                                </div>
                                <span>{session.time_remaining_seconds.toFixed(1)}s left</span>
                              </div>
                              <div className="enrollment-copy">
                                <span>{session.instruction}</span>
                                <strong>{session.latest_rejection_reason ?? (session.persisted ? "Enrollment saved to backend memory" : "Fresh sample accepted")}</strong>
                              </div>
                            </>
                          ) : (
                            <div className="enrollment-copy">
                              <span>
                                {isKnownEnrollmentLabel
                                  ? "Run another guided pass with the same name to add curated low-light or alternate-angle samples to that identity."
                                  : "Start guided enrollment to capture frontal, left, right, tilt, and depth coverage for this track."}
                              </span>
                              <strong>{formatTrackReadiness(track, activeFaceInterval)}</strong>
                            </div>
                          )}
                        </div>

                        <div className="track-footnote">
                          <span>{formatSampleState(track, activeFaceInterval)}</span>
                          <span>{track.face_checks_exhausted ? "sampling paused by cap" : "sampling active"}</span>
                        </div>
                        <div className="track-footnote">
                          <span>{track.face_rejection_reason ?? "Last usable face sample passed quality gates"}</span>
                          <span>{track.decision_reason}</span>
                        </div>
                          <div className="track-footnote">
                            <span>{track.face_bbox ? `face box ${track.face_bbox.join(", ")}` : "no face box"}</span>
                            <span>{track.embedding_backend ?? (enrollmentTargetBackendId ? `${enrollmentTargetBackendId} pending first sample` : "no embedding backend")}</span>
                          </div>
                          <div className="track-footnote">
                            <span>{track.pose_reason ?? "pose waiting"}</span>
                            <span>{track.pose_bucket ? `${formatPoseBucket(track.pose_bucket)}${track.pose_verified ? " verified" : ""}` : "no pose"}</span>
                          </div>
                          <div className="track-footnote">
                            <span>
                              {backendPending
                                ? "run backend is ready; waiting for first usable face sample"
                              : backendCompatible
                                ? "compatible with active enrollment memory"
                                : "backend mismatch with current run"}
                          </span>
                          <span>{session?.persisted ? `${session.label} saved` : "not saved yet"}</span>
                        </div>
                      </article>
                    );
                  })
                ) : (
                  <div className="empty-state">No live tracks yet.</div>
                )}
              </div>
            </section>

            <section className="panel controls">
              <div className="panel-head">
                <div>
                  <p className="panel-kicker">Model Presets</p>
                </div>
              </div>
              <div className="preset-list">
                {presets.map((preset) => (
                  <button
                    key={preset.id}
                    className={selectedPresetId === preset.id ? "preset-card active" : "preset-card"}
                    onClick={() => applyPresetDraft(preset)}
                    disabled={!preset.available}
                  >
                    <span className="preset-title">{preset.label}</span>
                    <span className="preset-copy">{preset.description}</span>
                    <span className={preset.available ? "preset-state available" : "preset-state unavailable"}>
                      {preset.available ? "ready" : preset.reason ?? "unavailable"}
                    </span>
                  </button>
                ))}
              </div>

              <div className="panel-head compact-head">
                <div>
                  <p className="panel-kicker">Run Config</p>
                </div>
              </div>
              <div className="toggle-row">
                <button className={axis === "x" ? "toggle active" : "toggle"} onClick={() => setAxis("x")}>
                  Horizontal
                </button>
                <button className={axis === "y" ? "toggle active" : "toggle"} onClick={() => setAxis("y")}>
                  Vertical
                </button>
              </div>
              <Slider label="Outside boundary" value={outsideMax} min={0.1} max={0.49} step={0.01} onChange={setOutsideMax} />
              <Slider label="Inside boundary" value={insideMin} min={0.51} max={0.9} step={0.01} onChange={setInsideMin} />
              <Slider label="Stable frames" value={stableFrames} min={1} max={10} step={1} onChange={setStableFrames} integer />
              <Slider label="Person confidence" value={personConfidence} min={0.1} max={0.9} step={0.01} onChange={setPersonConfidence} />
              <Slider label="Face hold threshold" value={holdThreshold} min={0.2} max={0.8} step={0.01} onChange={setHoldThreshold} />
              <Slider label="Face match threshold" value={matchThreshold} min={0.2} max={0.9} step={0.01} onChange={setMatchThreshold} />
              <Slider label="Match margin" value={matchMargin} min={0.01} max={0.2} step={0.01} onChange={setMatchMargin} />
              <Slider label="Minimum face size" value={minFaceSize} min={32} max={160} step={2} onChange={setMinFaceSize} integer />
              <Slider label="Face check interval" value={faceCheckInterval} min={1} max={6} step={1} onChange={setFaceCheckInterval} integer />
              <div className="camera-metadata-grid">
                <input
                  className="track-input"
                  type="text"
                  value={roomId}
                  placeholder="Room ID"
                  onChange={(event) => setRoomId(event.target.value)}
                />
                <input
                  className="track-input"
                  type="text"
                  value={cameraName}
                  placeholder="Camera name"
                  onChange={(event) => setCameraName(event.target.value)}
                />
                <input
                  className="track-input"
                  type="text"
                  value={calibrationProfile}
                  placeholder="Calibration profile"
                  onChange={(event) => setCalibrationProfile(event.target.value)}
                />
              </div>
              <div className="toggle-row">
                <button className={cameraRole === "standalone" ? "toggle active" : "toggle"} onClick={() => setCameraRole("standalone")}>
                  Standalone
                </button>
                <button className={cameraRole === "inside_cam" ? "toggle active" : "toggle"} onClick={() => setCameraRole("inside_cam")}>
                  Inside cam
                </button>
                <button className={cameraRole === "outside_cam" ? "toggle active" : "toggle"} onClick={() => setCameraRole("outside_cam")}>
                  Outside cam
                </button>
              </div>
            </section>
          </aside>
        </section>

        <section className="bottom-grid">
          <section className="panel identities-panel">
            <div className="panel-head">
              <div>
                <p className="panel-kicker">Registered Identities</p>
              </div>
              <button className="button subtle" onClick={clearRegistered}>
                Clear registered
              </button>
            </div>
            <div className="identity-list">
              {registeredIdentities.length ? (
                registeredIdentities.map((identity) => (
                  <article key={identity.label} className="identity-row">
                    <div className="identity-main">
                      <strong>{identity.label}</strong>
                      <span>
                        {identity.embedding_count} embeddings {enrollmentBackend ? `· ${enrollmentBackend}` : ""}
                      </span>
                    </div>
                    <div className="identity-actions">
                      <input
                        className="track-input"
                        type="text"
                        value={renameDrafts[identity.label] ?? identity.label}
                        onChange={(event) =>
                          setRenameDrafts((previous) => ({ ...previous, [identity.label]: event.target.value }))
                        }
                      />
                      <button className="button subtle" onClick={() => renameRegistered(identity.label)}>
                        Rename
                      </button>
                      <button className="button subtle danger" onClick={() => deleteRegistered(identity.label)}>
                        Delete
                      </button>
                    </div>
                  </article>
                ))
              ) : (
                <div className="empty-state">No registered identities in backend memory for this embedding backend.</div>
              )}
            </div>
          </section>

          <section className="panel">
            <div className="panel-head">
              <div>
                <p className="panel-kicker">Backend Event Stream</p>
              </div>
              <span className="badge">{deferredEvents.length} events</span>
            </div>
            <div className="event-list">
              {deferredEvents.length ? (
                deferredEvents.map((event) => (
                  <article key={`${event.track_id}-${event.frame_index}`} className="event-row">
                    <div className={`event-pill ${event.direction}`}>{event.direction}</div>
                    <div className="event-meta">
                      <strong>{event.label}</strong>
                      <span>track #{event.track_id} · frame {event.frame_index}</span>
                    </div>
                    <div className="event-right">
                      <span>{formatMs(event.timestamp_ms)}</span>
                      <strong>occ {event.occupancy}</strong>
                    </div>
                  </article>
                ))
              ) : (
                <div className="empty-state">No backend events yet.</div>
              )}
            </div>
          </section>
        </section>

        <section className="panel history-panel">
          <div className="panel-head">
            <div>
              <p className="panel-kicker">Recent Runs</p>
            </div>
            <span className="badge">{recentRuns.length}</span>
          </div>
          <div className="run-history-grid">
            {recentRuns.length ? (
              recentRuns.map((run) => (
                <article key={run.jobId} className="run-history-card">
                  <div className="run-history-head">
                    <strong>{run.presetLabel}</strong>
                    <span className="badge">{run.status}</span>
                  </div>
                  <span className="run-history-source">{run.sourceName}</span>
                  <div className="run-history-meta">
                    <span>{run.eventsCount} events</span>
                    <span>{run.knownTracks} known</span>
                    <span>{run.guestTracks} guest</span>
                    <span>{run.faceHits}/{run.faceChecks} usable checks</span>
                  </div>
                </article>
              ))
            ) : (
              <div className="empty-state">Run cards appear here after you launch presets on a clip or live camera.</div>
            )}
          </div>
        </section>

        <section className="panel config-panel">
          <div className="panel-head">
            <div>
              <p className="panel-kicker">Current Config JSON</p>
            </div>
            <span className="badge">{backendReady ? "backend ready" : "start backend"}</span>
          </div>
          <div className="code-block compact">
            <pre>{configPreview}</pre>
          </div>
        </section>

        <BenchmarkLab
          apiBase={API_BASE}
          presets={presets.map((preset) => ({
            id: preset.id,
            label: preset.label,
            available: preset.available,
            reason: preset.reason
          }))}
        />
      </main>
    </div>
  );
}

function StatCard({ label, value, accent = false }: { label: string; value: string; accent?: boolean }) {
  return (
    <article className={accent ? "stat-card accent" : "stat-card"}>
      <span>{label}</span>
      <strong>{value}</strong>
    </article>
  );
}

function KeyValue({ label, value }: { label: string; value: string }) {
  return (
    <div className="key-value">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function Metric({
  id,
  label,
  value,
  helpText,
  openTooltipId,
  setOpenTooltipId
}: {
  id: string;
  label: string;
  value: string;
  helpText: string;
  openTooltipId: string | null;
  setOpenTooltipId: (id: string | null) => void;
}) {
  const isOpen = openTooltipId === id;

  return (
    <div className="metric" onMouseLeave={() => { if (isOpen) setOpenTooltipId(null); }}>
      <div className="metric-head">
        <span>{label}</span>
        <button
          type="button"
          className="metric-help"
          aria-label={`Explain ${label}`}
          aria-expanded={isOpen}
          aria-describedby={isOpen ? `${id}-tooltip` : undefined}
          onMouseEnter={() => setOpenTooltipId(id)}
          onFocus={() => setOpenTooltipId(id)}
          onBlur={() => { if (isOpen) setOpenTooltipId(null); }}
          onKeyDown={(event) => {
            if (event.key === "Escape") {
              setOpenTooltipId(null);
              event.currentTarget.blur();
            }
          }}
          onClick={() => setOpenTooltipId(isOpen ? null : id)}
        >
          ?
        </button>
      </div>
      <strong>{value}</strong>
      {isOpen ? (
        <div id={`${id}-tooltip`} role="tooltip" className="metric-tooltip">
          {helpText}
        </div>
      ) : null}
    </div>
  );
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  integer = false,
  onChange
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  integer?: boolean;
  onChange: (value: number) => void;
}) {
  return (
    <label className="slider-field">
      <div className="slider-head">
        <span>{label}</span>
        <strong>{integer ? value.toFixed(0) : value.toFixed(2)}</strong>
      </div>
      <input type="range" value={value} min={min} max={max} step={step} onChange={(event) => onChange(Number(event.target.value))} />
    </label>
  );
}
