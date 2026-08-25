export type UnknownRecord = Record<string, unknown>;

export interface MetricWindow {
  current_2s?: number | null;
  p50_30s?: number | null;
  p95_30s?: number | null;
}

export interface StreamStatus extends UnknownRecord {
  processed?: MetricWindow;
  camera?: UnknownRecord;
  exposure?: UnknownRecord;
  capture_health?: UnknownRecord;
  stages?: Record<string, MetricWindow>;
  face_path?: UnknownRecord;
  tracks?: UnknownRecord[];
}

export interface SmartCampusStatus extends UnknownRecord {
  state?: string;
  pid?: number;
  started_at?: number;
  error?: string | null;
  streams?: Record<string, StreamStatus>;
  health?: UnknownRecord & {
    global_stages?: Record<string, MetricWindow>;
    uptime_seconds?: number;
    system_uptime_seconds?: number;
  };
  enrollment?: UnknownRecord;
  passage?: UnknownRecord;
  host_resources?: UnknownRecord;
  recorder?: UnknownRecord;
  remote_transport?: UnknownRecord;
}

export interface AttendanceEvent extends UnknownRecord {
  event_id?: string;
  occurred_at?: number;
  monotonic_ms?: number;
  kind?: string;
  subject_id?: string;
  identity_label?: string | null;
  camera_role?: string | null;
  confidence?: number | null;
  certainty?: string | null;
  detail?: string | null;
}

export interface AttendancePayload extends UnknownRecord {
  available?: boolean;
  generated_at?: number;
  events?: AttendanceEvent[];
  error?: string;
}

export interface CameraControl extends UnknownRecord {
  name: string;
  label?: string;
  type?: "bool" | "menu" | "integer_menu" | "int" | string;
  value?: unknown;
  minimum?: number;
  maximum?: number;
  step?: number;
  default?: unknown;
  inactive?: boolean;
  read_only?: boolean;
  options?: Array<{ label?: string; value?: unknown }>;
}

export interface RecordingItem extends UnknownRecord {
  session_id: string;
  state?: string;
  started_at?: string;
  finished_at?: string | null;
  duration_seconds?: number;
  target_fps?: number;
  payload_bytes?: number;
  paired_samples?: number;
  dropped_pairs?: number;
  retention_class?: "background" | "context" | "event" | string;
  event_group_id?: string | null;
  trigger_reasons?: string[];
  linked_event_ids?: string[];
  cameras?: Record<string, { name?: string | null; role?: string | null }>;
  videos?: Record<string, boolean>;
  playable?: boolean;
  error?: string | null;
}

export interface RecordingsPayload extends UnknownRecord {
  available?: boolean;
  date?: string;
  days?: string[];
  recordings?: RecordingItem[];
  error?: string;
}

export interface RecordingFocus extends UnknownRecord {
  primary_camera?: "A" | "B" | string;
  at_seconds?: number;
  reason?: string;
}
