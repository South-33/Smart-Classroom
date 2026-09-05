export type UnknownRecord = Record<string, unknown>;

export interface MetricWindow {
  current_2s?: number | null;
  p50_30s?: number | null;
  p95_30s?: number | null;
}

interface StreamStatus extends UnknownRecord {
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
  track_id?: number | null;
  confidence?: number | null;
  certainty?: string | null;
  passage_event_id?: string | null;
  detail?: string | null;
  historical_source?: string | null;
}

export interface AttendancePayload extends UnknownRecord {
  available?: boolean;
  complete?: boolean;
  revision?: string;
  generated_at?: number;
  range_start?: number | null;
  range_end?: number | null;
  events?: AttendanceEvent[];
  presence_events?: AttendanceEvent[];
  error?: string;
}

interface RecordingOverviewPerson extends UnknownRecord {
  identity_label: string;
  first_seen_at?: number | null;
  last_seen_at?: number | null;
  inside_first_seen_at?: number | null;
  inside_last_seen_at?: number | null;
  outside_first_seen_at?: number | null;
  outside_last_seen_at?: number | null;
  inside_evidence?: boolean;
  outside_evidence?: boolean;
  samples?: number;
  recordings?: number;
  moments?: number;
  inside_moments?: number;
  outside_moments?: number;
}

export interface RecordingOverviewDay extends UnknownRecord {
  date: string;
  coverage_seconds?: number;
  recording_count?: number;
  event_count?: number;
  event_counts?: {
    entry?: number;
    exit?: number;
    unconfirmed?: number;
    inside?: number;
    outside?: number;
  };
  known_recordings?: number;
  known_moments?: number;
  known_inside_moments?: number;
  known_outside_moments?: number;
  known_people_count?: number;
  people?: RecordingOverviewPerson[];
}

export interface RecordingOverviewPayload extends UnknownRecord {
  available?: boolean;
  year?: string;
  month?: string;
  revision?: string;
  days?: RecordingOverviewDay[];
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
  session_started_at?: string;
  finished_at?: string | null;
  duration_seconds?: number;
  recorder_elapsed_seconds?: number;
  timing_quality?: "source_indexed" | "approximate_legacy" | string;
  wall_clock_adjusted?: boolean;
  coverage_intervals?: Array<{
    start_seconds?: number;
    end_seconds?: number;
  }>;
  coverage_gaps?: Array<{
    start_seconds?: number;
    end_seconds?: number;
    duration_seconds?: number;
    reason?: string;
  }>;
  target_fps?: number;
  payload_bytes?: number;
  paired_samples?: number;
  dropped_pairs?: number;
  retention_class?: "background" | "context" | "event" | string;
  event_group_id?: string | null;
  trigger_reasons?: string[];
  ended_reason?: string | null;
  health_reasons?: string[];
  linked_event_ids?: string[];
  known_labels?: string[];
  related_known_labels?: string[];
  known_presence?: Array<{
    identity_label?: string;
    camera?: "A" | "B" | string;
    first_at_seconds?: number | null;
    last_at_seconds?: number | null;
    first_confidence?: number | null;
    last_confidence?: number | null;
    samples?: number;
  }>;
  known_count?: number;
  unknown_track_count?: number;
  peak_people?: number;
  has_people?: boolean;
  first_person_at_seconds?: number | null;
  last_person_at_seconds?: number | null;
  entries?: number;
  exits?: number;
  unconfirmed_passages?: number;
  passage_events?: Array<{
    event_id?: string;
    direction?: string;
    status?: string;
    identity_label?: string | null;
    identity_source?: string | null;
    identity_labeled_at?: string | null;
    confidence?: number | null;
    reason?: string;
    source_camera?: string | null;
    source_role?: string | null;
    arrival_camera?: string | null;
    arrival_role?: string | null;
    sample_index?: number;
    at_seconds?: number | null;
  }>;
  cameras?: Record<string, {
    name?: string | null;
    role?: string | null;
    unique_tracks?: number;
    peak_people?: number;
    known_labels?: string[];
    first_person_at_seconds?: number | null;
    last_person_at_seconds?: number | null;
  }>;
  videos?: Record<string, boolean>;
  playable?: boolean;
  error?: string | null;
}

export interface RecordingsPayload extends UnknownRecord {
  available?: boolean;
  date?: string;
  revision?: string;
  unchanged?: boolean;
  days?: string[];
  recordings?: RecordingItem[];
  recorder?: RecordingRecorderState | null;
  error?: string;
}

interface RecordingRecorderState extends UnknownRecord {
  recording?: boolean;
  mode?: string | null;
  session?: string | null;
  session_age_seconds?: number | null;
  effective_fps?: number | null;
  health_allowed?: boolean | null;
  health_reasons?: string[];
  writer_pairs?: number;
  writer_drops?: number;
  source_age_seconds?: number | null;
  last_error?: string | null;
  age_seconds?: number | null;
}

export interface RecordingFocus extends UnknownRecord {
  primary_camera?: "A" | "B" | string;
  at_seconds?: number;
  reason?: string;
}

export interface RecordingOpenRequest {
  id: number;
  atMs: number;
  person?: string;
}
