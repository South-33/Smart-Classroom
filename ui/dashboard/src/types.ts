export type UnknownRecord = Record<string, unknown>;

export interface MetricWindow {
  count_2s?: number;
  count_30s?: number;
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
  presence?: UnknownRecord;
  passage?: UnknownRecord;
  host_resources?: UnknownRecord;
  recorder?: UnknownRecord;
  remote_transport?: UnknownRecord;
}

interface FaceGalleryRecordingLink extends UnknownRecord {
  state?: "exact" | "near" | string;
  session?: string;
  sample_index?: number;
  at_seconds?: number | null;
  saved_source_frame_index?: number;
  source_frame_delta?: number;
  started_at?: string | number | null;
}

export interface FaceGalleryEncounter extends UnknownRecord {
  encounter_id?: string;
  epoch?: string;
  sample_count?: number;
  anchor_count?: number;
  trusted_pairwise_min?: number | null;
  trusted_pairwise_median?: number | null;
  minimum_sample_median_similarity?: number | null;
  sample_median_similarity_p25?: number | null;
  started_at_ms?: number;
  ended_at_ms?: number;
  recording?: FaceGalleryRecordingLink | null;
  recording_exact_links?: number;
  recording_near_links?: number;
  review_state?: "live" | "saved" | string;
  profile_id?: string;
  profile_size?: number;
  cannot_link_count?: number;
}

export interface FaceGalleryReviewPayload extends UnknownRecord {
  available?: boolean;
  mode?: string;
  automatic_linking?: boolean;
  suggestions_enabled?: boolean;
  reason?: string;
  diagnostics?: UnknownRecord;
  encounters?: FaceGalleryEncounter[];
  suggestions?: UnknownRecord[];
  review_store?: UnknownRecord | null;
  recording_link_summary?: UnknownRecord;
  privacy?: string;
  error?: string;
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
  recording_session_id?: string | null;
  recording_at_seconds?: number | null;
  recording_timing_quality?: string | null;
}

export interface AttendanceDayPayload extends UnknownRecord {
  available: boolean;
  date: string;
  journal_available: boolean;
  journal_complete: boolean;
  recording_available: boolean;
  events?: AttendanceEvent[];
  movement_summary?: {
    entries?: number;
    exits?: number;
    needs_review?: number;
  };
  review_events?: Array<{
    event_id?: string;
    occurred_at?: number;
    direction?: string;
    status?: string;
    confidence?: number | null;
    reason?: string | null;
    session_id?: string;
    at_seconds?: number | null;
  }>;
  error?: string;
}

export interface AttendanceCalendarPayload {
  available: boolean;
  month: string;
  days: Array<{ date: string; labels: string[] }>;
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

export interface RecordingOpenRequest {
  id: number;
  atMs: number;
  person?: string;
  sessionId?: string;
  atSeconds?: number;
}
