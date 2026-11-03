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

export interface FaceGalleryCapture extends UnknownRecord {
  eligible?: boolean;
  capture_id?: string;
  created_at?: number;
  frame_index?: number;
  timestamp_ms?: number;
  face_sha256?: string;
  face_width?: number;
  face_height?: number;
  pad_live_score?: number | null;
  image_path?: string;
  selection_score?: number;
  native_face_side_px?: number;
  defects?: string[];
  view?: string;
}

interface FaceGalleryEncounter extends UnknownRecord {
  encounter_id?: string;
  created_at?: number;
  run_id?: string;
  slot_id?: string;
  camera_role?: string | null;
  track_id?: number;
  track_epoch_frame_index?: number | null;
  backend_id?: string;
  capture_count?: number;
  profile_id?: string;
  profile_size?: number;
  cannot_link_count?: number;
  captures?: FaceGalleryCapture[];
}

export interface FaceGalleryReviewPayload extends UnknownRecord {
  available?: boolean;
  revision?: string;
  unchanged?: boolean;
  mode?: string;
  automatic_linking?: boolean;
  grouping_role?: string;
  reason?: string;
  encounters?: FaceGalleryEncounter[];
  profiles?: Array<{
    profile_id: string;
    display_name: string;
    encounter_id: string;
    encounter_ids: string[];
    capture_count: number;
    usable_capture_count: number;
    selected_capture_ids: string[];
    created_at: number;
    last_seen_at: number;
    suggested_group: boolean;
    lifecycle_state?: "provisional" | "mature" | "locked";
    current_crop_contract: boolean;
    coverage_complete: boolean;
    ready_to_review: boolean;
    slots: Array<{ view: string; label: string; capture_id: string | null; selection_score: number | null }>;
  }>;
  lifecycle_profiles?: Array<{
    profile_id: string;
    display_name: string;
    encounter_id: string;
    encounter_ids: string[];
    capture_count: number;
    usable_capture_count: number;
    selected_capture_ids: string[];
    created_at: number;
    last_seen_at: number;
    suggested_group: boolean;
    lifecycle_state?: "provisional" | "mature" | "locked";
    current_crop_contract: boolean;
    coverage_complete: boolean;
    ready_to_review: boolean;
    slots: Array<{ view: string; label: string; capture_id: string | null; selection_score: number | null }>;
  }>;
  lifecycle?: {
    candidate_id?: string;
    full_profiles_loaded?: number;
    half_profiles?: number;
    locked_half_profiles?: number;
    persisted?: boolean;
  };
  review_store?: UnknownRecord | null;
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

export interface AttendanceUnnamedEpisode {
  episode_id: string;
  session_id: string;
  camera: "A" | "B" | string;
  occurred_at: number;
  ended_at: number;
  recording_at_seconds: number;
  duration_seconds: number;
  samples?: number;
  timing_quality?: string;
}

export interface AttendanceUnnamedPayload extends UnknownRecord {
  available: boolean;
  date: string;
  revision?: string;
  unchanged?: boolean;
  complete?: boolean;
  legacy_sessions_without_timing?: number;
  episodes?: AttendanceUnnamedEpisode[];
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
  day_summaries?: Array<{
    date: string;
    coverage_seconds: number;
  }>;
  recordings?: RecordingItem[];
  next_before?: string | null;
  recorder?: RecordingRecorderState | null;
  error?: string;
}

export interface RecordingCalendarPayload extends UnknownRecord {
  available?: boolean;
  revision?: string;
  unchanged?: boolean;
  days?: Array<{
    date: string;
    coverage_seconds: number;
  }>;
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
  exact?: boolean;
  autoplay?: boolean;
  person?: string;
  sessionId?: string;
  atSeconds?: number;
}
