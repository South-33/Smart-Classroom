use std::{
    env,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, RwLock,
    },
    time::{Duration, Instant},
};

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tauri::State;
use tokio::sync::{Mutex as AsyncMutex, Notify};
use url::Url;

const DEFAULT_PORT: u16 = 8765;
const PREVIEW_STREAM_HEADER_BYTES: usize = 52;
const PREVIEW_STREAM_VERSION: u8 = 2;
const PREVIEW_STREAM_MAGIC: &[u8; 4] = b"SCJF";
const MAX_PREVIEW_JPEG_BYTES: usize = 4 * 1024 * 1024;
const PREVIEW_DEMAND_TTL: Duration = Duration::from_secs(2);

#[derive(Clone, Default)]
struct ConnectionConfig {
    base_url: String,
    token: String,
}

struct AppState {
    connection: RwLock<ConnectionConfig>,
    client: Client,
    recording_generation: AtomicU64,
    preview_generation: Arc<AtomicU64>,
    preview_a: Arc<PreviewSlot>,
    preview_b: Arc<PreviewSlot>,
}

struct PreviewSlot {
    state: AsyncMutex<PreviewSlotState>,
    notify: Notify,
}

struct PreviewSlotState {
    connection_generation: u64,
    worker_running: bool,
    latest: Option<Arc<RawPreviewFrame>>,
    error: Option<String>,
    last_requested: Instant,
}

impl PreviewSlot {
    fn new() -> Self {
        Self {
            state: AsyncMutex::new(PreviewSlotState {
                connection_generation: 0,
                worker_running: false,
                latest: None,
                error: None,
                last_requested: Instant::now(),
            }),
            notify: Notify::new(),
        }
    }
}

struct RawPreviewFrame {
    generation: String,
    sequence: u64,
    frame_index: u64,
    captured_at_ns: u64,
    published_at_ns: u64,
    source_age_ns: u64,
    jpeg: Vec<u8>,
}

struct PreviewStreamConnection {
    response: reqwest::Response,
    buffer: Vec<u8>,
    offset: usize,
    server_generation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LaunchConfig {
    remote_url: String,
    token: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct PreviewPacket {
    data_url: String,
    generation: String,
    sequence: u64,
    frame_index: u64,
    captured_at_ns: String,
    published_at_ns: String,
    source_age_ms: f64,
    request_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct RecordingFramePacket {
    data_url: String,
    at_seconds: f64,
    duration_seconds: f64,
    source_fps: f64,
    width: u32,
    height: u32,
    track_count: u32,
    sample_index: u32,
    encoded_at_seconds: f64,
    camera_at_seconds: Option<f64>,
    pair_skew_ms: Option<f64>,
    timing_quality: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct RecordingFramePairPacket {
    camera_a: Option<RecordingFramePacket>,
    camera_b: Option<RecordingFramePacket>,
    at_seconds: f64,
    duration_seconds: f64,
    sample_index: Option<u32>,
}

#[derive(Debug)]
struct RecordingFrameFetchError {
    status: Option<StatusCode>,
    message: String,
}

impl RecordingFrameFetchError {
    fn camera_unavailable(&self) -> bool {
        matches!(
            self.status,
            Some(StatusCode::NOT_FOUND | StatusCode::UNPROCESSABLE_ENTITY)
        ) && !self.message.contains("API route unavailable")
    }
}

fn normalize_remote_url(input: &str) -> Result<String, String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err("remote address is required".into());
    }
    let candidate = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("http://{trimmed}")
    };
    let mut parsed = Url::parse(&candidate).map_err(|_| "invalid remote address".to_string())?;
    match parsed.scheme() {
        "http" | "https" => {}
        _ => return Err("remote address must use http or https".into()),
    }
    if parsed.host_str().is_none() {
        return Err("remote address is missing a host".into());
    }
    if parsed.path() != "/" || parsed.query().is_some() || parsed.fragment().is_some() {
        return Err("remote address must not contain a path, query, or fragment".into());
    }
    if parsed.port().is_none() {
        parsed
            .set_port(Some(DEFAULT_PORT))
            .map_err(|_| "could not apply the default remote port".to_string())?;
    }
    parsed.set_path("");
    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

fn launch_config_from_process() -> LaunchConfig {
    let mut remote_url = env::var("SMARTCAMPUS_REMOTE_URL").unwrap_or_default();
    let mut token = env::var("SMARTCAMPUS_REMOTE_TOKEN").unwrap_or_default();
    let args: Vec<String> = env::args().collect();
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--remote" if index + 1 < args.len() => {
                remote_url = args[index + 1].clone();
                index += 2;
            }
            "--token" if index + 1 < args.len() => {
                token = args[index + 1].clone();
                index += 2;
            }
            _ => index += 1,
        }
    }
    if remote_url.trim().is_empty() {
        remote_url = "http://127.0.0.1:8765".into();
    }
    LaunchConfig { remote_url, token }
}

fn connection(state: &State<'_, AppState>) -> Result<ConnectionConfig, String> {
    state
        .connection
        .read()
        .map_err(|_| "connection state is unavailable".to_string())
        .map(|value| value.clone())
}

fn request_with_auth(
    client: &Client,
    config: &ConnectionConfig,
    method: reqwest::Method,
    path: &str,
) -> Result<reqwest::RequestBuilder, String> {
    if !path.starts_with("/api/v1/") {
        return Err("desktop API paths must stay under /api/v1/".into());
    }
    let url = format!("{}{}", config.base_url, path);
    let mut request = client
        .request(method, url)
        .header("Accept", "application/json");
    if !config.token.is_empty() {
        request = request.bearer_auth(&config.token);
    }
    Ok(request)
}

async fn response_error(response: reqwest::Response) -> String {
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        return format!("SmartCampus authorization failed ({status})");
    }
    if let Ok(value) = serde_json::from_str::<Value>(&text) {
        if let Some(message) = value.get("error").and_then(Value::as_str) {
            if status == StatusCode::NOT_FOUND && message.eq_ignore_ascii_case("not found") {
                return "SmartCampus API route unavailable (404)".to_string();
            }
            return message.to_string();
        }
    }
    if status == StatusCode::NOT_FOUND {
        return "SmartCampus API route unavailable (404)".to_string();
    }
    if text.trim().is_empty() {
        format!("SmartCampus request failed ({status})")
    } else {
        format!("SmartCampus request failed ({status}): {}", text.trim())
    }
}

#[tauri::command]
fn launch_config() -> LaunchConfig {
    launch_config_from_process()
}

#[tauri::command]
fn set_connection(
    state: State<'_, AppState>,
    remote_url: String,
    token: String,
) -> Result<LaunchConfig, String> {
    let normalized = normalize_remote_url(&remote_url)?;
    let mut guard = state
        .connection
        .write()
        .map_err(|_| "connection state is unavailable".to_string())?;
    guard.base_url = normalized.clone();
    guard.token = token.clone();
    state.recording_generation.fetch_add(1, Ordering::AcqRel);
    state.preview_generation.fetch_add(1, Ordering::AcqRel);
    Ok(LaunchConfig {
        remote_url: normalized,
        token,
    })
}

fn preview_header_u64(header: &[u8], start: usize) -> Result<u64, String> {
    let bytes: [u8; 8] = header
        .get(start..start + 8)
        .ok_or_else(|| "invalid preview stream header".to_string())?
        .try_into()
        .map_err(|_| "invalid preview stream header".to_string())?;
    Ok(u64::from_be_bytes(bytes))
}

fn preview_header_u32(header: &[u8], start: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = header
        .get(start..start + 4)
        .ok_or_else(|| "invalid preview stream header".to_string())?
        .try_into()
        .map_err(|_| "invalid preview stream header".to_string())?;
    Ok(u32::from_be_bytes(bytes))
}

async fn preview_stream_read_exact(
    stream: &mut PreviewStreamConnection,
    size: usize,
) -> Result<Vec<u8>, String> {
    while stream.buffer.len().saturating_sub(stream.offset) < size {
        let chunk = tokio::time::timeout(Duration::from_secs(2), stream.response.chunk())
            .await
            .map_err(|_| "preview stream timed out".to_string())?
            .map_err(|error| error.to_string())?
            .ok_or_else(|| "preview stream ended".to_string())?;
        stream.buffer.extend_from_slice(&chunk);
    }
    let end = stream.offset + size;
    let value = stream.buffer[stream.offset..end].to_vec();
    stream.offset = end;
    if stream.offset == stream.buffer.len() {
        stream.buffer.clear();
        stream.offset = 0;
    } else if stream.offset >= 64 * 1024 {
        stream.buffer.drain(..stream.offset);
        stream.offset = 0;
    }
    Ok(value)
}

async fn open_preview_stream(
    client: &Client,
    config: &ConnectionConfig,
    slot: &str,
) -> Result<PreviewStreamConnection, String> {
    let url = format!("{}/api/v1/stream/{slot}", config.base_url);
    let mut request = client
        .get(url)
        .header("Accept", "application/x-smartcampus-preview");
    if !config.token.is_empty() {
        request = request.bearer_auth(&config.token);
    }
    let response = tokio::time::timeout(Duration::from_secs(4), request.send())
        .await
        .map_err(|_| "preview stream connection timed out".to_string())?
        .map_err(|error| error.to_string())?;
    if !response.status().is_success() {
        return Err(response_error(response).await);
    }
    let server_generation = response
        .headers()
        .get("X-SmartCampus-Generation")
        .and_then(|value| value.to_str().ok())
        .map(str::to_string)
        .ok_or_else(|| "preview stream missing generation".to_string())?;
    if server_generation.is_empty()
        || server_generation.len() > 64
        || !server_generation
            .chars()
            .all(|value| value.is_ascii_hexdigit())
    {
        return Err("invalid preview generation".into());
    }
    Ok(PreviewStreamConnection {
        response,
        buffer: Vec::with_capacity(64 * 1024),
        offset: 0,
        server_generation,
    })
}

async fn read_preview_stream_frame(
    stream: &mut PreviewStreamConnection,
) -> Result<RawPreviewFrame, String> {
    let header = preview_stream_read_exact(stream, PREVIEW_STREAM_HEADER_BYTES).await?;
    if header.get(0..4) != Some(PREVIEW_STREAM_MAGIC.as_slice())
        || header.get(4).copied() != Some(PREVIEW_STREAM_VERSION)
    {
        return Err("invalid preview stream header".into());
    }
    let sequence = preview_header_u64(&header, 8)?;
    let frame_index = preview_header_u64(&header, 16)?;
    let captured_at_ns = preview_header_u64(&header, 24)?;
    let published_at_ns = preview_header_u64(&header, 32)?;
    let source_age_ns = preview_header_u64(&header, 40)?;
    let jpeg_length = preview_header_u32(&header, 48)? as usize;
    if sequence == 0 || captured_at_ns == 0 || published_at_ns == 0 {
        return Err("invalid preview stream metadata".into());
    }
    if jpeg_length == 0 || jpeg_length > MAX_PREVIEW_JPEG_BYTES {
        return Err("invalid preview frame size".into());
    }
    let jpeg = preview_stream_read_exact(stream, jpeg_length).await?;
    Ok(RawPreviewFrame {
        generation: stream.server_generation.clone(),
        sequence,
        frame_index,
        captured_at_ns,
        published_at_ns,
        source_age_ns,
        jpeg,
    })
}

fn preview_frame_is_newer(
    frame: &RawPreviewFrame,
    after: Option<u64>,
    after_generation: Option<&str>,
) -> bool {
    after_generation != Some(frame.generation.as_str())
        || after.is_none_or(|previous| frame.sequence > previous)
}

async fn finish_preview_worker(slot_state: &PreviewSlot, connection_generation: u64) {
    let mut state = slot_state.state.lock().await;
    if state.connection_generation == connection_generation {
        state.worker_running = false;
        state.latest = None;
        state.error = None;
    }
    drop(state);
    slot_state.notify.notify_waiters();
}

async fn run_preview_worker(
    client: Client,
    config: ConnectionConfig,
    slot: String,
    connection_generation: u64,
    preview_generation: Arc<AtomicU64>,
    slot_state: Arc<PreviewSlot>,
) {
    loop {
        if preview_generation.load(Ordering::Acquire) != connection_generation {
            finish_preview_worker(&slot_state, connection_generation).await;
            return;
        }
        {
            let state = slot_state.state.lock().await;
            if state.connection_generation != connection_generation
                || state.last_requested.elapsed() > PREVIEW_DEMAND_TTL
            {
                drop(state);
                finish_preview_worker(&slot_state, connection_generation).await;
                return;
            }
        }

        let mut stream = match open_preview_stream(&client, &config, &slot).await {
            Ok(stream) => stream,
            Err(error) => {
                let mut state = slot_state.state.lock().await;
                if state.connection_generation == connection_generation {
                    state.latest = None;
                    state.error = Some(error);
                }
                drop(state);
                slot_state.notify.notify_waiters();
                tokio::time::sleep(Duration::from_millis(300)).await;
                continue;
            }
        };

        loop {
            if preview_generation.load(Ordering::Acquire) != connection_generation {
                finish_preview_worker(&slot_state, connection_generation).await;
                return;
            }
            {
                let state = slot_state.state.lock().await;
                if state.connection_generation != connection_generation
                    || state.last_requested.elapsed() > PREVIEW_DEMAND_TTL
                {
                    drop(state);
                    finish_preview_worker(&slot_state, connection_generation).await;
                    return;
                }
            }

            match read_preview_stream_frame(&mut stream).await {
                Ok(frame) => {
                    let mut state = slot_state.state.lock().await;
                    if state.connection_generation != connection_generation {
                        drop(state);
                        finish_preview_worker(&slot_state, connection_generation).await;
                        return;
                    }
                    // The drainer consumes every wire frame but retains exactly
                    // one newest JPEG. A slower WebView therefore cannot build
                    // a TCP/application backlog of obsolete preview images.
                    state.latest = Some(Arc::new(frame));
                    state.error = None;
                    drop(state);
                    slot_state.notify.notify_waiters();
                }
                Err(error) => {
                    let mut state = slot_state.state.lock().await;
                    if state.connection_generation == connection_generation {
                        state.latest = None;
                        state.error = Some(error);
                    }
                    drop(state);
                    slot_state.notify.notify_waiters();
                    break;
                }
            }
        }
    }
}

#[tauri::command]
async fn api_get(state: State<'_, AppState>, path: String) -> Result<Value, String> {
    let config = connection(&state)?;
    let response = request_with_auth(&state.client, &config, reqwest::Method::GET, &path)?
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if !response.status().is_success() {
        return Err(response_error(response).await);
    }
    response
        .json::<Value>()
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
async fn api_post(
    state: State<'_, AppState>,
    path: String,
    payload: Value,
) -> Result<Value, String> {
    let config = connection(&state)?;
    let timeout = if path == "/api/v1/control" {
        Duration::from_secs(45)
    } else if path == "/api/v1/service" {
        Duration::from_secs(30)
    } else {
        Duration::from_secs(20)
    };
    let response = request_with_auth(&state.client, &config, reqwest::Method::POST, &path)?
        .json(&payload)
        .timeout(timeout)
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if !response.status().is_success() {
        return Err(response_error(response).await);
    }
    response
        .json::<Value>()
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
async fn preview_frame(
    state: State<'_, AppState>,
    slot: String,
    after: Option<u64>,
    after_generation: Option<String>,
) -> Result<Option<PreviewPacket>, String> {
    let slot = slot.trim().to_ascii_uppercase();
    if slot != "A" && slot != "B" {
        return Err("preview slot must be A or B".into());
    }
    if let Some(generation) = after_generation.as_deref() {
        if generation.is_empty()
            || generation.len() > 64
            || !generation.chars().all(|value| value.is_ascii_hexdigit())
        {
            return Err("invalid preview generation".into());
        }
    }
    let config = connection(&state)?;
    let connection_generation = state.preview_generation.load(Ordering::Acquire);
    let request_started = Instant::now();
    let slot_state = if slot == "A" {
        state.preview_a.clone()
    } else {
        state.preview_b.clone()
    };

    let should_start = {
        let mut preview = slot_state.state.lock().await;
        if preview.connection_generation != connection_generation {
            preview.connection_generation = connection_generation;
            preview.worker_running = false;
            preview.latest = None;
            preview.error = None;
        }
        preview.last_requested = Instant::now();
        let start = !preview.worker_running;
        if start {
            preview.worker_running = true;
        }
        start
    };
    if should_start {
        let worker_slot = slot_state.clone();
        let client = state.client.clone();
        let preview_generation = state.preview_generation.clone();
        tauri::async_runtime::spawn(run_preview_worker(
            client,
            config,
            slot.clone(),
            connection_generation,
            preview_generation,
            worker_slot,
        ));
    }

    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let notified = slot_state.notify.notified();
        {
            let preview = slot_state.state.lock().await;
            if preview.connection_generation != connection_generation {
                return Ok(None);
            }
            if let Some(frame) = preview.latest.as_ref() {
                if preview_frame_is_newer(frame, after, after_generation.as_deref()) {
                    return Ok(Some(PreviewPacket {
                        data_url: format!("data:image/jpeg;base64,{}", BASE64.encode(&frame.jpeg)),
                        generation: frame.generation.clone(),
                        sequence: frame.sequence,
                        frame_index: frame.frame_index,
                        captured_at_ns: frame.captured_at_ns.to_string(),
                        published_at_ns: frame.published_at_ns.to_string(),
                        source_age_ms: frame.source_age_ns as f64 / 1_000_000.0,
                        request_ms: request_started.elapsed().as_secs_f64() * 1000.0,
                    }));
                }
            }
            if let Some(error) = preview.error.as_ref() {
                return Err(error.clone());
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(None);
        }
        if tokio::time::timeout(remaining, notified).await.is_err() {
            return Ok(None);
        }
    }
}

fn validate_recording_session(session_id: &str) -> Result<(), String> {
    if session_id.is_empty()
        || session_id.len() > 128
        || !session_id
            .chars()
            .all(|value| value.is_ascii_alphanumeric() || matches!(value, '.' | '_' | '-'))
        || session_id == "."
        || session_id == ".."
    {
        return Err("invalid recording session".into());
    }
    Ok(())
}

async fn fetch_recording_frame(
    state: &AppState,
    config: &ConnectionConfig,
    session_id: &str,
    slot: &str,
    at_seconds: f64,
    show_boxes: bool,
    show_pose: bool,
    show_labels: bool,
) -> Result<RecordingFramePacket, RecordingFrameFetchError> {
    let url = format!(
        "{}/api/v1/recordings/{}/frame/{}?at={:.6}&boxes={}&pose={}&labels={}",
        config.base_url,
        session_id,
        slot,
        at_seconds.max(0.0),
        if show_boxes { 1 } else { 0 },
        if show_pose { 1 } else { 0 },
        if show_labels { 1 } else { 0 },
    );
    let mut request = state
        .client
        .get(url)
        .header("Accept", "image/jpeg")
        .timeout(Duration::from_secs(5));
    if !config.token.is_empty() {
        request = request.bearer_auth(&config.token);
    }
    let response = request
        .send()
        .await
        .map_err(|error| RecordingFrameFetchError {
            status: None,
            message: error.to_string(),
        })?;
    if !response.status().is_success() {
        let status = response.status();
        return Err(RecordingFrameFetchError {
            status: Some(status),
            message: response_error(response).await,
        });
    }

    let header_f64 = |name: &str| -> f64 {
        response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<f64>().ok())
            .unwrap_or_default()
    };
    let header_u32 = |name: &str| -> u32 {
        response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<u32>().ok())
            .unwrap_or_default()
    };
    let header_optional_f64 = |name: &str| -> Option<f64> {
        response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<f64>().ok())
    };
    let header_string = |name: &str| -> String {
        response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned()
    };
    let at_seconds = header_f64("X-SmartCampus-At-Seconds");
    let duration_seconds = header_f64("X-SmartCampus-Duration-Seconds");
    let source_fps = header_f64("X-SmartCampus-Source-Fps");
    let width = header_u32("X-SmartCampus-Width");
    let height = header_u32("X-SmartCampus-Height");
    let track_count = header_u32("X-SmartCampus-Track-Count");
    let sample_index = header_u32("X-SmartCampus-Sample-Index");
    let encoded_at_seconds = header_f64("X-SmartCampus-Encoded-At-Seconds");
    let camera_at_seconds = header_optional_f64("X-SmartCampus-Camera-At-Seconds");
    let pair_skew_ms = header_optional_f64("X-SmartCampus-Pair-Skew-Ms");
    let timing_quality = header_string("X-SmartCampus-Timing-Quality");
    let bytes = response
        .bytes()
        .await
        .map_err(|error| RecordingFrameFetchError {
            status: None,
            message: error.to_string(),
        })?;
    Ok(RecordingFramePacket {
        data_url: format!("data:image/jpeg;base64,{}", BASE64.encode(bytes)),
        at_seconds,
        duration_seconds,
        source_fps,
        width,
        height,
        track_count,
        sample_index,
        encoded_at_seconds,
        camera_at_seconds,
        pair_skew_ms,
        timing_quality,
    })
}

#[tauri::command]
async fn recording_frame_pair(
    state: State<'_, AppState>,
    session_id: String,
    at_seconds: f64,
    include_a: bool,
    include_b: bool,
    show_boxes: bool,
    show_pose: bool,
    show_labels: bool,
) -> Result<RecordingFramePairPacket, String> {
    validate_recording_session(&session_id)?;
    if !include_a && !include_b {
        return Err("recording has no available camera files".into());
    }
    let config = connection(&state)?;
    let generation = state.recording_generation.fetch_add(1, Ordering::AcqRel) + 1;
    let fetch_slot = |slot: &'static str| {
        fetch_recording_frame(
            &state,
            &config,
            &session_id,
            slot,
            at_seconds,
            show_boxes,
            show_pose,
            show_labels,
        )
    };
    let camera_a = if include_a {
        match fetch_slot("A").await {
            Ok(frame) => Some(frame),
            Err(error) if include_b && error.camera_unavailable() => None,
            Err(error) => return Err(error.message),
        }
    } else {
        None
    };
    // The Jetson decoder is serial. Check freshness before asking for camera B
    // so a superseded A+B request never spends a second obsolete decode.
    if state.recording_generation.load(Ordering::Acquire) != generation {
        return Err("recording request superseded".into());
    }
    let camera_b = if include_b {
        match fetch_slot("B").await {
            Ok(frame) => Some(frame),
            Err(error) if camera_a.is_some() && error.camera_unavailable() => None,
            Err(error) => return Err(error.message),
        }
    } else {
        None
    };
    if state.recording_generation.load(Ordering::Acquire) != generation {
        return Err("recording request superseded".into());
    }
    if camera_a.is_none() && camera_b.is_none() {
        return Err("recording has no decodable camera files".into());
    }
    if let (Some(a), Some(b)) = (&camera_a, &camera_b) {
        if a.sample_index != b.sample_index {
            return Err("recording camera files do not share the selected source sample".into());
        }
    }
    let at_seconds = camera_a
        .as_ref()
        .or(camera_b.as_ref())
        .map(|frame| frame.at_seconds)
        .unwrap_or_default();
    let duration_seconds = match (&camera_a, &camera_b) {
        (Some(a), Some(b)) => a.duration_seconds.min(b.duration_seconds),
        (Some(a), None) => a.duration_seconds,
        (None, Some(b)) => b.duration_seconds,
        (None, None) => 0.0,
    };
    let sample_index = camera_a
        .as_ref()
        .or(camera_b.as_ref())
        .map(|frame| frame.sample_index);
    Ok(RecordingFramePairPacket {
        camera_a,
        camera_b,
        at_seconds,
        duration_seconds,
        sample_index,
    })
}

#[tauri::command]
async fn open_lcd_window(app: tauri::AppHandle) -> Result<(), String> {
    use tauri::Manager;
    if let Some(window) = app.get_webview_window("lcd") {
        window.show().map_err(|e| e.to_string())?;
        window.set_focus().map_err(|e| e.to_string())?;
        return Ok(());
    }
    tauri::WebviewWindowBuilder::new(
        &app,
        "lcd",
        tauri::WebviewUrl::App("index.html?window=lcd".into()),
    )
    .title("SmartCampus LCD Terminal")
    .inner_size(600.0, 1024.0)
    .min_inner_size(600.0, 1024.0)
    .max_inner_size(600.0, 1024.0)
    .resizable(false)
    .maximizable(false)
    .build()
    .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let initial = launch_config_from_process();
    let normalized = normalize_remote_url(&initial.remote_url)
        .unwrap_or_else(|_| "http://127.0.0.1:8765".into());
    let client = Client::builder()
        .tcp_nodelay(true)
        .pool_idle_timeout(Duration::from_secs(30))
        .build()
        .expect("desktop HTTP client");
    tauri::Builder::default()
        .manage(AppState {
            connection: RwLock::new(ConnectionConfig {
                base_url: normalized,
                token: initial.token,
            }),
            client,
            recording_generation: AtomicU64::new(0),
            preview_generation: Arc::new(AtomicU64::new(0)),
            preview_a: Arc::new(PreviewSlot::new()),
            preview_b: Arc::new(PreviewSlot::new()),
        })
        .invoke_handler(tauri::generate_handler![
            launch_config,
            set_connection,
            api_get,
            api_post,
            preview_frame,
            recording_frame_pair,
            open_lcd_window
        ])
        .run(tauri::generate_context!())
        .expect("error while running SmartCampus desktop");
}

#[cfg(test)]
mod tests {
    use super::{
        normalize_remote_url, preview_frame_is_newer, preview_header_u32, preview_header_u64,
        RawPreviewFrame, RecordingFrameFetchError, PREVIEW_STREAM_HEADER_BYTES,
        PREVIEW_STREAM_MAGIC, PREVIEW_STREAM_VERSION,
    };
    use reqwest::StatusCode;

    #[test]
    fn normalizes_bare_host_and_default_port() {
        assert_eq!(
            normalize_remote_url("jetson-campus").unwrap(),
            "http://jetson-campus:8765"
        );
    }

    #[test]
    fn keeps_explicit_https_port() {
        assert_eq!(
            normalize_remote_url("https://campus.example:9443").unwrap(),
            "https://campus.example:9443"
        );
    }

    #[test]
    fn only_frame_specific_failures_can_fall_back_to_the_other_camera() {
        let corrupt = RecordingFrameFetchError {
            status: Some(StatusCode::UNPROCESSABLE_ENTITY),
            message: "recording frame could not be decoded".into(),
        };
        let missing_file = RecordingFrameFetchError {
            status: Some(StatusCode::NOT_FOUND),
            message: "recording video unavailable".into(),
        };
        let missing_route = RecordingFrameFetchError {
            status: Some(StatusCode::NOT_FOUND),
            message: "SmartCampus API route unavailable (404)".into(),
        };
        let network = RecordingFrameFetchError {
            status: None,
            message: "connection reset".into(),
        };

        assert!(corrupt.camera_unavailable());
        assert!(missing_file.camera_unavailable());
        assert!(!missing_route.camera_unavailable());
        assert!(!network.camera_unavailable());
    }

    #[test]
    fn parses_preview_stream_v2_metadata() {
        let mut header = vec![0_u8; PREVIEW_STREAM_HEADER_BYTES];
        header[0..4].copy_from_slice(PREVIEW_STREAM_MAGIC);
        header[4] = PREVIEW_STREAM_VERSION;
        header[8..16].copy_from_slice(&12_u64.to_be_bytes());
        header[16..24].copy_from_slice(&34_u64.to_be_bytes());
        header[24..32].copy_from_slice(&56_u64.to_be_bytes());
        header[32..40].copy_from_slice(&78_u64.to_be_bytes());
        header[40..48].copy_from_slice(&9_500_000_u64.to_be_bytes());
        header[48..52].copy_from_slice(&1234_u32.to_be_bytes());

        assert_eq!(preview_header_u64(&header, 8).unwrap(), 12);
        assert_eq!(preview_header_u64(&header, 16).unwrap(), 34);
        assert_eq!(preview_header_u64(&header, 24).unwrap(), 56);
        assert_eq!(preview_header_u64(&header, 32).unwrap(), 78);
        assert_eq!(preview_header_u64(&header, 40).unwrap(), 9_500_000);
        assert_eq!(preview_header_u32(&header, 48).unwrap(), 1234);
    }

    #[test]
    fn preview_cursor_accepts_resets_only_across_generations() {
        let frame = RawPreviewFrame {
            generation: "b".repeat(48),
            sequence: 2,
            frame_index: 1,
            captured_at_ns: 10,
            published_at_ns: 11,
            source_age_ns: 1,
            jpeg: vec![1],
        };

        assert!(preview_frame_is_newer(
            &frame,
            Some(100),
            Some(&"a".repeat(48))
        ));
        assert!(!preview_frame_is_newer(
            &frame,
            Some(2),
            Some(&"b".repeat(48))
        ));
        assert!(!preview_frame_is_newer(
            &frame,
            Some(3),
            Some(&"b".repeat(48))
        ));
        assert!(preview_frame_is_newer(
            &frame,
            Some(1),
            Some(&"b".repeat(48))
        ));
    }
}
