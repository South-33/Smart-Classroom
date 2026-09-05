use std::{
    env,
    sync::{
        atomic::{AtomicU64, Ordering},
        RwLock,
    },
    time::Duration,
};

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tauri::State;
use url::Url;

const DEFAULT_PORT: u16 = 8765;

#[derive(Clone, Default)]
struct ConnectionConfig {
    base_url: String,
    token: String,
}

struct AppState {
    connection: RwLock<ConnectionConfig>,
    client: Client,
    recording_generation: AtomicU64,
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
    sequence: u64,
    frame_index: u64,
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
    Ok(LaunchConfig {
        remote_url: normalized,
        token,
    })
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
) -> Result<Option<PreviewPacket>, String> {
    let slot = slot.trim().to_ascii_uppercase();
    if slot != "A" && slot != "B" {
        return Err("preview slot must be A or B".into());
    }
    let config = connection(&state)?;
    let mut path = format!("/api/v1/preview/{slot}?wait=1");
    if let Some(sequence) = after {
        path.push_str(&format!("&after={sequence}"));
    }
    let url = format!("{}{}", config.base_url, path);
    let mut request = state
        .client
        .get(url)
        .header("Accept", "image/jpeg")
        .timeout(Duration::from_secs(4));
    if !config.token.is_empty() {
        request = request.bearer_auth(&config.token);
    }
    let response = request.send().await.map_err(|error| error.to_string())?;
    if response.status() == StatusCode::NO_CONTENT {
        return Ok(None);
    }
    if !response.status().is_success() {
        return Err(response_error(response).await);
    }
    let sequence = response
        .headers()
        .get("X-SmartCampus-Sequence")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or_default();
    let frame_index = response
        .headers()
        .get("X-SmartCampus-Frame-Index")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or_default();
    let bytes = response.bytes().await.map_err(|error| error.to_string())?;
    Ok(Some(PreviewPacket {
        data_url: format!("data:image/jpeg;base64,{}", BASE64.encode(bytes)),
        sequence,
        frame_index,
    }))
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
    use super::{normalize_remote_url, RecordingFrameFetchError};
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
}
