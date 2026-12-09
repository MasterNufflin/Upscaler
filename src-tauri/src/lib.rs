use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::Arc;
use tauri::http::{header, Response, StatusCode};
use upscaler_core::{built_in_presets, HardwareInfo, Preset};
use upscaler_models::ModelRegistry;

pub struct AppState {
    /// Raw binary preview payloads keyed by frame id (`<item_id>:orig`, `<item_id>:out`, `<item_id>:roi`).
    pub preview_cache: Arc<RwLock<HashMap<String, Vec<u8>>>>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            preview_cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }
}

#[tauri::command]
fn get_presets() -> Vec<Preset> {
    built_in_presets()
}

#[tauri::command]
fn get_hardware_info() -> HardwareInfo {
    ModelRegistry::detect_hardware()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "upscaler=info,wgpu=warn".into()),
        )
        .init();

    let state = AppState::default();
    let preview_cache = Arc::clone(&state.preview_cache);

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .manage(state)
        .register_uri_scheme_protocol("preview", move |_ctx, request| {
            let key = request.uri().path().trim_start_matches('/').to_string();
            let guard = preview_cache.read();
            if let Some(bytes) = guard.get(&key) {
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/octet-stream")
                    .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                    .header(header::CACHE_CONTROL, "no-store")
                    .body(bytes.clone())
                    .unwrap_or_else(|_| Response::new(Vec::new()))
            } else {
                Response::builder()
                    .status(StatusCode::NOT_FOUND)
                    .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                    .body(b"Frame not found".to_vec())
                    .unwrap_or_else(|_| Response::new(Vec::new()))
            }
        })
        .invoke_handler(tauri::generate_handler![get_presets, get_hardware_info])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
