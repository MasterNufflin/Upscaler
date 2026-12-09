pub mod commands;
pub mod menu;
pub mod state;

use std::sync::Arc;
use std::time::Duration;

use tauri::http::{header, Method, Response, StatusCode};
use tauri::Manager;

pub use commands::{EVENT_MODEL_DOWNLOAD, EVENT_UPSCALER_PROGRESS};
pub use state::{
    expand_image_paths, percent_decode_path, AiRawCacheKey, AppState, CachedPreview,
    ModelDownloadEvent, PreviewResult, QueueEntry,
};

/// Interval at which the background watchdog polls `ModelLifecycleManager` for >2 min Level 3 idle eviction.
const IDLE_EVICTION_POLL_INTERVAL: Duration = Duration::from_secs(30);

/// Build an HTTP response for a `preview://` protocol request from `preview_cache`.
/// Exposed publicly so integration tests can verify exact CORS, caching, percent-decoding,
/// and binary `UPSP` / PNG thumbnail responses.
pub fn handle_preview_protocol_request(
    cache: &parking_lot::RwLock<std::collections::HashMap<String, CachedPreview>>,
    method: &Method,
    raw_uri_path: &str,
) -> Response<Vec<u8>> {
    if *method == Method::OPTIONS {
        return Response::builder()
            .status(StatusCode::NO_CONTENT)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .header(header::ACCESS_CONTROL_ALLOW_METHODS, "GET, OPTIONS")
            .header(header::ACCESS_CONTROL_ALLOW_HEADERS, "*")
            .header(header::CACHE_CONTROL, "no-store")
            .body(Vec::new())
            .unwrap_or_else(|_| Response::new(Vec::new()));
    }

    let trimmed = raw_uri_path.trim_start_matches('/');
    let key = percent_decode_path(trimmed);

    let guard = cache.read();
    if let Some(entry) = guard.get(&key) {
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, entry.content_type)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .header(header::CACHE_CONTROL, "no-store")
            .body(entry.bytes.clone())
            .unwrap_or_else(|_| Response::new(Vec::new()))
    } else {
        Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .header(header::CACHE_CONTROL, "no-store")
            .body(b"Frame not found".to_vec())
            .unwrap_or_else(|_| Response::new(Vec::new()))
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "upscaler=info,wgpu=warn".into()),
        )
        .init();

    let state = AppState::new();
    let preview_cache = Arc::clone(&state.preview_cache);
    let lifecycle_for_watchdog = Arc::clone(&state.lifecycle);
    let state_for_setup = state.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .manage(state)
        .setup(move |app| {
            // Install initial native application menu bar (File, Edit, View, Language, Window).
            let init_menu = menu::build_app_menu(app.handle(), "en")?;
            app.set_menu(init_menu)?;
            app.on_menu_event(|app_handle, event| {
                menu::handle_menu_event(app_handle, event.id().as_ref());
            });

            // Resolve bundled models directory from Tauri application resources if present.
            if let Ok(res_dir) = app.path().resource_dir() {
                let candidate_nested = res_dir.join("resources").join("models");
                let candidate_direct = res_dir.join("models");
                let bundled_dir = if candidate_nested.is_dir() {
                    Some(candidate_nested)
                } else if candidate_direct.is_dir() {
                    Some(candidate_direct)
                } else {
                    None
                };
                if bundled_dir.is_some() {
                    state_for_setup.set_bundled_models_dir(bundled_dir);
                }
            }

            // Spawn background idle-eviction watchdog checking every 30s to auto-unload
            // Level 3 diffusion models after > 2 minutes of inactivity.
            let lifecycle = Arc::clone(&lifecycle_for_watchdog);
            tauri::async_runtime::spawn(async move {
                let mut interval = tokio::time::interval(IDLE_EVICTION_POLL_INTERVAL);
                loop {
                    interval.tick().await;
                    let evicted = lifecycle.check_idle_eviction();
                    if !evicted.is_empty() {
                        tracing::info!(?evicted, "Background watchdog evicted idle heavy models");
                    }
                }
            });

            Ok(())
        })
        .register_uri_scheme_protocol("preview", move |_ctx, request| {
            handle_preview_protocol_request(
                &preview_cache,
                request.method(),
                request.uri().path(),
            )
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_presets,
            commands::get_hardware_info,
            commands::add_files_to_queue,
            commands::remove_queue_item,
            commands::prepare_original,
            commands::clear_queue,
            commands::render_preview,
            commands::cancel_preview,
            commands::export_single,
            commands::export_batch_folder,
            commands::export_batch_zip,
            commands::cancel_job,
            commands::list_models,
            commands::download_model,
            commands::delete_model,
            commands::set_language,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
