use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use upscaler_core::{ModelDescriptor, ModelLifecycle, ModelStatus, ModelTier, UpscalerError};
use upscaler_models::*;

fn make_temp_dir(label: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "upscaler_models_test_{label}_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---------------------------------------------------------------------------
// 1. Model Catalog & Cross-Platform Storage Path Tests
// ---------------------------------------------------------------------------

#[test]
fn test_catalog_contains_all_plan_models_and_resolves_status() {
    let dir = make_temp_dir("catalog");
    let bundled_dir = dir.join("bundled");
    let user_dir = dir.join("user");
    std::fs::create_dir_all(&bundled_dir).unwrap();
    std::fs::create_dir_all(&user_dir).unwrap();

    // Put a mock installed file for swinir
    std::fs::write(user_dir.join("swinir-m-x4-fp16.onnx"), b"mock-onnx-weights").unwrap();

    let registry = ModelRegistry::with_dirs(&user_dir, Some(bundled_dir.clone()));
    let models = registry.list_models();

    let required_ids = [
        MODEL_ID_ULTRASHARP,
        MODEL_ID_NMKD_SIAX,
        MODEL_ID_REALESRGAN,
        MODEL_ID_BSRGAN,
        MODEL_ID_SWINIR,
        MODEL_ID_Z_IMAGE_TURBO,
        MODEL_ID_SEEDVR2,
        MODEL_ID_NVIDIA_CUDA_WIN,
    ];

    for id in required_ids {
        assert!(
            models.iter().any(|m| m.id == id),
            "Catalog missing required model '{id}'"
        );
    }

    let ultrasharp = models.iter().find(|m| m.id == MODEL_ID_ULTRASHARP).unwrap();
    assert!(ultrasharp.bundled);
    assert_eq!(ultrasharp.status, ModelStatus::Bundled);
    assert_eq!(ultrasharp.tier, ModelTier::Onnx);

    let swinir = models.iter().find(|m| m.id == MODEL_ID_SWINIR).unwrap();
    assert!(!swinir.bundled);
    assert_eq!(swinir.status, ModelStatus::Installed);

    let bsrgan = models.iter().find(|m| m.id == MODEL_ID_BSRGAN).unwrap();
    assert_eq!(bsrgan.status, ModelStatus::NotInstalled);

    let path = default_models_dir();
    let path_str = path.to_string_lossy();
    #[cfg(target_os = "macos")]
    assert!(
        path_str.ends_with("Library/Application Support/Upscaler/models"),
        "Unexpected macOS models dir: {path_str}"
    );
    #[cfg(target_os = "windows")]
    assert!(
        path_str.ends_with(r"Upscaler\models"),
        "Unexpected Windows models dir: {path_str}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 2. SHA-256 Verification & Resumable HTTP Range Download Tests
// ---------------------------------------------------------------------------

#[test]
fn test_sha256_verification_pass_and_corrupted() {
    let dir = make_temp_dir("sha256");
    let file_path = dir.join("weights.bin");
    let payload = b"upscaler-model-test-payload-1234567890";
    std::fs::write(&file_path, payload).unwrap();

    let expected = hex::encode(Sha256::digest(payload));
    let actual = verify_sha256_file(&file_path, &expected, "test-model").unwrap();
    assert_eq!(actual, expected);

    // Mismatch returns ModelCorrupted
    let err = verify_sha256_file(&file_path, "deadbeef", "test-model").unwrap_err();
    match err {
        UpscalerError::ModelCorrupted { id, expected, actual: got } => {
            assert_eq!(id, "test-model");
            assert_eq!(expected, "deadbeef");
            assert_eq!(got, actual);
        }
        other => panic!("Expected ModelCorrupted, got {other:?}"),
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Spawn a minimal HTTP/1.1 test server supporting `Range: bytes=N-` requests.
async fn spawn_range_server(payload: Vec<u8>) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let range_hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = range_hits.clone();

    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let data = payload.clone();
            let hits = hits_clone.clone();
            tokio::spawn(async move {
                let mut req_buf = vec![0u8; 4096];
                let n = socket.read(&mut req_buf).await.unwrap_or(0);
                let req_str = String::from_utf8_lossy(&req_buf[..n]);

                let mut range_start: Option<usize> = None;
                for line in req_str.lines() {
                    if let Some(val) = line
                        .to_ascii_lowercase()
                        .strip_prefix("range: bytes=")
                    {
                        if let Some((start_s, _)) = val.split_once('-') {
                            range_start = start_s.trim().parse::<usize>().ok();
                        }
                    }
                }

                if let Some(start) = range_start {
                    hits.fetch_add(1, Ordering::Relaxed);
                    if start >= data.len() {
                        let resp = format!(
                            "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = socket.write_all(resp.as_bytes()).await;
                    } else {
                        let slice = &data[start..];
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            start,
                            data.len() - 1,
                            data.len(),
                            slice.len()
                        );
                        let _ = socket.write_all(header.as_bytes()).await;
                        let _ = socket.write_all(slice).await;
                    }
                } else {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        data.len()
                    );
                    let _ = socket.write_all(header.as_bytes()).await;
                    let _ = socket.write_all(&data).await;
                }
            });
        }
    });

    (format!("http://127.0.0.1:{}/model.onnx", addr.port()), range_hits)
}

#[tokio::test]
async fn test_resumable_http_download_sha256_and_delete() {
    let dir = make_temp_dir("download");
    let payload: Vec<u8> = (0..65536u32).map(|i| (i % 251) as u8).collect();
    let expected_sha = hex::encode(Sha256::digest(&payload));

    let (url, range_hits) = spawn_range_server(payload.clone()).await;

    let model = ModelDescriptor {
        id: "test-resumable".into(),
        name: "Test Model".into(),
        description: "Test".into(),
        tier: ModelTier::Onnx,
        scale_factor: 4,
        size_bytes: payload.len() as u64,
        sha256: expected_sha.clone(),
        download_url: url.clone(),
        filename: "test-model.onnx".into(),
        bundled: false,
        min_ram_gb: 4,
        recommended_ep: "CoreML".into(),
        compatibility_badge: "OK".into(),
        status: ModelStatus::NotInstalled,
    };

    let downloader = ModelDownloader::new(&dir).unwrap();

    // Seed first half into `.part` to exercise HTTP Range resume!
    let final_path = dir.join(&model.filename);
    let part_path = part_path_for(&final_path);
    std::fs::write(&part_path, &payload[..20_000]).unwrap();

    let mut progress_updates = Vec::new();
    let saved_path = downloader
        .download_model(&model, None, |p| progress_updates.push(p))
        .await
        .unwrap();

    assert_eq!(saved_path, final_path);
    assert!(final_path.is_file());
    assert!(!part_path.exists(), ".part file should be atomically moved");
    assert_eq!(range_hits.load(Ordering::Relaxed), 1, "Must send Range header to resume");
    assert!(progress_updates.iter().any(|p| p.resumed));
    assert_eq!(
        progress_updates.last().unwrap().downloaded_bytes,
        payload.len() as u64
    );
    assert_eq!(std::fs::read(&final_path).unwrap(), payload);

    // Delete model cleanly
    downloader.delete_model(&model).unwrap();
    assert!(!final_path.exists());

    // Corrupted SHA-256 test: should fail with ModelCorrupted and delete `.part`
    let mut bad_model = model.clone();
    bad_model.sha256 = "0000000000000000000000000000000000000000000000000000000000000000".into();
    let err = downloader.download_model(&bad_model, None, |_| {}).await.unwrap_err();
    assert!(matches!(err, UpscalerError::ModelCorrupted { .. }));
    assert!(!part_path.exists());
    assert!(!final_path.exists());

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 3. ModelLifecycleManager: RAM Budget, Mutual Eviction & Idle Auto-Unload
// ---------------------------------------------------------------------------

struct MockEngine {
    mem_bytes: AtomicU64,
    unload_calls: AtomicUsize,
}

impl MockEngine {
    fn new(initial_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            mem_bytes: AtomicU64::new(initial_bytes),
            unload_calls: AtomicUsize::new(0),
        })
    }

    fn load(&self, bytes: u64) {
        self.mem_bytes.store(bytes, Ordering::SeqCst);
    }
}

impl ModelLifecycle for MockEngine {
    fn active_memory_bytes(&self) -> u64 {
        self.mem_bytes.load(Ordering::SeqCst)
    }

    fn unload(&self) {
        self.mem_bytes.store(0, Ordering::SeqCst);
        self.unload_calls.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn test_lifecycle_ram_budget_and_mutual_eviction() {
    // Real sysinfo RAM detection must return > 0 GB
    let hw = ModelRegistry::detect_hardware();
    assert!(hw.total_ram_gb >= 1.0);
    assert!(hw.safe_memory_budget_gb >= 2.0);
    assert!(hw.safe_memory_budget_gb < hw.total_ram_gb);

    // Verify 16 GB MacBook Air budget rule: strictly <= 9.0 GB
    let budget_16 = compute_safe_memory_budget_gb(16.0);
    assert!(
        budget_16 <= 9.0 && budget_16 >= 8.0,
        "16 GB Mac safe budget should be <= 9.0 GB (got {budget_16})"
    );

    const GB: u64 = 1024 * 1024 * 1024;
    let mgr = ModelLifecycleManager::with_ram_gb(16.0);

    let onnx_engine = MockEngine::new(0);
    let diffusion_engine = MockEngine::new(0);
    mgr.register_engine(ActiveModelTier::Level2Onnx, "4x-UltraSharp", onnx_engine.clone());
    mgr.register_engine(ActiveModelTier::Level3Diffusion, "SeedVR2-3B", diffusion_engine.clone());

    // 1. Activate Level 2 (500 MB)
    let r1 = mgr
        .prepare_for_tier(ActiveModelTier::Level2Onnx, 500 * 1024 * 1024)
        .unwrap();
    assert!(r1.evicted_tiers.is_empty());
    onnx_engine.load(500 * 1024 * 1024);

    // 2. Switch to Level 3 (5 GB) -> MUST mutually evict Level 2 ONNX first!
    let r2 = mgr
        .prepare_for_tier(ActiveModelTier::Level3Diffusion, 5 * GB)
        .unwrap();
    assert_eq!(r2.evicted_tiers, vec![ActiveModelTier::Level2Onnx]);
    assert_eq!(r2.freed_bytes, 500 * 1024 * 1024);
    assert_eq!(onnx_engine.active_memory_bytes(), 0);
    assert_eq!(onnx_engine.unload_calls.load(Ordering::SeqCst), 1);
    diffusion_engine.load(5 * GB);

    // 3. Switch back to Level 2 -> MUST mutually evict Level 3 Diffusion first!
    let r3 = mgr
        .prepare_for_tier(ActiveModelTier::Level2Onnx, 500 * 1024 * 1024)
        .unwrap();
    assert_eq!(r3.evicted_tiers, vec![ActiveModelTier::Level3Diffusion]);
    assert_eq!(r3.freed_bytes, 5 * GB);
    assert_eq!(diffusion_engine.active_memory_bytes(), 0);
    assert_eq!(diffusion_engine.unload_calls.load(Ordering::SeqCst), 1);

    // 4. Exceeding safe memory budget (12 GB on 16 GB Mac) must return OutOfMemory
    let oom = mgr.prepare_for_tier(ActiveModelTier::Level3Diffusion, 12 * GB);
    assert!(matches!(oom, Err(UpscalerError::OutOfMemory(_))));
}

#[test]
fn test_lifecycle_idle_auto_unload() {
    const GB: u64 = 1024 * 1024 * 1024;
    let mgr = ModelLifecycleManager::with_ram_gb(16.0).with_idle_timeout(Duration::from_millis(50));
    let diffusion = MockEngine::new(5 * GB);
    mgr.register_engine(ActiveModelTier::Level3Diffusion, "Z-Image-Turbo", diffusion.clone());

    // Immediately after touch: should not evict
    mgr.touch();
    assert!(mgr.check_idle_eviction().is_empty());
    assert_eq!(diffusion.active_memory_bytes(), 5 * GB);

    // After exceeding idle timeout: should auto-unload Level 3
    std::thread::sleep(Duration::from_millis(75));
    let evicted = mgr.check_idle_eviction();
    assert_eq!(evicted, vec![ActiveModelTier::Level3Diffusion]);
    assert_eq!(diffusion.active_memory_bytes(), 0);
}
