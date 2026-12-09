fn stage_macos_webgpu_dylib() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dest_dir = manifest_dir.join("target").join("mac-frameworks");
    let dest = dest_dir.join("libwebgpu_dawn.dylib");

    let mut candidate: Option<std::path::PathBuf> = None;

    if let Ok(out_dir) = std::env::var("OUT_DIR") {
        if let Some(profile_dir) = std::path::Path::new(&out_dir).ancestors().nth(3) {
            let p = profile_dir.join("libwebgpu_dawn.dylib");
            if p.is_file() {
                candidate = Some(p);
            }
        }
    }

    if candidate.is_none() {
        if let Some(home) = std::env::var_os("HOME") {
            let target =
                std::env::var("TARGET").unwrap_or_else(|_| "aarch64-apple-darwin".to_string());
            let dfbin_root = std::path::PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join("ort.pyke.io")
                .join("dfbin")
                .join(target);
            if let Ok(entries) = std::fs::read_dir(&dfbin_root) {
                for entry in entries.flatten() {
                    let p = entry.path().join("libwebgpu_dawn.dylib");
                    if p.is_file() {
                        candidate = Some(p);
                        break;
                    }
                }
            }
        }
    }

    if let Some(src) = candidate {
        let _ = std::fs::create_dir_all(&dest_dir);
        let should_copy = match (std::fs::metadata(&src), std::fs::metadata(&dest)) {
            (Ok(sm), Ok(dm)) => sm.len() != dm.len(),
            _ => true,
        };
        if should_copy {
            let _ = std::fs::copy(&src, &dest);
        }
    }
}

fn main() {
    stage_macos_webgpu_dylib();
    tauri_build::build()
}
