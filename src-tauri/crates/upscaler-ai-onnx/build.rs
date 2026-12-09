use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    // 1. Link clang's Darwin compiler-rt (`libclang_rt.osx.a`) required by ONNX Runtime CoreML's
    //    Objective-C++ `@available(...)` (`___isPlatformVersionAtLeast`) checks.
    if let Ok(out) = Command::new("clang").arg("--print-runtime-dir").output() {
        if out.status.success() {
            let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let rt_dir = PathBuf::from(&dir);
            if rt_dir.join("libclang_rt.osx.a").is_file() {
                println!("cargo:rustc-link-search=native={dir}");
                println!("cargo:rustc-link-lib=static=clang_rt.osx");
            }
        }
    }

    // 2. Configure `@rpath` search locations for `libwebgpu_dawn.dylib` (Dawn Metal WebGPU EP)
    //    both for local `cargo test` / `tauri dev` and packaged `.app` bundles.
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/..");
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Frameworks");
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Resources");

    if let Some(home) = env::var_os("HOME") {
        let target = env::var("TARGET").unwrap_or_else(|_| "aarch64-apple-darwin".into());
        let dfbin_root = PathBuf::from(home)
            .join("Library")
            .join("Caches")
            .join("ort.pyke.io")
            .join("dfbin")
            .join(target);
        if let Ok(entries) = std::fs::read_dir(&dfbin_root) {
            for entry in entries.flatten() {
                let dir = entry.path();
                if dir.join("libwebgpu_dawn.dylib").is_file() {
                    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
                }
            }
        }
    }
}
