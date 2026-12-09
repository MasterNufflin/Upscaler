<p align="center">
  <img src="src-tauri/icons/icon.png" width="112" height="112" alt="Upscaler Logo" />
</p>

<h1 align="center">Upscaler</h1>

<p align="center">
  <strong>Local Cross-Platform AI &amp; GPU Image Upscaler for macOS &amp; Windows</strong><br/>
  No cloud uploads, no ComfyUI setup — hardware-accelerated Metal, CoreML (ANE), DirectML, and WGSL shaders in one lightweight desktop app.
</p>

<p align="center">
  <a href="https://github.com/MasterNufflin/Upscaler/releases/latest/download/Upscaler-macOS-AppleSilicon.dmg">
    <img src="https://img.shields.io/badge/Download-macOS%20(Apple%20Silicon%20.dmg)-000000?style=for-the-badge&logo=apple&logoColor=white" alt="Download for macOS" />
  </a>
  <a href="https://github.com/MasterNufflin/Upscaler/releases/latest/download/Upscaler-Windows-x64-Setup.exe">
    <img src="https://img.shields.io/badge/Download-Windows%20x64%20(.exe)-0078D6?style=for-the-badge&logo=windows&logoColor=white" alt="Download for Windows" />
  </a>
  <a href="https://github.com/MasterNufflin/Upscaler/actions/workflows/release.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/MasterNufflin/Upscaler/release.yml?style=for-the-badge&label=CI%20%26%20Release" alt="Build Status" />
  </a>
</p>

---

## Direct Downloads

| Platform | Architecture | Installer | Hardware Acceleration |
| :--- | :--- | :--- | :--- |
| **macOS** | Apple Silicon (`arm64`) | [**Upscaler-macOS-AppleSilicon.dmg**](https://github.com/MasterNufflin/Upscaler/releases/latest/download/Upscaler-macOS-AppleSilicon.dmg) | Metal GPU (`wgpu` FP16) + CoreML (ANE &amp; GPU) + WebGPU |
| **Windows** | 64-bit (`x64`) | [**Upscaler-Windows-x64-Setup.exe**](https://github.com/MasterNufflin/Upscaler/releases/latest/download/Upscaler-Windows-x64-Setup.exe) · [`.msi`](https://github.com/MasterNufflin/Upscaler/releases/latest/download/Upscaler-Windows-x64.msi) | DirectX 12 / Vulkan (`wgpu`) + DirectML (optional CUDA/TensorRT) |

> Browse all versions on the [Releases page](https://github.com/MasterNufflin/Upscaler/releases).

---

## What Upscaler Can Do

Upscaler combines **three processing engines** in a single native Tauri v2 + Rust + React desktop application:

### 1. Tier 1 — Fast Algorithmic GPU (`wgpu` WGSL Compute Shaders)
Instant, interactive preview on Metal (macOS) and DirectX 12 / Vulkan (Windows):
- **Pre-Upscale Denoise (De-JPEG):** Bilateral Filter &amp; GPU Patch-based Fast Non-Local Means (NLM) applied at source resolution.
- **Upscaling Algorithms:**
  - `Lanczos4` (8×8 kernel with Anti-Ringing)
  - `Iterative Lanczos` (cascaded ≤1.45× passes to eliminate diagonal stair-stepping)
  - `AMD FSR 1.0 (EASU)` (directional edge-adaptive spatial upscaling)
  - `Super-xBR` (analytic edge interpolation for crisp text, UI, and vector graphics)
  - `Bicubic` (soft interpolation for portraits)
  - `Nearest` (sharp pixel art &amp; retro sprites without blur)
- **Post-Processing:** `AMD CAS` (Contrast Adaptive Sharpening), `Unsharp Mask` (Amount, Radius, Grain Threshold), and `CLAHE` microcontrast in `CIE LAB` luminance space.
- **Built-in &amp; Custom Presets:** *Old Photo / Anti-JPEG*, *Text / Graphics / UI*, *Soft (Portrait / Natural)*, *Pixel Art / Retro*, plus save your own presets.

### 2. Tier 2 — Classic AI (`ort` / ONNX Runtime FP16)
Fast neural super-resolution with **Zero-Seam 2D Hann-window Tiling**, mirror padding, separate alpha-channel upscaling, and arbitrary output scaling (`2×`, `3×`, `4×`, or custom `W×H` via GPU `Lanczos4` supersampling):
- **Bundled out of the box:** `4x-UltraSharp (FP16)` (~32 MB) — works offline immediately after install.
- **1-Click Downloadable Models** (via the built-in Model Manager with HTTP Range resume):
  - `4x-NMKD-Siax (FP32)` — heavily compressed JPEGs, screenshots, memes, small text
  - `Real-ESRGAN x4plus (FP16)` — classic photo and web image restoration
  - `BSRGAN x4 (FP16)` — blind restoration for blurry and degraded photos
  - `SwinIR-M x4` — natural textures (skin, fabric, nature) without oversharpening
- **Instant Post-Process Tuning:** Raw AI output is cached in memory so tweaking `AMD CAS`, `Unsharp Mask`, or `CLAHE` updates in milliseconds without re-running the neural network.

### 3. Tier 3 — Deep Diffusion Restoration (`Pro`)
Heavy generative &amp; restorative pipelines downloadable on demand from the Model Manager, with **mutual Level 2 ↔ Level 3 memory eviction** and a **2-minute idle auto-unload watchdog** to keep RAM usage safe on 16 GB systems:
- **`SeedVR2 Photo Restore 3B (FP8)`** — faithful restoration of damaged photos, faces, and text with `CIE LAB` / `Wavelet` Color Fix.
- **`Ultimate Tile Diffusion (Z-Image-Turbo 2K GGUF)`** — tiled `img2img` via `stable-diffusion.cpp` + `Tiled VAE` for 4K/8K detail on illustrations, renders, and landscapes.

### Viewport, Batch Queue &amp; Ergonomics
- **Before / After Split Slider** + hold `Space` to peek at the original image.
- **True 1:1 Retina Pixel Zoom** (`devicePixelRatio`-accurate), Fit / 50% / 100% / 200%, wheel &amp; trackpad pinch-to-zoom, click-drag pan, and checkerboard transparency backdrop.
- **Quick ROI Fragment Preview:** Test AI/Diffusion settings on the visible viewport crop before rendering the full image, with live progress bar, percentage, elapsed timer, ETA, and instant cancellation.
- **Batch Processing &amp; Streaming Export:** Drag &amp; drop files or folders (`PNG`, `JPEG`, `WebP`, `TIFF`, `BMP`, and `HEIC` on macOS), export individual files, batch to a folder, or stream directly into a single **ZIP archive** with ICC profile preservation and quality sliders.
- **Eco Mode:** Throttles CPU encoding threads to keep fanless laptops (like MacBook Air) cool and quiet during large batches.
- **Bilingual Interface (`English` / `Українська`):** Switch anytime from the top menu bar (`Language` / `Мова (Language)`).

---

## Building from Source

### Prerequisites
- **Node.js 22+** &amp; `npm`
- **Rust** (`stable` toolchain via `rustup`)
- **macOS:** Xcode Command Line Tools (`xcode-select --install`)
- **Windows:** Visual Studio Build Tools (MSVC) + WebView2

### Development &amp; Production Build

```bash
# 1. Install frontend dependencies
npm ci

# 2. Run in development mode (Vite + Tauri)
npm run tauri dev

# 3. Run unit & integration tests
npm run build
cargo test --workspace --manifest-path src-tauri/Cargo.toml

# 4. Build platform installer (.dmg on macOS, .exe / .msi on Windows)
npm run tauri build
```

> Note: To bundle `4x-UltraSharp-fp16.onnx` locally into the installer, place `4x-UltraSharp-fp16.onnx` in `src-tauri/resources/models/` before running `npm run tauri build` (CI downloads and verifies its SHA-256 automatically during release builds).

---

<details>
<summary>🇺🇦 Короткий опис українською</summary>

**Upscaler** — локальний десктопний застосунок для macOS (Apple Silicon) та Windows (x64) без хмарних сервісів і налаштування ComfyUI:

- **Рівень 1 (Швидкий GPU):** `Lanczos4`, `Iterative Lanczos`, `AMD FSR 1.0`, `Super-xBR`, `Bicubic`, `Nearest`, шумодав `Bilateral` / `GPU NLM`, різкість `AMD CAS` / `Unsharp Mask`, мікроконтраст `CLAHE (CIE LAB)` та готові/власні пресети.
- **Рівень 2 (Класичний ШІ ONNX):** вбудована модель `4x-UltraSharp (FP16)` з коробки + докачування в 1 клік (`4x-NMKD-Siax`, `Real-ESRGAN x4plus`, `BSRGAN x4`, `SwinIR-M x4`). На macOS прискорюється через **CoreML (ANE + GPU)** та **Metal WebGPU**, на Windows — через **DirectML** (+ опціональний пакет CUDA/TensorRT).
- **Рівень 3 (Pro-реставрація):** `SeedVR2 Photo Restore 3B (FP8)` та `Ultimate Tile Diffusion (Z-Image-Turbo 2K GGUF)` з автоматичним вивантаженням пам’яті.
- **В’юпорт і пакетна обробка:** шторка «До / Після», чесний `100% (1:1 Retina)` зум, швидкий ROI-тест фрагмента, перетягування папок, експорт у PNG/JPEG/WebP, пакетний експорт у папку або ZIP, Eco-режим та перемикання мови (`English` / `Українська`) у верхньому меню **Language / Мова**.

</details>
