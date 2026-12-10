import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import {
  DEFAULT_PIPELINE_CONFIG,
  type BatchItemInfo,
  type DecodedPreviewFrame,
  type ExportConfig,
  type HardwareInfo,
  type ModelDescriptor,
  type PipelineConfig,
  type Preset,
  type ProgressEvent,
  type RoiRect,
} from "../types/pipeline";

const PREVIEW_HEADER_SIZE = 36;
const PREVIEW_FLAG_HAS_ALPHA = 1 << 0;
const PREVIEW_FLAG_IS_ROI = 1 << 1;
const PREVIEW_FLAG_DISPLAY_P3 = 1 << 2;

export interface RenderPreviewResult {
  origKey: string;
  outKey: string;
  width: number;
  height: number;
  elapsedMs: number;
  isRoi: boolean;
  /** Real execution backend (e.g. "CoreML (ANE+GPU)", "Metal GPU (WebGPU)", "CPU"). */
  backend?: string;
}

export interface ModelDownloadEvent {
  modelId: string;
  downloadedBytes: number;
  totalBytes: number;
  status: string;
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function previewProtocolUrl(key: string): string {
  const encoded = encodeURIComponent(key);
  const isWindows =
    typeof navigator !== "undefined" && /Windows/i.test(navigator.userAgent);
  return isWindows
    ? `http://preview.localhost/${encoded}`
    : `preview://localhost/${encoded}`;
}

export function decodeBinaryPreview(buffer: ArrayBuffer): DecodedPreviewFrame {
  if (buffer.byteLength < PREVIEW_HEADER_SIZE) {
    throw new Error("Binary preview payload shorter than 36-byte header");
  }
  const view = new DataView(buffer);
  const magic = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3),
  );
  if (magic !== "UPSP") {
    throw new Error(`Invalid binary preview magic: ${magic}`);
  }
  const width = view.getUint32(4, true);
  const height = view.getUint32(8, true);
  const flags = view.getUint32(16, true);
  const roiX = view.getUint32(20, true);
  const roiY = view.getUint32(24, true);
  const roiW = view.getUint32(28, true);
  const roiH = view.getUint32(32, true);

  return {
    width,
    height,
    hasAlpha: (flags & PREVIEW_FLAG_HAS_ALPHA) !== 0,
    isRoi: (flags & PREVIEW_FLAG_IS_ROI) !== 0,
    isDisplayP3: (flags & PREVIEW_FLAG_DISPLAY_P3) !== 0,
    roi: { x: roiX, y: roiY, width: roiW, height: roiH },
    rgba: new Uint8ClampedArray(buffer, PREVIEW_HEADER_SIZE),
  };
}

// ---------------------------------------------------------------------------
// Fallback data for browser preview outside Tauri runtime
// ---------------------------------------------------------------------------

const BROWSER_FALLBACK_PRESETS: Preset[] = [
  {
    id: "old-photo-anti-jpeg",
    name: "Старое фото / Анти-JPEG",
    description: "GPU NLM → Iterative Lanczos → лёгкий CLAHE → AMD CAS",
    builtIn: true,
    config: {
      ...DEFAULT_PIPELINE_CONFIG,
      tier: "math",
      preDenoise: {
        mode: "nonLocalMeans",
        strength: 0.45,
        spatialSigma: 2.0,
        rangeSigma: 0.14,
      },
      math: {
        algorithm: "iterativeLanczos",
        antiRinging: true,
        fsrSharpness: 0.5,
      },
      clahe: { enabled: true, clipLimit: 1.5, gridSize: 8, strength: 0.45 },
      sharpen: { mode: "cas", amount: 0.45, radius: 1.0, threshold: 0.04 },
    },
  },
  {
    id: "text-graphics-ui",
    name: "Текст / Графика / UI",
    description: "Bilateral → Super-xBR → сильный AMD CAS",
    builtIn: true,
    config: {
      ...DEFAULT_PIPELINE_CONFIG,
      tier: "math",
      preDenoise: {
        mode: "bilateral",
        strength: 0.25,
        spatialSigma: 1.5,
        rangeSigma: 0.08,
      },
      math: { algorithm: "superXbr", antiRinging: true, fsrSharpness: 0.6 },
      clahe: { enabled: false, clipLimit: 1.5, gridSize: 8, strength: 0.5 },
      sharpen: { mode: "cas", amount: 0.75, radius: 1.0, threshold: 0.02 },
    },
  },
  {
    id: "soft-portrait",
    name: "Мягкий (Портрет / Естественный)",
    description: "Лёгкий Bilateral → Bicubic → деликатный Unsharp Mask",
    builtIn: true,
    config: {
      ...DEFAULT_PIPELINE_CONFIG,
      tier: "math",
      preDenoise: {
        mode: "bilateral",
        strength: 0.2,
        spatialSigma: 1.8,
        rangeSigma: 0.1,
      },
      math: { algorithm: "bicubic", antiRinging: false, fsrSharpness: 0.4 },
      clahe: { enabled: false, clipLimit: 1.4, gridSize: 8, strength: 0.4 },
      sharpen: {
        mode: "unsharpMask",
        amount: 0.35,
        radius: 1.2,
        threshold: 0.08,
      },
    },
  },
  {
    id: "pixel-art-retro",
    name: "Пиксель-арт / Ретро",
    description: "Без шумодава → Nearest → чёткие пиксели без размытия",
    builtIn: true,
    config: {
      ...DEFAULT_PIPELINE_CONFIG,
      tier: "math",
      preDenoise: {
        mode: "off",
        strength: 0,
        spatialSigma: 1.0,
        rangeSigma: 0.1,
      },
      math: { algorithm: "nearest", antiRinging: false, fsrSharpness: 0.0 },
      clahe: { enabled: false, clipLimit: 1.5, gridSize: 8, strength: 0.5 },
      sharpen: { mode: "off", amount: 0, radius: 1.0, threshold: 0.04 },
    },
  },
];

const BROWSER_FALLBACK_HARDWARE: HardwareInfo = {
  os: "macos",
  arch: "aarch64",
  totalRamGb: 16,
  safeMemoryBudgetGb: 9.0,
  gpuName: "Apple M4 (Browser Preview)",
  gpuBackend: "Metal",
  onnxProvider: "CoreML (ANE + GPU)",
  hasAne: true,
  hasCuda: false,
  hasDirectml: false,
  cpuCores: 10,
  ecoRecommended: true,
};

const BROWSER_FALLBACK_MODELS: ModelDescriptor[] = [
  {
    id: "4x-ultrasharp-fp16",
    name: "4x-UltraSharp (FP16)",
    description:
      "Универсальная модель из коробки: фото, иллюстрации, графика с высокой детализацией.",
    tier: "onnx",
    scaleFactor: 4,
    sizeBytes: 33_605_809,
    sha256: "",
    downloadUrl: "",
    filename: "4x-UltraSharp-fp16.onnx",
    bundled: true,
    minRamGb: 4,
    recommendedEp: "CoreML ANE / DirectML",
    compatibilityBadge: "Metal / ANE • FP16",
    status: { state: "bundled" },
  },
  {
    id: "4x-nmkd-siax-fp16",
    name: "4x-NMKD-Siax (FP32)",
    description:
      "Отлично убирает JPEG-артефакты, скриншоты, мемы и мелкий текст.",
    tier: "onnx",
    scaleFactor: 4,
    sizeBytes: 67_167_471,
    sha256: "",
    downloadUrl: "",
    filename: "4x-NMKD-Siax-fp16.onnx",
    bundled: false,
    minRamGb: 4,
    recommendedEp: "CoreML ANE / DirectML",
    compatibilityBadge: "Metal / ANE • FP16",
    status: { state: "notInstalled" },
  },
  {
    id: "realesrgan-x4plus-fp16",
    name: "Real-ESRGAN x4plus (FP16)",
    description:
      "Классическая GAN-модель для восстановления сжатых фотографий и веба.",
    tier: "onnx",
    scaleFactor: 4,
    sizeBytes: 33_606_180,
    sha256: "",
    downloadUrl: "",
    filename: "realesrgan-x4plus-fp16.onnx",
    bundled: false,
    minRamGb: 4,
    recommendedEp: "CoreML ANE / DirectML",
    compatibilityBadge: "Metal / ANE • FP16",
    status: { state: "notInstalled" },
  },
  {
    id: "bsrgan-x4-fp16",
    name: "BSRGAN x4 (FP16)",
    description:
      "Слепое восстановление фото с сильным шумом, размытием и артефактами.",
    tier: "onnx",
    scaleFactor: 4,
    sizeBytes: 33_606_180,
    sha256: "",
    downloadUrl: "",
    filename: "bsrgan-x4-fp16.onnx",
    bundled: false,
    minRamGb: 4,
    recommendedEp: "CoreML ANE / DirectML",
    compatibilityBadge: "Metal / ANE • FP16",
    status: { state: "notInstalled" },
  },
  {
    id: "swinir-m-x4-fp16",
    name: "SwinIR-M x4",
    description:
      "Трансформер для естественных текстур кожи, ткани, природы без перешарпа.",
    tier: "onnx",
    scaleFactor: 4,
    sizeBytes: 52_681_177,
    sha256: "",
    downloadUrl: "",
    filename: "swinir-m-x4-fp16.onnx",
    bundled: false,
    minRamGb: 6,
    recommendedEp: "Metal GPU / CUDA",
    compatibilityBadge: "Metal GPU • FP16",
    status: { state: "notInstalled" },
  },
  {
    id: "seedvr2-3b-fp8",
    name: "SeedVR2 Photo Restore 3B (FP8)",
    description:
      "Честная реставрация повреждённых фото, лиц и надписей без галлюцинаций.",
    tier: "diffusionSeedVr2",
    scaleFactor: 4,
    sizeBytes: 4_850_000_000,
    sha256: "",
    downloadUrl: "",
    filename: "seedvr2-3b-fp8.safetensors",
    bundled: false,
    minRamGb: 16,
    recommendedEp: "PyTorch MPS / CUDA",
    compatibilityBadge: "16 ГБ RAM • FP8",
    status: { state: "notInstalled" },
  },
  {
    id: "z-image-turbo-2k-gguf",
    name: "Ultimate SD Upscale • Z-Image-Turbo 2K (GGUF)",
    description:
      "Тайловый img2img на базе stable-diffusion.cpp для иллюстраций, артов и пейзажей 4K+.",
    tier: "diffusionSdCpp",
    scaleFactor: 4,
    sizeBytes: 6_745_318_403,
    sha256: "",
    downloadUrl: "",
    filename: "z-image-turbo-2k-q4_k_m.gguf",
    bundled: false,
    minRamGb: 16,
    recommendedEp: "Metal / CUDA / Vulkan",
    compatibilityBadge: "16 ГБ RAM • GGUF Q4",
    status: { state: "notInstalled" },
  },
  {
    id: "nvidia-cuda-tensorrt-win",
    name: "NVIDIA CUDA / TensorRT Turbo (Windows)",
    description:
      "Опциональные DLL-библиотеки ускорения ONNX поверх DirectML (+40–70% скорости).",
    tier: "runtimeExtension",
    scaleFactor: 1,
    sizeBytes: 367_001_600,
    sha256: "",
    downloadUrl: "",
    filename: "onnxruntime-cuda-win-x64.zip",
    bundled: false,
    minRamGb: 8,
    recommendedEp: "CUDA / TensorRT",
    compatibilityBadge: "Windows NVIDIA",
    status: { state: "notInstalled" },
  },
];

// In-memory mock preview cache for browser preview mode
const browserPreviewCache = new Map<string, DecodedPreviewFrame>();

function generateSyntheticFrame(
  width: number,
  height: number,
  sharpened: boolean,
  isRoi: boolean,
  roi: RoiRect,
): DecodedPreviewFrame {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      const nx = x / Math.max(1, width - 1);
      const ny = y / Math.max(1, height - 1);
      const ring = Math.sin(Math.hypot(nx - 0.5, ny - 0.5) * (sharpened ? 48 : 28));
      const baseR = Math.round(40 + nx * 140 + (sharpened ? ring * 26 : ring * 10));
      const baseG = Math.round(55 + ny * 125 + (sharpened ? ring * 18 : ring * 8));
      const baseB = Math.round(95 + (1 - nx) * 120);
      rgba[idx] = Math.max(0, Math.min(255, baseR));
      rgba[idx + 1] = Math.max(0, Math.min(255, baseG));
      rgba[idx + 2] = Math.max(0, Math.min(255, baseB));
      rgba[idx + 3] = 255;
    }
  }
  return {
    width,
    height,
    hasAlpha: false,
    isRoi,
    isDisplayP3: false,
    roi,
    rgba,
  };
}

// ---------------------------------------------------------------------------
// Binary preview fetcher
// ---------------------------------------------------------------------------

export async function fetchBinaryPreview(
  key: string,
): Promise<DecodedPreviewFrame> {
  if (!isTauriRuntime()) {
    const cached = browserPreviewCache.get(key);
    if (cached) return cached;
    throw new Error(`Browser mock preview not found for key: ${key}`);
  }
  const resp = await fetch(previewProtocolUrl(key), { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`Preview fetch failed (${resp.status}) for ${key}`);
  }
  const buf = await resp.arrayBuffer();
  return decodeBinaryPreview(buf);
}

// ---------------------------------------------------------------------------
// Typed Tauri v2 IPC command wrappers
// ---------------------------------------------------------------------------

export async function getPresets(): Promise<Preset[]> {
  if (!isTauriRuntime()) return BROWSER_FALLBACK_PRESETS;
  return invoke<Preset[]>("get_presets");
}

export async function getHardwareInfo(): Promise<HardwareInfo | null> {
  if (!isTauriRuntime()) return BROWSER_FALLBACK_HARDWARE;
  return invoke<HardwareInfo>("get_hardware_info");
}

export async function addFilesToQueue(
  paths: string[],
  config: PipelineConfig,
): Promise<BatchItemInfo[]> {
  if (!isTauriRuntime()) {
    const factor = config.scale.kind === "factor" ? config.scale.factor : 2;
    return paths.map((p, i) => {
      const filename = p.split(/[\\/]/).pop() || `image_${i + 1}.png`;
      const srcWidth = 800;
      const srcHeight = 600;
      const dstWidth =
        config.scale.kind === "custom"
          ? config.scale.width
          : Math.round(srcWidth * factor);
      const dstHeight =
        config.scale.kind === "custom"
          ? config.scale.height
          : Math.round(srcHeight * factor);
      return {
        id: `mock-${Date.now()}-${i}`,
        path: p,
        filename,
        srcWidth,
        srcHeight,
        dstWidth,
        dstHeight,
        status: { kind: "queued" },
        progress: 0,
        elapsedMs: 0,
        error: null,
      };
    });
  }
  return invoke<BatchItemInfo[]>("add_files_to_queue", { paths, config });
}

/** Ensure the full-resolution original is available over `preview://` and return its key. */
export async function prepareOriginal(itemId: string): Promise<string> {
  if (!isTauriRuntime()) {
    const key = `${itemId}:orig`;
    if (!browserPreviewCache.has(key)) {
      browserPreviewCache.set(
        key,
        generateSyntheticFrame(640, 480, false, false, { x: 0, y: 0, width: 640, height: 480 }),
      );
    }
    return key;
  }
  return invoke<string>("prepare_original", { itemId });
}

export async function removeQueueItem(itemId: string): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("remove_queue_item", { itemId });
}

export async function clearQueue(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("clear_queue");
}

export async function renderPreview(
  itemId: string,
  config: PipelineConfig,
  roi: RoiRect | null,
): Promise<RenderPreviewResult> {
  if (!isTauriRuntime()) {
    const w = roi ? Math.max(64, Math.min(1024, roi.width * 2)) : 640;
    const h = roi ? Math.max(64, Math.min(1024, roi.height * 2)) : 480;
    const rect: RoiRect = roi ?? { x: 0, y: 0, width: w, height: h };
    const origKey = `${itemId}:orig`;
    const outKey = `${itemId}:${roi ? "roi" : "out"}`;
    browserPreviewCache.set(
      origKey,
      generateSyntheticFrame(w, h, false, Boolean(roi), rect),
    );
    browserPreviewCache.set(
      outKey,
      generateSyntheticFrame(w, h, true, Boolean(roi), rect),
    );
    return {
      origKey,
      outKey,
      width: w,
      height: h,
      elapsedMs: config.tier === "math" ? 12 : 185,
      isRoi: Boolean(roi),
    };
  }
  return invoke<RenderPreviewResult>("render_preview", { itemId, config, roi });
}

export async function exportSingle(
  itemId: string,
  outputPath: string,
  config: PipelineConfig,
  exportConfig: ExportConfig,
): Promise<number> {
  if (!isTauriRuntime()) {
    await new Promise((r) => setTimeout(r, 350));
    return 42;
  }
  return invoke<number>("export_single", {
    itemId,
    outputPath,
    config,
    exportConfig,
  });
}

export async function exportBatchFolder(
  itemIds: string[],
  outputDir: string,
  config: PipelineConfig,
  exportConfig: ExportConfig,
): Promise<string> {
  if (!isTauriRuntime()) {
    await new Promise((r) => setTimeout(r, 500));
    return outputDir;
  }
  return invoke<string>("export_batch_folder", {
    itemIds,
    outputDir,
    config,
    exportConfig,
  });
}

export async function exportBatchZip(
  itemIds: string[],
  zipPath: string,
  config: PipelineConfig,
  exportConfig: ExportConfig,
): Promise<string> {
  if (!isTauriRuntime()) {
    await new Promise((r) => setTimeout(r, 500));
    return zipPath;
  }
  return invoke<string>("export_batch_zip", {
    itemIds,
    zipPath,
    config,
    exportConfig,
  });
}

export async function cancelPreview(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke<void>("cancel_preview");
}

export async function cancelJob(jobId: string): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("cancel_job", { jobId });
}

export async function listModels(): Promise<ModelDescriptor[]> {
  if (!isTauriRuntime()) return BROWSER_FALLBACK_MODELS;
  return invoke<ModelDescriptor[]>("list_models");
}

export async function downloadModel(modelId: string): Promise<string> {
  if (!isTauriRuntime()) {
    await new Promise((r) => setTimeout(r, 600));
    return `/mock/models/${modelId}`;
  }
  return invoke<string>("download_model", { modelId });
}

export async function deleteModel(modelId: string): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("delete_model", { modelId });
}

export async function setNativeLanguage(lang: "en" | "uk"): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("set_language", { lang });
}

// ---------------------------------------------------------------------------
// Tauri Event Listeners
// ---------------------------------------------------------------------------

export async function listenProgressEvents(
  handler: (event: ProgressEvent) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<ProgressEvent>("upscaler:progress", (ev) => {
    handler(ev.payload);
  });
}

export async function listenModelDownloadEvents(
  handler: (event: ModelDownloadEvent) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<ModelDownloadEvent>("upscaler:model-download", (ev) => {
    handler(ev.payload);
  });
}

export async function listenLanguageChanged(
  handler: (lang: "en" | "uk") => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<string>("upscaler:language-changed", (ev) => {
    handler(ev.payload === "uk" ? "uk" : "en");
  });
}

export async function listenMenuActions(
  handler: (action: string) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<string>("upscaler:menu-action", (ev) => {
    handler(ev.payload);
  });
}
