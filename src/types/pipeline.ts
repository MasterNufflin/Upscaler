export type ProcessingTier = "math" | "aiOnnx" | "diffusion";

export type ScaleMode =
  | { kind: "factor"; factor: number }
  | { kind: "custom"; width: number; height: number; lockAspect: boolean };

export type DenoiseMode = "off" | "bilateral" | "nonLocalMeans";

export interface PreDenoiseConfig {
  mode: DenoiseMode;
  strength: number;
  spatialSigma: number;
  rangeSigma: number;
}

export type MathAlgorithm =
  | "nearest"
  | "bicubic"
  | "lanczos4"
  | "iterativeLanczos"
  | "superXbr"
  | "fsr1";

export interface MathConfig {
  algorithm: MathAlgorithm;
  antiRinging: boolean;
  fsrSharpness: number;
}

export interface AiOnnxConfig {
  modelId: string;
  tileSize: number;
  tileOverlap: number;
  useFp16: boolean;
}

export type DiffusionMode = "seedVr2" | "zImageTurbo";
export type ColorFixMode = "off" | "lab" | "wavelet";

export interface DiffusionConfig {
  mode: DiffusionMode;
  modelId: string;
  denoise: number;
  restorationFidelity: number;
  steps: number;
  tileSize: number;
  tileOverlap: number;
  prompt: string;
  colorFix: ColorFixMode;
  tiledVae: boolean;
}

export interface ClaheConfig {
  enabled: boolean;
  clipLimit: number;
  gridSize: number;
  strength: number;
}

export type SharpenMode = "off" | "cas" | "unsharpMask";

export interface SharpenConfig {
  mode: SharpenMode;
  amount: number;
  radius: number;
  threshold: number;
}

export interface PipelineConfig {
  tier: ProcessingTier;
  scale: ScaleMode;
  preDenoise: PreDenoiseConfig;
  math: MathConfig;
  aiOnnx: AiOnnxConfig;
  diffusion: DiffusionConfig;
  clahe: ClaheConfig;
  sharpen: SharpenConfig;
  ecoMode: boolean;
}

export interface Preset {
  id: string;
  name: string;
  description: string;
  builtIn: boolean;
  config: PipelineConfig;
}

export type ExportFormat = "png" | "jpeg" | "webp";

export interface ExportConfig {
  format: ExportFormat;
  jpegQuality: number;
  webpQuality: number;
  preserveIcc: boolean;
  ecoMode: boolean;
}

export interface RoiRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type ModelTier =
  | "onnx"
  | "diffusionSdCpp"
  | "diffusionSeedVr2"
  | "runtimeExtension";

export type ModelStatus =
  | { state: "bundled" }
  | { state: "installed" }
  | { state: "notInstalled" }
  | { state: "downloading"; downloadedBytes: number; totalBytes: number }
  | { state: "error"; message: string };

export interface ModelDescriptor {
  id: string;
  name: string;
  description: string;
  tier: ModelTier;
  scaleFactor: number;
  sizeBytes: number;
  sha256: string;
  downloadUrl: string;
  filename: string;
  bundled: boolean;
  minRamGb: number;
  recommendedEp: string;
  compatibilityBadge: string;
  status: ModelStatus;
}

export interface HardwareInfo {
  os: string;
  arch: string;
  totalRamGb: number;
  safeMemoryBudgetGb: number;
  gpuName: string;
  gpuBackend: string;
  onnxProvider: string;
  hasAne: boolean;
  hasCuda: boolean;
  hasDirectml: boolean;
  cpuCores: number;
  ecoRecommended: boolean;
}

export type ProgressStage =
  | { kind: "queued" }
  | { kind: "decoding" }
  | { kind: "preDenoise" }
  | { kind: "upscaling" }
  | { kind: "tiling"; currentTile: number; totalTiles: number }
  | { kind: "postProcess" }
  | { kind: "encoding" }
  | { kind: "completed" }
  | { kind: "failed" }
  | { kind: "cancelled" };

export interface ProgressEvent {
  jobId: string;
  itemId: string;
  stage: ProgressStage;
  progress: number;
  elapsedMs: number;
  etaMs?: number | null;
  message?: string | null;
}

export interface BatchItemInfo {
  id: string;
  path: string;
  filename: string;
  srcWidth: number;
  srcHeight: number;
  dstWidth: number;
  dstHeight: number;
  status: ProgressStage;
  progress: number;
  elapsedMs: number;
  error?: string | null;
}

export interface DecodedPreviewFrame {
  width: number;
  height: number;
  hasAlpha: boolean;
  isRoi: boolean;
  isDisplayP3: boolean;
  roi: RoiRect;
  rgba: Uint8ClampedArray;
}

export const DEFAULT_PIPELINE_CONFIG: PipelineConfig = {
  tier: "math",
  scale: { kind: "factor", factor: 2 },
  preDenoise: {
    mode: "off",
    strength: 0.35,
    spatialSigma: 2.0,
    rangeSigma: 0.12,
  },
  math: {
    algorithm: "lanczos4",
    antiRinging: true,
    fsrSharpness: 0.5,
  },
  aiOnnx: {
    modelId: "4x-ultrasharp-fp16",
    tileSize: 0,
    tileOverlap: 32,
    useFp16: true,
  },
  diffusion: {
    mode: "seedVr2",
    modelId: "seedvr2-3b-fp8",
    denoise: 0.25,
    restorationFidelity: 0.75,
    steps: 6,
    tileSize: 1024,
    tileOverlap: 128,
    prompt: "high resolution, sharp focus, intricate details",
    colorFix: "lab",
    tiledVae: true,
  },
  clahe: {
    enabled: false,
    clipLimit: 1.5,
    gridSize: 8,
    strength: 0.5,
  },
  sharpen: {
    mode: "cas",
    amount: 0.35,
    radius: 1.0,
    threshold: 0.04,
  },
  ecoMode: false,
};

export const DEFAULT_EXPORT_CONFIG: ExportConfig = {
  format: "png",
  jpegQuality: 92,
  webpQuality: 90,
  preserveIcc: true,
  ecoMode: false,
};
