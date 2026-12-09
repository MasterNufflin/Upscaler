import { invoke } from "@tauri-apps/api/core";
import type {
  DecodedPreviewFrame,
  HardwareInfo,
  Preset,
} from "../types/pipeline";

const PREVIEW_HEADER_SIZE = 36;
const PREVIEW_FLAG_HAS_ALPHA = 1 << 0;
const PREVIEW_FLAG_IS_ROI = 1 << 1;
const PREVIEW_FLAG_DISPLAY_P3 = 1 << 2;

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
  const magic =
    String.fromCharCode(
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

export async function fetchBinaryPreview(
  key: string,
): Promise<DecodedPreviewFrame> {
  const resp = await fetch(previewProtocolUrl(key), { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`Preview fetch failed (${resp.status}) for ${key}`);
  }
  const buf = await resp.arrayBuffer();
  return decodeBinaryPreview(buf);
}

export async function getPresets(): Promise<Preset[]> {
  if (!isTauriRuntime()) return [];
  return invoke<Preset[]>("get_presets");
}

export async function getHardwareInfo(): Promise<HardwareInfo | null> {
  if (!isTauriRuntime()) return null;
  return invoke<HardwareInfo>("get_hardware_info");
}
