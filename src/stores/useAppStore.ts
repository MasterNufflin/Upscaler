import { create } from "zustand";
import {
  DEFAULT_EXPORT_CONFIG,
  DEFAULT_PIPELINE_CONFIG,
  type BatchItemInfo,
  type ExportConfig,
  type HardwareInfo,
  type ModelDescriptor,
  type PipelineConfig,
  type Preset,
} from "../types/pipeline";

interface AppState {
  config: PipelineConfig;
  exportConfig: ExportConfig;
  presets: Preset[];
  queue: BatchItemInfo[];
  selectedItemId: string | null;
  models: ModelDescriptor[];
  hardware: HardwareInfo | null;
  modelManagerOpen: boolean;

  setConfig: (patch: Partial<PipelineConfig>) => void;
  setExportConfig: (patch: Partial<ExportConfig>) => void;
  setPresets: (presets: Preset[]) => void;
  setHardware: (hw: HardwareInfo | null) => void;
  setSelectedItemId: (id: string | null) => void;
  setModelManagerOpen: (open: boolean) => void;
}

export const useAppStore = create<AppState>((set) => ({
  config: DEFAULT_PIPELINE_CONFIG,
  exportConfig: DEFAULT_EXPORT_CONFIG,
  presets: [],
  queue: [],
  selectedItemId: null,
  models: [],
  hardware: null,
  modelManagerOpen: false,

  setConfig: (patch) =>
    set((s) => ({ config: { ...s.config, ...patch } })),
  setExportConfig: (patch) =>
    set((s) => ({ exportConfig: { ...s.exportConfig, ...patch } })),
  setPresets: (presets) => set({ presets }),
  setHardware: (hardware) => set({ hardware }),
  setSelectedItemId: (selectedItemId) => set({ selectedItemId }),
  setModelManagerOpen: (modelManagerOpen) => set({ modelManagerOpen }),
}));
