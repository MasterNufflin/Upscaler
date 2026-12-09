import { create } from "zustand";
import {
  addFilesToQueue,
  cancelJob,
  cancelPreview,
  clearQueue,
  deleteModel,
  downloadModel,
  fetchBinaryPreview,
  getHardwareInfo,
  getPresets,
  isTauriRuntime,
  listModels,
  listenLanguageChanged,
  listenMenuActions,
  listenModelDownloadEvents,
  listenProgressEvents,
  removeQueueItem,
  prepareOriginal,
  renderPreview,
  setNativeLanguage,
  type ModelDownloadEvent,
} from "../lib/ipc";
import {
  loadInitialLanguage,
  localizeProgressMessage,
  saveLanguage,
  TRANSLATIONS,
  type Language,
} from "../i18n/translations";
import {
  DEFAULT_EXPORT_CONFIG,
  DEFAULT_PIPELINE_CONFIG,
  type BatchItemInfo,
  type DecodedPreviewFrame,
  type ExportConfig,
  type HardwareInfo,
  type ModelDescriptor,
  type PipelineConfig,
  type Preset,
  type ProgressEvent,
  type ProcessingTier,
  type RoiRect,
  type ScaleMode,
} from "../types/pipeline";

const CUSTOM_PRESETS_KEY = "upscaler.customPresets.v1";

function loadCustomPresets(): Preset[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(CUSTOM_PRESETS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveCustomPresets(presets: Preset[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(CUSTOM_PRESETS_KEY, JSON.stringify(presets));
  } catch {
    // ignore storage quota errors
  }
}

export function computeTargetDimensions(
  srcW: number,
  srcH: number,
  scale: ScaleMode,
): { dstWidth: number; dstHeight: number } {
  if (scale.kind === "factor") {
    return {
      dstWidth: Math.max(1, Math.round(srcW * scale.factor)),
      dstHeight: Math.max(1, Math.round(srcH * scale.factor)),
    };
  }
  return {
    dstWidth: Math.max(1, Math.round(scale.width)),
    dstHeight: Math.max(1, Math.round(scale.height)),
  };
}

export interface ToastNotice {
  id: number;
  kind: "info" | "success" | "error";
  message: string;
}

export interface BatchProgressState {
  jobId: string;
  completed: number;
  total: number;
  progress: number;
  etaMs: number | null;
  message: string | null;
}

let previewRequestSeq = 0;
let cachedOrigKey: string | null = null;
let cachedOrigFrame: DecodedPreviewFrame | null = null;

export interface PreviewProgressState {
  progress: number;
  elapsedMs: number;
  etaMs: number | null;
  message: string;
}

interface AppState {
  config: PipelineConfig;
  exportConfig: ExportConfig;
  presets: Preset[];
  customPresets: Preset[];
  activePresetId: string | null;
  queue: BatchItemInfo[];
  selectedItemId: string | null;
  models: ModelDescriptor[];
  hardware: HardwareInfo | null;
  modelManagerOpen: boolean;

  // Viewport preview state
  previewOrig: DecodedPreviewFrame | null;
  previewOut: DecodedPreviewFrame | null;
  previewLoading: boolean;
  previewProgress: PreviewProgressState | null;
  previewElapsedMs: number | null;
  previewIsRoi: boolean;
  previewError: string | null;
  /** Tier that produced `previewOut` (null when none). Guards against re-running AI on stale output. */
  previewTier: ProcessingTier | null;
  /** Real execution backend reported by the engine for the last preview. */
  previewBackend: string | null;

  // Export & batch progress
  activeJobId: string | null;
  exportBusy: boolean;
  batchProgress: BatchProgressState | null;

  // Model download progress map
  downloadProgress: Record<string, ModelDownloadEvent>;

  // Toast notification
  toast: ToastNotice | null;

  // Localization
  language: Language;

  // Basic setters
  setLanguage: (lang: Language, syncNative?: boolean) => void;
  setConfig: (patch: Partial<PipelineConfig>) => void;
  replaceConfig: (config: PipelineConfig, presetId?: string | null) => void;
  setExportConfig: (patch: Partial<ExportConfig>) => void;
  setPresets: (presets: Preset[]) => void;
  setHardware: (hw: HardwareInfo | null) => void;
  setSelectedItemId: (id: string | null) => void;
  setModelManagerOpen: (open: boolean) => void;
  showToast: (kind: ToastNotice["kind"], message: string) => void;
  clearToast: () => void;

  // Presets
  saveCustomPreset: (name: string, description?: string) => void;
  deleteCustomPreset: (presetId: string) => void;

  // Async actions
  bootstrap: () => Promise<() => void>;
  refreshModels: () => Promise<void>;
  addFiles: (paths: string[]) => Promise<void>;
  removeItem: (itemId: string) => Promise<void>;
  clearAllQueue: () => Promise<void>;
  requestPreview: (roi?: RoiRect | null) => Promise<void>;
  showOriginalOnly: (itemId: string) => Promise<void>;
  resetQueueStatuses: () => void;
  cancelActivePreview: () => Promise<void>;
  startModelDownload: (modelId: string) => Promise<void>;
  removeInstalledModel: (modelId: string) => Promise<void>;
  setExportBusy: (busy: boolean, jobId?: string | null) => void;
  cancelActiveJob: () => Promise<void>;
}

export const useAppStore = create<AppState>((set, get) => ({
  config: DEFAULT_PIPELINE_CONFIG,
  exportConfig: DEFAULT_EXPORT_CONFIG,
  presets: [],
  customPresets: loadCustomPresets(),
  activePresetId: null,
  queue: [],
  selectedItemId: null,
  models: [],
  hardware: null,
  modelManagerOpen: false,

  previewOrig: null,
  previewOut: null,
  previewLoading: false,
  previewProgress: null,
  previewElapsedMs: null,
  previewIsRoi: false,
  previewError: null,
  previewTier: null,
  previewBackend: null,

  activeJobId: null,
  exportBusy: false,
  batchProgress: null,

  downloadProgress: {},
  toast: null,
  language: loadInitialLanguage(),

  setLanguage: (lang, syncNative = true) => {
    saveLanguage(lang);
    set({ language: lang });
    if (typeof document !== "undefined") {
      document.documentElement.lang = lang;
    }
    if (syncNative) {
      void setNativeLanguage(lang).catch(() => {});
    }
  },

  setConfig: (patch) =>
    set((s) => {
      const nextConfig: PipelineConfig = { ...s.config, ...patch };
      const scaleChanged = patch.scale !== undefined;
      // Switching processing tier invalidates the displayed output (it belongs to another engine).
      const tierChanged = patch.tier !== undefined && patch.tier !== s.config.tier;
      const nextQueue = scaleChanged
        ? s.queue.map((item) => ({
            ...item,
            ...computeTargetDimensions(
              item.srcWidth,
              item.srcHeight,
              nextConfig.scale,
            ),
          }))
        : s.queue;
      return {
        config: nextConfig,
        queue: nextQueue,
        activePresetId: null,
        ...(tierChanged && nextConfig.tier !== "math"
          ? { previewOut: null, previewTier: null, previewIsRoi: false, previewBackend: null }
          : {}),
      };
    }),

  replaceConfig: (config, presetId = null) =>
    set((s) => ({
      config,
      activePresetId: presetId,
      queue: s.queue.map((item) => ({
        ...item,
        ...computeTargetDimensions(item.srcWidth, item.srcHeight, config.scale),
      })),
    })),

  setExportConfig: (patch) =>
    set((s) => {
      const nextExport = { ...s.exportConfig, ...patch };
      const nextConfig =
        patch.ecoMode !== undefined
          ? { ...s.config, ecoMode: patch.ecoMode }
          : s.config;
      return { exportConfig: nextExport, config: nextConfig };
    }),

  setPresets: (presets) => set({ presets }),
  setHardware: (hardware) => set({ hardware }),

  setSelectedItemId: (selectedItemId) => {
    set({
      selectedItemId,
      previewError: null,
      previewIsRoi: false,
    });
    if (!selectedItemId) {
      set({ previewOrig: null, previewOut: null, previewElapsedMs: null, previewTier: null });
      return;
    }
    if (get().config.tier === "math") {
      void get().requestPreview(null);
    } else {
      // Heavy AI tiers never auto-run on selection: show the original instantly and wait for the user.
      void get().showOriginalOnly(selectedItemId);
    }
  },

  showOriginalOnly: async (itemId) => {
    const seq = ++previewRequestSeq;
    set({ previewOut: null, previewTier: null, previewElapsedMs: null, previewLoading: false, previewProgress: null });
    try {
      const key = await prepareOriginal(itemId);
      const frame = await fetchBinaryPreview(key);
      if (seq !== previewRequestSeq) return;
      cachedOrigKey = key;
      cachedOrigFrame = frame;
      set({ previewOrig: frame });
    } catch (err) {
      if (seq !== previewRequestSeq) return;
      set({ previewError: err instanceof Error ? err.message : String(err) });
    }
  },

  setModelManagerOpen: (modelManagerOpen) => set({ modelManagerOpen }),

  showToast: (kind, message) => {
    const id = Date.now();
    set({ toast: { id, kind, message } });
    window.setTimeout(() => {
      if (get().toast?.id === id) {
        set({ toast: null });
      }
    }, 4200);
  },

  clearToast: () => set({ toast: null }),

  saveCustomPreset: (name, description) => {
    const trimmed = name.trim();
    if (!trimmed) return;
    const t = TRANSLATIONS[get().language];
    const preset: Preset = {
      id: `custom-${Date.now()}`,
      name: trimmed,
      description: description ?? t.store.customPresetDefaultDesc,
      builtIn: false,
      config: structuredClone(get().config),
    };
    const next = [...get().customPresets, preset];
    saveCustomPresets(next);
    set({ customPresets: next, activePresetId: preset.id });
    get().showToast("success", t.store.presetSaved(trimmed));
  },

  deleteCustomPreset: (presetId) => {
    const next = get().customPresets.filter((p) => p.id !== presetId);
    saveCustomPresets(next);
    set((s) => ({
      customPresets: next,
      activePresetId: s.activePresetId === presetId ? null : s.activePresetId,
    }));
  },

  bootstrap: async () => {
    const initialLang = get().language;
    if (typeof document !== "undefined") {
      document.documentElement.lang = initialLang;
    }
    void setNativeLanguage(initialLang).catch(() => {});

    const [presets, hardware, models] = await Promise.all([
      getPresets().catch(() => []),
      getHardwareInfo().catch(() => null),
      listModels().catch(() => []),
    ]);

    set((s) => ({
      presets,
      hardware,
      models,
      exportConfig: hardware?.ecoRecommended
        ? { ...s.exportConfig, ecoMode: true }
        : s.exportConfig,
      config: hardware?.ecoRecommended
        ? { ...s.config, ecoMode: true }
        : s.config,
    }));

    const unlistenProgress = await listenProgressEvents((ev: ProgressEvent) => {
      if (ev.jobId === "preview") {
        set((s) => {
          if (!s.previewLoading || ev.itemId !== s.selectedItemId) return {};
          return {
            previewProgress: {
              progress: ev.progress,
              elapsedMs: ev.elapsedMs,
              etaMs: ev.etaMs ?? null,
              message: localizeProgressMessage(ev.message, s.language),
            },
          };
        });
        return;
      }

      set((s) => {
        const t = TRANSLATIONS[s.language];
        const nextQueue = s.queue.map((item) =>
          item.id === ev.itemId
            ? {
                ...item,
                status: ev.stage,
                progress: overall,
                elapsedMs: ev.elapsedMs,
                error:
                  ev.stage.kind === "failed"
                    ? (ev.message ?? t.store.processingFailed)
                    : item.error,
              }
            : item,
        );
        const completed = nextQueue.filter(
          (i) => i.status.kind === "completed" || i.status.kind === "failed",
        ).length;
        const total = nextQueue.length || 1;
        // Overall = finished items + fractional progress of in-flight items (never jumps backwards).
        const inFlight = nextQueue
          .filter(
            (i) =>
              i.status.kind !== "completed" &&
              i.status.kind !== "failed" &&
              i.status.kind !== "cancelled" &&
              i.status.kind !== "queued",
          )
          .reduce((acc, i) => acc + i.progress, 0);
        const overall = Math.min(1, (completed + inFlight) / total);
        const isTerminal =
          ev.stage.kind === "cancelled" ||
          (completed >= total &&
            (ev.stage.kind === "completed" || ev.stage.kind === "failed"));

        return {
          queue: nextQueue,
          activeJobId: isTerminal ? null : ev.jobId,
          batchProgress: isTerminal
            ? null
            : {
                jobId: ev.jobId,
                completed,
                total,
                progress: overall,
                etaMs: ev.etaMs ?? null,
                message: ev.message ?? null,
              },
        };
      });
    });

    const unlistenDownload = await listenModelDownloadEvents(
      (ev: ModelDownloadEvent) => {
        set((s) => {
          const nextDownloads = { ...s.downloadProgress, [ev.modelId]: ev };
          const nextModels = s.models.map((m) => {
            if (m.id !== ev.modelId) return m;
            if (ev.status === "completed") {
              return { ...m, status: { state: "installed" as const } };
            }
            if (ev.status.startsWith("error")) {
              return {
                ...m,
                status: { state: "error" as const, message: ev.status },
              };
            }
            return {
              ...m,
              status: {
                state: "downloading" as const,
                downloadedBytes: ev.downloadedBytes,
                totalBytes: ev.totalBytes,
              },
            };
          });
          return { downloadProgress: nextDownloads, models: nextModels };
        });
      },
    );

    const unlistenLanguage = await listenLanguageChanged((lang) => {
      get().setLanguage(lang, false);
    });

    const unlistenMenu = await listenMenuActions((action) => {
      if (action === "model-manager") {
        get().setModelManagerOpen(true);
        return;
      }
      if (typeof window !== "undefined") {
        window.dispatchEvent(new CustomEvent("upscaler:menu-action", { detail: action }));
      }
    });

    return () => {
      unlistenProgress();
      unlistenDownload();
      unlistenLanguage();
      unlistenMenu();
    };
  },

  refreshModels: async () => {
    try {
      const fresh = await listModels();
      set((s) => ({
        // A download in flight is invisible to disk status (`.part` file); keep its live state.
        models: fresh.map((m) => {
          const local = s.models.find((x) => x.id === m.id);
          return local?.status.state === "downloading" && m.status.state !== "installed"
            ? { ...m, status: local.status }
            : m;
        }),
      }));
    } catch (err) {
      get().showToast(
        "error",
        TRANSLATIONS[get().language].store.refreshModelsFailed(String(err)),
      );
    }
  },

  addFiles: async (paths) => {
    if (paths.length === 0) return;
    try {
      const added = await addFilesToQueue(paths, get().config);
      if (added.length === 0) return;
      const prevSelected = get().selectedItemId;
      set((s) => ({
        queue: [...s.queue, ...added],
        selectedItemId: prevSelected ?? added[0].id,
      }));
      if (!prevSelected && added[0]) {
        if (get().config.tier === "math") void get().requestPreview(null);
        else void get().showOriginalOnly(added[0].id);
      }
    } catch (err) {
      get().showToast("error", TRANSLATIONS[get().language].store.addFilesFailed(String(err)));
    }
  },

  removeItem: async (itemId) => {
    try {
      await removeQueueItem(itemId);
    } catch {
      // keep UI responsive even if backend item was already removed
    }
    const prevSelected = get().selectedItemId;
    const remaining = get().queue.filter((i) => i.id !== itemId);
    const nextSelected =
      prevSelected === itemId ? (remaining[0]?.id ?? null) : prevSelected;

    set({
      queue: remaining,
      selectedItemId: nextSelected,
      ...(nextSelected === null
        ? { previewOrig: null, previewOut: null, previewElapsedMs: null }
        : {}),
    });

    if (prevSelected === itemId && nextSelected) {
      if (get().config.tier === "math") void get().requestPreview(null);
      else void get().showOriginalOnly(nextSelected);
    }
  },

  clearAllQueue: async () => {
    try {
      await clearQueue();
    } catch {
      // ignore
    }
    set({
      queue: [],
      selectedItemId: null,
      previewOrig: null,
      previewOut: null,
      previewTier: null,
      previewElapsedMs: null,
      previewIsRoi: false,
      previewError: null,
      batchProgress: null,
    });
  },

  requestPreview: async (roi = null) => {
    const { selectedItemId, config, language } = get();
    if (!selectedItemId) return;

    const seq = ++previewRequestSeq;
    set({
      previewLoading: true,
      previewProgress: {
        progress: 0,
        elapsedMs: 0,
        etaMs: null,
        message: TRANSLATIONS[language].store.preparing,
      },
      previewError: null,
    });

    try {
      const result = await renderPreview(selectedItemId, config, roi);
      if (seq !== previewRequestSeq) return;

      // Reuse the (potentially huge) original frame when its key is unchanged.
      const origPromise =
        cachedOrigKey === result.origKey && cachedOrigFrame
          ? Promise.resolve(cachedOrigFrame)
          : fetchBinaryPreview(result.origKey);
      const [origFrame, outFrame] = await Promise.all([
        origPromise,
        fetchBinaryPreview(result.outKey),
      ]);
      cachedOrigKey = result.origKey;
      cachedOrigFrame = origFrame;
      if (seq !== previewRequestSeq) return;

      set((s) => ({
        previewOrig: origFrame,
        previewOut: outFrame,
        previewTier: config.tier,
        previewBackend: result.backend ?? null,
        previewElapsedMs: result.elapsedMs,
        previewIsRoi: result.isRoi,
        previewLoading: false,
        previewProgress: null,
        previewError: null,
        queue: s.queue.map((item) =>
          item.id === selectedItemId && !result.isRoi
            ? { ...item, elapsedMs: result.elapsedMs }
            : item,
        ),
      }));
    } catch (err) {
      if (seq !== previewRequestSeq) return;
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.toLowerCase().includes("cancel")) {
        set({
          previewLoading: false,
          previewProgress: null,
          previewError: null,
        });
        get().showToast("info", TRANSLATIONS[get().language].store.processingCancelled);
        return;
      }
      set({
        previewLoading: false,
        previewProgress: null,
        previewError: msg,
      });
    }
  },

  cancelActivePreview: async () => {
    previewRequestSeq++;
    try {
      await cancelPreview();
    } catch {
      // ignore
    }
    set({
      previewLoading: false,
      previewProgress: null,
      previewError: null,
    });
    get().showToast("info", TRANSLATIONS[get().language].store.cancellingProcessing);
  },

  startModelDownload: async (modelId) => {
    set((s) => ({
      models: s.models.map((m) =>
        m.id === modelId
          ? {
              ...m,
              status: {
                state: "downloading",
                downloadedBytes: 0,
                totalBytes: m.sizeBytes,
              },
            }
          : m,
      ),
    }));

    try {
      await downloadModel(modelId);
      if (!isTauriRuntime()) {
        set((s) => ({
          models: s.models.map((m) =>
            m.id === modelId ? { ...m, status: { state: "installed" } } : m,
          ),
        }));
      } else {
        await get().refreshModels();
      }
      get().showToast("success", TRANSLATIONS[get().language].store.modelInstalled);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const t = TRANSLATIONS[get().language];
      if (msg.toLowerCase().includes("cancel")) {
        set((s) => ({
          models: s.models.map((m) =>
            m.id === modelId ? { ...m, status: { state: "notInstalled" as const } } : m,
          ),
        }));
        void get().refreshModels();
        get().showToast("info", t.store.downloadCancelled);
        return;
      }
      set((s) => ({
        models: s.models.map((m) =>
          m.id === modelId
            ? { ...m, status: { state: "error", message: msg } }
            : m,
        ),
      }));
      get().showToast("error", t.store.downloadError(msg));
    }
  },

  removeInstalledModel: async (modelId) => {
    const t = TRANSLATIONS[get().language];
    try {
      await deleteModel(modelId);
      if (!isTauriRuntime()) {
        set((s) => ({
          models: s.models.map((m) =>
            m.id === modelId ? { ...m, status: { state: "notInstalled" } } : m,
          ),
        }));
      } else {
        await get().refreshModels();
      }
      get().showToast("info", t.store.modelDeleted);
      const cfg = get().config;
      if (cfg.aiOnnx.modelId === modelId) {
        set({ config: { ...cfg, aiOnnx: { ...cfg.aiOnnx, modelId: "4x-ultrasharp-fp16" } } });
      }
    } catch (err) {
      get().showToast("error", t.store.deleteModelFailed(String(err)));
    }
  },

  resetQueueStatuses: () =>
    set((s) => ({
      queue: s.queue.map((i) => ({
        ...i,
        status: { kind: "queued" as const },
        progress: 0,
        error: null,
      })),
      batchProgress: null,
    })),

  setExportBusy: (exportBusy, jobId = null) =>
    set((s) => ({
      exportBusy,
      activeJobId: exportBusy ? (jobId ?? s.activeJobId) : null,
      batchProgress: exportBusy ? s.batchProgress : null,
    })),

  cancelActiveJob: async () => {
    const jobId = get().activeJobId ?? "current";
    try {
      await cancelJob(jobId);
      set({ exportBusy: false, activeJobId: null, batchProgress: null });
      get().showToast("info", TRANSLATIONS[get().language].store.processingCancelled);
    } catch (err) {
      get().showToast("error", TRANSLATIONS[get().language].store.cancelJobFailed(String(err)));
    }
  },
}));
