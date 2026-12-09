import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Bookmark,
  BookmarkPlus,
  Brain,
  Check,
  CloudDownload,
  Loader2,
  Lock,
  Sparkles,
  Trash2,
  Unlock,
  Zap,
} from "lucide-react";
import { useAppStore } from "../../stores/useAppStore";
import {
  localizeModel,
  localizePreset,
  TRANSLATIONS,
  type Language,
} from "../../i18n/translations";
import type {
  ColorFixMode,
  DenoiseMode,
  DiffusionMode,
  MathAlgorithm,
  ModelDescriptor,
  ProcessingTier,
  SharpenMode,
} from "../../types/pipeline";

const MATH_ALGORITHM_IDS: MathAlgorithm[] = [
  "lanczos4",
  "iterativeLanczos",
  "fsr1",
  "superXbr",
  "bicubic",
  "nearest",
];

function formatSizeMb(bytes: number, lang: Language): string {
  const u = TRANSLATIONS[lang].units;
  if (bytes >= 1_000_000_000) {
    return `${(bytes / 1_000_000_000).toFixed(1)} ${u.gb}`;
  }
  return `${Math.max(1, Math.round(bytes / 1_000_000))} ${u.mb}`;
}

function isModelReady(model: ModelDescriptor | undefined): boolean {
  if (!model) return false;
  return model.status.state === "bundled" || model.status.state === "installed";
}

interface SliderRowProps {
  label: string;
  valueLabel: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
}

const SliderRow: React.FC<SliderRowProps> = ({
  label,
  valueLabel,
  min,
  max,
  step,
  value,
  onChange,
}) => (
  <div className="space-y-1">
    <div className="flex items-center justify-between text-[11px]">
      <span className="text-zinc-400">{label}</span>
      <span className="font-mono text-zinc-200 tabular-nums">{valueLabel}</span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      className="w-full accent-indigo-500 h-1.5 bg-zinc-800 rounded-lg cursor-pointer"
    />
  </div>
);

export const Controls: React.FC = () => {
  const config = useAppStore((s) => s.config);
  const presets = useAppStore((s) => s.presets);
  const customPresets = useAppStore((s) => s.customPresets);
  const activePresetId = useAppStore((s) => s.activePresetId);
  const models = useAppStore((s) => s.models);
  const queue = useAppStore((s) => s.queue);
  const selectedItemId = useAppStore((s) => s.selectedItemId);
  const previewOut = useAppStore((s) => s.previewOut);
  const previewTier = useAppStore((s) => s.previewTier);

  const setConfig = useAppStore((s) => s.setConfig);
  const replaceConfig = useAppStore((s) => s.replaceConfig);
  const saveCustomPreset = useAppStore((s) => s.saveCustomPreset);
  const deleteCustomPreset = useAppStore((s) => s.deleteCustomPreset);
  const requestPreview = useAppStore((s) => s.requestPreview);
  const startModelDownload = useAppStore((s) => s.startModelDownload);
  const setModelManagerOpen = useAppStore((s) => s.setModelManagerOpen);
  const language = useAppStore((s) => s.language);
  const t = TRANSLATIONS[language];

  const [savingPreset, setSavingPreset] = useState(false);
  const [presetName, setPresetName] = useState("");
  const [showPresetsTab, setShowPresetsTab] = useState(false);

  const selectedItem = useMemo(
    () => queue.find((i) => i.id === selectedItemId) ?? null,
    [queue, selectedItemId],
  );

  const onnxModels = useMemo(
    () => models.filter((m) => m.tier === "onnx"),
    [models],
  );

  const diffusionModel = useMemo(() => {
    const targetId =
      config.diffusion.mode === "seedVr2"
        ? "seedvr2-3b-fp8"
        : "z-image-turbo-2k-gguf";
    return models.find((m) => m.id === targetId);
  }, [models, config.diffusion.mode]);

  const allPresets = useMemo(
    () => [...presets, ...customPresets],
    [presets, customPresets],
  );

  // Debounced live preview for Math tier (all params)
  const firstRenderRef = useRef(true);
  useEffect(() => {
    if (firstRenderRef.current) {
      firstRenderRef.current = false;
      return;
    }
    if (!selectedItemId || config.tier !== "math") return;
    const timer = window.setTimeout(() => {
      void requestPreview(null);
    }, 80);
    return () => window.clearTimeout(timer);
  }, [selectedItemId, config, requestPreview]);

  // Debounced live post-process (CAS/USM/CLAHE) update for AI/Diffusion when preview exists
  const postKey = `${config.sharpen.mode}:${config.sharpen.amount}:${config.sharpen.radius}:${config.sharpen.threshold}:${config.clahe.enabled}:${config.clahe.clipLimit}:${config.clahe.strength}`;
  const prevPostKeyRef = useRef(postKey);
  useEffect(() => {
    if (prevPostKeyRef.current === postKey) return;
    prevPostKeyRef.current = postKey;
    // Only refresh post-processing when the visible output really came from the current AI tier
    // (otherwise a cache miss would silently launch a full-image neural run).
    if (
      !selectedItemId ||
      config.tier === "math" ||
      !previewOut ||
      previewTier !== config.tier
    )
      return;
    const timer = window.setTimeout(() => {
      void requestPreview(previewOut.isRoi ? previewOut.roi : null);
    }, 120);
    return () => window.clearTimeout(timer);
  }, [postKey, selectedItemId, config.tier, previewOut, previewTier, requestPreview]);

  const setTier = (tier: ProcessingTier) => {
    setShowPresetsTab(false);
    setConfig({ tier });
  };

  const setScaleFactor = (factor: number) => {
    setConfig({ scale: { kind: "factor", factor } });
  };

  const enableCustomScale = () => {
    const baseW = selectedItem?.dstWidth ?? 1920;
    const baseH = selectedItem?.dstHeight ?? 1080;
    setConfig({
      scale: {
        kind: "custom",
        width: baseW,
        height: baseH,
        lockAspect: true,
      },
    });
  };

  const updateCustomWidth = (raw: string) => {
    if (config.scale.kind !== "custom") return;
    const width = Math.max(1, parseInt(raw, 10) || 1);
    let height = config.scale.height;
    if (config.scale.lockAspect && selectedItem && selectedItem.srcWidth > 0) {
      height = Math.max(
        1,
        Math.round((width * selectedItem.srcHeight) / selectedItem.srcWidth),
      );
    }
    setConfig({ scale: { ...config.scale, width, height } });
  };

  const updateCustomHeight = (raw: string) => {
    if (config.scale.kind !== "custom") return;
    const height = Math.max(1, parseInt(raw, 10) || 1);
    let width = config.scale.width;
    if (config.scale.lockAspect && selectedItem && selectedItem.srcHeight > 0) {
      width = Math.max(
        1,
        Math.round((height * selectedItem.srcWidth) / selectedItem.srcHeight),
      );
    }
    setConfig({ scale: { ...config.scale, width, height } });
  };

  const handleSavePreset = (e: React.FormEvent) => {
    e.preventDefault();
    if (!presetName.trim()) return;
    saveCustomPreset(presetName.trim());
    setPresetName("");
    setSavingPreset(false);
  };

  const setDiffusionMode = (mode: DiffusionMode) => {
    const modelId =
      mode === "seedVr2" ? "seedvr2-3b-fp8" : "z-image-turbo-2k-gguf";
    setConfig({
      diffusion: { ...config.diffusion, mode, modelId },
    });
  };

  return (
    <aside className="w-[340px] border-l border-zinc-800/90 bg-zinc-900/60 flex flex-col min-h-0 shrink-0">
      {/* 4 Top Tabs: 3 Processing Tiers + Dedicated Presets Tab */}
      <div className="p-2 border-b border-zinc-800/80 shrink-0">
        <div className="grid grid-cols-4 gap-1 bg-zinc-950/80 p-1 rounded-xl border border-zinc-800">
          <button
            type="button"
            onClick={() => setTier("math")}
            className={`px-1.5 py-1.5 rounded-lg text-[11px] font-medium transition-all flex items-center justify-center gap-1 ${
              !showPresetsTab && config.tier === "math"
                ? "bg-indigo-600 text-white shadow-sm"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/70"
            }`}
          >
            <Zap className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">{t.controls.tabs.math}</span>
          </button>
          <button
            type="button"
            onClick={() => setTier("aiOnnx")}
            className={`px-1.5 py-1.5 rounded-lg text-[11px] font-medium transition-all flex items-center justify-center gap-1 ${
              !showPresetsTab && config.tier === "aiOnnx"
                ? "bg-indigo-600 text-white shadow-sm"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/70"
            }`}
          >
            <Brain className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">{t.controls.tabs.aiOnnx}</span>
          </button>
          <button
            type="button"
            onClick={() => setTier("diffusion")}
            className={`px-1.5 py-1.5 rounded-lg text-[11px] font-medium transition-all flex items-center justify-center gap-1 ${
              !showPresetsTab && config.tier === "diffusion"
                ? "bg-indigo-600 text-white shadow-sm"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/70"
            }`}
          >
            <Sparkles className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">{t.controls.tabs.diffusion}</span>
          </button>
          <button
            type="button"
            onClick={() => setShowPresetsTab(true)}
            className={`px-1.5 py-1.5 rounded-lg text-[11px] font-medium transition-all flex items-center justify-center gap-1 relative ${
              showPresetsTab
                ? "bg-indigo-600 text-white shadow-sm"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/70"
            }`}
          >
            <Bookmark className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">{t.controls.tabs.presets}</span>
            {activePresetId && !showPresetsTab && (
              <span className="w-1.5 h-1.5 rounded-full bg-indigo-400 shrink-0" />
            )}
          </button>
        </div>
      </div>

      {/* Scrollable Controls Body */}
      <div className="flex-1 overflow-y-auto p-3 space-y-4 min-h-0">
        {showPresetsTab ? (
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
                  {t.controls.presets.title}
                </h3>
                <p className="text-[10px] text-zinc-500 mt-0.5">
                  {t.controls.presets.subtitle}
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => setSavingPreset((v) => !v)}
              className="w-full py-2 px-3 rounded-lg bg-indigo-600/15 hover:bg-indigo-600/25 border border-indigo-500/40 text-indigo-300 text-xs font-medium flex items-center justify-center gap-1.5 transition-colors"
            >
              <BookmarkPlus className="w-3.5 h-3.5" />
              {t.controls.presets.saveCurrent}
            </button>

            {savingPreset && (
              <form onSubmit={handleSavePreset} className="flex gap-1.5">
                <input
                  type="text"
                  autoFocus
                  placeholder={t.controls.presets.namePlaceholder}
                  value={presetName}
                  onChange={(e) => setPresetName(e.target.value)}
                  className="flex-1 px-2.5 py-1.5 rounded-md bg-zinc-950 border border-zinc-700 text-xs text-zinc-100 focus:outline-none focus:border-indigo-500"
                />
                <button
                  type="submit"
                  className="px-3 py-1.5 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium"
                >
                  <Check className="w-3.5 h-3.5" />
                </button>
              </form>
            )}

            <div className="space-y-2">
              {allPresets.map((preset) => {
                const active = activePresetId === preset.id;
                const loc = localizePreset(preset, language);
                const tierLabel =
                  preset.config.tier === "math"
                    ? t.controls.tabs.math
                    : preset.config.tier === "aiOnnx"
                      ? t.controls.tabs.aiOnnx
                      : t.controls.tabs.diffusion;
                return (
                  <div
                    key={preset.id}
                    onClick={() =>
                      replaceConfig(
                        {
                          ...structuredClone(preset.config),
                          scale: config.scale,
                          ecoMode: config.ecoMode,
                        },
                        preset.id,
                      )
                    }
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        replaceConfig(
                          {
                            ...structuredClone(preset.config),
                            scale: config.scale,
                            ecoMode: config.ecoMode,
                          },
                          preset.id,
                        );
                      }
                    }}
                    className={`group p-2.5 rounded-xl border text-left transition-colors cursor-pointer flex items-start justify-between gap-2 ${
                      active
                        ? "bg-indigo-600/20 border-indigo-500/70"
                        : "bg-zinc-950/60 border-zinc-800/80 hover:border-zinc-700 hover:bg-zinc-900"
                    }`}
                  >
                    <div className="min-w-0 space-y-1">
                      <div className="flex items-center gap-1.5">
                        <span className="text-xs font-semibold text-zinc-100 truncate">
                          {loc.name}
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-zinc-800 text-[9px] font-medium text-zinc-400 shrink-0">
                          {tierLabel}
                        </span>
                      </div>
                      <div className="text-[11px] text-zinc-400 leading-snug">
                        {loc.description}
                      </div>
                    </div>
                    {!preset.builtIn && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          deleteCustomPreset(preset.id);
                        }}
                        className="opacity-0 group-hover:opacity-100 p-1 text-zinc-500 hover:text-red-400 transition-opacity shrink-0"
                        title={t.controls.presets.deleteTitle}
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          </section>
        ) : (
          <>
        {/* 1. Scale Selector */}
        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              {t.controls.scale.title}
            </h3>
            {selectedItem && (
              <span className="text-[10px] font-mono text-indigo-300 tabular-nums">
                {selectedItem.dstWidth}×{selectedItem.dstHeight}
              </span>
            )}
          </div>

          <div className="grid grid-cols-4 gap-1.5">
            {[2, 3, 4].map((factor) => {
              const active =
                config.scale.kind === "factor" && config.scale.factor === factor;
              return (
                <button
                  key={factor}
                  type="button"
                  onClick={() => setScaleFactor(factor)}
                  className={`py-1.5 rounded-lg text-xs font-semibold border transition-colors ${
                    active
                      ? "bg-indigo-600/20 border-indigo-500 text-indigo-200"
                      : "bg-zinc-950/60 border-zinc-800 text-zinc-400 hover:text-zinc-100 hover:border-zinc-700"
                  }`}
                >
                  {factor}x
                </button>
              );
            })}
            <button
              type="button"
              onClick={enableCustomScale}
              className={`py-1.5 rounded-lg text-[11px] font-medium border transition-colors ${
                config.scale.kind === "custom"
                  ? "bg-indigo-600/20 border-indigo-500 text-indigo-200"
                  : "bg-zinc-950/60 border-zinc-800 text-zinc-400 hover:text-zinc-100 hover:border-zinc-700"
              }`}
            >
              {t.controls.scale.custom}
            </button>
          </div>

          {config.scale.kind === "custom" && (
            <div className="flex items-center gap-1.5 pt-1">
              <div className="flex-1">
                <label className="block text-[10px] text-zinc-500 mb-0.5">
                  {t.controls.scale.widthLabel}
                </label>
                <input
                  type="number"
                  min={16}
                  max={32768}
                  value={config.scale.width}
                  onChange={(e) => updateCustomWidth(e.target.value)}
                  className="w-full px-2 py-1 rounded-md bg-zinc-950 border border-zinc-800 text-xs font-mono text-zinc-100 focus:outline-none focus:border-indigo-500"
                />
              </div>

              <button
                type="button"
                onClick={() =>
                  config.scale.kind === "custom" &&
                  setConfig({
                    scale: {
                      ...config.scale,
                      lockAspect: !config.scale.lockAspect,
                    },
                  })
                }
                className={`mt-4 p-1.5 rounded-md border transition-colors ${
                  config.scale.lockAspect
                    ? "bg-indigo-600/20 border-indigo-500/50 text-indigo-300"
                    : "bg-zinc-950 border-zinc-800 text-zinc-500 hover:text-zinc-200"
                }`}
                title={t.controls.scale.lockAspectTitle}
              >
                {config.scale.lockAspect ? (
                  <Lock className="w-3.5 h-3.5" />
                ) : (
                  <Unlock className="w-3.5 h-3.5" />
                )}
              </button>

              <div className="flex-1">
                <label className="block text-[10px] text-zinc-500 mb-0.5">
                  {t.controls.scale.heightLabel}
                </label>
                <input
                  type="number"
                  min={16}
                  max={32768}
                  value={config.scale.height}
                  onChange={(e) => updateCustomHeight(e.target.value)}
                  className="w-full px-2 py-1 rounded-md bg-zinc-950 border border-zinc-800 text-xs font-mono text-zinc-100 focus:outline-none focus:border-indigo-500"
                />
              </div>
            </div>
          )}
        </section>

        {/* 2. Pre-Denoise */}
        <section className="space-y-2.5 border-t border-zinc-800/70 pt-3">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            {t.controls.preDenoise.title}
          </h3>

          <div className="grid grid-cols-3 gap-1 bg-zinc-950/70 p-0.5 rounded-lg border border-zinc-800">
            {(
              [
                { id: "off", label: t.controls.preDenoise.off },
                { id: "bilateral", label: t.controls.preDenoise.bilateral },
                { id: "nonLocalMeans", label: t.controls.preDenoise.nlm },
              ] as { id: DenoiseMode; label: string }[]
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() =>
                  setConfig({
                    preDenoise: { ...config.preDenoise, mode: opt.id },
                  })
                }
                className={`py-1 rounded-md text-[11px] font-medium transition-colors ${
                  config.preDenoise.mode === opt.id
                    ? "bg-zinc-800 text-zinc-100 shadow-sm"
                    : "text-zinc-500 hover:text-zinc-300"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {config.preDenoise.mode !== "off" && (
            <SliderRow
              label={t.controls.preDenoise.strength}
              valueLabel={`${Math.round(config.preDenoise.strength * 100)}%`}
              min={0.05}
              max={1.0}
              step={0.05}
              value={config.preDenoise.strength}
              onChange={(strength) =>
                setConfig({
                  preDenoise: { ...config.preDenoise, strength },
                })
              }
            />
          )}
        </section>

        {/* 4. Tier-Specific Engine Picker */}
        <section className="space-y-2.5 border-t border-zinc-800/70 pt-3">
          {config.tier === "math" && (
            <>
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                {t.controls.math.title}
              </h3>
              <div className="space-y-1.5">
                {MATH_ALGORITHM_IDS.map((algId) => {
                  const alg = t.controls.math.algorithms[algId];
                  const active = config.math.algorithm === algId;
                  return (
                    <button
                      key={algId}
                      type="button"
                      onClick={() =>
                        setConfig({ math: { ...config.math, algorithm: algId } })
                      }
                      className={`w-full px-2.5 py-2 rounded-lg border text-left transition-colors ${
                        active
                          ? "bg-indigo-600/20 border-indigo-500/60"
                          : "bg-zinc-950/50 border-zinc-800/80 hover:border-zinc-700"
                      }`}
                    >
                      <div className="text-xs font-medium text-zinc-100">
                        {alg.name}
                      </div>
                      <div className="text-[10px] text-zinc-500">{alg.hint}</div>
                    </button>
                  );
                })}
              </div>

              {(config.math.algorithm === "lanczos4" ||
                config.math.algorithm === "iterativeLanczos") && (
                <label className="flex items-center justify-between pt-1 cursor-pointer">
                  <span className="text-xs text-zinc-300">
                    {t.controls.math.antiRinging}
                  </span>
                  <input
                    type="checkbox"
                    checked={config.math.antiRinging}
                    onChange={(e) =>
                      setConfig({
                        math: { ...config.math, antiRinging: e.target.checked },
                      })
                    }
                    className="accent-indigo-500 rounded"
                  />
                </label>
              )}

              {config.math.algorithm === "fsr1" && (
                <SliderRow
                  label={t.controls.math.fsrSharpness}
                  valueLabel={`${Math.round(config.math.fsrSharpness * 100)}%`}
                  min={0}
                  max={1}
                  step={0.05}
                  value={config.math.fsrSharpness}
                  onChange={(fsrSharpness) =>
                    setConfig({ math: { ...config.math, fsrSharpness } })
                  }
                />
              )}
            </>
          )}

          {config.tier === "aiOnnx" && (
            <>
              <div className="flex items-center justify-between">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                  {t.controls.ai.title}
                </h3>
                <button
                  type="button"
                  onClick={() => setModelManagerOpen(true)}
                  className="text-[11px] text-indigo-400 hover:text-indigo-300"
                >
                  {t.controls.ai.allModels}
                </button>
              </div>

              <div className="space-y-1.5">
                {onnxModels.map((model) => {
                  const active = config.aiOnnx.modelId === model.id;
                  const ready = isModelReady(model);
                  const locModel = localizeModel(model, language);
                  const downloading = model.status.state === "downloading";
                  const pct =
                    model.status.state === "downloading" &&
                    model.status.totalBytes > 0
                      ? Math.round(
                          (model.status.downloadedBytes /
                            model.status.totalBytes) *
                            100,
                        )
                      : 0;

                  return (
                    <div
                      key={model.id}
                      onClick={() => {
                        if (ready) {
                          setConfig({
                            aiOnnx: { ...config.aiOnnx, modelId: model.id },
                          });
                        }
                      }}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if ((e.key === "Enter" || e.key === " ") && ready) {
                          e.preventDefault();
                          setConfig({
                            aiOnnx: { ...config.aiOnnx, modelId: model.id },
                          });
                        }
                      }}
                      className={`p-2.5 rounded-lg border transition-colors ${
                        active && ready
                          ? "bg-indigo-600/20 border-indigo-500/60"
                          : "bg-zinc-950/50 border-zinc-800/80 hover:border-zinc-700"
                      } ${ready ? "cursor-pointer" : "cursor-default"}`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-medium text-zinc-100 truncate">
                          {model.name}
                        </span>
                        {ready ? (
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 shrink-0">
                            {model.bundled ? t.controls.ai.bundled : t.controls.ai.installed}
                          </span>
                        ) : downloading ? (
                          <span className="text-[10px] font-mono text-indigo-300 flex items-center gap-1 shrink-0">
                            <Loader2 className="w-3 h-3 animate-spin" />
                            {pct}%
                          </span>
                        ) : (
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              void startModelDownload(model.id);
                            }}
                            className="px-2 py-0.5 rounded-md bg-indigo-600/20 border border-indigo-500/40 text-indigo-300 hover:bg-indigo-600/35 text-[10px] font-medium flex items-center gap-1 shrink-0"
                          >
                            <CloudDownload className="w-3 h-3" />
                            {t.controls.ai.download} • {formatSizeMb(model.sizeBytes, language)}
                          </button>
                        )}
                      </div>
                      <p className="text-[10px] text-zinc-500 mt-0.5 line-clamp-2">
                        {locModel.description}
                      </p>
                    </div>
                  );
                })}
              </div>

              <div className="grid grid-cols-2 gap-2 pt-1">
                <div>
                  <label className="block text-[10px] text-zinc-500 mb-1">
                    {t.controls.ai.tileSize}
                  </label>
                  <select
                    value={config.aiOnnx.tileSize}
                    onChange={(e) =>
                      setConfig({
                        aiOnnx: {
                          ...config.aiOnnx,
                          tileSize: parseInt(e.target.value, 10),
                        },
                      })
                    }
                    className="w-full px-2 py-1 rounded-md bg-zinc-950 border border-zinc-800 text-xs text-zinc-200 focus:outline-none focus:border-indigo-500"
                  >
                    <option value={0}>{t.controls.ai.tileAuto}</option>
                    <option value={256}>{t.controls.ai.tile256}</option>
                    <option value={512}>{t.controls.ai.tile512}</option>
                  </select>
                </div>
              </div>
            </>
          )}

          {config.tier === "diffusion" && (
            <>
              <div className="flex items-center justify-between">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                  {t.controls.diffusion.title}
                </h3>
                <button
                  type="button"
                  onClick={() => setModelManagerOpen(true)}
                  className="text-[11px] text-indigo-400 hover:text-indigo-300"
                >
                  {t.controls.diffusion.modules}
                </button>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => setDiffusionMode("seedVr2")}
                  className={`p-2 rounded-lg border text-left transition-colors ${
                    config.diffusion.mode === "seedVr2"
                      ? "bg-indigo-600/20 border-indigo-500/60"
                      : "bg-zinc-950/50 border-zinc-800 hover:border-zinc-700"
                  }`}
                >
                  <div className="text-xs font-semibold text-zinc-100">
                    {t.controls.diffusion.seedVr2Title}
                  </div>
                  <div className="text-[10px] text-zinc-400">
                    {t.controls.diffusion.seedVr2Hint}
                  </div>
                </button>
                <button
                  type="button"
                  onClick={() => setDiffusionMode("zImageTurbo")}
                  className={`p-2 rounded-lg border text-left transition-colors ${
                    config.diffusion.mode === "zImageTurbo"
                      ? "bg-indigo-600/20 border-indigo-500/60"
                      : "bg-zinc-950/50 border-zinc-800 hover:border-zinc-700"
                  }`}
                >
                  <div className="text-xs font-semibold text-zinc-100">
                    {t.controls.diffusion.zImageTitle}
                  </div>
                  <div className="text-[10px] text-zinc-400">
                    {t.controls.diffusion.zImageHint}
                  </div>
                </button>
              </div>

              {/* Inline install prompt if chosen diffusion module is not installed */}
              {diffusionModel && !isModelReady(diffusionModel) && (
                <div className="p-2.5 rounded-lg bg-amber-500/10 border border-amber-500/30 flex items-center justify-between gap-2">
                  <div className="text-[11px] text-amber-200 leading-tight">
                    {t.controls.diffusion.notInstalled} ({formatSizeMb(diffusionModel.sizeBytes, language)})
                  </div>
                  <button
                    type="button"
                    disabled={diffusionModel.status.state === "downloading"}
                    onClick={() => void startModelDownload(diffusionModel.id)}
                    className="px-2.5 py-1 rounded-md bg-amber-500 text-zinc-950 font-semibold text-[11px] hover:bg-amber-400 disabled:opacity-60 flex items-center gap-1 shrink-0"
                  >
                    {diffusionModel.status.state === "downloading" ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : (
                      <CloudDownload className="w-3 h-3" />
                    )}
                    {t.controls.diffusion.download}
                  </button>
                </div>
              )}

              {config.diffusion.mode === "seedVr2" ? (
                <div className="space-y-3 pt-1">
                  <SliderRow
                    label={t.controls.diffusion.fidelity}
                    valueLabel={`${Math.round(config.diffusion.restorationFidelity * 100)}%`}
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    value={config.diffusion.restorationFidelity}
                    onChange={(restorationFidelity) =>
                      setConfig({
                        diffusion: {
                          ...config.diffusion,
                          restorationFidelity,
                        },
                      })
                    }
                  />
                </div>
              ) : (
                <div className="space-y-3 pt-1">
                  <SliderRow
                    label={t.controls.diffusion.denoise}
                    valueLabel={config.diffusion.denoise.toFixed(2)}
                    min={0.15}
                    max={0.35}
                    step={0.01}
                    value={config.diffusion.denoise}
                    onChange={(denoise) =>
                      setConfig({
                        diffusion: { ...config.diffusion, denoise },
                      })
                    }
                  />
                  <SliderRow
                    label={t.controls.diffusion.steps}
                    valueLabel={`${config.diffusion.steps}`}
                    min={4}
                    max={8}
                    step={1}
                    value={config.diffusion.steps}
                    onChange={(steps) =>
                      setConfig({
                        diffusion: { ...config.diffusion, steps },
                      })
                    }
                  />
                  <div>
                    <label className="block text-[11px] text-zinc-400 mb-1">
                      {t.controls.diffusion.promptLabel}
                    </label>
                    <input
                      type="text"
                      value={config.diffusion.prompt}
                      onChange={(e) =>
                        setConfig({
                          diffusion: {
                            ...config.diffusion,
                            prompt: e.target.value,
                          },
                        })
                      }
                      placeholder="high resolution, sharp focus, intricate details"
                      className="w-full px-2.5 py-1.5 rounded-md bg-zinc-950 border border-zinc-800 text-xs text-zinc-100 focus:outline-none focus:border-indigo-500"
                    />
                  </div>
                  <label className="flex items-center justify-between cursor-pointer">
                    <span className="text-xs text-zinc-300">
                      {t.controls.diffusion.tiledVae}
                    </span>
                    <input
                      type="checkbox"
                      checked={config.diffusion.tiledVae}
                      onChange={(e) =>
                        setConfig({
                          diffusion: {
                            ...config.diffusion,
                            tiledVae: e.target.checked,
                          },
                        })
                      }
                      className="accent-indigo-500"
                    />
                  </label>
                </div>
              )}

              {/* Color Fix (shared by SeedVR2 & Z-Image-Turbo) */}
              <div className="space-y-1.5 pt-1">
                <span className="text-[11px] text-zinc-400">
                  {t.controls.diffusion.colorFix}
                </span>
                <div className="grid grid-cols-3 gap-1 bg-zinc-950/70 p-0.5 rounded-lg border border-zinc-800">
                  {(
                    [
                      { id: "lab", label: "CIE LAB" },
                      { id: "wavelet", label: "Wavelet" },
                      { id: "off", label: t.controls.diffusion.colorFixOff },
                    ] as { id: ColorFixMode; label: string }[]
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() =>
                        setConfig({
                          diffusion: { ...config.diffusion, colorFix: opt.id },
                        })
                      }
                      className={`py-1 rounded-md text-[11px] font-medium transition-colors ${
                        config.diffusion.colorFix === opt.id
                          ? "bg-zinc-800 text-zinc-100"
                          : "text-zinc-500 hover:text-zinc-300"
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            </>
          )}
        </section>

        {/* 5. Post-Process: Sharpen & CLAHE */}
        <section className="space-y-3 border-t border-zinc-800/70 pt-3 pb-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            {t.controls.post.title}
          </h3>

          {/* Sharpen */}
          <div className="space-y-2">
            <span className="text-[11px] text-zinc-400">{t.controls.post.sharpenLabel}</span>
            <div className="grid grid-cols-3 gap-1 bg-zinc-950/70 p-0.5 rounded-lg border border-zinc-800">
              {(
                [
                  { id: "off", label: t.controls.post.sharpenOff },
                  { id: "cas", label: t.controls.post.sharpenCas },
                  { id: "unsharpMask", label: t.controls.post.sharpenUsm },
                ] as { id: SharpenMode; label: string }[]
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() =>
                    setConfig({
                      sharpen: { ...config.sharpen, mode: opt.id },
                    })
                  }
                  className={`py-1 rounded-md text-[11px] font-medium transition-colors ${
                    config.sharpen.mode === opt.id
                      ? "bg-zinc-800 text-zinc-100"
                      : "text-zinc-500 hover:text-zinc-300"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            {config.sharpen.mode !== "off" && (
              <div className="space-y-2 pt-1">
                <SliderRow
                  label={t.controls.post.sharpenAmount}
                  valueLabel={`${Math.round(config.sharpen.amount * 100)}%`}
                  min={0}
                  max={config.sharpen.mode === "cas" ? 1.0 : 2.0}
                  step={0.05}
                  value={config.sharpen.amount}
                  onChange={(amount) =>
                    setConfig({ sharpen: { ...config.sharpen, amount } })
                  }
                />

                {config.sharpen.mode === "unsharpMask" && (
                  <>
                    <SliderRow
                      label={t.controls.post.sharpenRadius}
                      valueLabel={`${config.sharpen.radius.toFixed(1)} ${t.units.px}`}
                      min={0.5}
                      max={3.0}
                      step={0.1}
                      value={config.sharpen.radius}
                      onChange={(radius) =>
                        setConfig({ sharpen: { ...config.sharpen, radius } })
                      }
                    />
                    <SliderRow
                      label={t.controls.post.sharpenThreshold}
                      valueLabel={`${Math.round(config.sharpen.threshold * 100)}%`}
                      min={0}
                      max={0.25}
                      step={0.01}
                      value={config.sharpen.threshold}
                      onChange={(threshold) =>
                        setConfig({
                          sharpen: { ...config.sharpen, threshold },
                        })
                      }
                    />
                  </>
                )}
              </div>
            )}
          </div>

          {/* CLAHE (CIE LAB) */}
          <div className="space-y-2 pt-1 border-t border-zinc-800/50">
            <label className="flex items-center justify-between cursor-pointer pt-1">
              <span className="text-xs font-medium text-zinc-200">
                {t.controls.post.claheLabel}
              </span>
              <input
                type="checkbox"
                checked={config.clahe.enabled}
                onChange={(e) =>
                  setConfig({
                    clahe: { ...config.clahe, enabled: e.target.checked },
                  })
                }
                className="accent-indigo-500"
              />
            </label>

            {config.clahe.enabled && (
              <div className="space-y-2">
                <SliderRow
                  label={t.controls.post.claheClip}
                  valueLabel={config.clahe.clipLimit.toFixed(1)}
                  min={1.0}
                  max={4.0}
                  step={0.1}
                  value={config.clahe.clipLimit}
                  onChange={(clipLimit) =>
                    setConfig({ clahe: { ...config.clahe, clipLimit } })
                  }
                />
                <SliderRow
                  label={t.controls.post.claheStrength}
                  valueLabel={`${Math.round(config.clahe.strength * 100)}%`}
                  min={0.1}
                  max={1.0}
                  step={0.05}
                  value={config.clahe.strength}
                  onChange={(strength) =>
                    setConfig({ clahe: { ...config.clahe, strength } })
                  }
                />
              </div>
            )}
          </div>
        </section>
          </>
        )}
      </div>
    </aside>
  );
};
