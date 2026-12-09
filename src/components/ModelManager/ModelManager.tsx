import React, { useEffect, useMemo } from "react";
import {
  AlertTriangle,
  Boxes,
  CheckCircle2,
  CloudDownload,
  Cpu,
  HardDrive,
  Loader2,
  PackageCheck,
  RefreshCw,
  Trash2,
  X,
} from "lucide-react";
import { useAppStore } from "../../stores/useAppStore";
import {
  localizeModel,
  TRANSLATIONS,
  type Language,
} from "../../i18n/translations";
import type { ModelDescriptor } from "../../types/pipeline";

function formatBytes(bytes: number, lang: Language): string {
  const u = TRANSLATIONS[lang].units;
  if (bytes <= 0) return `0 ${u.mb}`;
  if (bytes >= 1_000_000_000) {
    return `${(bytes / 1_000_000_000).toFixed(2)} ${u.gb}`;
  }
  return `${Math.max(1, Math.round(bytes / 1_000_000))} ${u.mb}`;
}

interface ModelRowProps {
  model: ModelDescriptor;
  lang: Language;
  onDownload: (id: string) => void;
  onDelete: (id: string) => void;
}

const ModelRow: React.FC<ModelRowProps> = ({ model, lang, onDownload, onDelete }) => {
  const t = TRANSLATIONS[lang].modelManager;
  const loc = localizeModel(model, lang);
  const { status } = model;
  const isDownloading = status.state === "downloading";
  const pct =
    status.state === "downloading" && status.totalBytes > 0
      ? Math.min(
          100,
          Math.round((status.downloadedBytes / status.totalBytes) * 100),
        )
      : 0;

  return (
    <div className="p-3 rounded-xl bg-zinc-950/70 border border-zinc-800/90 hover:border-zinc-700/90 transition-colors space-y-2">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2 flex-wrap">
            <h4 className="text-xs font-semibold text-zinc-100">{model.name}</h4>
            <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-zinc-800 text-zinc-300">
              {formatBytes(model.sizeBytes, lang)}
            </span>
            <span className="px-1.5 py-0.5 rounded text-[10px] bg-indigo-500/15 text-indigo-300 border border-indigo-500/25">
              {loc.compatibilityBadge}
            </span>
          </div>
          <p className="text-[11px] text-zinc-400 mt-1 leading-relaxed">
            {loc.description}
          </p>
        </div>

        {/* Status / Actions */}
        <div className="flex items-center gap-1.5 shrink-0">
          {status.state === "bundled" && (
            <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 text-[11px] font-medium">
              <PackageCheck className="w-3.5 h-3.5" />
              {t.bundled}
            </span>
          )}

          {status.state === "installed" && (
            <>
              <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 text-[11px] font-medium">
                <CheckCircle2 className="w-3.5 h-3.5" />
                {t.installed}
              </span>
              <button
                type="button"
                onClick={() => onDelete(model.id)}
                className="p-1.5 rounded-lg bg-zinc-900 border border-zinc-800 text-zinc-400 hover:text-red-400 hover:border-red-500/40 transition-colors"
                title={t.deleteTitle}
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </>
          )}

          {status.state === "notInstalled" && (
            <button
              type="button"
              onClick={() => onDownload(model.id)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-semibold transition-colors"
            >
              <CloudDownload className="w-3.5 h-3.5" />
              {t.download}
            </button>
          )}

          {status.state === "downloading" && (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-indigo-500/15 border border-indigo-500/30 text-indigo-300 text-[11px] font-mono tabular-nums">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              {pct}%
            </span>
          )}

          {status.state === "error" && (
            <button
              type="button"
              onClick={() => onDownload(model.id)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-red-500/15 border border-red-500/40 text-red-300 hover:bg-red-500/25 text-[11px] font-medium transition-colors"
            >
              <AlertTriangle className="w-3.5 h-3.5" />
              {t.retry}
            </button>
          )}
        </div>
      </div>

      {/* Live download progress bar */}
      {isDownloading && (
        <div className="space-y-1">
          <div className="h-1.5 w-full rounded-full bg-zinc-800 overflow-hidden">
            <div
              className="h-full bg-indigo-500 transition-all duration-150"
              style={{ width: `${Math.max(3, pct)}%` }}
            />
          </div>
          <div className="flex items-center justify-between text-[10px] font-mono text-zinc-400 tabular-nums">
            <span>{t.downloading}</span>
            <span>
              {formatBytes(status.downloadedBytes, lang)} /{" "}
              {formatBytes(status.totalBytes, lang)}
            </span>
          </div>
        </div>
      )}

      {status.state === "error" && (
        <div className="text-[10px] text-red-400">{status.message}</div>
      )}
    </div>
  );
};

export const ModelManager: React.FC = () => {
  const open = useAppStore((s) => s.modelManagerOpen);
  const setOpen = useAppStore((s) => s.setModelManagerOpen);
  const models = useAppStore((s) => s.models);
  const hardware = useAppStore((s) => s.hardware);
  const refreshModels = useAppStore((s) => s.refreshModels);
  const startModelDownload = useAppStore((s) => s.startModelDownload);
  const removeInstalledModel = useAppStore((s) => s.removeInstalledModel);
  const language = useAppStore((s) => s.language);
  const t = TRANSLATIONS[language].modelManager;

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, setOpen]);

  const grouped = useMemo(() => {
    const onnx = models.filter((m) => m.tier === "onnx");
    const diffusion = models.filter(
      (m) => m.tier === "diffusionSeedVr2" || m.tier === "diffusionSdCpp",
    );
    const runtime = models.filter((m) => m.tier === "runtimeExtension");
    return { onnx, diffusion, runtime };
  }, [models]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4"
      onClick={() => setOpen(false)}
    >
      <div
        className="w-full max-w-2xl max-h-[85vh] rounded-2xl bg-zinc-900 border border-zinc-800 shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-zinc-800 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-indigo-600/20 border border-indigo-500/30 flex items-center justify-center">
              <Boxes className="w-4 h-4 text-indigo-400" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-zinc-100">
                {t.title}
              </h2>
              <p className="text-[11px] text-zinc-400">
                {t.subtitle}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => void refreshModels()}
              className="p-1.5 rounded-lg text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 transition-colors"
              title={t.refreshTitle}
            >
              <RefreshCw className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="p-1.5 rounded-lg text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 transition-colors"
              title={t.closeTitle}
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Hardware Summary Bar */}
        {hardware && (
          <div className="px-5 py-2 bg-zinc-950/60 border-b border-zinc-800/80 flex items-center justify-between gap-3 text-[11px] text-zinc-400 shrink-0">
            <div className="flex items-center gap-2">
              <Cpu className="w-3.5 h-3.5 text-emerald-400" />
              <span className="text-zinc-200 font-medium">
                {hardware.gpuName}
              </span>
              <span>• {hardware.onnxProvider}</span>
            </div>
            <div className="flex items-center gap-1.5 font-mono">
              <HardDrive className="w-3.5 h-3.5 text-indigo-400" />
              <span>
                {t.ramLimit(
                  hardware.totalRamGb.toFixed(0),
                  hardware.safeMemoryBudgetGb.toFixed(1),
                )}
              </span>
            </div>
          </div>
        )}

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5 min-h-0">
          {/* Level 2 ONNX */}
          <section className="space-y-2.5">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              {t.tierOnnx}
            </h3>
            <div className="space-y-2">
              {grouped.onnx.map((m) => (
                <ModelRow
                  key={m.id}
                  model={m}
                  lang={language}
                  onDownload={(id) => void startModelDownload(id)}
                  onDelete={(id) => void removeInstalledModel(id)}
                />
              ))}
            </div>
          </section>

          {/* Level 3 Diffusion */}
          <section className="space-y-2.5">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              {t.tierDiffusion}
            </h3>
            <div className="space-y-2">
              {grouped.diffusion.map((m) => (
                <ModelRow
                  key={m.id}
                  model={m}
                  lang={language}
                  onDownload={(id) => void startModelDownload(id)}
                  onDelete={(id) => void removeInstalledModel(id)}
                />
              ))}
            </div>
          </section>

          {/* Runtime Extensions */}
          {grouped.runtime.length > 0 && (
            <section className="space-y-2.5">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                {t.tierRuntime}
              </h3>
              <div className="space-y-2">
                {grouped.runtime.map((m) => (
                  <ModelRow
                    key={m.id}
                    model={m}
                    lang={language}
                    onDownload={(id) => void startModelDownload(id)}
                    onDelete={(id) => void removeInstalledModel(id)}
                  />
                ))}
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
};
