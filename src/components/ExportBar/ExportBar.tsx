import React, { useCallback, useEffect, useMemo } from "react";
import {
  Archive,
  Boxes,
  Cpu,
  Download,
  FolderOutput,
  Leaf,
  Loader2,
  Square,
} from "lucide-react";
import { open, save } from "@tauri-apps/plugin-dialog";
import {
  exportBatchFolder,
  exportBatchZip,
  exportSingle,
  isTauriRuntime,
} from "../../lib/ipc";
import { useAppStore } from "../../stores/useAppStore";
import { TRANSLATIONS, type Language } from "../../i18n/translations";
import type { ExportFormat } from "../../types/pipeline";

function formatEta(ms: number | null | undefined, lang: Language): string {
  if (!ms || ms <= 0) return "";
  const u = TRANSLATIONS[lang].units;
  const totalSec = Math.ceil(ms / 1000);
  if (totalSec < 60) return `~${totalSec} ${u.s}`;
  const min = Math.floor(totalSec / 60);
  const sec = totalSec % 60;
  return `~${min}${u.m} ${sec}${u.s}`;
}

function stripExt(filename: string): string {
  const dot = filename.lastIndexOf(".");
  return dot > 0 ? filename.slice(0, dot) : filename;
}

export const ExportBar: React.FC = () => {
  const config = useAppStore((s) => s.config);
  const exportConfig = useAppStore((s) => s.exportConfig);
  const setExportConfig = useAppStore((s) => s.setExportConfig);
  const queue = useAppStore((s) => s.queue);
  const selectedItemId = useAppStore((s) => s.selectedItemId);
  const hardware = useAppStore((s) => s.hardware);
  const exportBusy = useAppStore((s) => s.exportBusy);
  const batchProgress = useAppStore((s) => s.batchProgress);
  const setExportBusy = useAppStore((s) => s.setExportBusy);
  const resetQueueStatuses = useAppStore((s) => s.resetQueueStatuses);
  const cancelActiveJob = useAppStore((s) => s.cancelActiveJob);
  const setModelManagerOpen = useAppStore((s) => s.setModelManagerOpen);
  const showToast = useAppStore((s) => s.showToast);
  const language = useAppStore((s) => s.language);
  const t = TRANSLATIONS[language];

  const selectedItem = useMemo(
    () => queue.find((i) => i.id === selectedItemId) ?? null,
    [queue, selectedItemId],
  );

  const ext = exportConfig.format === "jpeg" ? "jpg" : exportConfig.format;

  const hardwareBadge = useMemo(() => {
    if (!hardware) return "GPU";
    if (hardware.hasAne) return `${hardware.gpuBackend} / ANE`;
    if (hardware.hasCuda) return "CUDA / DirectML";
    if (hardware.hasDirectml) return "DirectML";
    return hardware.gpuBackend || "CPU";
  }, [hardware]);

  const handleExportCurrent = useCallback(async () => {
    if (!selectedItem || exportBusy) return;
    let outputPath = `${stripExt(selectedItem.filename)}_upscaled.${ext}`;
    if (isTauriRuntime()) {
      const chosen = await save({
        defaultPath: outputPath,
        filters: [
          {
            name: exportConfig.format.toUpperCase(),
            extensions: [ext],
          },
        ],
      });
      if (!chosen) return;
      outputPath = chosen;
    }

    setExportBusy(true);
    try {
      const elapsedMs = await exportSingle(
        selectedItem.id,
        outputPath,
        config,
        exportConfig,
      );
      const dur =
        elapsedMs < 1000
          ? `${elapsedMs} ${t.units.ms}`
          : `${(elapsedMs / 1000).toFixed(1)} ${t.units.s}`;
      showToast("success", t.exportBar.savedIn(dur));
    } catch (err) {
      if (String(err).toLowerCase().includes("cancel")) {
        showToast("info", t.exportBar.exportCancelled);
      } else {
        showToast("error", t.exportBar.exportError(String(err)));
      }
    } finally {
      setExportBusy(false);
    }
  }, [selectedItem, exportBusy, ext, exportConfig, config, setExportBusy, showToast, t]);

  const handleExportFolder = useCallback(async () => {
    if (queue.length === 0 || exportBusy) return;
    let outputDir = "./upscaled_output";
    if (isTauriRuntime()) {
      const chosen = await open({
        directory: true,
        multiple: false,
      });
      if (!chosen || Array.isArray(chosen)) return;
      outputDir = chosen;
    }

    setExportBusy(true);
    resetQueueStatuses();
    try {
      const dir = await exportBatchFolder(
        queue.map((i) => i.id),
        outputDir,
        config,
        exportConfig,
      );
      showToast("success", t.exportBar.batchSuccess(dir));
    } catch (err) {
      if (String(err).toLowerCase().includes("cancel")) {
        showToast("info", t.exportBar.exportCancelled);
      } else {
        showToast("error", t.exportBar.batchError(String(err)));
      }
    } finally {
      setExportBusy(false);
    }
  }, [queue, exportBusy, config, exportConfig, setExportBusy, resetQueueStatuses, showToast, t]);

  const handleExportZip = useCallback(async () => {
    if (queue.length === 0 || exportBusy) return;
    let zipPath = "upscaled_batch.zip";
    if (isTauriRuntime()) {
      const chosen = await save({
        defaultPath: zipPath,
        filters: [{ name: t.exportBar.zipFilterName, extensions: ["zip"] }],
      });
      if (!chosen) return;
      zipPath = chosen;
    }

    setExportBusy(true);
    resetQueueStatuses();
    try {
      const saved = await exportBatchZip(
        queue.map((i) => i.id),
        zipPath,
        config,
        exportConfig,
      );
      showToast("success", t.exportBar.zipSuccess(saved));
    } catch (err) {
      if (String(err).toLowerCase().includes("cancel")) {
        showToast("info", t.exportBar.exportCancelled);
      } else {
        showToast("error", t.exportBar.zipError(String(err)));
      }
    } finally {
      setExportBusy(false);
    }
  }, [queue, exportBusy, config, exportConfig, setExportBusy, resetQueueStatuses, showToast, t]);

  useEffect(() => {
    const onMenuAction = (e: Event) => {
      const action = (e as CustomEvent<string>).detail;
      if (action === "export-current") void handleExportCurrent();
      else if (action === "export-folder") void handleExportFolder();
      else if (action === "export-zip") void handleExportZip();
    };
    window.addEventListener("upscaler:menu-action", onMenuAction);
    return () => window.removeEventListener("upscaler:menu-action", onMenuAction);
  }, [handleExportCurrent, handleExportFolder, handleExportZip]);

  return (
    <footer className="h-14 border-t border-zinc-800/90 bg-zinc-900/85 backdrop-blur-md px-3 flex items-center justify-between gap-3 shrink-0 z-20">
      {/* Left: Format & Quality */}
      <div className="flex items-center gap-2.5 shrink-0">
        <div className="flex items-center bg-zinc-950/80 border border-zinc-800 rounded-lg p-0.5">
          {(
            [
              { id: "png", label: "PNG" },
              { id: "jpeg", label: "JPEG" },
              { id: "webp", label: "WebP" },
            ] as { id: ExportFormat; label: string }[]
          ).map((fmt) => (
            <button
              key={fmt.id}
              type="button"
              onClick={() => setExportConfig({ format: fmt.id })}
              className={`px-2.5 py-1 rounded-md text-[11px] font-semibold transition-colors ${
                exportConfig.format === fmt.id
                  ? "bg-indigo-600 text-white"
                  : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              {fmt.label}
            </button>
          ))}
        </div>

        {exportConfig.format === "jpeg" && (
          <div className="flex items-center gap-2 bg-zinc-950/60 border border-zinc-800 rounded-lg px-2.5 py-1">
            <span className="text-[11px] text-zinc-400">{t.exportBar.quality}</span>
            <input
              type="range"
              min={1}
              max={100}
              step={1}
              value={exportConfig.jpegQuality}
              onChange={(e) =>
                setExportConfig({ jpegQuality: parseInt(e.target.value, 10) })
              }
              className="w-20 accent-indigo-500 h-1.5 cursor-pointer"
            />
            <span className="text-[11px] font-mono text-zinc-200 w-8 text-right tabular-nums">
              {exportConfig.jpegQuality}%
            </span>
          </div>
        )}

        {exportConfig.format === "webp" && (
          <div className="flex items-center gap-2 bg-zinc-950/60 border border-zinc-800 rounded-lg px-2.5 py-1">
            <span className="text-[11px] text-zinc-400">{t.exportBar.quality}</span>
            <input
              type="range"
              min={1}
              max={100}
              step={1}
              value={exportConfig.webpQuality}
              onChange={(e) =>
                setExportConfig({ webpQuality: parseInt(e.target.value, 10) })
              }
              className="w-20 accent-indigo-500 h-1.5 cursor-pointer"
            />
            <span className="text-[11px] font-mono text-zinc-200 w-8 text-right tabular-nums">
              {exportConfig.webpQuality}%
            </span>
          </div>
        )}
      </div>

      {/* Center: Hardware Indicator, Eco Toggle, Batch Progress & Models */}
      <div className="flex items-center gap-2.5 min-w-0">
        {exportBusy && batchProgress ? (
          <div className="flex items-center gap-2.5 px-3 py-1.5 rounded-lg bg-zinc-950 border border-indigo-500/40">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-indigo-400 shrink-0" />
            <div className="w-32">
              <div className="flex items-center justify-between text-[10px] text-zinc-300 mb-0.5">
                <span>
                  {batchProgress.completed}/{batchProgress.total}
                </span>
                <span className="font-mono text-zinc-400">
                  {formatEta(batchProgress.etaMs, language)}
                </span>
              </div>
              <div className="h-1.5 w-full rounded-full bg-zinc-800 overflow-hidden">
                <div
                  className="h-full bg-indigo-500 transition-all duration-200"
                  style={{
                    width: `${Math.max(5, Math.round(batchProgress.progress * 100))}%`,
                  }}
                />
              </div>
            </div>
          </div>
        ) : (
          <div
            className="hidden lg:flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-zinc-950/70 border border-zinc-800 text-[11px] text-zinc-300"
            title={
              hardware
                ? `${hardware.gpuName} • ${hardware.totalRamGb.toFixed(0)} ${t.units.gb} RAM`
                : t.exportBar.hwTooltipSuffix
            }
          >
            <Cpu className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            <span className="font-medium truncate max-w-[140px]">
              {hardwareBadge}
            </span>
          </div>
        )}

        {/* Eco Mode Toggle */}
        <button
          type="button"
          onClick={() => setExportConfig({ ecoMode: !exportConfig.ecoMode })}
          className={`px-2.5 py-1 rounded-lg border text-[11px] font-medium flex items-center gap-1.5 transition-colors shrink-0 ${
            exportConfig.ecoMode
              ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
              : "bg-zinc-950/60 border-zinc-800 text-zinc-400 hover:text-zinc-200"
          }`}
          title={t.exportBar.ecoTitle}
        >
          <Leaf className="w-3.5 h-3.5" />
          {t.exportBar.ecoLabel}
        </button>

        {/* Model Manager Button */}
        <button
          type="button"
          onClick={() => setModelManagerOpen(true)}
          className="px-2.5 py-1 rounded-lg bg-zinc-800/80 hover:bg-zinc-800 border border-zinc-700/80 text-zinc-200 text-[11px] font-medium flex items-center gap-1.5 transition-colors shrink-0"
        >
          <Boxes className="w-3.5 h-3.5 text-indigo-400" />
          {t.exportBar.modelsButton}
        </button>
      </div>

      {/* Right: Action Buttons / Cancel */}
      <div className="flex items-center gap-1.5 shrink-0">
        {exportBusy ? (
          <button
            type="button"
            onClick={() => void cancelActiveJob()}
            className="px-3.5 py-1.5 rounded-lg bg-red-600/90 hover:bg-red-500 text-white text-xs font-semibold flex items-center gap-1.5 transition-colors"
          >
            <Square className="w-3.5 h-3.5 fill-current" />
            {t.exportBar.cancel}
          </button>
        ) : (
          <>
            <button
              type="button"
              disabled={!selectedItem}
              onClick={() => void handleExportCurrent()}
              className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:pointer-events-none text-white text-xs font-semibold flex items-center gap-1.5 transition-colors shadow-sm"
            >
              <Download className="w-3.5 h-3.5" />
              {t.exportBar.saveCurrent}
            </button>

            <button
              type="button"
              disabled={queue.length === 0}
              onClick={() => void handleExportFolder()}
              className="px-2.5 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 disabled:pointer-events-none text-zinc-100 border border-zinc-700 text-xs font-medium flex items-center gap-1.5 transition-colors"
            >
              <FolderOutput className="w-3.5 h-3.5 text-zinc-300" />
              {t.exportBar.toFolder}
            </button>

            <button
              type="button"
              disabled={queue.length === 0}
              onClick={() => void handleExportZip()}
              className="px-2.5 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 disabled:pointer-events-none text-zinc-100 border border-zinc-700 text-xs font-medium flex items-center gap-1.5 transition-colors"
              title={t.exportBar.toZipTitle}
            >
              <Archive className="w-3.5 h-3.5 text-amber-400" />
              {t.exportBar.toZip}
            </button>
          </>
        )}
      </div>
    </footer>
  );
};
