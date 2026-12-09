import React, { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FolderOpen,
  Image as ImageIcon,
  Loader2,
  Plus,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { open } from "@tauri-apps/plugin-dialog";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { isTauriRuntime, previewProtocolUrl } from "../../lib/ipc";
import { useAppStore } from "../../stores/useAppStore";
import {
  formatStageLabel,
  TRANSLATIONS,
  type Language,
} from "../../i18n/translations";
import type { BatchItemInfo } from "../../types/pipeline";

function formatElapsed(ms: number, lang: Language): string {
  if (ms <= 0) return "";
  const u = TRANSLATIONS[lang].units;
  if (ms < 1000) return `${ms} ${u.ms}`;
  return `${(ms / 1000).toFixed(1)} ${u.s}`;
}

const QueueThumb: React.FC<{ item: BatchItemInfo }> = ({ item }) => {
  const [imgFailed, setImgFailed] = useState(false);

  if (!isTauriRuntime() || imgFailed) {
    return (
      <div className="w-11 h-11 rounded-md bg-zinc-800/90 border border-zinc-700/70 flex items-center justify-center shrink-0">
        <ImageIcon className="w-5 h-5 text-zinc-500" />
      </div>
    );
  }

  return (
    <img
      src={previewProtocolUrl(`${item.id}:thumb`)}
      alt={item.filename}
      onError={() => setImgFailed(true)}
      className="w-11 h-11 rounded-md object-cover bg-zinc-900 border border-zinc-700/70 shrink-0"
    />
  );
};

export const SidebarQueue: React.FC = () => {
  const queue = useAppStore((s) => s.queue);
  const selectedItemId = useAppStore((s) => s.selectedItemId);
  const setSelectedItemId = useAppStore((s) => s.setSelectedItemId);
  const addFiles = useAppStore((s) => s.addFiles);
  const removeItem = useAppStore((s) => s.removeItem);
  const clearAllQueue = useAppStore((s) => s.clearAllQueue);
  const language = useAppStore((s) => s.language);
  const t = TRANSLATIONS[language];

  const [isDragOver, setIsDragOver] = useState(false);

  // Native Tauri v2 Drag & Drop listener (supports files & folders)
  useEffect(() => {
    if (!isTauriRuntime()) return;
    let unlisten: (() => void) | undefined;
    let mounted = true;

    void getCurrentWebview()
      .onDragDropEvent((event) => {
        if (!mounted) return;
        if (event.payload.type === "enter" || event.payload.type === "over") {
          setIsDragOver(true);
        } else if (event.payload.type === "leave") {
          setIsDragOver(false);
        } else if (event.payload.type === "drop") {
          setIsDragOver(false);
          if (event.payload.paths.length > 0) {
            void addFiles(event.payload.paths);
          }
        }
      })
      .then((fn) => {
        if (mounted) {
          unlisten = fn;
        } else {
          fn();
        }
      })
      .catch(() => {});

    return () => {
      mounted = false;
      unlisten?.();
    };
  }, [addFiles]);

  const handlePickFiles = useCallback(async () => {
    if (!isTauriRuntime()) {
      await addFiles([`photo_${queue.length + 1}.png`]);
      return;
    }
    const picked = await open({
      multiple: true,
      filters: [
        {
          name: t.sidebar.imagesFilter,
          extensions: [
            "png",
            "jpg",
            "jpeg",
            "webp",
            "bmp",
            "tif",
            "tiff",
            "heic",
            "heif",
          ],
        },
      ],
    });
    if (!picked) return;
    const paths = Array.isArray(picked) ? picked : [picked];
    await addFiles(paths);
  }, [addFiles, queue.length, t.sidebar.imagesFilter]);

  const handlePickFolder = useCallback(async () => {
    if (!isTauriRuntime()) {
      await addFiles([
        `folder_img_${queue.length + 1}.jpg`,
        `folder_img_${queue.length + 2}.png`,
      ]);
      return;
    }
    const picked = await open({
      directory: true,
      multiple: true,
    });
    if (!picked) return;
    const paths = Array.isArray(picked) ? picked : [picked];
    await addFiles(paths);
  }, [addFiles, queue.length]);

  useEffect(() => {
    const onMenuAction = (e: Event) => {
      const action = (e as CustomEvent<string>).detail;
      if (action === "open-files") void handlePickFiles();
      else if (action === "open-folder") void handlePickFolder();
    };
    window.addEventListener("upscaler:menu-action", onMenuAction);
    return () => window.removeEventListener("upscaler:menu-action", onMenuAction);
  }, [handlePickFiles, handlePickFolder]);

  // HTML5 drag & drop fallback (browser dev preview)
  const handleHtmlDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleHtmlDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
  };

  const handleHtmlDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (isTauriRuntime()) return;
    const files = Array.from(e.dataTransfer.files);
    if (files.length > 0) {
      void addFiles(files.map((f) => f.name));
    }
  };

  return (
    <aside
      onDragOver={handleHtmlDragOver}
      onDragLeave={handleHtmlDragLeave}
      onDrop={handleHtmlDrop}
      className="w-72 border-r border-zinc-800/90 bg-zinc-900/60 flex flex-col min-h-0 shrink-0"
    >
      {/* Header */}
      <div className="h-11 px-3 border-b border-zinc-800/80 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold tracking-wide text-zinc-200 uppercase">
            {t.sidebar.title}
          </span>
          <span className="px-1.5 py-0.5 rounded-full text-[10px] font-mono bg-zinc-800 text-zinc-300">
            {queue.length}
          </span>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => void handlePickFiles()}
            className="p-1.5 rounded-md text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 transition-colors"
            title={t.sidebar.addFiles}
          >
            <Plus className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => void handlePickFolder()}
            className="p-1.5 rounded-md text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 transition-colors"
            title={t.sidebar.addFolder}
          >
            <FolderOpen className="w-3.5 h-3.5" />
          </button>
          {queue.length > 0 && (
            <button
              type="button"
              onClick={() => void clearAllQueue()}
              className="p-1.5 rounded-md text-zinc-400 hover:text-red-400 hover:bg-red-500/10 transition-colors"
              title={t.sidebar.clearQueue}
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Drop Zone */}
      <div className="p-2.5 shrink-0">
        <button
          type="button"
          onClick={() => void handlePickFiles()}
          className={`w-full rounded-xl border border-dashed p-3 text-center transition-all flex flex-col items-center gap-1.5 ${
            isDragOver
              ? "border-indigo-400 bg-indigo-500/15 text-indigo-200 scale-[0.99]"
              : "border-zinc-700/80 bg-zinc-950/50 hover:border-zinc-600 hover:bg-zinc-900/70 text-zinc-400"
          }`}
        >
          <Upload
            className={`w-4 h-4 ${isDragOver ? "text-indigo-300" : "text-zinc-500"}`}
          />
          <span className="text-[11px] font-medium text-zinc-300">
            {isDragOver ? t.sidebar.dropActive : t.sidebar.dropIdle}
          </span>
          <span className="text-[10px] text-zinc-500">
            {t.sidebar.dropFormats}
          </span>
        </button>
      </div>

      {/* Scrollable Queue List */}
      <div className="flex-1 overflow-y-auto px-2.5 pb-3 space-y-1.5 min-h-0">
        {queue.length === 0 ? (
          <div className="py-10 text-center text-[11px] text-zinc-500">
            {t.sidebar.empty}
          </div>
        ) : (
          queue.map((item) => {
            const isSelected = item.id === selectedItemId;
            const badge = formatStageLabel(item.status, language);
            const isWorking = Boolean(badge.spinning);
            const pct = Math.max(0, Math.min(100, Math.round(item.progress * 100)));

            return (
              <div
                key={item.id}
                role="button"
                tabIndex={0}
                onClick={() => setSelectedItemId(item.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    setSelectedItemId(item.id);
                  }
                }}
                className={`group relative rounded-lg p-2 border transition-all cursor-pointer ${
                  isSelected
                    ? "bg-indigo-600/15 border-indigo-500/60 shadow-sm"
                    : "bg-zinc-900/70 border-zinc-800/80 hover:border-zinc-700 hover:bg-zinc-800/60"
                }`}
              >
                <div className="flex items-start gap-2.5">
                  <QueueThumb item={item} />

                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-1">
                      <span
                        className="text-xs font-medium text-zinc-100 truncate"
                        title={item.path}
                      >
                        {item.filename}
                      </span>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void removeItem(item.id);
                        }}
                        className="opacity-0 group-hover:opacity-100 p-0.5 rounded text-zinc-400 hover:text-red-400 hover:bg-red-500/10 transition-all shrink-0"
                        title={t.sidebar.removeFromQueue}
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>

                    {/* Resolution badge */}
                    <div className="text-[10px] font-mono text-zinc-400 mt-0.5 tabular-nums">
                      {item.srcWidth}×{item.srcHeight} →{" "}
                      <span className="text-indigo-300">
                        {item.dstWidth}×{item.dstHeight}
                      </span>
                    </div>

                    {/* Status & elapsed */}
                    <div className="flex items-center justify-between gap-1.5 mt-1.5">
                      <span
                        className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-medium ${badge.tone}`}
                      >
                        {badge.spinning && (
                          <Loader2 className="w-2.5 h-2.5 animate-spin" />
                        )}
                        {item.status.kind === "completed" && (
                          <CheckCircle2 className="w-2.5 h-2.5" />
                        )}
                        {item.status.kind === "failed" && (
                          <AlertCircle className="w-2.5 h-2.5" />
                        )}
                        {badge.text}
                      </span>

                      {item.elapsedMs > 0 && (
                        <span className="text-[10px] font-mono text-zinc-500 tabular-nums">
                          {formatElapsed(item.elapsedMs, language)}
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                {/* Progress bar */}
                {(isWorking || (item.progress > 0 && item.progress < 1)) && (
                  <div className="mt-2 h-1 w-full rounded-full bg-zinc-800 overflow-hidden">
                    <div
                      className="h-full bg-indigo-500 transition-all duration-150"
                      style={{ width: `${Math.max(4, pct)}%` }}
                    />
                  </div>
                )}

                {item.error && (
                  <p className="mt-1.5 text-[10px] text-red-400 truncate" title={item.error}>
                    {item.error}
                  </p>
                )}
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
};
