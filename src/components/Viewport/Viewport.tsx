import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Crop,
  Eye,
  ImagePlus,
  Loader2,
  Maximize2,
  MoveHorizontal,
  Sparkles,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { open } from "@tauri-apps/plugin-dialog";
import { isTauriRuntime } from "../../lib/ipc";
import { useAppStore } from "../../stores/useAppStore";
import { TRANSLATIONS } from "../../i18n/translations";
import type { DecodedPreviewFrame, RoiRect } from "../../types/pipeline";

function frameToOffscreenCanvas(
  frame: DecodedPreviewFrame | null,
): HTMLCanvasElement | null {
  if (!frame || frame.width <= 0 || frame.height <= 0) return null;
  const expected = frame.width * frame.height * 4;
  if (frame.rgba.byteLength < expected) return null;
  const canvas = document.createElement("canvas");
  canvas.width = frame.width;
  canvas.height = frame.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  // Zero-copy view over the fetched buffer (previously a second full-size copy was allocated).
  const view = frame.rgba.subarray(0, expected) as Uint8ClampedArray<ArrayBuffer>;
  ctx.putImageData(new ImageData(view, frame.width, frame.height), 0, 0);
  return canvas;
}

const checkerCache = new Map<number, HTMLCanvasElement>();

function createCheckerPattern(
  ctx: CanvasRenderingContext2D,
  cellSize: number,
): CanvasPattern | null {
  let tile = checkerCache.get(cellSize);
  if (!tile) {
    tile = document.createElement("canvas");
    tile.width = cellSize * 2;
    tile.height = cellSize * 2;
    const tctx = tile.getContext("2d");
    if (!tctx) return null;
    tctx.fillStyle = "#18181b";
    tctx.fillRect(0, 0, tile.width, tile.height);
    tctx.fillStyle = "#27272a";
    tctx.fillRect(0, 0, cellSize, cellSize);
    tctx.fillRect(cellSize, cellSize, cellSize, cellSize);
    checkerCache.set(cellSize, tile);
  }
  return ctx.createPattern(tile, "repeat");
}

export const Viewport: React.FC = () => {
  const queue = useAppStore((s) => s.queue);
  const selectedItemId = useAppStore((s) => s.selectedItemId);
  const config = useAppStore((s) => s.config);
  const hardware = useAppStore((s) => s.hardware);
  const previewOrig = useAppStore((s) => s.previewOrig);
  const previewOut = useAppStore((s) => s.previewOut);
  const previewLoading = useAppStore((s) => s.previewLoading);
  const previewProgress = useAppStore((s) => s.previewProgress);
  const previewElapsedMs = useAppStore((s) => s.previewElapsedMs);
  const previewIsRoi = useAppStore((s) => s.previewIsRoi);
  const previewError = useAppStore((s) => s.previewError);
  const requestPreview = useAppStore((s) => s.requestPreview);
  const cancelActivePreview = useAppStore((s) => s.cancelActivePreview);
  const addFiles = useAppStore((s) => s.addFiles);
  const language = useAppStore((s) => s.language);
  const t = TRANSLATIONS[language];

  const selectedItem = useMemo(
    () => queue.find((i) => i.id === selectedItemId) ?? null,
    [queue, selectedItemId],
  );

  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Split slider normalized position [0..1] across container width
  const [splitPos, setSplitPos] = useState(0.5);
  const [draggingSplit, setDraggingSplit] = useState(false);

  // Hold Space to view full "До" (Before)
  const [spaceHeld, setSpaceHeld] = useState(false);

  // Zoom (1.0 = 100% honest 1:1 physical Retina pixel) & Pan (in physical canvas pixels)
  const [zoom, setZoom] = useState<number>(1.0);
  const [zoomMode, setZoomMode] = useState<"fit" | "custom">("fit");
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const panStartRef = useRef<{
    clientX: number;
    clientY: number;
    panX: number;
    panY: number;
  } | null>(null);

  const [containerSize, setContainerSize] = useState<{ w: number; h: number }>({
    w: 800,
    h: 600,
  });

  // Build offscreen canvases whenever decoded frames change
  const origCanvas = useMemo(
    () => frameToOffscreenCanvas(previewOrig),
    [previewOrig],
  );
  const outCanvas = useMemo(
    () => frameToOffscreenCanvas(previewOut),
    [previewOut],
  );

  const activeWidth = previewOut?.width ?? previewOrig?.width ?? 0;
  const activeHeight = previewOut?.height ?? previewOrig?.height ?? 0;
  const hasAlpha = Boolean(previewOut?.hasAlpha || previewOrig?.hasAlpha);

  // A new ROI (or leaving ROI mode) changes the displayed frame size: recentre so it is never off-screen.
  useEffect(() => {
    setPan({ x: 0, y: 0 });
    setZoomMode("fit");
  }, [previewIsRoi, activeWidth, activeHeight]);

  // Track container resize
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        setContainerSize({
          w: Math.max(1, Math.floor(width)),
          h: Math.max(1, Math.floor(height)),
        });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const computeFitZoom = useCallback((): number => {
    if (activeWidth <= 0 || activeHeight <= 0) return 1.0;
    const dpr = window.devicePixelRatio || 1;
    const availW = containerSize.w * dpr * 0.92;
    const availH = containerSize.h * dpr * 0.88;
    const fit = Math.min(availW / activeWidth, availH / activeHeight);
    return Math.max(0.05, Math.min(8, fit));
  }, [activeWidth, activeHeight, containerSize.w, containerSize.h]);

  // Keep fit zoom synced when in fit mode or when a new image loads
  useEffect(() => {
    if (zoomMode === "fit" && activeWidth > 0 && activeHeight > 0) {
      setZoom(computeFitZoom());
      setPan({ x: 0, y: 0 });
    }
  }, [zoomMode, activeWidth, activeHeight, computeFitZoom]);

  // Reset to fit when switching selected item
  useEffect(() => {
    setZoomMode("fit");
    setPan({ x: 0, y: 0 });
  }, [selectedItemId]);

  // Spacebar hold listener (ignores inputs/textareas)
  useEffect(() => {
    const isTypingTarget = (target: EventTarget | null) => {
      if (!(target instanceof HTMLElement)) return false;
      const tag = target.tagName;
      return tag === "INPUT" || tag === "TEXTAREA" || target.isContentEditable;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === "Space" && !isTypingTarget(e.target)) {
        e.preventDefault();
        setSpaceHeld(true);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") {
        setSpaceHeld(false);
      }
    };
    const onBlur = () => setSpaceHeld(false);

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  // Main 2D Canvas render (physical Retina pixel accurate)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const physW = Math.max(1, Math.round(containerSize.w * dpr));
    const physH = Math.max(1, Math.round(containerSize.h * dpr));

    if (canvas.width !== physW || canvas.height !== physH) {
      canvas.width = physW;
      canvas.height = physH;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, physW, physH);

    if (!origCanvas && !outCanvas) return;

    const drawW = activeWidth * zoom;
    const drawH = activeHeight * zoom;
    const drawX = Math.round((physW - drawW) / 2 + pan.x);
    const drawY = Math.round((physH - drawH) / 2 + pan.y);

    // Checkerboard backdrop for transparent images
    if (hasAlpha) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(drawX, drawY, drawW, drawH);
      ctx.clip();
      const pattern = createCheckerPattern(ctx, Math.round(10 * dpr));
      if (pattern) {
        ctx.fillStyle = pattern;
        ctx.fillRect(drawX, drawY, drawW, drawH);
      }
      ctx.restore();
    }

    // Crisp nearest-neighbor when zoomed >= 200% or using Nearest algorithm
    const crisp =
      zoom >= 1.99 ||
      (config.tier === "math" && config.math.algorithm === "nearest");
    ctx.imageSmoothingEnabled = !crisp;
    ctx.imageSmoothingQuality = "high";

    const splitPhysX = Math.round(splitPos * physW);

    if (spaceHeld || !outCanvas) {
      if (origCanvas) {
        ctx.drawImage(origCanvas, drawX, drawY, drawW, drawH);
      }
    } else if (!origCanvas) {
      ctx.drawImage(outCanvas, drawX, drawY, drawW, drawH);
    } else {
      // Left side: Before (origCanvas)
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, splitPhysX, physH);
      ctx.clip();
      ctx.drawImage(origCanvas, drawX, drawY, drawW, drawH);
      ctx.restore();

      // Right side: After (outCanvas)
      ctx.save();
      ctx.beginPath();
      ctx.rect(splitPhysX, 0, physW - splitPhysX, physH);
      ctx.clip();
      ctx.drawImage(outCanvas, drawX, drawY, drawW, drawH);
      ctx.restore();
    }

    // Subtle border around image bounds
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = Math.max(1, dpr);
    ctx.strokeRect(drawX + 0.5, drawY + 0.5, drawW, drawH);
  }, [
    origCanvas,
    outCanvas,
    activeWidth,
    activeHeight,
    hasAlpha,
    zoom,
    pan,
    splitPos,
    spaceHeld,
    containerSize.w,
    containerSize.h,
    config.tier,
    config.math.algorithm,
  ]);

  // Wheel & Mac Trackpad pinch-to-zoom (ctrlKey === true on macOS trackpad pinch)
  const handleWheel = useCallback(
    (e: React.WheelEvent<HTMLDivElement>) => {
      if (!selectedItem) return;
      e.preventDefault();
      const rect = e.currentTarget.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const cursorPhysX = (e.clientX - rect.left) * dpr;
      const cursorPhysY = (e.clientY - rect.top) * dpr;
      const centerPhysX = (rect.width * dpr) / 2;
      const centerPhysY = (rect.height * dpr) / 2;

      const sensitivity = e.ctrlKey ? 0.012 : 0.0018;
      const factor = Math.exp(-e.deltaY * sensitivity);
      const nextZoom = Math.max(0.05, Math.min(16, zoom * factor));
      const ratio = nextZoom / zoom;

      const relX = cursorPhysX - centerPhysX - pan.x;
      const relY = cursorPhysY - centerPhysY - pan.y;

      setZoomMode("custom");
      setZoom(nextZoom);
      setPan({
        x: pan.x - relX * (ratio - 1),
        y: pan.y - relY * (ratio - 1),
      });
    },
    [selectedItem, zoom, pan],
  );

  // Split slider dragging
  useEffect(() => {
    if (!draggingSplit) return;
    const onMove = (e: PointerEvent) => {
      const rect = containerRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0) return;
      const next = (e.clientX - rect.left) / rect.width;
      setSplitPos(Math.max(0.02, Math.min(0.98, next)));
    };
    const onUp = () => setDraggingSplit(false);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [draggingSplit]);

  // Click-drag panning
  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (draggingSplit || !selectedItem) return;
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsPanning(true);
    panStartRef.current = {
      clientX: e.clientX,
      clientY: e.clientY,
      panX: pan.x,
      panY: pan.y,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isPanning || !panStartRef.current) return;
    const dpr = window.devicePixelRatio || 1;
    const dx = (e.clientX - panStartRef.current.clientX) * dpr;
    const dy = (e.clientY - panStartRef.current.clientY) * dpr;
    setPan({
      x: panStartRef.current.panX + dx,
      y: panStartRef.current.panY + dy,
    });
  };

  const handlePointerUp = () => {
    setIsPanning(false);
    panStartRef.current = null;
  };

  // Compute visible viewport ROI in source image coordinates (for AI/Diffusion fast test)
  const handleRoiPreview = useCallback(() => {
    if (!selectedItem || activeWidth <= 0 || activeHeight <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    const physW = containerSize.w * dpr;
    const physH = containerSize.h * dpr;
    const drawW = activeWidth * zoom;
    const drawH = activeHeight * zoom;
    const drawX = (physW - drawW) / 2 + pan.x;
    const drawY = (physH - drawH) / 2 + pan.y;

    // Visible region in active frame coordinates (clamped so it can never invert)
    const visLeft = Math.max(0, -drawX / zoom);
    const visTop = Math.max(0, -drawY / zoom);
    const visRight = Math.max(visLeft, Math.min(activeWidth, (physW - drawX) / zoom));
    const visBottom = Math.max(visTop, Math.min(activeHeight, (physH - drawY) / zoom));

    const centerNormX = (visLeft + visRight) / 2 / activeWidth;
    const centerNormY = (visTop + visBottom) / 2 / activeHeight;

    // The active frame spans either the whole source or (when viewing an ROI) just that sub-rectangle.
    const base: RoiRect =
      previewIsRoi && previewOut
        ? previewOut.roi
        : { x: 0, y: 0, width: selectedItem.srcWidth, height: selectedItem.srcHeight };
    const srcW = selectedItem.srcWidth;
    const srcH = selectedItem.srcHeight;
    const visSrcW = Math.round(((visRight - visLeft) / activeWidth) * base.width);
    const visSrcH = Math.round(((visBottom - visTop) / activeHeight) * base.height);

    // Square-ish ROI (<=512 source px) centred on what the user is inspecting
    const roiW = Math.max(64, Math.min(srcW, Math.min(512, visSrcW > 0 ? visSrcW : 512)));
    const roiH = Math.max(64, Math.min(srcH, Math.min(512, visSrcH > 0 ? visSrcH : 512)));
    const centerSrcX = base.x + centerNormX * base.width;
    const centerSrcY = base.y + centerNormY * base.height;
    const roiX = Math.max(0, Math.min(srcW - roiW, Math.round(centerSrcX - roiW / 2)));
    const roiY = Math.max(0, Math.min(srcH - roiH, Math.round(centerSrcY - roiH / 2)));

    const roi: RoiRect = { x: roiX, y: roiY, width: roiW, height: roiH };
    void requestPreview(roi);
  }, [
    selectedItem,
    activeWidth,
    activeHeight,
    containerSize.w,
    containerSize.h,
    zoom,
    pan.x,
    pan.y,
    previewIsRoi,
    previewOut,
    requestPreview,
  ]);

  const handleOpenPicker = async () => {
    if (!isTauriRuntime()) {
      await addFiles(["sample_photo.png"]);
      return;
    }
    const picked = await open({
      multiple: true,
      filters: [
        {
          name: t.viewport.imagesFilter,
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
  };

  const setPresetZoom = useCallback(
    (value: number | "fit") => {
      if (value === "fit") {
        setZoomMode("fit");
        setZoom(computeFitZoom());
        setPan({ x: 0, y: 0 });
      } else {
        setZoomMode("custom");
        setZoom(value);
        setPan({ x: 0, y: 0 });
      }
    },
    [computeFitZoom],
  );

  useEffect(() => {
    const onMenuAction = (e: Event) => {
      const action = (e as CustomEvent<string>).detail;
      if (action === "zoom-fit") setPresetZoom("fit");
      else if (action === "zoom-100") setPresetZoom(1.0);
      else if (action === "zoom-200") setPresetZoom(2.0);
    };
    window.addEventListener("upscaler:menu-action", onMenuAction);
    return () => window.removeEventListener("upscaler:menu-action", onMenuAction);
  }, [setPresetZoom]);

  const [liveElapsedMs, setLiveElapsedMs] = useState(0);
  useEffect(() => {
    if (!previewLoading) {
      setLiveElapsedMs(0);
      return;
    }
    const started = performance.now();
    const timer = window.setInterval(() => {
      setLiveElapsedMs(Math.round(performance.now() - started));
    }, 250);
    return () => window.clearInterval(timer);
  }, [previewLoading]);

  const formatDurationShort = (ms: number): string => {
    const sec = ms / 1000;
    if (sec < 60) return `${sec.toFixed(1)} ${t.units.s}`;
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    return `${m}${t.units.m} ${s}${t.units.s}`;
  };

  const previewBackend = useAppStore((s) => s.previewBackend);
  const backendTag = previewBackend ?? hardware?.gpuBackend ?? "GPU";

  const isAiOrDiffusion =
    config.tier === "aiOnnx" || config.tier === "diffusion";

  const zoomPercent = Math.round(zoom * 100);

  return (
    <main className="flex-1 relative flex flex-col bg-zinc-950 min-w-0 overflow-hidden">
      {/* Top Overlay Toolbar */}
      <div className="h-11 px-3 border-b border-zinc-800/80 bg-zinc-900/60 backdrop-blur-md flex items-center justify-between gap-2 z-20 shrink-0">
        {/* Zoom Controls */}
        <div className="flex items-center gap-1 bg-zinc-950/80 border border-zinc-800 rounded-lg p-0.5">
          <button
            type="button"
            onClick={() => setPresetZoom("fit")}
            className={`px-2 py-1 rounded-md text-xs font-medium transition-colors flex items-center gap-1 ${
              zoomMode === "fit"
                ? "bg-indigo-600 text-white"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800"
            }`}
            title={t.viewport.zoomFitTitle}
          >
            <Maximize2 className="w-3.5 h-3.5" />
            {t.viewport.zoomFit}
          </button>
          <button
            type="button"
            onClick={() => setPresetZoom(0.5)}
            className={`px-2 py-1 rounded-md text-xs font-medium transition-colors ${
              zoomMode === "custom" && Math.abs(zoom - 0.5) < 0.02
                ? "bg-indigo-600 text-white"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800"
            }`}
          >
            50%
          </button>
          <button
            type="button"
            onClick={() => setPresetZoom(1.0)}
            className={`px-2 py-1 rounded-md text-xs font-medium transition-colors ${
              zoomMode === "custom" && Math.abs(zoom - 1.0) < 0.02
                ? "bg-indigo-600 text-white"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800"
            }`}
            title={t.viewport.zoom100Title}
          >
            {t.viewport.zoom100}
          </button>
          <button
            type="button"
            onClick={() => setPresetZoom(2.0)}
            className={`px-2 py-1 rounded-md text-xs font-medium transition-colors ${
              zoomMode === "custom" && Math.abs(zoom - 2.0) < 0.02
                ? "bg-indigo-600 text-white"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800"
            }`}
          >
            200%
          </button>
          <div className="w-px h-4 bg-zinc-800 mx-0.5" />
          <button
            type="button"
            onClick={() => setPresetZoom(Math.max(0.1, zoom / 1.25))}
            className="p-1 text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 rounded"
            title={t.viewport.zoomOut}
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="text-[11px] font-mono text-zinc-300 w-10 text-center tabular-nums">
            {zoomPercent}%
          </span>
          <button
            type="button"
            onClick={() => setPresetZoom(Math.min(16, zoom * 1.25))}
            className="p-1 text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 rounded"
            title={t.viewport.zoomIn}
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* AI / Diffusion ROI Action Buttons */}
        {selectedItem && isAiOrDiffusion && (
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={previewLoading}
              onClick={handleRoiPreview}
              className="px-2.5 py-1 rounded-md text-xs font-medium bg-indigo-600/20 text-indigo-300 border border-indigo-500/40 hover:bg-indigo-600/30 disabled:opacity-50 transition-colors flex items-center gap-1.5"
              title={t.viewport.roiTitle}
            >
              <Crop className="w-3.5 h-3.5" />
              {t.viewport.roiButton}
            </button>
            <button
              type="button"
              disabled={previewLoading}
              onClick={() => void requestPreview(null)}
              className="px-2.5 py-1 rounded-md text-xs font-medium bg-zinc-800 text-zinc-200 border border-zinc-700 hover:bg-zinc-700 disabled:opacity-50 transition-colors flex items-center gap-1.5"
            >
              <Sparkles className="w-3.5 h-3.5 text-amber-400" />
              {t.viewport.fullPhotoButton}
            </button>
          </div>
        )}

        {/* Render Time & Hardware Badge */}
        <div className="flex items-center gap-2">
          {previewIsRoi && (
            <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-amber-500/15 text-amber-300 border border-amber-500/30">
              ROI {activeWidth}×{activeHeight}
            </span>
          )}
          {previewElapsedMs !== null && selectedItem && (
            <span className="px-2.5 py-0.5 rounded-full text-[11px] font-mono bg-zinc-800/90 text-emerald-300 border border-zinc-700/80">
              {previewElapsedMs} ms • {backendTag}
            </span>
          )}
        </div>
      </div>

      {/* Interactive Canvas Surface */}
      <div
        ref={containerRef}
        onWheel={handleWheel}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        className={`flex-1 relative overflow-hidden select-none ${
          selectedItem
            ? isPanning
              ? "cursor-grabbing"
              : "cursor-grab"
            : "cursor-default"
        }`}
        style={{
          backgroundImage:
            "radial-gradient(circle at 1px 1px, rgba(255,255,255,0.035) 1px, transparent 0)",
          backgroundSize: "20px 20px",
        }}
      >
        <canvas ref={canvasRef} className="w-full h-full block" />

        {/* Empty State */}
        {!selectedItem && (
          <div className="absolute inset-0 flex flex-col items-center justify-center p-8 text-center">
            <div className="w-16 h-16 rounded-2xl bg-zinc-900 border border-zinc-800 flex items-center justify-center mb-4 shadow-lg">
              <ImagePlus className="w-8 h-8 text-indigo-400" />
            </div>
            <h2 className="text-base font-semibold text-zinc-100 mb-1">
              {t.viewport.emptyTitle}
            </h2>
            <p className="text-xs text-zinc-400 max-w-sm mb-5">
              {t.viewport.emptySubtitle}
            </p>
            <button
              type="button"
              onClick={() => void handleOpenPicker()}
              className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium transition-colors shadow-sm"
            >
              {t.viewport.selectFiles}
            </button>
          </div>
        )}

        {/* Split-Slider Handle & Labels */}
        {selectedItem && (origCanvas || outCanvas) && !spaceHeld && (
          <>
            <div
              className="absolute top-0 bottom-0 w-0.5 bg-white/80 shadow-[0_0_12px_rgba(0,0,0,0.8)] pointer-events-none z-10"
              style={{ left: `${splitPos * 100}%` }}
            />
            <button
              type="button"
              aria-label={t.viewport.splitAria}
              onPointerDown={(e) => {
                e.stopPropagation();
                setDraggingSplit(true);
              }}
              className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-9 h-9 rounded-full bg-zinc-900/90 border border-white/60 text-white shadow-xl flex items-center justify-center cursor-ew-resize hover:bg-indigo-600 hover:border-indigo-300 transition-colors z-20"
              style={{ left: `${splitPos * 100}%` }}
            >
              <MoveHorizontal className="w-4 h-4" />
            </button>

            <div className="absolute top-3 left-3 px-2.5 py-1 rounded-md bg-zinc-950/75 backdrop-blur-sm border border-zinc-800/80 text-[11px] font-medium text-zinc-200 pointer-events-none z-10">
              {t.viewport.before} • {previewOrig?.width ?? selectedItem.srcWidth}×{previewOrig?.height ?? selectedItem.srcHeight}
            </div>
            <div className="absolute top-3 right-3 px-2.5 py-1 rounded-md bg-zinc-950/75 backdrop-blur-sm border border-indigo-500/40 text-[11px] font-medium text-indigo-200 pointer-events-none z-10">
              {t.viewport.after} • {previewOut?.width ?? selectedItem.dstWidth}×{previewOut?.height ?? selectedItem.dstHeight}
            </div>
          </>
        )}

        {/* Spacebar Hold Indicator */}
        {selectedItem && spaceHeld && (
          <div className="absolute top-3 left-1/2 -translate-x-1/2 px-3 py-1 rounded-full bg-amber-500/90 text-zinc-950 text-xs font-semibold flex items-center gap-1.5 shadow-lg z-20 pointer-events-none">
            <Eye className="w-3.5 h-3.5" />
            {t.viewport.spaceHeld}
          </div>
        )}

        {/* Spacebar Hint at bottom */}
        {selectedItem && !spaceHeld && (
          <div className="absolute bottom-3 left-3 px-2.5 py-1 rounded-md bg-zinc-950/65 backdrop-blur-sm border border-zinc-800/70 text-[11px] text-zinc-400 pointer-events-none z-10">
            {t.viewport.hintBeforeSpace}{" "}
            <kbd className="px-1 py-0.5 rounded bg-zinc-800 text-zinc-200 font-mono text-[10px]">
              Space
            </kbd>{" "}
            {t.viewport.hintAfterSpace}
          </div>
        )}

        {/* Loading Overlay with Progress Bar, Percentage & Live ETA */}
        {previewLoading && (() => {
          const pct = Math.min(
            100,
            Math.max(0, Math.round((previewProgress?.progress ?? 0) * 100)),
          );
          const elapsed = Math.max(
            liveElapsedMs,
            previewProgress?.elapsedMs ?? 0,
          );
          const etaMs = previewProgress?.etaMs ?? null;
          const stageMsg = previewProgress?.message || t.viewport.previewFallbackMsg;
          return (
            <div className="absolute bottom-3 right-3 px-3.5 py-2.5 rounded-xl bg-zinc-900/95 backdrop-blur-md border border-zinc-700/90 text-xs text-zinc-200 shadow-2xl z-20 min-w-[230px] space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-indigo-400 shrink-0" />
                  <span className="truncate text-[11px] font-medium text-zinc-100">
                    {stageMsg}
                  </span>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  <span className="font-mono text-[11px] font-semibold text-indigo-300 tabular-nums">
                    {pct}%
                  </span>
                  <button
                    type="button"
                    onClick={() => void cancelActivePreview()}
                    className="px-1.5 py-0.5 rounded bg-red-500/20 hover:bg-red-500/35 border border-red-500/40 text-red-200 text-[10px] font-medium flex items-center gap-0.5 transition-colors"
                    title={t.viewport.cancelTitle}
                  >
                    <X className="w-3 h-3" />
                    {t.viewport.cancel}
                  </button>
                </div>
              </div>

              <div className="w-full h-1.5 bg-zinc-800 rounded-full overflow-hidden">
                <div
                  className="h-full bg-indigo-500 rounded-full transition-all duration-200 ease-out"
                  style={{ width: `${Math.max(pct, 4)}%` }}
                />
              </div>

              <div className="flex items-center justify-between text-[10px] font-mono text-zinc-400 tabular-nums">
                <span>{t.viewport.elapsed(formatDurationShort(elapsed))}</span>
                <span>
                  {etaMs !== null && etaMs > 0
                    ? t.viewport.etaRemaining(formatDurationShort(etaMs))
                    : t.viewport.etaEstimating}
                </span>
              </div>
            </div>
          );
        })()}

        {/* Preview Error Banner */}
        {previewError && (
          <div className="absolute bottom-12 left-1/2 -translate-x-1/2 max-w-md px-3 py-2 rounded-lg bg-red-950/90 border border-red-500/40 text-xs text-red-200 shadow-lg z-20">
            {previewError}
          </div>
        )}
      </div>
    </main>
  );
};
