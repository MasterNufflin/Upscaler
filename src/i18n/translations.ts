import type { ModelDescriptor, Preset, ProgressStage } from "../types/pipeline";

export type Language = "en" | "ru";

const LANG_STORAGE_KEY = "upscaler.lang.v1";

export function loadInitialLanguage(): Language {
  if (typeof window !== "undefined") {
    try {
      const saved = window.localStorage.getItem(LANG_STORAGE_KEY);
      if (saved === "en" || saved === "ru") return saved;
    } catch {
      // ignore storage errors
    }
    if (typeof navigator !== "undefined") {
      return navigator.language.toLowerCase().startsWith("ru") ? "ru" : "en";
    }
  }
  return "en";
}

export function saveLanguage(lang: Language): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(LANG_STORAGE_KEY, lang);
  } catch {
    // ignore storage errors
  }
}

export const TRANSLATIONS = {
  en: {
    units: {
      mb: "MB",
      gb: "GB",
      ms: "ms",
      s: "s",
      m: "m",
      px: "px",
    },
    app: {
      closeToastAria: "Close notification",
    },
    store: {
      customPresetDefaultDesc: "Custom preset",
      presetSaved: (name: string) => `Preset "${name}" saved`,
      processingDefault: "Processing…",
      processingFailed: "Processing failed",
      refreshModelsFailed: (err: string) => `Failed to refresh models: ${err}`,
      addFilesFailed: (err: string) => `Failed to add files: ${err}`,
      preparing: "Preparing…",
      processingCancelled: "Processing cancelled",
      cancellingProcessing: "Cancelling processing…",
      modelInstalled: "Model installed",
      downloadCancelled: "Download cancelled",
      downloadError: (msg: string) => `Model download failed: ${msg}`,
      modelDeleted: "Model removed",
      deleteModelFailed: (err: string) => `Failed to remove model: ${err}`,
      cancelJobFailed: (err: string) => `Failed to cancel job: ${err}`,
    },
    sidebar: {
      title: "Queue",
      addFiles: "Add files",
      addFolder: "Add folder",
      clearQueue: "Clear queue",
      dropActive: "Drop files or folders",
      dropIdle: "Drag photos / folder here",
      dropFormats: "PNG, JPG, WebP, TIFF, HEIC",
      empty: "Queue is empty. Add one or more files for batch processing.",
      removeFromQueue: "Remove from queue",
      imagesFilter: "Images",
      stage: {
        queued: "Queued",
        decoding: "Decoding",
        preDenoise: "Denoise",
        upscaling: "Upscaling",
        tiling: (cur: number, total: number) => `Tile ${cur}/${total}`,
        postProcess: "Post-process",
        encoding: "Saving",
        completed: "Done",
        failed: "Failed",
        cancelled: "Cancelled",
      },
    },
    viewport: {
      zoomFitTitle: "Fit to window",
      zoomFit: "Fit",
      zoom100Title: "True 1:1 physical Retina pixels (devicePixelRatio)",
      zoom100: "100% (1:1 Retina)",
      zoomOut: "Zoom out",
      zoomIn: "Zoom in",
      roiTitle: "Quickly preview only the visible fragment",
      roiButton: "Quick ROI preview",
      fullPhotoButton: "Process full photo",
      emptyTitle: "Drop images or a folder",
      emptySubtitle:
        "Supports PNG, JPEG, WebP, TIFF, BMP and HEIC (macOS). Compare Before / After in real time with true 1:1 Retina zoom.",
      selectFiles: "Select files",
      splitAria: "Drag Before / After divider",
      before: "Before",
      after: "After",
      spaceHeld: "Original (Before) — release Space",
      hintBeforeSpace: "Hold",
      hintAfterSpace: "to view Before • Scroll / Pinch to zoom",
      previewFallbackMsg: "Rendering preview…",
      cancelTitle: "Cancel current render",
      cancel: "Cancel",
      elapsed: (d: string) => `Elapsed: ${d}`,
      etaRemaining: (d: string) => `~${d} left`,
      etaEstimating: "estimating time…",
      imagesFilter: "Images",
    },
    controls: {
      tabs: {
        math: "Fast",
        aiOnnx: "AI",
        diffusion: "Pro",
        presets: "Presets",
      },
      presets: {
        title: "Built-in & Custom Presets",
        subtitle: "Applies algorithm, denoise & sharpen (keeps current scale)",
        saveCurrent: "Save current settings as preset",
        namePlaceholder: "Preset name…",
        deleteTitle: "Delete preset",
      },
      scale: {
        title: "Scale",
        custom: "Custom",
        widthLabel: "Width (px)",
        heightLabel: "Height (px)",
        lockAspectTitle: "Lock aspect ratio",
      },
      preDenoise: {
        title: "Pre-Upscale Denoise (De-JPEG)",
        off: "Off",
        bilateral: "Bilateral",
        nlm: "GPU NLM",
        strength: "Denoise Strength",
      },
      math: {
        title: "Algorithm (wgpu Metal / DX12)",
        antiRinging: "Anti-Ringing (reduce halos)",
        fsrSharpness: "FSR EASU Sharpness",
        algorithms: {
          lanczos4: { name: "Lanczos4", hint: "Photo standard 8×8 + Anti-Ringing" },
          iterativeLanczos: {
            name: "Iterative Lanczos",
            hint: "≤1.45x cascade without stair-stepping on diagonals",
          },
          fsr1: {
            name: "AMD FSR 1.0 (EASU)",
            hint: "Adaptive directional edge gradient upscaling",
          },
          superXbr: {
            name: "Super-xBR",
            hint: "Crisp text, UI, vector art and clean edges",
          },
          bicubic: { name: "Bicubic", hint: "Soft interpolation for portraits" },
          nearest: { name: "Nearest", hint: "Pixel art & retro without blur" },
        },
      },
      ai: {
        title: "AI Model (ONNX FP16)",
        allModels: "All models",
        bundled: "Bundled",
        installed: "Installed",
        download: "Download",
        tileSize: "Tile Size",
        tileAuto: "Auto (256 px — fastest on Mac)",
        tile256: "256 px (ANE / compiled cache)",
        tile512: "512 px (slower first run)",
      },
      diffusion: {
        title: "Restoration Mode (Pro)",
        modules: "Modules",
        seedVr2Title: "SeedVR2 3B",
        seedVr2Hint: "True-to-life photos & faces",
        zImageTitle: "Z-Image-Turbo",
        zImageHint: "Art & landscapes 4K+",
        notInstalled: "Module not installed",
        download: "Download",
        fidelity: "Restoration Fidelity",
        denoise: "Detail Generation (Denoise)",
        steps: "Diffusion Steps",
        promptLabel: "Prompt (optional)",
        tiledVae: "Tiled VAE Decode (save RAM)",
        colorFix: "Color Correction (Color Fix)",
        colorFixOff: "Off",
      },
      post: {
        title: "Post-Upscale Refinement",
        sharpenLabel: "Contour Sharpening",
        sharpenOff: "Off",
        sharpenCas: "AMD CAS",
        sharpenUsm: "Unsharp",
        sharpenAmount: "Sharpen Amount",
        sharpenRadius: "Radius",
        sharpenThreshold: "Grain Threshold",
        claheLabel: "CLAHE Microcontrast (CIE LAB)",
        claheClip: "Clip Limit",
        claheStrength: "Strength",
      },
    },
    exportBar: {
      quality: "Quality",
      hwTooltipSuffix: "Hardware acceleration",
      ecoTitle:
        "Limits CPU encoding threads for cool, quiet operation (MacBook Air)",
      ecoLabel: "Eco Mode",
      modelsButton: "Models",
      cancel: "Cancel",
      saveCurrent: "Export Current",
      toFolder: "To Folder",
      toZip: "All to ZIP",
      toZipTitle: "Stream the entire queue into a single ZIP archive",
      zipFilterName: "ZIP Archive",
      savedIn: (dur: string) => `Saved in ${dur}`,
      exportCancelled: "Export cancelled",
      exportError: (err: string) => `Export error: ${err}`,
      batchSuccess: (dir: string) => `Done! Exported to folder: ${dir}`,
      batchError: (err: string) => `Batch export error: ${err}`,
      zipSuccess: (path: string) => `ZIP archive created: ${path}`,
      zipError: (err: string) => `ZIP export error: ${err}`,
    },
    modelManager: {
      title: "Model & Module Manager",
      subtitle: "1-click download with HTTP Range resume, SHA-256 verification & RAM budget",
      refreshTitle: "Refresh list",
      closeTitle: "Close",
      ramLimit: (total: string, budget: string) => `${total} GB RAM (budget ${budget} GB)`,
      tierOnnx: "Tier 2 — Classic AI (ONNX FP16)",
      tierDiffusion: "Tier 3 — Deep Diffusion Restoration (Pro)",
      tierRuntime: "Runtime Acceleration Extensions",
      bundled: "Bundled",
      installed: "Installed",
      deleteTitle: "Remove model from disk",
      download: "Download",
      retry: "Retry",
      downloading: "Downloading with HTTP Range resume…",
    },
  },
  ru: {
    units: {
      mb: "МБ",
      gb: "ГБ",
      ms: "мс",
      s: "с",
      m: "м",
      px: "px",
    },
    app: {
      closeToastAria: "Закрыть уведомление",
    },
    store: {
      customPresetDefaultDesc: "Пользовательский пресет",
      presetSaved: (name: string) => `Пресет «${name}» сохранён`,
      processingDefault: "Обработка…",
      processingFailed: "Ошибка обработки",
      refreshModelsFailed: (err: string) => `Не удалось обновить список моделей: ${err}`,
      addFilesFailed: (err: string) => `Ошибка добавления файлов: ${err}`,
      preparing: "Подготовка…",
      processingCancelled: "Обработка отменена",
      cancellingProcessing: "Отмена обработки…",
      modelInstalled: "Модель успешно установлена",
      downloadCancelled: "Загрузка отменена",
      downloadError: (msg: string) => `Ошибка загрузки модели: ${msg}`,
      modelDeleted: "Модель удалена",
      deleteModelFailed: (err: string) => `Не удалось удалить модель: ${err}`,
      cancelJobFailed: (err: string) => `Не удалось отменить задачу: ${err}`,
    },
    sidebar: {
      title: "Очередь",
      addFiles: "Добавить файлы",
      addFolder: "Добавить папку",
      clearQueue: "Очистить очередь",
      dropActive: "Отпустите файлы или папки",
      dropIdle: "Перетащите фото / папку",
      dropFormats: "PNG, JPG, WebP, TIFF, HEIC",
      empty: "Очередь пуста. Добавьте один или несколько файлов для пакетной обработки.",
      removeFromQueue: "Удалить из очереди",
      imagesFilter: "Изображения",
      stage: {
        queued: "В очереди",
        decoding: "Декод",
        preDenoise: "Очистка",
        upscaling: "Апскейл",
        tiling: (cur: number, total: number) => `Тайл ${cur}/${total}`,
        postProcess: "Доводка",
        encoding: "Сохранение",
        completed: "Готово",
        failed: "Ошибка",
        cancelled: "Отменено",
      },
    },
    viewport: {
      zoomFitTitle: "По размеру окна",
      zoomFit: "Fit",
      zoom100Title: "Честные 1:1 физические пиксели Retina (devicePixelRatio)",
      zoom100: "100% (1:1 Retina)",
      zoomOut: "Уменьшить",
      zoomIn: "Увеличить",
      roiTitle: "Быстро просчитать только видимый фрагмент",
      roiButton: "Быстрый тест фрагмента (ROI)",
      fullPhotoButton: "Обработать всё фото",
      emptyTitle: "Перетащите изображения или папку",
      emptySubtitle:
        "Поддерживаются PNG, JPEG, WebP, TIFF, BMP и HEIC (macOS). Сравнивайте «До / После» в реальном времени с честным 1:1 Retina зумом.",
      selectFiles: "Выбрать файлы",
      splitAria: "Перетащить шторку До / После",
      before: "До",
      after: "После",
      spaceHeld: "Оригинал (До) — отпустите Пробел",
      hintBeforeSpace: "Удерживайте",
      hintAfterSpace: "для просмотра «До» • Колесо / Pinch для зума",
      previewFallbackMsg: "Обработка превью…",
      cancelTitle: "Отменить текущий расчёт",
      cancel: "Отменить",
      elapsed: (d: string) => `Прошло: ${d}`,
      etaRemaining: (d: string) => `~${d} осталось`,
      etaEstimating: "оценка времени…",
      imagesFilter: "Изображения",
    },
    controls: {
      tabs: {
        math: "Быстрый",
        aiOnnx: "ИИ",
        diffusion: "Pro",
        presets: "Пресеты",
      },
      presets: {
        title: "Готовые и свои пресеты",
        subtitle: "Применяет алгоритм, очистку и резкость (масштаб сохраняется)",
        saveCurrent: "Сохранить текущие настройки как пресет",
        namePlaceholder: "Название пресета…",
        deleteTitle: "Удалить пресет",
      },
      scale: {
        title: "Масштаб",
        custom: "Свой",
        widthLabel: "Ширина (px)",
        heightLabel: "Высота (px)",
        lockAspectTitle: "Сохранять пропорции",
      },
      preDenoise: {
        title: "Очистка до апскейла (De-JPEG)",
        off: "Выкл",
        bilateral: "Bilateral",
        nlm: "GPU NLM",
        strength: "Сила шумодава",
      },
      math: {
        title: "Алгоритм (wgpu Metal / DX12)",
        antiRinging: "Anti-Ringing (убрать ореолы)",
        fsrSharpness: "FSR EASU чёткость",
        algorithms: {
          lanczos4: { name: "Lanczos4", hint: "Фото-стандарт 8×8 + Anti-Ringing" },
          iterativeLanczos: {
            name: "Iterative Lanczos",
            hint: "Каскад ≤1.45x без лесенок на диагоналях",
          },
          fsr1: {
            name: "AMD FSR 1.0 (EASU)",
            hint: "Адаптивный градиент вдоль краёв",
          },
          superXbr: {
            name: "Super-xBR",
            hint: "Текст, UI, вектор и чёткие линии",
          },
          bicubic: { name: "Bicubic", hint: "Мягкая интерполяция для портретов" },
          nearest: { name: "Nearest", hint: "Пиксель-арт и ретро без размытия" },
        },
      },
      ai: {
        title: "ИИ-Модель (ONNX FP16)",
        allModels: "Все модели",
        bundled: "В комплекте",
        installed: "Установлена",
        download: "Скачать",
        tileSize: "Размер тайла",
        tileAuto: "Авто (256 px — быстрее всего на Mac)",
        tile256: "256 px (ANE / кэш компиляции)",
        tile512: "512 px (медленный первый запуск)",
      },
      diffusion: {
        title: "Режим реставрации (Pro)",
        modules: "Модули",
        seedVr2Title: "SeedVR2 3B",
        seedVr2Hint: "Честное фото и лица",
        zImageTitle: "Z-Image-Turbo",
        zImageHint: "Арт, пейзажи 4K+",
        notInstalled: "Модуль не установлен",
        download: "Скачать",
        fidelity: "Сила восстановления (Fidelity)",
        denoise: "Дорисовка деталей (Denoise)",
        steps: "Шаги диффузии (Steps)",
        promptLabel: "Промпт (опционально)",
        tiledVae: "Tiled VAE Decode (экономия RAM)",
        colorFix: "Цветокоррекция (Color Fix)",
        colorFixOff: "Выкл",
      },
      post: {
        title: "Доводка после апскейла",
        sharpenLabel: "Контурная резкость",
        sharpenOff: "Выкл",
        sharpenCas: "AMD CAS",
        sharpenUsm: "Unsharp",
        sharpenAmount: "Сила резкости (Amount)",
        sharpenRadius: "Радиус (Radius)",
        sharpenThreshold: "Порог зерна (Threshold)",
        claheLabel: "Микроконтраст CLAHE (CIE LAB)",
        claheClip: "Лимит отсечения (Clip Limit)",
        claheStrength: "Интенсивность",
      },
    },
    exportBar: {
      quality: "Качество",
      hwTooltipSuffix: "Аппаратное ускорение",
      ecoTitle:
        "Ограничивает потоки CPU при кодировании для тихой работы без перегрева (MacBook Air)",
      ecoLabel: "Eco-режим",
      modelsButton: "Менеджер моделей",
      cancel: "Отменить",
      saveCurrent: "Сохранить текущее",
      toFolder: "В папку",
      toZip: "Все в ZIP",
      toZipTitle: "Потоковый экспорт всей очереди в единый ZIP-архив",
      zipFilterName: "ZIP Архив",
      savedIn: (dur: string) => `Сохранено за ${dur}`,
      exportCancelled: "Экспорт отменён",
      exportError: (err: string) => `Ошибка экспорта: ${err}`,
      batchSuccess: (dir: string) => `Готово! Экспортировано в папку: ${dir}`,
      batchError: (err: string) => `Ошибка пакетного экспорта: ${err}`,
      zipSuccess: (path: string) => `ZIP-архив создан: ${path}`,
      zipError: (err: string) => `Ошибка создания ZIP: ${err}`,
    },
    modelManager: {
      title: "Менеджер моделей и модулей",
      subtitle: "Докачка в 1 клик с проверкой SHA-256 и контролем бюджета памяти",
      refreshTitle: "Обновить список",
      closeTitle: "Закрыть",
      ramLimit: (total: string, budget: string) => `${total} ГБ RAM (лимит ${budget} ГБ)`,
      tierOnnx: "Уровень 2 — Классический ИИ (ONNX FP16)",
      tierDiffusion: "Уровень 3 — Глубокая диффузионная реставрация (Pro)",
      tierRuntime: "Расширения ускорения (Runtime Extensions)",
      bundled: "В комплекте",
      installed: "Установлена",
      deleteTitle: "Удалить модель с диска",
      download: "Скачать",
      retry: "Повторить",
      downloading: "Загрузка с поддержкой докачки (HTTP Range)…",
    },
  },
} as const;

const EN_PRESET_MAP: Record<string, { name: string; description: string }> = {
  "old-photo-anti-jpeg": {
    name: "Old Photo / Anti-JPEG",
    description: "GPU NLM → Iterative Lanczos → CLAHE (1.5) → CAS (0.45)",
  },
  "text-graphics-ui": {
    name: "Text / Graphics / UI",
    description: "Bilateral → Super-xBR → CLAHE Off → CAS (0.75)",
  },
  "soft-portrait": {
    name: "Soft (Portrait / Natural)",
    description: "Light Bilateral → Bicubic → CLAHE Off → Unsharp Mask",
  },
  "pixel-art-retro": {
    name: "Pixel Art / Retro",
    description: "Denoise Off → Nearest → CLAHE Off → Sharpen Off",
  },
};

export function localizePreset(
  preset: Preset,
  lang: Language,
): { name: string; description: string } {
  if (lang === "en" && preset.builtIn && EN_PRESET_MAP[preset.id]) {
    return EN_PRESET_MAP[preset.id];
  }
  return { name: preset.name, description: preset.description };
}

const EN_MODEL_DESCRIPTIONS: Record<string, string> = {
  "4x-ultrasharp-fp16":
    "All-round bundled ONNX FP16 model: sharp details for photos, illustrations and graphics.",
  "4x-nmkd-siax-fp16":
    "Restores heavily compressed JPEGs, screenshots, memes and small text while removing artifacts.",
  "realesrgan-x4plus-fp16":
    "Classic universal GAN restoration for photos and web images with noise reduction.",
  "bsrgan-x4-fp16":
    "Blind super-resolution for blurry and heavily degraded photos / JPEGs.",
  "swinir-m-x4-fp16":
    "Transformer model for natural skin, fabric and nature textures without oversharpening.",
  "z-image-turbo-2k-gguf":
    "stable-diffusion.cpp + GGUF Q4_K_M + Tiled VAE for generative 4K/8K detail on art and landscapes.",
  "seedvr2-3b-fp8":
    "True-to-life diffusion restoration for damaged photos, faces and text with LAB/Wavelet Color Fix.",
  "nvidia-cuda-tensorrt-win":
    "Optional ONNX Runtime CUDA/TensorRT DLL pack for NVIDIA RTX/GTX GPUs (+40–70% speed).",
};

function translateBadgeToEn(badge: string): string {
  return badge
    .replace("В комплекте", "Bundled")
    .replace("Оптимально", "Optimal")
    .replace("Совместимо", "Compatible")
    .replace("Естественные текстуры", "Natural textures")
    .replace("Требуется >= 12 ГБ RAM", "Requires >= 12 GB RAM")
    .replace("ГБ RAM", "GB RAM")
    .replace("Вт", "W")
    .replace("Рекомендуется для NVIDIA RTX/GTX", "Recommended for NVIDIA RTX/GTX")
    .replace("Только для Windows NVIDIA", "Windows NVIDIA only");
}

export function localizeModel(
  model: ModelDescriptor,
  lang: Language,
): { description: string; compatibilityBadge: string } {
  if (lang === "ru") {
    return {
      description: model.description,
      compatibilityBadge: model.compatibilityBadge,
    };
  }
  return {
    description: EN_MODEL_DESCRIPTIONS[model.id] ?? model.description,
    compatibilityBadge: translateBadgeToEn(model.compatibilityBadge),
  };
}

export function localizeProgressMessage(
  msg: string | null | undefined,
  lang: Language,
): string {
  if (!msg) return TRANSLATIONS[lang].store.processingDefault;
  if (lang === "ru") return msg;

  const exactMap: Record<string, string> = {
    "Обработка…": "Processing…",
    "Подготовка…": "Preparing…",
    "Декодирование кадра…": "Decoding frame…",
    "Подготовка ONNX-модели…": "Preparing ONNX model…",
    "Очистка шума (Pre-Denoise)…": "Pre-Denoise cleanup…",
    "Кэш ИИ • пост-обработка": "AI cache • post-processing",
    "Резкость / CLAHE на GPU…": "GPU Sharpen / CLAHE…",
    "Подготовка диффузионного движка…": "Preparing diffusion engine…",
    "Кэш реставрации • пост-обработка": "Restoration cache • post-processing",
    "Готово": "Done",
    "Инициализация GPU/ANE сессии ONNX…": "Initializing ONNX GPU/ANE session…",
    "Супер-сэмплинг до целевого размера на GPU…": "GPU supersampling to target size…",
    "Очистка шума на GPU…": "GPU denoising…",
    "Кэш ИИ • пропуск нейросети": "AI cache • skipping neural pass",
    "Пост-обработка на GPU…": "GPU post-processing…",
  };

  if (exactMap[msg]) return exactMap[msg];

  // Dynamic patterns from engine.rs:
  // "{ep_label}: тайл {cur}/{total} ({tile_size}×{tile_size})…"
  const tileMatch = msg.match(/^(.+?):\s*тайл\s+(\d+\/\d+\s*\([^)]+\))…$/);
  if (tileMatch) {
    return `${tileMatch[1]}: tile ${tileMatch[2]}…`;
  }
  // "{ep_after}: готово {done}/{total} тайлов"
  const doneMatch = msg.match(/^(.+?):\s*готово\s+(\d+\/\d+)\s+тайлов$/);
  if (doneMatch) {
    return `${doneMatch[1]}: ${doneMatch[2]} tiles done`;
  }

  return msg;
}

export function formatStageLabel(
  stage: ProgressStage,
  lang: Language,
): { text: string; tone: string; spinning?: boolean } {
  const s = TRANSLATIONS[lang].sidebar.stage;
  switch (stage.kind) {
    case "queued":
      return { text: s.queued, tone: "text-zinc-400 bg-zinc-800/80" };
    case "decoding":
      return { text: s.decoding, tone: "text-sky-300 bg-sky-500/15", spinning: true };
    case "preDenoise":
      return { text: s.preDenoise, tone: "text-sky-300 bg-sky-500/15", spinning: true };
    case "upscaling":
      return { text: s.upscaling, tone: "text-indigo-300 bg-indigo-500/20", spinning: true };
    case "tiling":
      return {
        text: s.tiling(stage.currentTile, stage.totalTiles),
        tone: "text-indigo-300 bg-indigo-500/20",
        spinning: true,
      };
    case "postProcess":
      return { text: s.postProcess, tone: "text-violet-300 bg-violet-500/20", spinning: true };
    case "encoding":
      return { text: s.encoding, tone: "text-amber-300 bg-amber-500/20", spinning: true };
    case "completed":
      return { text: s.completed, tone: "text-emerald-300 bg-emerald-500/15" };
    case "failed":
      return { text: s.failed, tone: "text-red-300 bg-red-500/15" };
    case "cancelled":
      return { text: s.cancelled, tone: "text-zinc-400 bg-zinc-800" };
  }
}
