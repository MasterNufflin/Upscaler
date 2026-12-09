import type { ModelDescriptor, Preset, ProgressStage } from "../types/pipeline";

export type Language = "en" | "uk";

const LANG_STORAGE_KEY = "upscaler.lang.v1";

export function loadInitialLanguage(): Language {
  if (typeof window !== "undefined") {
    try {
      const saved = window.localStorage.getItem(LANG_STORAGE_KEY);
      if (saved === "en" || saved === "uk") return saved;
    } catch {
      // ignore storage errors
    }
    if (typeof navigator !== "undefined") {
      const nav = navigator.language.toLowerCase();
      return nav.startsWith("uk") || nav.startsWith("ua") ? "uk" : "en";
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
  uk: {
    units: {
      mb: "МБ",
      gb: "ГБ",
      ms: "мс",
      s: "с",
      m: "хв",
      px: "px",
    },
    app: {
      closeToastAria: "Закрити сповіщення",
    },
    store: {
      customPresetDefaultDesc: "Користувацький пресет",
      presetSaved: (name: string) => `Пресет «${name}» збережено`,
      processingDefault: "Обробка…",
      processingFailed: "Помилка обробки",
      refreshModelsFailed: (err: string) => `Не вдалося оновити список моделей: ${err}`,
      addFilesFailed: (err: string) => `Помилка додавання файлів: ${err}`,
      preparing: "Підготовка…",
      processingCancelled: "Обробку скасовано",
      cancellingProcessing: "Скасування обробки…",
      modelInstalled: "Модель успішно встановлено",
      downloadCancelled: "Завантаження скасовано",
      downloadError: (msg: string) => `Помилка завантаження моделі: ${msg}`,
      modelDeleted: "Модель видалено",
      deleteModelFailed: (err: string) => `Не вдалося видалити модель: ${err}`,
      cancelJobFailed: (err: string) => `Не вдалося скасувати завдання: ${err}`,
    },
    sidebar: {
      title: "Черга",
      addFiles: "Додати файли",
      addFolder: "Додати папку",
      clearQueue: "Очистити чергу",
      dropActive: "Відпустіть файли або папки",
      dropIdle: "Перетягніть фото / папку",
      dropFormats: "PNG, JPG, WebP, TIFF, HEIC",
      empty: "Черга порожня. Додайте один або кілька файлів для пакетної обробки.",
      removeFromQueue: "Видалити з черги",
      imagesFilter: "Зображення",
      stage: {
        queued: "У черзі",
        decoding: "Декодування",
        preDenoise: "Очищення",
        upscaling: "Апскейл",
        tiling: (cur: number, total: number) => `Тайл ${cur}/${total}`,
        postProcess: "Доробка",
        encoding: "Збереження",
        completed: "Готово",
        failed: "Помилка",
        cancelled: "Скасовано",
      },
    },
    viewport: {
      zoomFitTitle: "За розміром вікна",
      zoomFit: "Fit",
      zoom100Title: "Чесні 1:1 фізичні пікселі Retina (devicePixelRatio)",
      zoom100: "100% (1:1 Retina)",
      zoomOut: "Зменшити",
      zoomIn: "Збільшити",
      roiTitle: "Швидко прорахувати лише видимий фрагмент",
      roiButton: "Швидкий тест фрагмента (ROI)",
      fullPhotoButton: "Обробити все фото",
      emptyTitle: "Перетягніть зображення або папку",
      emptySubtitle:
        "Підтримуються PNG, JPEG, WebP, TIFF, BMP та HEIC (macOS). Порівнюйте «До / Після» в реальному часі з чесним 1:1 Retina зумом.",
      selectFiles: "Вибрати файли",
      splitAria: "Перетягнути шторку До / Після",
      before: "До",
      after: "Після",
      spaceHeld: "Оригінал (До) — відпустіть Пробіл",
      hintBeforeSpace: "Утримуйте",
      hintAfterSpace: "для перегляду «До» • Колесо / Pinch для зуму",
      previewFallbackMsg: "Обробка прев’ю…",
      cancelTitle: "Скасувати поточний розрахунок",
      cancel: "Скасувати",
      elapsed: (d: string) => `Минуло: ${d}`,
      etaRemaining: (d: string) => `~${d} залишилось`,
      etaEstimating: "оцінка часу…",
      imagesFilter: "Зображення",
    },
    controls: {
      tabs: {
        math: "Швидкий",
        aiOnnx: "ШІ",
        diffusion: "Pro",
        presets: "Пресети",
      },
      presets: {
        title: "Готові та власні пресети",
        subtitle: "Застосовує алгоритм, очищення та різкість (масштаб зберігається)",
        saveCurrent: "Зберегти поточні налаштування як пресет",
        namePlaceholder: "Назва пресета…",
        deleteTitle: "Видалити пресет",
      },
      scale: {
        title: "Масштаб",
        custom: "Свій",
        widthLabel: "Ширина (px)",
        heightLabel: "Висота (px)",
        lockAspectTitle: "Зберігати пропорції",
      },
      preDenoise: {
        title: "Очищення до апскейлу (De-JPEG)",
        off: "Вимк",
        bilateral: "Bilateral",
        nlm: "GPU NLM",
        strength: "Сила шумодаву",
      },
      math: {
        title: "Алгоритм (wgpu Metal / DX12)",
        antiRinging: "Anti-Ringing (прибрати ореоли)",
        fsrSharpness: "FSR EASU чіткість",
        algorithms: {
          lanczos4: { name: "Lanczos4", hint: "Фото-стандарт 8×8 + Anti-Ringing" },
          iterativeLanczos: {
            name: "Iterative Lanczos",
            hint: "Каскад ≤1.45x без сходинок на діагоналях",
          },
          fsr1: {
            name: "AMD FSR 1.0 (EASU)",
            hint: "Адаптивний градієнт уздовж країв",
          },
          superXbr: {
            name: "Super-xBR",
            hint: "Текст, UI, вектор та чіткі лінії",
          },
          bicubic: { name: "Bicubic", hint: "М’яка інтерполяція для портретів" },
          nearest: { name: "Nearest", hint: "Піксель-арт та ретро без розмиття" },
        },
      },
      ai: {
        title: "ШІ-Модель (ONNX FP16)",
        allModels: "Усі моделі",
        bundled: "У комплекті",
        installed: "Встановлено",
        download: "Завантажити",
        tileSize: "Розмір тайла",
        tileAuto: "Авто (256 px — найшвидше на Mac)",
        tile256: "256 px (ANE / кеш компіляції)",
        tile512: "512 px (повільніший перший запуск)",
      },
      diffusion: {
        title: "Режим реставрації (Pro)",
        modules: "Модулі",
        seedVr2Title: "SeedVR2 3B",
        seedVr2Hint: "Чесне фото та обличчя",
        zImageTitle: "Z-Image-Turbo",
        zImageHint: "Арт, пейзажі 4K+",
        notInstalled: "Модуль не встановлено",
        download: "Завантажити",
        fidelity: "Сила відновлення (Fidelity)",
        denoise: "Домальовка деталей (Denoise)",
        steps: "Кроки дифузії (Steps)",
        promptLabel: "Промпт (опціонально)",
        tiledVae: "Tiled VAE Decode (економія RAM)",
        colorFix: "Корекція кольору (Color Fix)",
        colorFixOff: "Вимк",
      },
      post: {
        title: "Доробка після апскейлу",
        sharpenLabel: "Контурна різкість",
        sharpenOff: "Вимк",
        sharpenCas: "AMD CAS",
        sharpenUsm: "Unsharp",
        sharpenAmount: "Сила різкості (Amount)",
        sharpenRadius: "Радіус (Radius)",
        sharpenThreshold: "Поріг зерна (Threshold)",
        claheLabel: "Мікроконтраст CLAHE (CIE LAB)",
        claheClip: "Ліміт відсікання (Clip Limit)",
        claheStrength: "Інтенсивність",
      },
    },
    exportBar: {
      quality: "Якість",
      hwTooltipSuffix: "Апаратне прискорення",
      ecoTitle:
        "Обмежує потоки CPU під час кодування для тихої роботи без перегріву (MacBook Air)",
      ecoLabel: "Eco-режим",
      modelsButton: "Менеджер моделей",
      cancel: "Скасувати",
      saveCurrent: "Зберегти поточне",
      toFolder: "У папку",
      toZip: "Усе в ZIP",
      toZipTitle: "Потоковий експорт усієї черги в єдиний ZIP-архів",
      zipFilterName: "ZIP Архів",
      savedIn: (dur: string) => `Збережено за ${dur}`,
      exportCancelled: "Експорт скасовано",
      exportError: (err: string) => `Помилка експорту: ${err}`,
      batchSuccess: (dir: string) => `Готово! Експортовано до папки: ${dir}`,
      batchError: (err: string) => `Помилка пакетного експорту: ${err}`,
      zipSuccess: (path: string) => `ZIP-архів створено: ${path}`,
      zipError: (err: string) => `Помилка створення ZIP: ${err}`,
    },
    modelManager: {
      title: "Менеджер моделей і модулів",
      subtitle: "Докачування в 1 клік із перевіркою SHA-256 та контролем бюджету пам’яті",
      refreshTitle: "Оновити список",
      closeTitle: "Закрити",
      ramLimit: (total: string, budget: string) => `${total} ГБ RAM (ліміт ${budget} ГБ)`,
      tierOnnx: "Рівень 2 — Класичний ШІ (ONNX FP16)",
      tierDiffusion: "Рівень 3 — Глибока дифузійна реставрація (Pro)",
      tierRuntime: "Розширення прискорення (Runtime Extensions)",
      bundled: "У комплекті",
      installed: "Встановлено",
      deleteTitle: "Видалити модель із диска",
      download: "Завантажити",
      retry: "Повторити",
      downloading: "Завантаження з підтримкою докачування (HTTP Range)…",
    },
  },
} as const;

const LOCALIZED_PRESETS: Record<
  Language,
  Record<string, { name: string; description: string }>
> = {
  en: {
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
  },
  uk: {
    "old-photo-anti-jpeg": {
      name: "Старе фото / Анти-JPEG",
      description: "GPU NLM → Iterative Lanczos → CLAHE (1.5) → CAS (0.45)",
    },
    "text-graphics-ui": {
      name: "Текст / Графіка / UI",
      description: "Bilateral → Super-xBR → CLAHE Вимк → CAS (0.75)",
    },
    "soft-portrait": {
      name: "М’який (Портрет / Природний)",
      description: "Bilateral (легкий) → Bicubic → CLAHE Вимк → Unsharp Mask",
    },
    "pixel-art-retro": {
      name: "Піксель-арт / Ретро",
      description: "Denoise Вимк → Nearest → CLAHE Вимк → Sharpen Вимк",
    },
  },
};

export function localizePreset(
  preset: Preset,
  lang: Language,
): { name: string; description: string } {
  if (preset.builtIn && LOCALIZED_PRESETS[lang][preset.id]) {
    return LOCALIZED_PRESETS[lang][preset.id];
  }
  return { name: preset.name, description: preset.description };
}

const LOCALIZED_MODEL_DESCRIPTIONS: Record<Language, Record<string, string>> = {
  en: {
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
  },
  uk: {
    "4x-ultrasharp-fp16":
      "Універсальна базова модель ONNX FP16 у комплекті: фото, графіка та ілюстрації з високою чіткістю.",
    "4x-nmkd-siax-fp16":
      "Відновлення перетиснутих JPEG, скріншотів, мемів і дрібного тексту з очищенням артефактів.",
    "realesrgan-x4plus-fp16":
      "Класична універсальна реставрація фотографій і стиснутих зображень із приглушенням шуму.",
    "bsrgan-x4-fp16":
      "Посилена сліпа реставрація розмитих та сильно пошкоджених фото / JPEG.",
    "swinir-m-x4-fp16":
      "Трансформер для природних текстур шкіри, тканини, природи та портретів без перешарпу.",
    "z-image-turbo-2k-gguf":
      "Модуль stable-diffusion.cpp + GGUF Q4_K_M + Tiled VAE для генеративної деталізації ілюстрацій, рендерів і пейзажів до 4K/8K.",
    "seedvr2-3b-fp8":
      "Чесне дифузійне відновлення реальних фото, облич, товарів і написів із LAB/Wavelet Color Fix без галюцинацій.",
    "nvidia-cuda-tensorrt-win":
      "Додаткові DLL прискорення ONNX Runtime поверх DirectML для відеокарт NVIDIA RTX/GTX (+40–70% до швидкості).",
  },
};

function translateBadge(badge: string, lang: Language): string {
  if (lang === "en") {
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
  return badge
    .replace("В комплекте", "У комплекті")
    .replace("Совместимо", "Сумісно")
    .replace("Естественные текстуры", "Природні текстури")
    .replace("Требуется >= 12 ГБ RAM", "Потрібно >= 12 ГБ RAM")
    .replace("Рекомендуется для NVIDIA RTX/GTX", "Рекомендовано для NVIDIA RTX/GTX")
    .replace("Только для Windows NVIDIA", "Лише для Windows NVIDIA");
}

export function localizeModel(
  model: ModelDescriptor,
  lang: Language,
): { description: string; compatibilityBadge: string } {
  return {
    description: LOCALIZED_MODEL_DESCRIPTIONS[lang][model.id] ?? model.description,
    compatibilityBadge: translateBadge(model.compatibilityBadge, lang),
  };
}

export function localizeProgressMessage(
  msg: string | null | undefined,
  lang: Language,
): string {
  if (!msg) return TRANSLATIONS[lang].store.processingDefault;

  const exactEn: Record<string, string> = {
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

  const exactUk: Record<string, string> = {
    "Обработка…": "Обробка…",
    "Подготовка…": "Підготовка…",
    "Декодирование кадра…": "Декодування кадра…",
    "Подготовка ONNX-модели…": "Підготовка ONNX-моделі…",
    "Очистка шума (Pre-Denoise)…": "Очищення шуму (Pre-Denoise)…",
    "Кэш ИИ • пост-обработка": "Кеш ШІ • постобробка",
    "Резкость / CLAHE на GPU…": "Різкість / CLAHE на GPU…",
    "Подготовка диффузионного движка…": "Підготовка дифузійного рушія…",
    "Кэш реставрации • пост-обработка": "Кеш реставрації • постобробка",
    "Готово": "Готово",
    "Инициализация GPU/ANE сессии ONNX…": "Ініціалізація GPU/ANE сесії ONNX…",
    "Супер-сэмплинг до целевого размера на GPU…": "Суперсемплінг до цільового розміру на GPU…",
    "Очистка шума на GPU…": "Очищення шуму на GPU…",
    "Кэш ИИ • пропуск нейросети": "Кеш ШІ • пропуск нейромережі",
    "Пост-обработка на GPU…": "Постобробка на GPU…",
  };

  const table = lang === "en" ? exactEn : exactUk;
  if (table[msg]) return table[msg];

  const tileMatch = msg.match(/^(.+?):\s*тайл\s+(\d+\/\d+\s*\([^)]+\))…$/);
  if (tileMatch) {
    return lang === "en"
      ? `${tileMatch[1]}: tile ${tileMatch[2]}…`
      : `${tileMatch[1]}: тайл ${tileMatch[2]}…`;
  }

  const doneMatch = msg.match(/^(.+?):\s*готово\s+(\d+\/\d+)\s+тайлов$/);
  if (doneMatch) {
    return lang === "en"
      ? `${doneMatch[1]}: ${doneMatch[2]} tiles done`
      : `${doneMatch[1]}: готово ${doneMatch[2]} тайлів`;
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
