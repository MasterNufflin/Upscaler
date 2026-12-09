import React, { useEffect } from "react";
import { AlertCircle, CheckCircle2, Info, X } from "lucide-react";
import { SidebarQueue } from "./components/SidebarQueue/SidebarQueue";
import { Viewport } from "./components/Viewport/Viewport";
import { Controls } from "./components/Controls/Controls";
import { ExportBar } from "./components/ExportBar/ExportBar";
import { ModelManager } from "./components/ModelManager/ModelManager";
import { useAppStore } from "./stores/useAppStore";
import { TRANSLATIONS } from "./i18n/translations";

export function App() {
  const bootstrap = useAppStore((s) => s.bootstrap);
  const toast = useAppStore((s) => s.toast);
  const clearToast = useAppStore((s) => s.clearToast);
  const language = useAppStore((s) => s.language);
  const t = TRANSLATIONS[language];

  useEffect(() => {
    let cleanup: (() => void) | undefined;
    let active = true;

    void bootstrap().then((unlisten) => {
      if (active) {
        cleanup = unlisten;
      } else {
        unlisten();
      }
    });

    return () => {
      active = false;
      cleanup?.();
    };
  }, [bootstrap]);

  return (
    <div className="h-screen w-screen flex flex-col bg-zinc-950 text-zinc-100 overflow-hidden relative">
      <div className="flex-1 flex min-h-0">
        <SidebarQueue />
        <Viewport />
        <Controls />
      </div>
      <ExportBar />
      <ModelManager />

      {toast && (
        <div
          className={`fixed bottom-16 left-1/2 -translate-x-1/2 z-50 px-3.5 py-2 rounded-xl border shadow-2xl backdrop-blur-md flex items-center gap-2 text-xs font-medium ${
            toast.kind === "success"
              ? "bg-emerald-950/90 border-emerald-500/40 text-emerald-200"
              : toast.kind === "error"
                ? "bg-red-950/90 border-red-500/40 text-red-200"
                : "bg-zinc-900/95 border-zinc-700 text-zinc-200"
          }`}
        >
          {toast.kind === "success" && (
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
          )}
          {toast.kind === "error" && (
            <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
          )}
          {toast.kind === "info" && (
            <Info className="w-4 h-4 text-indigo-400 shrink-0" />
          )}
          <span>{toast.message}</span>
          <button
            type="button"
            onClick={clearToast}
            className="ml-1 p-0.5 rounded hover:bg-white/10 transition-colors"
            aria-label={t.app.closeToastAria}
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
}

export default App;
