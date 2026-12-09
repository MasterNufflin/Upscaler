import React from "react";
import { SidebarQueue } from "./components/SidebarQueue/SidebarQueue";
import { Viewport } from "./components/Viewport/Viewport";
import { Controls } from "./components/Controls/Controls";
import { ExportBar } from "./components/ExportBar/ExportBar";
import { ModelManager } from "./components/ModelManager/ModelManager";

export function App() {
  return (
    <div className="h-screen w-screen flex flex-col bg-zinc-950 text-zinc-100 overflow-hidden">
      <div className="flex-1 flex min-h-0">
        <SidebarQueue />
        <Viewport />
        <Controls />
      </div>
      <ExportBar />
      <ModelManager />
    </div>
  );
}

export default App;
