import { useState } from "react";
import { useAuth } from "@/context/AuthContext";
import { TRACK_TITLES } from "@/lib/roles";
import { cn } from "@/lib/utils";

/** "My track" vs "All tracks" switch for catalogue pages (projects, coding lab). */
export function useTrackScope() {
  const { user } = useAuth();
  const [scope, setScope] = useState<"mine" | "all">("mine");
  const mine = TRACK_TITLES[user?.profile.track ?? "ai-engineer"];
  const query = scope === "all" ? "?track=all" : "";
  const toggle = (
    <div className="inline-flex rounded-lg border border-border bg-surface p-0.5 text-xs">
      {([["mine", `${mine} track`], ["all", "All tracks"]] as const).map(([v, label]) => (
        <button key={v} onClick={() => setScope(v)}
          className={cn("rounded-md px-3 py-1 font-medium transition-all", scope === v ? "bg-primary text-primary-fg shadow-sm" : "text-muted hover:text-fg")}>
          {label}
        </button>
      ))}
    </div>
  );
  return { query, toggle };
}
