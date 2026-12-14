import { AnimatePresence, motion } from "framer-motion";
import { BookOpen, Code2, ExternalLink, FolderKanban, Library, MessagesSquare, Search } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Spinner } from "@/components/ui";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";

interface Result {
  type: "concept" | "project" | "interview" | "coding" | "resource";
  title: string;
  subtitle: string;
  url: string;
  external?: boolean;
}

const ICONS = { concept: BookOpen, project: FolderKanban, interview: MessagesSquare, coding: Code2, resource: Library };

export function SearchDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [q, setQ] = useState("");
  const [results, setResults] = useState<Result[]>([]);
  const [loading, setLoading] = useState(false);
  const [active, setActive] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const navigate = useNavigate();

  useEffect(() => {
    if (open) {
      setTimeout(() => inputRef.current?.focus(), 10);
    } else {
      setQ("");
      setResults([]);
    }
  }, [open]);

  useEffect(() => {
    if (!q.trim()) {
      setResults([]);
      return;
    }
    const t = setTimeout(async () => {
      setLoading(true);
      try {
        setResults(await api.get<Result[]>(`/api/search?q=${encodeURIComponent(q.trim())}`));
        setActive(0);
      } catch {
        setResults([]);
      } finally {
        setLoading(false);
      }
    }, 180);
    return () => clearTimeout(t);
  }, [q]);

  const go = (r: Result) => {
    onClose();
    if (r.external) window.open(r.url, "_blank", "noopener,noreferrer");
    else navigate(r.url);
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div className="fixed inset-0 z-50 flex items-start justify-center bg-black/50 px-4 pt-[12vh]" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}>
          <motion.div
            className="w-full max-w-xl overflow-hidden rounded-xl border border-border bg-bg-elev shadow-2xl"
            initial={{ y: -10, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            exit={{ y: -10, opacity: 0 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-3 border-b border-border px-4">
              <Search className="h-4 w-4 text-subtle" />
              <input
                ref={inputRef}
                value={q}
                onChange={(e) => setQ(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Escape") onClose();
                  if (e.key === "ArrowDown") setActive((a) => Math.min(a + 1, results.length - 1));
                  if (e.key === "ArrowUp") setActive((a) => Math.max(a - 1, 0));
                  if (e.key === "Enter" && results[active]) go(results[active]);
                }}
                placeholder="Search concepts, algorithms, projects, interview questions, problems, resources…"
                className="h-12 flex-1 bg-transparent text-sm text-fg placeholder:text-subtle focus:outline-none"
              />
              {loading && <Spinner className="h-4 w-4" />}
            </div>
            <div className="max-h-[55vh] overflow-y-auto p-2">
              {!q.trim() && <p className="px-3 py-6 text-center text-sm text-subtle">Try “eigenvalues”, “RAG”, “fraud”, “two sum” or “docker”.</p>}
              {q.trim() && !loading && results.length === 0 && <p className="px-3 py-6 text-center text-sm text-subtle">No results for “{q}”.</p>}
              {results.map((r, i) => {
                const Icon = ICONS[r.type];
                return (
                  <button
                    key={`${r.type}-${r.url}-${i}`}
                    onMouseEnter={() => setActive(i)}
                    onClick={() => go(r)}
                    className={cn("flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left cursor-pointer", i === active ? "bg-surface-2" : "")}
                  >
                    <Icon className="h-4 w-4 shrink-0 text-primary" />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-sm text-fg">{r.title}</div>
                      <div className="truncate text-xs text-subtle">{r.subtitle}</div>
                    </div>
                    {r.external && <ExternalLink className="h-3.5 w-3.5 text-subtle" />}
                  </button>
                );
              })}
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
