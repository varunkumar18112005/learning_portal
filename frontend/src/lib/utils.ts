import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export const MASTERY_META: Record<string, { label: string; color: string; soft: string; rank: number }> = {
  not_started: { label: "Not started", color: "var(--fg-subtle)", soft: "var(--surface-2)", rank: 0 },
  learning: { label: "Learning", color: "var(--chart-6)", soft: "rgba(34,211,238,0.12)", rank: 1 },
  practicing: { label: "Practicing", color: "var(--warning)", soft: "var(--warning-soft)", rank: 2 },
  proficient: { label: "Proficient", color: "var(--primary)", soft: "var(--primary-soft)", rank: 3 },
  mastered: { label: "Mastered", color: "var(--success)", soft: "var(--success-soft)", rank: 4 },
};

export function formatDate(iso: string) {
  return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

export function relativeTime(iso: string) {
  const diff = (Date.now() - new Date(iso).getTime()) / 1000;
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)} min ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} h ago`;
  return `${Math.floor(diff / 86400)} d ago`;
}

export const DIFFICULTY_COLORS: Record<string, string> = {
  easy: "text-success bg-success-soft",
  beginner: "text-success bg-success-soft",
  medium: "text-warning bg-warning-soft",
  intermediate: "text-warning bg-warning-soft",
  hard: "text-danger bg-danger-soft",
  advanced: "text-danger bg-danger-soft",
  research: "text-accent bg-accent-soft",
};
