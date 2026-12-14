import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

export function VizFrame({ title, subtitle, controls, children, footer, className }: { title: string; subtitle?: string; controls?: ReactNode; children: ReactNode; footer?: ReactNode; className?: string }) {
  return (
    <div className={cn("overflow-hidden rounded-xl border border-border bg-surface", className)}>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-4 py-3">
        <div>
          <div className="text-sm font-semibold text-fg">{title}</div>
          {subtitle && <div className="text-xs text-muted">{subtitle}</div>}
        </div>
        <span className="rounded-md bg-accent-soft px-2 py-0.5 text-[10px] font-medium uppercase tracking-wider text-accent">Interactive</span>
      </div>
      <div className="grid gap-0 lg:grid-cols-[1fr_280px]">
        <div className="min-w-0 p-3 sm:p-4">{children}</div>
        {controls && <div className="space-y-4 border-t border-border p-4 lg:border-l lg:border-t-0">{controls}</div>}
      </div>
      {footer && <div className="border-t border-border px-4 py-3 text-xs text-muted">{footer}</div>}
    </div>
  );
}

export function Slider({ label, value, min, max, step, onChange, format }: { label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; format?: (v: number) => string }) {
  return (
    <label className="block">
      <div className="mb-1 flex items-center justify-between text-xs">
        <span className="text-muted">{label}</span>
        <span className="font-mono text-fg tabular-nums">{format ? format(value) : value}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(parseFloat(e.target.value))} className="w-full accent-[var(--primary)]" />
    </label>
  );
}

export function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-center justify-between text-xs text-muted">
      {label}
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} className="h-4 w-4 accent-[var(--primary)]" />
    </label>
  );
}

export function Segmented<T extends string>({ value, options, onChange, label }: { value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; label?: string }) {
  return (
    <div>
      {label && <div className="mb-1 text-xs text-muted">{label}</div>}
      <div className="flex flex-wrap gap-1">
        {options.map((o) => (
          <button
            key={o.value}
            onClick={() => onChange(o.value)}
            className={cn("rounded-md border px-2 py-1 text-xs cursor-pointer", value === o.value ? "border-primary bg-primary-soft text-primary" : "border-border text-muted hover:text-fg")}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export function Readout({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5 rounded-lg bg-surface-2 p-3 text-xs">
      {items.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-muted">{k}</dt>
          <dd className="text-right font-mono text-fg tabular-nums">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function VizButton({ children, onClick, primary, disabled }: { children: ReactNode; onClick: () => void; primary?: boolean; disabled?: boolean }) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className={cn(
        "inline-flex h-8 items-center justify-center gap-1.5 rounded-lg px-3 text-xs font-medium cursor-pointer disabled:opacity-40",
        primary ? "bg-primary text-primary-fg hover:opacity-90" : "border border-border bg-surface-2 text-fg hover:border-border-strong",
      )}
    >
      {children}
    </button>
  );
}

/** Deterministic PRNG so demos are reproducible. */
export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rand: () => number) {
  let u = 0;
  while (u === 0) u = rand();
  const v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function linScale(d0: number, d1: number, r0: number, r1: number) {
  const f = (v: number) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  f.invert = (p: number) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0);
  return f;
}

export const fmt = (v: number, d = 3) => (Number.isFinite(v) ? (Math.abs(v) >= 1e4 ? v.toExponential(2) : v.toFixed(d)) : "∞");

export const C = {
  primary: "var(--primary)",
  accent: "var(--accent)",
  success: "var(--success)",
  warning: "var(--warning)",
  danger: "var(--danger)",
  grid: "var(--border)",
  axis: "var(--border-strong)",
  text: "var(--fg-muted)",
  fg: "var(--fg)",
  c: ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)", "var(--chart-5)", "var(--chart-6)"],
};

/** Simple 2D axes with gridlines for SVG plots. */
export function Axes({ x, y, width, height, xTicks, yTicks, xLabel, yLabel }: {
  x: ReturnType<typeof linScale>; y: ReturnType<typeof linScale>; width: number; height: number; xTicks: number[]; yTicks: number[]; xLabel?: string; yLabel?: string;
}) {
  return (
    <g fontSize={10} fill={C.text}>
      {xTicks.map((t) => (
        <g key={`x${t}`}>
          <line x1={x(t)} x2={x(t)} y1={0} y2={height} stroke={C.grid} strokeWidth={t === 0 ? 1.2 : 0.6} />
          <text x={x(t)} y={height - 4} textAnchor="middle">{t}</text>
        </g>
      ))}
      {yTicks.map((t) => (
        <g key={`y${t}`}>
          <line x1={0} x2={width} y1={y(t)} y2={y(t)} stroke={C.grid} strokeWidth={t === 0 ? 1.2 : 0.6} />
          <text x={4} y={y(t) - 3}>{t}</text>
        </g>
      ))}
      {xLabel && <text x={width - 4} y={height - 16} textAnchor="end" fill={C.fg}>{xLabel}</text>}
      {yLabel && <text x={8} y={14} fill={C.fg}>{yLabel}</text>}
    </g>
  );
}

export function range(a: number, b: number, step = 1) {
  const out: number[] = [];
  for (let v = a; v <= b + 1e-9; v += step) out.push(Math.round(v * 1e6) / 1e6);
  return out;
}

/** Convert an SVG mouse event to viewBox coordinates. */
export function svgPoint(e: React.MouseEvent<SVGElement>, svg: SVGSVGElement) {
  const pt = svg.createSVGPoint();
  pt.x = e.clientX;
  pt.y = e.clientY;
  const p = pt.matrixTransform(svg.getScreenCTM()!.inverse());
  return { x: p.x, y: p.y };
}
