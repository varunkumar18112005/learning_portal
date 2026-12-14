import { useEffect, useRef } from "react";
import { CLASS_COLORS, CLASS_RGB, type Pt } from "./datasets";

/** Draws a probability field p(class=1 | x, y) plus data points on a canvas. */
export function DecisionCanvas({ prob, points, size = 360, extra, onClick, res = 90 }: {
  prob: ((x: number, y: number) => number) | null;
  points: Pt[];
  size?: number;
  extra?: (ctx: CanvasRenderingContext2D, S: number) => void;
  onClick?: (x: number, y: number) => void;
  res?: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current!;
    const dpr = window.devicePixelRatio || 1;
    cv.width = size * dpr;
    cv.height = size * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const isLight = !document.documentElement.classList.contains("dark");
    ctx.fillStyle = isLight ? "#ffffff" : "#0f1629";
    ctx.fillRect(0, 0, size, size);
    if (prob) {
      const cell = size / res;
      for (let i = 0; i < res; i++)
        for (let j = 0; j < res; j++) {
          const px = (i + 0.5) / res, py = 1 - (j + 0.5) / res;
          const p = prob(px, py);
          const [r0, g0, b0] = CLASS_RGB[0], [r1, g1, b1] = CLASS_RGB[1];
          const a = Math.abs(p - 0.5) * 2;
          ctx.fillStyle = `rgba(${Math.round(r0 + (r1 - r0) * p)},${Math.round(g0 + (g1 - g0) * p)},${Math.round(b0 + (b1 - b0) * p)},${0.12 + 0.33 * a})`;
          ctx.fillRect(i * cell, j * cell, cell + 0.5, cell + 0.5);
        }
      // decision boundary: cells where p crosses 0.5
      ctx.fillStyle = isLight ? "rgba(15,23,42,0.85)" : "rgba(255,255,255,0.85)";
      const f = 2;
      for (let i = 0; i < res * f; i++)
        for (let j = 0; j < res * f; j++) {
          const px = i / (res * f), py = 1 - j / (res * f), d = 1 / (res * f);
          const a = prob(px, py) > 0.5, b = prob(px + d, py) > 0.5, c = prob(px, py - d) > 0.5;
          if (a !== b || a !== c) ctx.fillRect((i * size) / (res * f), (j * size) / (res * f), 1.6, 1.6);
        }
    }
    extra?.(ctx, size);
    for (const p of points) {
      ctx.beginPath();
      ctx.arc(p.x * size, (1 - p.y) * size, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = CLASS_COLORS[p.label];
      ctx.fill();
      ctx.strokeStyle = isLight ? "#0f172a" : "#ffffff";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }, [prob, points, size, extra, res]);
  return (
    <canvas
      ref={ref}
      style={{ width: "100%", maxWidth: size, aspectRatio: "1" }}
      className={onClick ? "cursor-crosshair rounded-lg" : "rounded-lg"}
      onClick={(e) => {
        if (!onClick) return;
        const r = (e.target as HTMLCanvasElement).getBoundingClientRect();
        onClick((e.clientX - r.left) / r.width, 1 - (e.clientY - r.top) / r.height);
      }}
    />
  );
}
