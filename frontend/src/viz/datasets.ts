import { gaussian, mulberry32 } from "./common";

export type Pt = { x: number; y: number; label: number };

/** 2-class toy datasets in [0,1]² used by the classifier demos. */
export function makeDataset(kind: "blobs" | "moons" | "xor" | "circles", n = 120, seed = 1, noise = 0.08): Pt[] {
  const r = mulberry32(seed);
  const pts: Pt[] = [];
  for (let i = 0; i < n; i++) {
    const label = i % 2;
    let x = 0, y = 0;
    if (kind === "blobs") {
      x = (label ? 0.68 : 0.32) + gaussian(r) * (noise + 0.06);
      y = (label ? 0.62 : 0.38) + gaussian(r) * (noise + 0.06);
    } else if (kind === "moons") {
      const t = r() * Math.PI;
      x = label ? 0.5 + 0.3 * Math.cos(t) - 0.15 : 0.5 - 0.3 * Math.cos(t) + 0.15;
      y = label ? 0.45 - 0.25 * Math.sin(t) + 0.08 : 0.55 + 0.25 * Math.sin(t) - 0.08;
      x += gaussian(r) * noise;
      y += gaussian(r) * noise;
    } else if (kind === "xor") {
      const qx = r() < 0.5 ? 0.27 : 0.73, qy = r() < 0.5 ? 0.27 : 0.73;
      x = qx + gaussian(r) * (noise + 0.04);
      y = qy + gaussian(r) * (noise + 0.04);
      pts.push({ x, y, label: (qx > 0.5) !== (qy > 0.5) ? 1 : 0 });
      continue;
    } else {
      const rad = label ? 0.32 : 0.12, t = r() * 2 * Math.PI;
      x = 0.5 + rad * Math.cos(t) + gaussian(r) * noise * 0.7;
      y = 0.5 + rad * Math.sin(t) + gaussian(r) * noise * 0.7;
    }
    pts.push({ x, y, label });
  }
  return pts.map((p) => ({ ...p, x: Math.min(0.99, Math.max(0.01, p.x)), y: Math.min(0.99, Math.max(0.01, p.y)) }));
}

export const CLASS_COLORS = ["#6d8dff", "#f59e0b"];
export const CLASS_RGB: [number, number, number][] = [[109, 141, 255], [245, 158, 11]];
