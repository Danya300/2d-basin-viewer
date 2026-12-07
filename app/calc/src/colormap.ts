export type RGB = [number, number, number];

export const COLORMAP_STOPS: Array<[number, RGB]> = [
  [0.0, [0, 0, 180]],
  [0.15, [0, 80, 220]],
  [0.3, [0, 180, 220]],
  [0.45, [0, 200, 150]],
  [0.55, [50, 210, 50]],
  [0.7, [150, 220, 30]],
  [0.85, [220, 220, 0]],
  [1.0, [255, 255, 50]],
];

export function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

export function normalize(value: number, vMin: number, vMax: number): number {
  if (!Number.isFinite(value)) return 0;
  if (!(vMax > vMin)) return 0.5;
  return clamp01((value - vMin) / (vMax - vMin));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function colorForT(tRaw: number): RGB {
  const t = clamp01(tRaw);

  for (let i = 0; i < COLORMAP_STOPS.length - 1; i++) {
    const [p0, c0] = COLORMAP_STOPS[i];
    const [p1, c1] = COLORMAP_STOPS[i + 1];

    if (t >= p0 && t <= p1) {
      const frac = p1 === p0 ? 0 : (t - p0) / (p1 - p0);
      return [
        Math.round(lerp(c0[0], c1[0], frac)),
        Math.round(lerp(c0[1], c1[1], frac)),
        Math.round(lerp(c0[2], c1[2], frac)),
      ];
    }
  }

  return COLORMAP_STOPS[COLORMAP_STOPS.length - 1][1];
}

export function colorCss(t: number, alpha = 1): string {
  const [r, g, b] = colorForT(t);
  return alpha >= 1 ? `rgb(${r}, ${g}, ${b})` : `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

let lutCache: Uint8Array | null = null;

export function colormapLut(): Uint8Array {
  if (lutCache) return lutCache;

  const lut = new Uint8Array(256 * 3);

  for (let i = 0; i < 256; i++) {
    const [r, g, b] = colorForT(i / 255);
    lut[i * 3] = r;
    lut[i * 3 + 1] = g;
    lut[i * 3 + 2] = b;
  }

  lutCache = lut;
  return lut;
}
