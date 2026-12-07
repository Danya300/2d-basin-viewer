import type { LayerArrays } from './types';

export function layerSortKey(name: string): number[] {
  const digits = name.match(/\d+/g);
  return digits ? digits.map(Number) : [0];
}

function compareNumberArrays(a: number[], b: number[]): number {
  const length = Math.max(a.length, b.length);

  for (let i = 0; i < length; i++) {
    const av = a[i] ?? 0;
    const bv = b[i] ?? 0;
    if (av !== bv) return av - bv;
  }

  return a.length - b.length;
}

export function compareLayers(a: LayerArrays, b: LayerArrays): number {
  return compareNumberArrays(layerSortKey(a.name), layerSortKey(b.name));
}

export function sortLayers(layers: LayerArrays[], deepestFirst = false): LayerArrays[] {
  const copy = [...layers];
  copy.sort((a, b) => (deepestFirst ? compareLayers(b, a) : compareLayers(a, b)));
  return copy;
}

export function nearestIndex(layer: LayerArrays, x: number): number | null {
  const xs = layer.x;

  if (xs.length === 0) return null;
  if (x < xs[0] || x > xs[xs.length - 1]) return null;

  let lo = 0;
  let hi = xs.length;

  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] < x) lo = mid + 1;
    else hi = mid;
  }

  let index = Math.max(0, Math.min(lo - 1, xs.length - 1));

  if (index + 1 < xs.length && x - xs[index] > xs[index + 1] - x) {
    index += 1;
  }

  return index;
}

export interface LayerSample {
  layer: LayerArrays;
  index: number;
  zTop: number;
  zBot: number;
  vTop: number;
  vBot: number;
  vAver: number;
}

export function sampleLayer(layer: LayerArrays, x: number): LayerSample | null {
  const index = nearestIndex(layer, x);
  if (index === null) return null;

  return {
    layer,
    index,
    zTop: layer.zTop[index],
    zBot: layer.zBot[index],
    vTop: layer.vTop[index],
    vBot: layer.vBot[index],
    vAver: layer.vAver[index],
  };
}

export function hitLayer(
  layers: LayerArrays[],
  x: number,
  depth: number,
): LayerSample | null {
  for (const layer of layers) {
    const xs = layer.x;
    if (xs.length < 2) continue;
    if (x < xs[0] || x > xs[xs.length - 1]) continue;

    let lo = 0;
    let hi = xs.length;

    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] < x) lo = mid + 1;
      else hi = mid;
    }

    const index = Math.max(0, Math.min(lo - 1, xs.length - 1));

    let zTop: number;
    let zBot: number;

    if (index < xs.length - 1) {
      const span = xs[index + 1] - xs[index];
      const frac = span === 0 ? 0 : (x - xs[index]) / span;
      zTop = layer.zTop[index] + frac * (layer.zTop[index + 1] - layer.zTop[index]);
      zBot = layer.zBot[index] + frac * (layer.zBot[index + 1] - layer.zBot[index]);
    } else {
      zTop = layer.zTop[index];
      zBot = layer.zBot[index];
    }

    const nearest =
      index + 1 < xs.length && x - xs[index] > xs[index + 1] - x ? index + 1 : index;

    const lo_Z = Math.min(zTop, zBot);
    const hi_Z = Math.max(zTop, zBot);

    if (depth >= lo_Z && depth <= hi_Z) {
      return {
        layer,
        index: nearest,
        zTop,
        zBot,
        vTop: layer.vTop[nearest],
        vBot: layer.vBot[nearest],
        vAver: layer.vAver[nearest],
      };
    }
  }

  return null;
}

export function xExtent(layers: LayerArrays[]): { min: number; max: number } {
  let min = Infinity;
  let max = -Infinity;

  for (const layer of layers) {
    for (const value of layer.x) {
      if (!Number.isFinite(value)) continue;
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }

  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) {
    return { min: 0, max: 1 };
  }

  return { min, max };
}
