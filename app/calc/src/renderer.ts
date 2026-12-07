import type { ActivePayload, BurialPayload, DisplayMode, LayerArrays } from './types';
import { COLORMAP_STOPS, colorCss, colormapLut, normalize } from './colormap';
import {
  drawAxes,
  drawVerticalGradient,
  formatValue,
  niceTicks,
  plotArea,
  setupCanvas,
  xToPx,
  yToPx,
  type Margins,
  type PlotArea,
} from './plot';
import { nearestIndex, sortLayers, xExtent } from './layers';

export interface SectionView {
  xMin: number;
  xMax: number;
  zMin: number;
  zMax: number;
}

export interface HoverState {
  visible: boolean;
  x: number;
  z: number;
}

export interface BurialGeometry {
  area: PlotArea;
  ageMin: number;
  ageMax: number;
  depthMin: number;
  depthMax: number;
  ageToX: (age: number) => number;
  depthToY: (depth: number) => number;
}

export interface BurialView {
  ageMin: number;
  ageMax: number;
  depthMin: number;
  depthMax: number;
}

export interface BurialHover {
  px: number;
  py: number;
  age: number;
  depth: number;
}

export function burialFullView(payload: BurialPayload): BurialView {
  return {
    ageMin: payload.ages[0] ?? 0,
    ageMax: payload.ages[payload.ages.length - 1] ?? 1,
    depthMin: payload.depths[0] ?? 0,
    depthMax: payload.depths[payload.depths.length - 1] ?? 1,
  };
}

export type QuadConsumer = (
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
  dx: number,
  dy: number,
  value: number,
) => void;

const BACKGROUND = '#1e1e1e';
const SECTION_MARGINS: Margins = { left: 78, top: 18, right: 18, bottom: 56 };
const PROFILE_MARGINS: Margins = { left: 64, top: 18, right: 16, bottom: 56 };
const BURIAL_MARGINS: Margins = { left: 78, right: 110, top: 54, bottom: 62 };

export function sectionArea(canvas: HTMLElement, view: SectionView): PlotArea {
  return plotArea(
    canvas,
    SECTION_MARGINS,
    view.xMin,
    view.xMax,
    view.zMin,
    view.zMax,
  );
}

export function burialGeometry(
  canvas: HTMLElement,
  payload: BurialPayload,
  view?: BurialView | null,
): BurialGeometry {
  const full = burialFullView(payload);
  const ageMin = view?.ageMin ?? full.ageMin;
  const ageMax = view?.ageMax ?? full.ageMax;
  const depthMin = view?.depthMin ?? full.depthMin;
  const depthMax = view?.depthMax ?? full.depthMax;

  const area = plotArea(canvas, BURIAL_MARGINS, ageMin, ageMax, depthMin, depthMax);

  const ageSpan = ageMax - ageMin || 1;
  const depthSpan = depthMax - depthMin || 1;

  return {
    area,
    ageMin,
    ageMax,
    depthMin,
    depthMax,
    ageToX: (age) => area.left + ((ageMax - age) / ageSpan) * area.width,
    depthToY: (depth) => area.top + ((depth - depthMin) / depthSpan) * area.height,
  };
}

export function burialAgeAt(geometry: BurialGeometry, px: number): number {
  const { area, ageMin, ageMax } = geometry;
  return ageMax - ((px - area.left) / area.width) * (ageMax - ageMin);
}

export function burialDepthAt(geometry: BurialGeometry, py: number): number {
  const { area, depthMin, depthMax } = geometry;
  return depthMin + ((py - area.top) / area.height) * (depthMax - depthMin);
}

function indexAt(values: number[], target: number): number {
  const n = values.length;
  if (n <= 1) return 0;

  const ascending = values[n - 1] >= values[0];
  if (ascending) {
    if (target <= values[0]) return 0;
    if (target >= values[n - 1]) return n - 1;
  } else {
    if (target >= values[0]) return 0;
    if (target <= values[n - 1]) return n - 1;
  }

  for (let i = 0; i < n - 1; i++) {
    const a = values[i];
    const b = values[i + 1];
    if ((target - a) * (target - b) <= 0) {
      const span = b - a;
      return span === 0 ? i : i + (target - a) / span;
    }
  }

  return n - 1;
}

export interface BurialIndexRange {
  ageMinIndex: number;
  ageMaxIndex: number;
  depthMinIndex: number;
  depthMaxIndex: number;
}

export function burialIndexRange(
  payload: BurialPayload,
  view: BurialView,
): BurialIndexRange {
  return {
    ageMinIndex: indexAt(payload.ages, view.ageMin),
    ageMaxIndex: indexAt(payload.ages, view.ageMax),
    depthMinIndex: indexAt(payload.depths, view.depthMin),
    depthMaxIndex: indexAt(payload.depths, view.depthMax),
  };
}

function fieldValue(
  payload: BurialPayload,
  ages: number[],
  depths: number[],
  age: number,
  depth: number,
): number {
  const { nAge, nDepth } = payload;
  if (nAge === 0 || nDepth === 0) return Number.NaN;

  const bytes = payload.field;
  const field = new Float32Array(
    bytes.buffer,
    bytes.byteOffset,
    Math.min(bytes.byteLength / 4, nAge * nDepth),
  );

  const bracket = (values: number[], target: number): [number, number, number] => {
    if (values.length < 2) return [0, 0, 0];
    let index = 0;
    for (let i = 0; i < values.length - 1; i++) {
      const a = values[i];
      const b = values[i + 1];
      if ((target >= Math.min(a, b) && target <= Math.max(a, b))) {
        index = i;
        break;
      }
      index = i;
    }
    const a = values[index];
    const b = values[index + 1];
    const weight = a === b ? 0 : (target - a) / (b - a);
    return [index, index + 1, weight];
  };

  const [a0, a1, wa] = bracket(ages, age);
  const [d0, d1, wd] = bracket(depths, depth);

  const sample = (ageIndex: number, depthIndex: number): number =>
    field[ageIndex * nDepth + depthIndex] ?? Number.NaN;

  const v00 = sample(a0, d0);
  const v01 = sample(a0, d1);
  const v10 = sample(a1, d0);
  const v11 = sample(a1, d1);

  if (![v00, v01, v10, v11].every((value) => Number.isFinite(value))) {
    const nearestAge = Math.abs(wa) < 0.5 ? a0 : a1;
    const nearestDepth = Math.abs(wd) < 0.5 ? d0 : d1;
    return sample(nearestAge, nearestDepth);
  }

  const top = v00 + wd * (v01 - v00);
  const bottom = v10 + wd * (v11 - v10);
  return top + wa * (bottom - top);
}

export function burialValueAt(
  payload: BurialPayload,
  age: number,
  depth: number,
): number {
  return fieldValue(payload, payload.ages, payload.depths, age, depth);
}

function clear(canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D): void {
  ctx.fillStyle = BACKGROUND;
  ctx.fillRect(0, 0, canvas.clientWidth, canvas.clientHeight);
}

function valueRange(payload: ActivePayload): { min: number; max: number } {
  let { vMin: min, vMax: max } = payload.ranges;

  if (!(max > min)) {
    const mid = Number.isFinite(min) ? min : 0;
    min = mid - 1;
    max = mid + 1;
  }

  return { min, max };
}

export function forEachQuad(
  payload: ActivePayload,
  mode: DisplayMode,
  consume: QuadConsumer,
): void {
  const layers = sortLayers(payload.layers, true);

  for (const layer of layers) {
    const count = layer.x.length;
    if (count < 2) continue;

    if (mode === 1) {
      const subCells = 3;

      for (let i = 0; i < count - 1; i++) {
        const vtL = layer.vTop[i];
        const vbL = layer.vBot[i];
        const vtR = layer.vTop[i + 1];
        const vbR = layer.vBot[i + 1];

        const zTopL = layer.zTop[i];
        const zBotL = layer.zBot[i];
        const zTopR = layer.zTop[i + 1];
        const zBotR = layer.zBot[i + 1];
        const xL = layer.x[i];
        const xR = layer.x[i + 1];

        if (!Number.isFinite(xL) || !Number.isFinite(xR)) continue;

        for (let s = 0; s < subCells; s++) {
          const f0 = s / subCells;
          const f1 = (s + 1) / subCells;
          const fm = (f0 + f1) / 2;

          const z0L = zTopL + f0 * (zBotL - zTopL);
          const z1L = zTopL + f1 * (zBotL - zTopL);
          const z0R = zTopR + f0 * (zBotR - zTopR);
          const z1R = zTopR + f1 * (zBotR - zTopR);

          const value =
            (vtL + fm * (vbL - vtL) + vtR + fm * (vbR - vtR)) / 2;

          if (
            !Number.isFinite(value) ||
            !Number.isFinite(z0L) ||
            !Number.isFinite(z1L) ||
            !Number.isFinite(z0R) ||
            !Number.isFinite(z1R)
          ) {
            continue;
          }

          consume(xL, z0L, xR, z0R, xR, z1R, xL, z1L, value);
        }
      }
    } else {
      for (let i = 0; i < count - 1; i++) {
        const value = layer.vAver[i];
        const zTopL = layer.zTop[i];
        const zBotL = layer.zBot[i];
        const zTopR = layer.zTop[i + 1];
        const zBotR = layer.zBot[i + 1];
        const xL = layer.x[i];
        const xR = layer.x[i + 1];

        if (
          !Number.isFinite(value) ||
          !Number.isFinite(xL) ||
          !Number.isFinite(xR) ||
          !Number.isFinite(zTopL) ||
          !Number.isFinite(zBotL) ||
          !Number.isFinite(zTopR) ||
          !Number.isFinite(zBotR)
        ) {
          continue;
        }

        consume(xL, zTopL, xR, zTopR, xR, zBotR, xL, zBotL, value);
      }
    }
  }
}

function drawSectionFills(
  ctx: CanvasRenderingContext2D,
  area: PlotArea,
  payload: ActivePayload,
  mode: DisplayMode,
): void {
  const { min: vMin, max: vMax } = valueRange(payload);

  forEachQuad(payload, mode, (ax, ay, bx, by, cx, cy, dx, dy, value) => {
    const color = colorCss(normalize(value, vMin, vMax));

    ctx.fillStyle = color;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;

    ctx.beginPath();
    ctx.moveTo(xToPx(area, ax), yToPx(area, ay));
    ctx.lineTo(xToPx(area, bx), yToPx(area, by));
    ctx.lineTo(xToPx(area, cx), yToPx(area, cy));
    ctx.lineTo(xToPx(area, dx), yToPx(area, dy));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  });
}

export function drawSectionFills2D(
  canvas: HTMLCanvasElement,
  payload: ActivePayload | null,
  view: SectionView,
  mode: DisplayMode,
): void {
  const ctx = setupCanvas(canvas);
  clear(canvas, ctx);

  if (!payload) return;

  const area = sectionArea(canvas, view);

  ctx.save();
  ctx.beginPath();
  ctx.rect(area.left, area.top, area.width, area.height);
  ctx.clip();
  drawSectionFills(ctx, area, payload, mode);
  ctx.restore();
}

function drawBoundaries(
  ctx: CanvasRenderingContext2D,
  area: PlotArea,
  layers: LayerArrays[],
): void {
  const ordered = sortLayers(layers, true);
  const drawn = new Set<string>();

  ctx.lineWidth = 1.3;
  ctx.strokeStyle = 'rgba(35, 35, 35, 0.8)';

  for (const layer of ordered) {
    const count = layer.x.length;
    if (count < 2) continue;

    for (const depths of [layer.zTop, layer.zBot]) {
      const key = [
        layer.x[0].toFixed(3),
        layer.x[count - 1].toFixed(3),
        count,
        depths[0].toFixed(3),
        depths[count - 1].toFixed(3),
      ].join('|');

      if (drawn.has(key)) continue;
      drawn.add(key);

      ctx.beginPath();
      let started = false;

      for (let i = 0; i < count; i++) {
        const px = xToPx(area, layer.x[i]);
        const py = yToPx(area, depths[i]);

        if (!Number.isFinite(px) || !Number.isFinite(py)) {
          started = false;
          continue;
        }

        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }

      ctx.stroke();
    }
  }
}

export function drawOverlay(
  canvas: HTMLCanvasElement,
  payload: ActivePayload | null,
  view: SectionView,
  sliceX: number,
  hover: HoverState,
): void {
  const ctx = setupCanvas(canvas);
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);

  if (!payload) return;

  const area = sectionArea(canvas, view);

  drawAxes(ctx, area, 'X, m', 'Depth, m');

  ctx.save();
  ctx.beginPath();
  ctx.rect(area.left, area.top, area.width, area.height);
  ctx.clip();

  drawBoundaries(ctx, area, payload.layers);

  if (hover.visible) {
    const px = xToPx(area, hover.x);
    const py = yToPx(area, hover.z);

    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = 'rgba(255, 255, 90, 0.85)';
    ctx.lineWidth = 1;

    ctx.beginPath();
    ctx.moveTo(px, area.top);
    ctx.lineTo(px, area.top + area.height);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(area.left, py);
    ctx.lineTo(area.left + area.width, py);
    ctx.stroke();

    ctx.setLineDash([]);
  }

  const px = xToPx(area, sliceX);

  ctx.strokeStyle = '#ff5050';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px, area.top);
  ctx.lineTo(px, area.top + area.height);
  ctx.stroke();

  ctx.fillStyle = '#ff5050';
  ctx.fillRect(px - 4, area.top, 8, 11);

  ctx.restore();
}

export function drawColorbar(
  canvas: HTMLCanvasElement,
  payload: ActivePayload | null,
): void {
  const ctx = setupCanvas(canvas);
  clear(canvas, ctx);

  if (!payload) return;

  const width = canvas.clientWidth;
  const height = canvas.clientHeight;

  const barX = 14;
  const barW = 24;
  const barTop = 42;
  const barBottom = height - 34;
  const barH = Math.max(12, barBottom - barTop);

  const { min: vMin, max: vMax } = valueRange(payload);

  drawVerticalGradient(
    ctx,
    barX,
    barTop,
    barW,
    barH,
    COLORMAP_STOPS.map(([offset, rgb]) => [
      offset,
      `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`,
    ]),
  );

  ctx.strokeStyle = '#6f6f6f';
  ctx.lineWidth = 1;
  ctx.strokeRect(barX, barTop, barW, barH);

  ctx.font = '11px "Segoe UI", sans-serif';
  ctx.fillStyle = '#dddddd';
  ctx.strokeStyle = '#9a9a9a';

  const ticks = niceTicks(vMin, vMax, 5);

  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';

  for (const tick of ticks) {
    const t = normalize(tick, vMin, vMax);
    const py = barTop + (1 - t) * barH;

    ctx.beginPath();
    ctx.moveTo(barX + barW - 4, py);
    ctx.lineTo(barX + barW, py);
    ctx.stroke();

    ctx.fillText(formatValue(tick), barX + barW + 7, py);
  }

  if (payload.unit) {
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = '#e0e0e0';
    ctx.fillText(payload.unit, barX - 2, barTop - 8);
  }

  ctx.fillStyle = '#8d8d8d';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'bottom';
  ctx.fillText('Value', width / 2, 14);
}

export function drawProfile(
  canvas: HTMLCanvasElement,
  payload: ActivePayload | null,
  view: SectionView,
  sliceX: number,
  mode: DisplayMode,
): void {
  const ctx = setupCanvas(canvas);
  clear(canvas, ctx);

  if (!payload) return;

  const { min: vMin, max: vMax } = valueRange(payload);

  const area = plotArea(canvas, PROFILE_MARGINS, vMin, vMax, view.zMin, view.zMax);

  drawAxes(ctx, area, `Value [${payload.unit}]`, 'Depth, m');

  ctx.save();
  ctx.beginPath();
  ctx.rect(area.left, area.top, area.width, area.height);
  ctx.clip();

  const layers = sortLayers(payload.layers);

  ctx.strokeStyle = 'rgba(130, 130, 130, 0.6)';
  ctx.lineWidth = 0.8;

  const drawnDepths = new Set<number>();

  for (const layer of layers) {
    const index = nearestIndex(layer, sliceX);
    if (index === null) continue;

    for (const depth of [layer.zTop[index], layer.zBot[index]]) {
      if (!Number.isFinite(depth)) continue;

      const rounded = Math.round(depth * 10) / 10;
      if (drawnDepths.has(rounded)) continue;
      drawnDepths.add(rounded);

      const py = yToPx(area, depth);

      ctx.beginPath();
      ctx.moveTo(area.left, py);
      ctx.lineTo(area.left + area.width, py);
      ctx.stroke();
    }
  }

  ctx.strokeStyle = '#64c8ff';
  ctx.lineWidth = 2;
  ctx.lineCap = 'round';

  for (const layer of layers) {
    const index = nearestIndex(layer, sliceX);
    if (index === null) continue;

    const zTop = layer.zTop[index];
    const zBot = layer.zBot[index];

    if (!Number.isFinite(zTop) || !Number.isFinite(zBot)) continue;

    ctx.beginPath();

    if (mode === 0) {
      const value = layer.vAver[index];
      if (!Number.isFinite(value)) continue;

      const px = xToPx(area, value);
      ctx.moveTo(px, yToPx(area, zTop));
      ctx.lineTo(px, yToPx(area, zBot));
    } else {
      const vTop = layer.vTop[index];
      const vBot = layer.vBot[index];

      if (!Number.isFinite(vTop) || !Number.isFinite(vBot)) continue;

      ctx.moveTo(xToPx(area, vTop), yToPx(area, zTop));
      ctx.lineTo(xToPx(area, vBot), yToPx(area, zBot));
    }

    ctx.stroke();
  }

  ctx.restore();
}

export function floatView(bytes: Uint8Array, length: number): Float32Array {
  if (bytes.byteOffset % 4 === 0) {
    return new Float32Array(bytes.buffer, bytes.byteOffset, length);
  }

  const copy = bytes.slice();
  return new Float32Array(copy.buffer, 0, length);
}

export function drawBurialField2D(
  canvas: HTMLCanvasElement,
  payload: BurialPayload | null,
  view?: BurialView | null,
): void {
  const ctx = setupCanvas(canvas);
  clear(canvas, ctx);

  if (!payload || payload.nAge === 0 || payload.nDepth === 0) return;

  const geometry = burialGeometry(canvas, payload, view);
  const { area } = geometry;

  const field = floatView(payload.field, payload.nAge * payload.nDepth);
  const lut = colormapLut();

  const image = document.createElement('canvas');
  image.width = payload.nAge;
  image.height = payload.nDepth;

  const imageCtx = image.getContext('2d');
  if (!imageCtx) return;

  const imageData = imageCtx.createImageData(payload.nAge, payload.nDepth);
  const data = imageData.data;

  for (let ageIndex = 0; ageIndex < payload.nAge; ageIndex++) {
    const column = payload.nAge - 1 - ageIndex;

    for (let depthIndex = 0; depthIndex < payload.nDepth; depthIndex++) {
      const value = field[ageIndex * payload.nDepth + depthIndex];
      const offset = (depthIndex * payload.nAge + column) * 4;

      if (!Number.isFinite(value)) {
        data[offset + 3] = 0;
        continue;
      }

      const t = normalize(value, payload.vMin, payload.vMax);
      const lutIndex = Math.round(t * 255) * 3;

      data[offset] = lut[lutIndex];
      data[offset + 1] = lut[lutIndex + 1];
      data[offset + 2] = lut[lutIndex + 2];
      data[offset + 3] = 255;
    }
  }

  imageCtx.putImageData(imageData, 0, 0);

  ctx.imageSmoothingEnabled = true;

  if (view) {
    const range = burialIndexRange(payload, view);
    const sx = payload.nAge - 1 - range.ageMaxIndex;
    const sw = Math.max(1e-3, range.ageMaxIndex - range.ageMinIndex);
    const sy = range.depthMinIndex;
    const sh = Math.max(1e-3, range.depthMaxIndex - range.depthMinIndex);
    ctx.drawImage(image, sx, sy, sw, sh, area.left, area.top, area.width, area.height);
    return;
  }

  ctx.drawImage(image, area.left, area.top, area.width, area.height);
}

export function drawBurialOverlay(
  canvas: HTMLCanvasElement,
  payload: BurialPayload | null,
  view?: BurialView | null,
  hover?: BurialHover | null,
): void {
  const ctx = setupCanvas(canvas);
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);

  if (!payload) return;

  ctx.font = '13px "Segoe UI", sans-serif';
  ctx.fillStyle = '#dddddd';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';

  if (payload.nAge === 0 || payload.nDepth === 0) {
    ctx.fillText('Нет данных для burial plot при выбранном X', 24, 26);
    return;
  }

  const geometry = burialGeometry(canvas, payload, view);
  const { area, ageMin, ageMax, depthMin, depthMax } = geometry;

  const ageTicks = niceTicks(ageMin, ageMax, 7);
  const depthTicks = niceTicks(depthMin, depthMax, 6);

  ctx.font = '11px "Segoe UI", sans-serif';
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
  ctx.lineWidth = 1;

  ctx.fillStyle = '#b5b5b5';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';

  for (const age of ageTicks) {
    const px = geometry.ageToX(age);

    ctx.beginPath();
    ctx.moveTo(px, area.top);
    ctx.lineTo(px, area.top + area.height);
    ctx.stroke();

    ctx.fillText(formatValue(age), px, area.top + area.height + 7);
  }

  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  for (const depth of depthTicks) {
    const py = geometry.depthToY(depth);

    ctx.beginPath();
    ctx.moveTo(area.left, py);
    ctx.lineTo(area.left + area.width, py);
    ctx.stroke();

    ctx.fillText(formatValue(depth), area.left - 9, py);
  }

  ctx.strokeStyle = '#4a4a4a';
  ctx.strokeRect(area.left, area.top, area.width, area.height);

  ctx.strokeStyle = 'rgba(0, 0, 0, 0.85)';
  ctx.lineWidth = 1.1;

  ctx.save();
  ctx.beginPath();
  ctx.rect(area.left, area.top, area.width, area.height);
  ctx.clip();

  for (const horizon of payload.horizons) {
    for (const depths of [horizon.zTop, horizon.zBot]) {
      ctx.beginPath();
      let started = false;

      for (let i = 0; i < horizon.t.length; i++) {
        const px = geometry.ageToX(horizon.t[i]);
        const py = geometry.depthToY(depths[i]);

        if (!Number.isFinite(px) || !Number.isFinite(py)) {
          started = false;
          continue;
        }

        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }

      ctx.stroke();
    }
  }

  ctx.restore();

  if (hover) {
    const inside =
      hover.px >= area.left &&
      hover.px <= area.left + area.width &&
      hover.py >= area.top &&
      hover.py <= area.top + area.height;

    if (inside) {
      ctx.save();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1;

      ctx.beginPath();
      ctx.moveTo(hover.px, area.top);
      ctx.lineTo(hover.px, area.top + area.height);
      ctx.moveTo(area.left, hover.py);
      ctx.lineTo(area.left + area.width, hover.py);
      ctx.stroke();
      ctx.restore();

      const value = burialValueAt(payload, hover.age, hover.depth);
      const unit = payload.unit ? ` ${payload.unit}` : '';
      const lines = [
        `Возраст: ${formatValue(hover.age)} млн лет`,
        `Глубина: ${formatValue(hover.depth)} м`,
        `Значение: ${Number.isFinite(value) ? formatValue(value) : '—'}${unit}`,
      ];

      ctx.save();
      ctx.font = '11px "Segoe UI", sans-serif';
      const width = Math.max(...lines.map((line) => ctx.measureText(line).width)) + 16;
      const height = lines.length * 16 + 10;
      let boxX = hover.px + 14;
      let boxY = hover.py + 14;

      if (boxX + width > area.left + area.width) boxX = hover.px - width - 14;
      if (boxY + height > area.top + area.height) boxY = hover.py - height - 14;

      ctx.fillStyle = 'rgba(20, 20, 20, 0.94)';
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.18)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.rect(boxX, boxY, width, height);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#e8e8e8';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      lines.forEach((line, index) => {
        ctx.fillText(line, boxX + 8, boxY + 7 + index * 16);
      });
      ctx.restore();
    }
  }

  ctx.fillStyle = '#e4e4e4';
  ctx.font = '13px "Segoe UI", sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText(payload.title, area.left, 16);

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText('Возраст, млн лет', area.left + area.width / 2, canvas.clientHeight - 28);

  ctx.save();
  ctx.translate(18, area.top + area.height / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('Глубина, м', 0, 0);
  ctx.restore();

  const barX = canvas.clientWidth - 58;
  const barY = area.top;
  const barW = 18;
  const barH = area.height;

  drawVerticalGradient(
    ctx,
    barX,
    barY,
    barW,
    barH,
    COLORMAP_STOPS.map(([offset, rgb]) => [
      offset,
      `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`,
    ]),
  );

  ctx.strokeStyle = '#6f6f6f';
  ctx.strokeRect(barX, barY, barW, barH);

  ctx.font = '11px "Segoe UI", sans-serif';
  ctx.fillStyle = '#dddddd';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';

  for (const tick of niceTicks(payload.vMin, payload.vMax, 5)) {
    const t = normalize(tick, payload.vMin, payload.vMax);
    const py = barY + (1 - t) * barH;

    ctx.beginPath();
    ctx.moveTo(barX + barW - 4, py);
    ctx.lineTo(barX + barW, py);
    ctx.stroke();

    ctx.fillText(formatValue(tick), barX + barW + 6, py);
  }

  if (payload.unit) {
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(payload.unit, barX - 2, barY - 6);
  }
}

export function defaultView(
  payload: ActivePayload,
  previousSlice: number,
): { view: SectionView; sliceX: number } {
  const extent = xExtent(payload.layers);
  const view: SectionView = {
    xMin: extent.min,
    xMax: extent.max,
    zMin: payload.ranges.zMin,
    zMax: payload.ranges.zMax,
  };

  const center = (view.xMin + view.xMax) / 2;
  let sliceX = Number.isFinite(previousSlice) ? previousSlice : center;

  if (sliceX < view.xMin || sliceX > view.xMax) {
    sliceX = center;
  }

  return { view, sliceX };
}
