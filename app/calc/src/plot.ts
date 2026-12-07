export interface Margins {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface PlotArea {
  left: number;
  top: number;
  width: number;
  height: number;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
}

export const FONT = '11px "Segoe UI", "Inter", sans-serif';
export const AXIS_COLOR = '#9a9a9a';
export const GRID_COLOR = 'rgba(255, 255, 255, 0.08)';

export function setupCanvas(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(1, canvas.clientWidth);
  const height = Math.max(1, canvas.clientHeight);

  const pixelWidth = Math.round(width * dpr);
  const pixelHeight = Math.round(height * dpr);

  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D context is unavailable');

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

export function plotArea(
  canvas: HTMLElement,
  margins: Margins,
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number,
): PlotArea {
  const width = Math.max(12, canvas.clientWidth - margins.left - margins.right);
  const height = Math.max(12, canvas.clientHeight - margins.top - margins.bottom);

  return {
    left: margins.left,
    top: margins.top,
    width,
    height,
    xMin: xMax > xMin ? xMin : xMin - 1,
    xMax: xMax > xMin ? xMax : xMin + 1,
    yMin: yMax > yMin ? yMin : yMin - 1,
    yMax: yMax > yMin ? yMax : yMin + 1,
  };
}

export function xToPx(area: PlotArea, x: number): number {
  return area.left + ((x - area.xMin) / (area.xMax - area.xMin)) * area.width;
}

export function yToPx(area: PlotArea, y: number): number {
  return area.top + ((y - area.yMin) / (area.yMax - area.yMin)) * area.height;
}

export function pxToX(area: PlotArea, px: number): number {
  return area.xMin + ((px - area.left) / area.width) * (area.xMax - area.xMin);
}

export function pxToY(area: PlotArea, py: number): number {
  return area.yMin + ((py - area.top) / area.height) * (area.yMax - area.yMin);
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function formatValue(value: number, precision = 4): string {
  if (!Number.isFinite(value)) return '—';
  if (value === 0) return '0';

  const exp = Math.floor(Math.log10(Math.abs(value)));

  if (exp < -4 || exp >= precision) {
    return value
      .toExponential(Math.max(0, precision - 1))
      .replace(/\.?0+e/, 'e')
      .replace('e+', 'e');
  }

  const decimals = Math.max(0, precision - 1 - exp);
  const fixed = value.toFixed(decimals);
  return fixed.includes('.') ? fixed.replace(/0+$/, '').replace(/\.$/, '') : fixed;
}

export function niceTicks(min: number, max: number, count = 6): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  if (min === max) return [min];

  const span = max - min;
  const rough = span / Math.max(1, count);
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const normalized = rough / magnitude;

  let step: number;
  if (normalized >= 7.5) step = 10 * magnitude;
  else if (normalized >= 3.5) step = 5 * magnitude;
  else if (normalized >= 1.5) step = 2 * magnitude;
  else step = magnitude;

  const start = Math.ceil(min / step) * step;
  const ticks: number[] = [];

  for (let value = start; value <= max + step * 1e-6; value += step) {
    ticks.push(value);
  }

  return ticks;
}

export function drawAxes(
  ctx: CanvasRenderingContext2D,
  area: PlotArea,
  xLabel: string,
  yLabel: string,
): void {
  const xTicks = niceTicks(area.xMin, area.xMax, 7);
  const yTicks = niceTicks(area.yMin, area.yMax, 6);

  ctx.save();
  ctx.font = FONT;
  ctx.lineWidth = 1;

  ctx.strokeStyle = GRID_COLOR;
  for (const tick of xTicks) {
    const px = xToPx(area, tick);
    if (px < area.left || px > area.left + area.width) continue;
    ctx.beginPath();
    ctx.moveTo(px, area.top);
    ctx.lineTo(px, area.top + area.height);
    ctx.stroke();
  }

  for (const tick of yTicks) {
    const py = yToPx(area, tick);
    if (py < area.top || py > area.top + area.height) continue;
    ctx.beginPath();
    ctx.moveTo(area.left, py);
    ctx.lineTo(area.left + area.width, py);
    ctx.stroke();
  }

  ctx.fillStyle = AXIS_COLOR;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';

  for (const tick of xTicks) {
    const px = xToPx(area, tick);
    if (px < area.left || px > area.left + area.width) continue;
    ctx.fillText(formatValue(tick), px, area.top + area.height + 7);
  }

  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  for (const tick of yTicks) {
    const py = yToPx(area, tick);
    if (py < area.top || py > area.top + area.height) continue;
    ctx.fillText(formatValue(tick), area.left - 9, py);
  }

  ctx.strokeStyle = '#4a4a4a';
  ctx.strokeRect(area.left, area.top, area.width, area.height);

  ctx.fillStyle = '#d6d6d6';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText(xLabel, area.left + area.width / 2, area.top + area.height + 26);

  ctx.save();
  ctx.translate(18, area.top + area.height / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();

  ctx.restore();
}

export function drawVerticalGradient(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  stops: Array<[number, string]>,
): void {
  const gradient = ctx.createLinearGradient(0, y, 0, y + height);
  for (const [offset, color] of stops) {
    gradient.addColorStop(clamp(1 - offset, 0, 1), color);
  }
  ctx.fillStyle = gradient;
  ctx.fillRect(x, y, width, height);
}
