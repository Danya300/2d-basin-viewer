import { invoke } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';

import type {
  ActivePayload,
  BurialPayload,
  DisplayMode,
  FileBlob,
  LoadFile,
  QueryResult,
  SolveResult,
  Summary,
  WorkerRequest,
  WorkerResponse,
} from './types';
import { runGpuBench } from './gpu_bench';
import { hitLayer } from './layers';
import { formatValue, pxToX, pxToY, xToPx, clamp } from './plot';
import {
  burialAgeAt,
  burialDepthAt,
  burialFullView,
  burialGeometry,
  defaultView,
  drawBurialOverlay,
  drawColorbar,
  drawOverlay,
  drawProfile,
  sectionArea,
  type BurialHover,
  type BurialView,
  type HoverState,
  type SectionView,
} from './renderer';
import { CanvasFillRenderer, type FillRenderer } from './fills';
import { createFillRenderer } from './gpu';

function byId<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Element not found: #${id}`);
  return element as T;
}

const folderButton = byId<HTMLButtonElement>('folderButton');
const filesButton = byId<HTMLButtonElement>('filesButton');
const folderLabel = byId<HTMLSpanElement>('folderLabel');
const propSelect = byId<HTMLSelectElement>('propSelect');
const prevButton = byId<HTMLButtonElement>('prevButton');
const nextButton = byId<HTMLButtonElement>('nextButton');
const timeLabel = byId<HTMLSpanElement>('timeLabel');
const modeSelect = byId<HTMLSelectElement>('modeSelect');
const burialButton = byId<HTMLButtonElement>('burialButton');
const resetButton = byId<HTMLButtonElement>('resetButton');
const statusElement = byId<HTMLSpanElement>('status');
const progressPanel = byId<HTMLDivElement>('progressPanel');
const progressLabel = byId<HTMLDivElement>('progressLabel');
const progressFill = byId<HTMLDivElement>('progressFill');
const infoElement = byId<HTMLDivElement>('info');
const backendBadge = byId<HTMLSpanElement>('backendBadge');

const content = byId<HTMLDivElement>('content');
const sectionCanvas = byId<HTMLCanvasElement>('sectionCanvas');
const overlayCanvas = byId<HTMLCanvasElement>('overlayCanvas');
const colorbarCanvas = byId<HTMLCanvasElement>('colorbarCanvas');
const profileCanvas = byId<HTMLCanvasElement>('profileCanvas');

const burialDialog = byId<HTMLDialogElement>('burialDialog');
const burialCanvas = byId<HTMLCanvasElement>('burialCanvas');
const burialOverlayCanvas = byId<HTMLCanvasElement>('burialOverlayCanvas');
const burialClose = byId<HTMLButtonElement>('burialClose');
const dropOverlay = byId<HTMLDivElement>('dropOverlay');
const settingsButton = byId<HTMLButtonElement>('settingsButton');
const settingsDialog = byId<HTMLDialogElement>('settingsDialog');
const settingsClose = byId<HTMLButtonElement>('settingsClose');
const computeButton = byId<HTMLButtonElement>('computeButton');
const calibratedCheck = byId<HTMLInputElement>('calibratedCheck');
const cpuEngineButton = byId<HTMLButtonElement>('cpuEngineButton');
const gpuWgpuEngineButton = byId<HTMLButtonElement>('gpuWgpuEngineButton');
const gpuEngineButton = byId<HTMLButtonElement>('gpuEngineButton');
const engineStatus = byId<HTMLParagraphElement>('engineStatus');
const preloadButton = byId<HTMLButtonElement>('preloadButton');
const queryButton = byId<HTMLButtonElement>('queryButton');
const fileList = byId<HTMLUListElement>('fileList');
const queryDialog = byId<HTMLDialogElement>('queryDialog');
const queryInput = byId<HTMLTextAreaElement>('queryInput');
const queryEngine = byId<HTMLSelectElement>('queryEngine');
const queryRun = byId<HTMLButtonElement>('queryRun');
const queryStatus = byId<HTMLSpanElement>('queryStatus');
const queryResult = byId<HTMLDivElement>('queryResult');
const queryClose = byId<HTMLButtonElement>('queryClose');

settingsButton.addEventListener('click', () => settingsDialog.showModal());
settingsClose.addEventListener('click', () => settingsDialog.close());

preloadButton.addEventListener('click', () => {
  preloadButton.disabled = true;
  worker.postMessage({ type: 'PRELOAD' } satisfies WorkerRequest);
});

queryButton.addEventListener('click', () => {
  queryDialog.showModal();
  queryInput.focus();
  queryInput.select();

  if (!sqlReady && !sqlLoading) {
    void ensureSqlDataset();
  }
});

queryClose.addEventListener('click', () => queryDialog.close());
queryRun.addEventListener('click', runQuery);

queryInput.addEventListener('keydown', (event: KeyboardEvent) => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
    event.preventDefault();
    runQuery();
  }
});

computeButton.addEventListener('click', async () => {
  if (!summary || currentPaths.length === 0) return;

  computeButton.disabled = true;
  const engineLabel = computeGpu ? 'GPU (wgpu), эксперимент' : 'CPU (Rust)';
  const progressText =
    `Расчёт 2D-модели: ${engineLabel}${calibratedCheck.checked ? ', калибровка' : ''}…`;
  setStatus(progressText);
  showProgress(progressText);

  try {
    const result = await invoke<SolveResult>('viewer_solve', {
      paths: currentPaths,
      outDir: null,
      calibrated: calibratedCheck.checked,
      gpu: computeGpu,
    });

    currentPaths = Array.from(new Set([...currentPaths, ...result.files]));
    setStatus(`Готово (${result.engine}): ${result.outDir}`);
    await loadPaths(currentPaths);
  } catch (error) {
    setStatus(`Ошибка: ${String(error)}`);
  } finally {
    hideProgress();
    computeButton.disabled = false;
    updateComputeButton();
  }
});

let worker: Worker;

let fills: FillRenderer | null = null;

let summary: Summary | null = null;
let active: ActivePayload | null = null;
let currentPaths: string[] = [];
let sqlReady = false;
let sqlLoading = false;
let sqlRequestId = 0;
let pyodideReady = false;
let computeGpu = false;

cpuEngineButton.addEventListener('click', () => {
  computeGpu = false;
  updateComputeButton();
  engineStatus.textContent = 'Выбран CPU (Rust). Нажмите «Посчитать (CPU)» в панели сверху.';
  settingsDialog.close();
});

gpuWgpuEngineButton.addEventListener('click', () => {
  computeGpu = true;
  updateComputeButton();
  engineStatus.textContent =
    'Выбран GPU (wgpu), экспериментально. Нажмите «Посчитать (GPU wgpu)» в панели сверху.';
  settingsDialog.close();
});

gpuEngineButton.addEventListener('click', async () => {
  gpuEngineButton.disabled = true;
  engineStatus.textContent = 'GPU.js: загрузка модуля…';

  try {
    await new Promise<void>((resolve) => window.setTimeout(resolve, 0));
    engineStatus.textContent = 'GPU.js: запуск бенчмарка…';
    await new Promise<void>((resolve) => window.setTimeout(resolve, 0));

    const result = await runGpuBench(active);
    if (result.gpuMs === null) {
      engineStatus.textContent =
        `GPU.js: GPU недоступен (${result.error ?? 'неизвестная ошибка'}). ` +
        `CPU-бенчмарк: ${result.cpuMs.toFixed(1)} мс; сетка ${result.nx}×${result.nz}.`;
    } else {
      const ratio = result.cpuMs / result.gpuMs;
      engineStatus.textContent =
        `GPU.js: ${result.gpuMs.toFixed(1)} мс, CPU-JS: ${result.cpuMs.toFixed(1)} мс, ` +
        `отношение ${ratio.toFixed(2)}×; сетка ${result.nx}×${result.nz}, ` +
        `${result.steps} шагов. Backend: ${result.backend}; Renderer: ${result.renderer}.`;
    }
  } catch (error) {
    engineStatus.textContent = `GPU.js: ошибка: ${String(error)}`;
  } finally {
    gpuEngineButton.disabled = false;
  }
});

updateComputeButton();

let currentProp = '';
let currentTimes: number[] = [];
let timeIndex = 0;
let displayMode: DisplayMode = 0;

let view: SectionView = { xMin: 0, xMax: 1, zMin: 0, zMax: 1 };
let sliceX = Number.NaN;

const hover: HoverState = { visible: false, x: 0, z: 0 };

let activeRequestId = 0;
let burialRequestId = 0;
let queryRequestId = 0;
let lastBurial: BurialPayload | null = null;
let burialView: BurialView | null = null;
let burialHover: BurialHover | null = null;
let burialDragging = false;
let burialDragStart = { px: 0, py: 0, ageMin: 0, ageMax: 0, depthMin: 0, depthMax: 0 };

type DragMode = 'none' | 'slice' | 'pan';

let dragMode: DragMode = 'none';
let dragStart = {
  px: 0,
  py: 0,
  xMin: 0,
  xMax: 0,
  zMin: 0,
  zMax: 0,
  width: 1,
  height: 1,
};

function setStatus(text: string): void {
  statusElement.textContent = text;
  statusElement.title = text;
}

function showProgress(label: string, current?: number, total?: number): void {
  progressPanel.hidden = false;
  progressLabel.textContent = label;
  progressLabel.title = label;

  if (current !== undefined && total !== undefined && total > 0) {
    progressPanel.classList.remove('indeterminate');
    const percent = Math.min(100, Math.max(0, (current / total) * 100));
    progressFill.style.width = `${percent}%`;
  } else {
    progressPanel.classList.add('indeterminate');
    progressFill.style.width = '';
  }
}

function hideProgress(): void {
  progressPanel.hidden = true;
  progressPanel.classList.remove('indeterminate');
  progressFill.style.width = '0%';
  progressLabel.textContent = '';
  progressLabel.title = '';
}

function updateComputeButton(): void {
  computeButton.textContent = computeGpu ? 'Посчитать (GPU wgpu)' : 'Посчитать (CPU)';
  computeButton.title = computeGpu
    ? 'Пересчитать 2D-модель на GPU (wgpu, экспериментально)'
    : 'Пересчитать 2D-модель на CPU (Rust)';
  cpuEngineButton.classList.toggle('active', !computeGpu);
  gpuWgpuEngineButton.classList.toggle('active', computeGpu);
}

function currentTime(): number | undefined {
  return currentTimes[timeIndex];
}

function setControlsEnabled(enabled: boolean): void {
  propSelect.disabled = !enabled;
  modeSelect.disabled = !enabled;
  updateTimeUi();
  burialButton.disabled = !active;
}

function updateTimeUi(): void {
  if (currentTimes.length === 0) {
    timeLabel.textContent = '—';
    prevButton.disabled = true;
    nextButton.disabled = true;
    return;
  }

  prevButton.disabled = timeIndex <= 0;
  nextButton.disabled = timeIndex >= currentTimes.length - 1;
  timeLabel.textContent = `${formatValue(currentTimes[timeIndex])} Ma`;
}

function nearestTimeIndex(times: number[], target: number): number {
  let best = 0;
  let bestDiff = Infinity;

  for (let i = 0; i < times.length; i++) {
    const diff = Math.abs(times[i] - target);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = i;
    }
  }

  return best;
}

function drawAll(): void {
  if (fills) {
    fills.section(sectionCanvas, active, view, displayMode);
  }

  drawOverlay(overlayCanvas, active, view, sliceX, hover);
  drawColorbar(colorbarCanvas, active);
  drawProfile(profileCanvas, active, view, sliceX, displayMode);
}

function redrawView(): void {
  if (!active) return;

  if (fills) fills.section(sectionCanvas, active, view, displayMode);

  drawOverlay(overlayCanvas, active, view, sliceX, hover);
  drawProfile(profileCanvas, active, view, sliceX, displayMode);
}

function drawBurialNow(payload: BurialPayload): void {
  if (!fills) return;

  fills.burial(burialCanvas, payload, burialView);
  drawBurialOverlay(burialOverlayCanvas, payload, burialView, burialHover);
}

function applyBurial(payload: BurialPayload): void {
  const raw = payload.field as unknown;
  if (!(raw instanceof Uint8Array)) {
    payload.field = new Uint8Array(raw as number[]);
  }

  lastBurial = payload;
  burialView = burialFullView(lastBurial);
  burialHover = null;
  burialButton.disabled = false;
  setStatus('');
  hideProgress();

  if (!burialDialog.open) {
    burialDialog.showModal();
  }

  requestAnimationFrame(() => {
    if (lastBurial) drawBurialNow(lastBurial);
  });
}

function clampBurialView(payload: BurialPayload, next: BurialView): BurialView {
  const full = burialFullView(payload);
  const ageSpan = full.ageMax - full.ageMin || 1;
  const depthSpan = full.depthMax - full.depthMin || 1;
  const minAge = Math.max(ageSpan * 1e-3, 1e-6);
  const minDepth = Math.max(depthSpan * 1e-3, 1e-6);

  const ageLo = Math.max(full.ageMin, Math.min(full.ageMax - minAge, next.ageMin));
  const ageHi = Math.min(full.ageMax, Math.max(full.ageMin + minAge, next.ageMax));
  const depthLo = Math.max(
    full.depthMin,
    Math.min(full.depthMax - minDepth, next.depthMin),
  );
  const depthHi = Math.min(
    full.depthMax,
    Math.max(full.depthMin + minDepth, next.depthMax),
  );

  return { ageMin: ageLo, ageMax: ageHi, depthMin: depthLo, depthMax: depthHi };
}

function updateInfo(): void {
  if (!active || !hover.visible) {
    infoElement.textContent = '';
    return;
  }

  const hit = hitLayer(active.layers, hover.x, hover.z);

  if (!hit) {
    infoElement.textContent =
      `X = ${formatValue(hover.x)} m  |  Depth = ${formatValue(hover.z)} m`;
    return;
  }

  const unit = active.unit ? ` ${active.unit}` : '';
  infoElement.textContent =
    `X = ${formatValue(hover.x)} m  |  Depth = ${formatValue(hover.z)} m  |  ` +
    `${hit.layer.name}  |  Value = ${formatValue(hit.vAver)}${unit}`;
}

function requestActive(): void {
  if (!summary || currentTimes.length === 0) return;

  const requestId = ++activeRequestId;

  invoke<ActivePayload>('viewer_active', {
    prop: currentProp,
    time: currentTimes[timeIndex],
  })
    .then((payload) => {
      if (requestId === activeRequestId) {
        setActive(payload);
      }
    })
    .catch((error) => {
      setStatus(`Ошибка: ${String(error)}`);
    });
}

function applyProperty(prop: string, keepTime: boolean): void {
  const previousTime = currentTime();

  currentProp = prop;
  currentTimes = summary?.times[prop] ?? [];

  if (keepTime && previousTime !== undefined && currentTimes.length > 0) {
    timeIndex = nearestTimeIndex(currentTimes, previousTime);
  } else {
    timeIndex = 0;
  }

  updateTimeUi();
  updateFileSelection();
  requestActive();
}

function setActive(payload: ActivePayload): void {
  active = payload;

  const next = defaultView(payload, sliceX);
  view = next.view;
  sliceX = next.sliceX;

  burialButton.disabled = false;
  computeButton.disabled = false;
  queryButton.disabled = !pyodideReady;
  setStatus('');
  drawAll();
}

function applySummary(payload: Summary): void {
  summary = payload;

  propSelect.innerHTML = '';

  if (payload.properties.length === 0) {
    renderFileList(payload);
    setControlsEnabled(false);
    queryButton.disabled = true;
    setStatus('В выбранной папке нет подходящих .xlsx файлов');
    return;
  }

  const previousProp = payload.properties.includes(currentProp)
    ? currentProp
    : payload.properties[0];

  for (const property of payload.properties) {
    const option = document.createElement('option');
    option.value = property;
    option.textContent = property;
    propSelect.appendChild(option);
  }

  propSelect.value = previousProp;

  renderFileList(payload);
  setControlsEnabled(true);
  applyProperty(previousProp, false);

  if (payload.skipped.length > 0) {
    console.warn(
      'Пропущенные файлы:',
      payload.skipped.map((item) => `${item.name} (${item.reason})`).join(', '),
    );
  }
}

function renderFileList(payload: Summary): void {
  fileList.innerHTML = '';

  for (const property of payload.properties) {
    const item = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.prop = property;
    button.textContent = property;

    const meta = document.createElement('span');
    meta.className = 'file-meta';
    const unit = payload.units[property] ?? '';
    const times = payload.times[property]?.length ?? 0;
    meta.textContent = `${times} эпох${unit ? ` · ${unit}` : ''}`;
    button.appendChild(meta);

    button.addEventListener('click', () => {
      propSelect.value = property;
      applyProperty(property, true);
    });

    item.appendChild(button);
    fileList.appendChild(item);
  }

  for (const skipped of payload.skipped) {
    const item = document.createElement('li');
    item.className = 'skipped';
    item.textContent = skipped.name;
    item.title = skipped.reason;
    fileList.appendChild(item);
  }

  if (payload.properties.length === 0 && payload.skipped.length === 0) {
    const item = document.createElement('li');
    item.className = 'skipped';
    item.textContent = 'Нет .xlsx';
    fileList.appendChild(item);
  }

  updateFileSelection();
}

function updateFileSelection(): void {
  for (const button of fileList.querySelectorAll<HTMLButtonElement>(
    'button[data-prop]',
  )) {
    button.classList.toggle('active', button.dataset.prop === currentProp);
  }
}

function runQuery(): void {
  if (!summary) return;
  if (!sqlReady) {
    queryStatus.textContent = sqlLoading
      ? 'Dataset ещё загружается…'
      : 'Dataset не загружен';
    return;
  }

  const sql = queryInput.value.trim();
  if (!sql) {
    queryStatus.textContent = 'Пустой запрос';
    return;
  }

  const id = ++queryRequestId;
  queryRun.disabled = true;
  queryStatus.textContent = 'Выполняю…';

  const engine = queryEngine.value === 'polars' ? 'polars' : 'duckdb';

  worker.postMessage({
    type: 'QUERY',
    id,
    request: { sql, limit: 200, engine },
  } satisfies WorkerRequest);
}

function renderQueryResult(payload: QueryResult): void {
  queryResult.innerHTML = '';

  if (payload.error) {
    const message = document.createElement('div');
    message.className = 'error';
    message.textContent = payload.error;
    queryResult.appendChild(message);
    queryStatus.textContent = 'Ошибка';
    return;
  }

  if (payload.columns.length === 0) {
    const message = document.createElement('div');
    message.className = 'message';
    message.textContent = 'Запрос выполнен';
    queryResult.appendChild(message);
    queryStatus.textContent = '0 строк';
    return;
  }

  const table = document.createElement('table');
  const head = document.createElement('thead');
  const headRow = document.createElement('tr');

  for (const column of payload.columns) {
    const cell = document.createElement('th');
    cell.textContent = column;
    headRow.appendChild(cell);
  }

  head.appendChild(headRow);
  table.appendChild(head);

  const body = document.createElement('tbody');
  for (const row of payload.rows) {
    const tableRow = document.createElement('tr');
    for (const value of row) {
      const cell = document.createElement('td');
      cell.textContent = value === null ? 'NULL' : String(value);
      if (value === null) {
        cell.style.color = '#8d8d8d';
      }
      tableRow.appendChild(cell);
    }
    body.appendChild(tableRow);
  }

  table.appendChild(body);
  queryResult.appendChild(table);
  queryStatus.textContent = `${payload.rowCount} строк${
    payload.truncated ? ' (лимит)' : ''
  }`;
}

function decodeBase64(data: string): Uint8Array {
  const binary = atob(data);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index++) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}

async function loadPaths(paths: string[]): Promise<void> {
  if (paths.length === 0) return;

  const label =
    paths.length === 1
      ? (paths[0].split(/[\\/]/).filter(Boolean).pop() ?? paths[0])
      : `${paths.length} файл(ов)`;

  currentPaths = paths;
  sqlReady = false;
  sqlLoading = false;
  sqlRequestId += 1;
  queryRun.disabled = false;
  queryStatus.textContent = '';
  folderLabel.textContent = label;
  folderLabel.title = paths.join('\n');

  const progressText = `Чтение данных: ${label}…`;
  setStatus(progressText);
  showProgress(progressText);

  try {
    const summary = await invoke<Summary>('viewer_load', { paths });
    applySummary(summary);
  } catch (error) {
    setStatus(`Ошибка чтения файлов: ${String(error)}`);
  } finally {
    hideProgress();
  }
}

async function ensureSqlDataset(): Promise<void> {
  if (sqlReady || sqlLoading || currentPaths.length === 0) return;

  const requestId = ++sqlRequestId;
  sqlLoading = true;
  queryRun.disabled = true;
  queryStatus.textContent = 'Загрузка dataset для SQL…';
  setStatus('SQL: читаю xlsx в Pyodide…');
  showProgress('Подготовка SQL-данных в Pyodide…');

  try {
    const blobs = await invoke<FileBlob[]>('viewer_read_files', {
      paths: currentPaths,
    });
    if (requestId !== sqlRequestId) return;

    const files: LoadFile[] = blobs.map((blob) => ({
      name: blob.name,
      bytes: decodeBase64(blob.data),
    }));

    worker.postMessage({
      type: 'LOAD_FILES',
      id: requestId,
      files,
    } satisfies WorkerRequest);
  } catch (error) {
    if (requestId !== sqlRequestId) return;
    sqlLoading = false;
    queryRun.disabled = false;
    queryStatus.textContent = String(error);
    setStatus(`SQL: ${String(error)}`);
    hideProgress();
  }
}

function nextTime(): void {
  if (timeIndex < currentTimes.length - 1) {
    timeIndex += 1;
    updateTimeUi();
    requestActive();
  }
}

function prevTime(): void {
  if (timeIndex > 0) {
    timeIndex -= 1;
    updateTimeUi();
    requestActive();
  }
}

function resetView(): void {
  if (!active) return;

  const next = defaultView(active, sliceX);
  view = next.view;
  sliceX = next.sliceX;
  drawAll();
}

function canvasPoint(
  event: { clientX: number; clientY: number },
  canvas: HTMLCanvasElement,
): { px: number; py: number } {
  const rect = canvas.getBoundingClientRect();
  return { px: event.clientX - rect.left, py: event.clientY - rect.top };
}

function insideArea(
  area: { left: number; top: number; width: number; height: number },
  px: number,
  py: number,
): boolean {
  return (
    px >= area.left &&
    px <= area.left + area.width &&
    py >= area.top &&
    py <= area.top + area.height
  );
}

overlayCanvas.addEventListener('pointermove', (event: PointerEvent) => {
  if (!active) return;

  const area = sectionArea(overlayCanvas, view);
  const { px, py } = canvasPoint(event, overlayCanvas);

  if (dragMode === 'slice') {
    sliceX = clamp(pxToX(area, px), view.xMin, view.xMax);
    drawOverlay(overlayCanvas, active, view, sliceX, hover);
    drawProfile(profileCanvas, active, view, sliceX, displayMode);
    updateInfo();
    return;
  }

  if (dragMode === 'pan') {
    const dx = px - dragStart.px;
    const dy = py - dragStart.py;
    const xSpan = dragStart.xMax - dragStart.xMin;
    const zSpan = dragStart.zMax - dragStart.zMin;

    const shiftX = -(dx / dragStart.width) * xSpan;
    const shiftY = -(dy / dragStart.height) * zSpan;

    view = {
      xMin: dragStart.xMin + shiftX,
      xMax: dragStart.xMax + shiftX,
      zMin: dragStart.zMin + shiftY,
      zMax: dragStart.zMax + shiftY,
    };

    overlayCanvas.style.cursor = 'grabbing';
    redrawView();
    return;
  }

  hover.visible = insideArea(area, px, py);
  hover.x = pxToX(area, px);
  hover.z = pxToY(area, py);

  const slicePx = xToPx(area, sliceX);
  overlayCanvas.style.cursor =
    Math.abs(px - slicePx) < 8 ? 'ew-resize' : 'crosshair';

  drawOverlay(overlayCanvas, active, view, sliceX, hover);
  updateInfo();
});

overlayCanvas.addEventListener('pointerleave', () => {
  hover.visible = false;

  if (!active) return;

  drawOverlay(overlayCanvas, active, view, sliceX, hover);
  updateInfo();
});

overlayCanvas.addEventListener('pointerdown', (event: PointerEvent) => {
  if (!active) return;

  const area = sectionArea(overlayCanvas, view);
  const { px, py } = canvasPoint(event, overlayCanvas);

  if (!insideArea(area, px, py)) return;

  const slicePx = xToPx(area, sliceX);

  dragMode = Math.abs(px - slicePx) < 8 ? 'slice' : 'pan';
  dragStart = {
    px,
    py,
    xMin: view.xMin,
    xMax: view.xMax,
    zMin: view.zMin,
    zMax: view.zMax,
    width: area.width,
    height: area.height,
  };

  overlayCanvas.style.cursor = dragMode === 'slice' ? 'ew-resize' : 'grabbing';
  overlayCanvas.setPointerCapture(event.pointerId);
});

overlayCanvas.addEventListener('pointerup', (event: PointerEvent) => {
  dragMode = 'none';
  overlayCanvas.style.cursor = 'crosshair';

  try {
    overlayCanvas.releasePointerCapture(event.pointerId);
  } catch {
    /* pointer capture may already be released */
  }
});

overlayCanvas.addEventListener('pointercancel', () => {
  dragMode = 'none';
  overlayCanvas.style.cursor = 'crosshair';
});

overlayCanvas.addEventListener(
  'wheel',
  (event: WheelEvent) => {
    if (!active) return;

    event.preventDefault();

    const area = sectionArea(overlayCanvas, view);
    const { px, py } = canvasPoint(event, overlayCanvas);

    const anchorX = pxToX(area, px);
    const anchorY = pxToY(area, py);
    const factor = Math.exp(event.deltaY * 0.0012);

    const xSpan = Math.max((view.xMax - view.xMin) * factor, 1e-9);
    const zSpan = Math.max((view.zMax - view.zMin) * factor, 1e-9);

    const tx = (anchorX - view.xMin) / (view.xMax - view.xMin);
    const ty = (anchorY - view.zMin) / (view.zMax - view.zMin);

    view = {
      xMin: anchorX - tx * xSpan,
      xMax: anchorX + (1 - tx) * xSpan,
      zMin: anchorY - ty * zSpan,
      zMax: anchorY + (1 - ty) * zSpan,
    };

    redrawView();
  },
  { passive: false },
);

overlayCanvas.addEventListener('dblclick', () => {
  resetView();
});

prevButton.addEventListener('click', prevTime);
nextButton.addEventListener('click', nextTime);
resetButton.addEventListener('click', resetView);

propSelect.addEventListener('change', () => {
  applyProperty(propSelect.value, true);
});

modeSelect.addEventListener('change', () => {
  displayMode = modeSelect.selectedIndex === 1 ? 1 : 0;
  drawAll();
});

burialButton.addEventListener('click', () => {
  if (!active) return;

  const requestId = ++burialRequestId;
  burialButton.disabled = true;
  setStatus('Burial plot считается…');
  showProgress('Расчёт burial plot…');

  invoke<BurialPayload>('viewer_burial', {
    prop: currentProp,
    x: sliceX,
  })
    .then((payload) => {
      if (requestId !== burialRequestId) return;
      applyBurial(payload);
    })
    .catch((error) => {
      burialButton.disabled = false;
      hideProgress();
      setStatus(`Ошибка burial: ${String(error)}`);
    });
});

burialClose.addEventListener('click', () => {
  burialDialog.close();
});

folderButton.addEventListener('click', async () => {
  try {
    const selected = await open({
      directory: true,
      multiple: false,
      title: 'Выберите папку с .xlsx',
    });

    if (typeof selected === 'string') {
      loadPaths([selected]);
    }
  } catch (error) {
    setStatus(`Ошибка выбора папки: ${String(error)}`);
  }
});

filesButton.addEventListener('click', async () => {
  try {
    const selected = await open({
      directory: false,
      multiple: true,
      title: 'Выберите файлы .xlsx',
      filters: [{ name: 'Excel', extensions: ['xlsx'] }],
    });

    if (Array.isArray(selected)) {
      loadPaths(selected);
    } else if (typeof selected === 'string') {
      loadPaths([selected]);
    }
  } catch (error) {
    setStatus(`Ошибка выбора файлов: ${String(error)}`);
  }
});

let dragDepth = 0;

window.addEventListener('dragenter', (event: DragEvent) => {
  event.preventDefault();
  dragDepth += 1;
  document.body.classList.add('dragging');
  dropOverlay.hidden = false;
});

window.addEventListener('dragover', (event: DragEvent) => {
  event.preventDefault();
});

window.addEventListener('dragleave', (event: DragEvent) => {
  event.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);

  if (dragDepth === 0) {
    document.body.classList.remove('dragging');
    dropOverlay.hidden = true;
  }
});

window.addEventListener('drop', (event: DragEvent) => {
  event.preventDefault();
  dragDepth = 0;
  document.body.classList.remove('dragging');
  dropOverlay.hidden = true;

  setStatus('Перетаскивание недоступно: выберите папку или файлы кнопками');
});

window.addEventListener('keydown', (event: KeyboardEvent) => {
  const target = event.target;
  if (
    target instanceof HTMLInputElement ||
    target instanceof HTMLSelectElement ||
    target instanceof HTMLTextAreaElement
  ) {
    return;
  }

  if (event.key === 'ArrowLeft') {
    event.preventDefault();
    prevTime();
  } else if (event.key === 'ArrowRight') {
    event.preventDefault();
    nextTime();
  } else if (event.key === 'Home') {
    event.preventDefault();
    resetView();
  }
});

window.addEventListener('resize', () => {
  drawAll();

  if (lastBurial && burialDialog.open) {
    drawBurialNow(lastBurial);
  }
});

burialOverlayCanvas.addEventListener('pointermove', (event: PointerEvent) => {
  if (!lastBurial) return;

  const geometry = burialGeometry(burialOverlayCanvas, lastBurial, burialView);
  const { px, py } = canvasPoint(event, burialOverlayCanvas);

  if (burialDragging) {
    const ageSpan = burialDragStart.ageMax - burialDragStart.ageMin;
    const depthSpan = burialDragStart.depthMax - burialDragStart.depthMin;
    const shiftAge = ((px - burialDragStart.px) / geometry.area.width) * ageSpan;
    const shiftDepth =
      ((py - burialDragStart.py) / geometry.area.height) * depthSpan;

    burialView = clampBurialView(lastBurial, {
      ageMin: burialDragStart.ageMin + shiftAge,
      ageMax: burialDragStart.ageMax + shiftAge,
      depthMin: burialDragStart.depthMin + shiftDepth,
      depthMax: burialDragStart.depthMax + shiftDepth,
    });

    burialOverlayCanvas.style.cursor = 'grabbing';
    drawBurialNow(lastBurial);
    return;
  }

  const inside = insideArea(geometry.area, px, py);
  burialHover = inside
    ? {
        px,
        py,
        age: burialAgeAt(geometry, px),
        depth: burialDepthAt(geometry, py),
      }
    : null;

  burialOverlayCanvas.style.cursor = inside ? 'crosshair' : 'default';
  drawBurialNow(lastBurial);
});

burialOverlayCanvas.addEventListener('pointerleave', () => {
  burialHover = null;
  burialDragging = false;

  if (lastBurial) drawBurialNow(lastBurial);
});

burialOverlayCanvas.addEventListener('pointerdown', (event: PointerEvent) => {
  if (!lastBurial) return;

  const geometry = burialGeometry(burialOverlayCanvas, lastBurial, burialView);
  const { px, py } = canvasPoint(event, burialOverlayCanvas);

  if (!insideArea(geometry.area, px, py)) return;

  const current = burialView ?? burialFullView(lastBurial);
  burialDragging = true;
  burialDragStart = {
    px,
    py,
    ageMin: current.ageMin,
    ageMax: current.ageMax,
    depthMin: current.depthMin,
    depthMax: current.depthMax,
  };

  burialOverlayCanvas.style.cursor = 'grabbing';
  burialOverlayCanvas.setPointerCapture(event.pointerId);
});

function endBurialDrag(event?: PointerEvent): void {
  burialDragging = false;
  burialOverlayCanvas.style.cursor = 'crosshair';

  if (event) {
    try {
      burialOverlayCanvas.releasePointerCapture(event.pointerId);
    } catch {
      /* pointer capture may already be released */
    }
  }
}

burialOverlayCanvas.addEventListener('pointerup', endBurialDrag);
burialOverlayCanvas.addEventListener('pointercancel', () => endBurialDrag());

burialOverlayCanvas.addEventListener('dblclick', () => {
  if (!lastBurial) return;

  burialView = burialFullView(lastBurial);
  drawBurialNow(lastBurial);
});

burialOverlayCanvas.addEventListener(
  'wheel',
  (event: WheelEvent) => {
    if (!lastBurial) return;

    event.preventDefault();

    const geometry = burialGeometry(burialOverlayCanvas, lastBurial, burialView);
    const { px, py } = canvasPoint(event, burialOverlayCanvas);

    if (!insideArea(geometry.area, px, py)) return;

    const current = burialView ?? burialFullView(lastBurial);
    const anchorAge = burialAgeAt(geometry, px);
    const anchorDepth = burialDepthAt(geometry, py);
    const factor = Math.exp(event.deltaY * 0.0015);

    const ageSpan = (current.ageMax - current.ageMin) * factor;
    const depthSpan = (current.depthMax - current.depthMin) * factor;
    const ta =
      (anchorAge - current.ageMin) / (current.ageMax - current.ageMin || 1);
    const td =
      (anchorDepth - current.depthMin) / (current.depthMax - current.depthMin || 1);

    burialView = clampBurialView(lastBurial, {
      ageMin: anchorAge - ta * ageSpan,
      ageMax: anchorAge + (1 - ta) * ageSpan,
      depthMin: anchorDepth - td * depthSpan,
      depthMax: anchorDepth + (1 - td) * depthSpan,
    });

    drawBurialNow(lastBurial);
  },
  { passive: false },
);

const resizeObserver = new ResizeObserver(() => {
  drawAll();
});

resizeObserver.observe(content);

function onWorkerMessage(event: MessageEvent<WorkerResponse>): void {
  const message = event.data;

  switch (message.type) {
    case 'READY': {
      const info = message.payload as { ms?: number } | undefined;
      const timing = info?.ms
        ? ` за ${(info.ms / 1000).toFixed(1)} с`
        : '';

      pyodideReady = true;
      folderButton.disabled = false;
      filesButton.disabled = false;
      preloadButton.disabled = false;
      if (active) queryButton.disabled = false;
      hideProgress();
      setStatus(`Pyodide готов${timing}.`);
      break;
    }

    case 'PACKAGES': {
      preloadButton.disabled = false;
      const payload = message.payload as { message?: string } | undefined;
      hideProgress();
      setStatus(payload?.message ?? 'Доп. пакеты загружены');
      break;
    }

    case 'PROGRESS': {
      const payload = message.payload as
        | { message?: string; current?: number; total?: number }
        | undefined;
      const raw = payload?.message ?? 'Работа…';
      const isPackageList = /^(Loading|Loaded)\s/i.test(raw);
      const label = isPackageList ? 'Загрузка Python-пакетов…' : raw;
      showProgress(
        label,
        isPackageList ? undefined : payload?.current,
        isPackageList ? undefined : payload?.total,
      );
      setStatus(label);
      break;
    }

    case 'LOADED': {
      if (message.id !== sqlRequestId) return;
      sqlLoading = false;
      sqlReady = true;
      queryRun.disabled = false;
      queryStatus.textContent = 'Dataset готов';
      hideProgress();
      setStatus('SQL dataset готов');
      break;
    }

    case 'QUERY': {
      if (message.id !== queryRequestId) return;
      queryRun.disabled = false;
      renderQueryResult(message.payload as QueryResult);
      break;
    }

    case 'ERROR': {
      const payload = message.payload as { message?: string } | undefined;
      console.error(payload?.message);
      computeButton.disabled = false;
      preloadButton.disabled = false;
      queryRun.disabled = false;
      if (sqlLoading) {
        sqlLoading = false;
        sqlReady = false;
        queryRun.disabled = true;
        queryStatus.textContent = 'Ошибка загрузки dataset';
      }
      setStatus(`Ошибка: ${payload?.message ?? 'неизвестная'}`);
      hideProgress();
      burialButton.disabled = !active;
      break;
    }
  }
}

worker = new Worker(new URL('./pyodide.worker.ts', import.meta.url), {
  type: 'module',
});
worker.onmessage = onWorkerMessage;

folderButton.disabled = false;
filesButton.disabled = false;
preloadButton.disabled = true;
burialButton.disabled = true;
backendBadge.textContent = 'инициализация…';

drawOverlay(overlayCanvas, null, view, sliceX, hover);
drawColorbar(colorbarCanvas, null);
drawProfile(profileCanvas, null, view, sliceX, displayMode);

worker.postMessage({ type: 'INIT' } satisfies WorkerRequest);

void createFillRenderer()
  .then((renderer) => {
    fills = renderer;
    backendBadge.textContent = renderer.kind === 'webgpu' ? 'WebGPU' : 'Canvas 2D';
    backendBadge.dataset.backend = renderer.kind;
    drawAll();

    if (lastBurial && burialDialog.open) {
      drawBurialNow(lastBurial);
    }
  })
  .catch((error) => {
    console.error(error);
    fills = new CanvasFillRenderer();
    backendBadge.textContent = 'Canvas 2D';
    backendBadge.dataset.backend = 'canvas2d';
    drawAll();
  });
