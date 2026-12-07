import type {
  ActivePayload,
  BurialPayload,
  LoadFile,
  QueryResult,
  Summary,
  WorkerRequest,
  WorkerResponse,
} from './types';
import pythonSource from './analysis.py?raw';
import solverDataSource from './basin_solver_data.py?raw';
import solverSource from './basin_solver.py?raw';

const PYODIDE_VERSION = '314.0.7';
const PYODIDE_CDN = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

const PACKAGES = [
  'numpy',
  'pandas',
  'polars',
  'python-calamine',
  'pyarrow',
  'duckdb',
];
const OPTIONAL_PACKAGES = [
  'matplotlib',
  'scikit-image',
  'xarray',
  'scikit-learn',
  'statsmodels',
];

const scope = globalThis as unknown as {
  postMessage: (message: unknown, transfer?: Transferable[]) => void;
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
};

let pyodide: any = null;
let scipyReady = false;
let optionalReady = false;

function post(
  type: WorkerResponse['type'],
  payload?: unknown,
  id?: number,
  transfer?: Transferable[],
): void {
  scope.postMessage({ type, payload, id }, transfer);
}

let loadedPackages = new Set<string>();
let packageTotal = 0;

function progress(message: string, current?: number, total?: number): void {
  post('PROGRESS', { message, current, total });
}

function resetPackageProgress(): void {
  loadedPackages = new Set<string>();
  packageTotal = 0;
}

function packageMessage(message: string, label: string): void {
  const clean = message.replace(/\s+/g, ' ').trim();

  if (/^Loading\s/i.test(clean)) {
    const names = clean
      .slice('Loading'.length)
      .split(',')
      .map((name) => name.trim())
      .filter(Boolean);
    packageTotal = Math.max(packageTotal, names.length);
    progress(label, 0, packageTotal);
    return;
  }

  if (/^Loaded\s/i.test(clean)) {
    const names = clean
      .slice('Loaded'.length)
      .split(',')
      .map((name) => name.trim())
      .filter(Boolean);
    for (const name of names) loadedPackages.add(name);
    if (packageTotal === 0) packageTotal = loadedPackages.size;
    progress(label, Math.min(loadedPackages.size, packageTotal), packageTotal);
    return;
  }

  if (/error|failed/i.test(clean)) {
    progress(clean);
  }
}

async function callPython(name: string, args: unknown): Promise<unknown> {
  const fn = pyodide.globals.get(name);
  try {
    const result = fn(args === null ? null : JSON.stringify(args));
    const converted = result?.toJs
      ? result.toJs({ create_proxies: false })
      : result;
    result?.destroy?.();
    return converted;
  } finally {
    fn?.destroy?.();
  }
}

async function ensureScipy(): Promise<void> {
  if (scipyReady) return;

  resetPackageProgress();
  progress('Загрузка SciPy / LAPACK…');
  await pyodide.loadPackage(['scipy'], {
    messageCallback: (message: string) => packageMessage(message, 'Загрузка SciPy / LAPACK…'),
    errorCallback: (message: string) => progress(message),
  });
  scipyReady = true;
}

async function ensureOptional(): Promise<void> {
  if (optionalReady) return;

  resetPackageProgress();
  progress('Загрузка дополнительных пакетов…');
  await pyodide.loadPackage(OPTIONAL_PACKAGES, {
    messageCallback: (message: string) =>
      packageMessage(message, 'Загрузка дополнительных пакетов…'),
    errorCallback: (message: string) => progress(message),
  });
  optionalReady = true;
}

async function init(): Promise<void> {
  const started = performance.now();

  progress('Загрузка Pyodide…');
  const module: any = await import(/* @vite-ignore */ `${PYODIDE_CDN}pyodide.mjs`);
  pyodide = await module.loadPyodide({ indexURL: PYODIDE_CDN });

  resetPackageProgress();
  progress('Загрузка Python-пакетов…');
  await pyodide.loadPackage(PACKAGES, {
    messageCallback: (message: string) => packageMessage(message, 'Загрузка Python-пакетов…'),
    errorCallback: (message: string) => progress(message),
  });

  pyodide.FS.mkdirTree('/work');
  pyodide.FS.writeFile('/work/basin_data.py', solverDataSource);
  pyodide.FS.writeFile('/work/basin_solver.py', solverSource);
  pyodide.runPython("import sys; sys.path.insert(0, '/work')");
  await pyodide.runPythonAsync(pythonSource);

  post('READY', {
    ms: Math.round(performance.now() - started),
    local: false,
  });
}

async function loadFiles(files: LoadFile[], id?: number): Promise<void> {
  if (!pyodide) throw new Error('Pyodide ещё не инициализирован');

  progress('Чтение выбранных .xlsx…');

  const manifest: Array<{ orig: string; safe: string }> = [];
  for (let index = 0; index < files.length; index++) {
    const file = files[index];
    const safe = `book_${index}.xlsx`;
    pyodide.FS.writeFile(`/work/${safe}`, file.bytes);
    pyodide.FS.writeFile(`/work/${file.name}`, file.bytes);
    manifest.push({ orig: file.name, safe });
  }

  const summary = (await callPython('parse_xlsx', manifest)) as Summary;
  post('LOADED', summary, id);
}

async function requestActive(
  id: number,
  request: { prop: string; time: number },
): Promise<void> {
  if (!pyodide) throw new Error('Pyodide ещё не инициализирован');

  const payload = (await callPython('request_active', request)) as ActivePayload;
  post('ACTIVE', payload, id);
}

async function requestBurial(
  id: number,
  request: { prop: string; x: number; useLapack: boolean },
): Promise<void> {
  if (!pyodide) throw new Error('Pyodide ещё не инициализирован');

  await ensureScipy();
  progress('Burial plot считается в SciPy/LAPACK…');
  const payload = (await callPython('request_burial', request)) as BurialPayload;

  const transfer: Transferable[] = [];
  if (payload.field && payload.field.buffer instanceof ArrayBuffer) {
    transfer.push(payload.field.buffer);
  }

  post('BURIAL', payload, id, transfer);
}

async function requestQuery(
  id: number,
  request: { sql: string; limit?: number },
): Promise<void> {
  if (!pyodide) throw new Error('Pyodide ещё не инициализирован');

  const payload = (await callPython('request_query', request)) as QueryResult;
  post('QUERY', payload, id);
}

async function handle(message: WorkerRequest): Promise<void> {
  try {
    switch (message.type) {
      case 'INIT':
        await init();
        break;

      case 'LOAD_FILES':
        await loadFiles(message.files, message.id);
        break;

      case 'PRELOAD':
        await ensureOptional();
        post('PACKAGES', { message: 'Доп. пакеты загружены' });
        break;

      case 'ACTIVE':
        await requestActive(message.id, message.request);
        break;

      case 'BURIAL':
        await requestBurial(message.id, message.request);
        break;

      case 'QUERY':
        await requestQuery(message.id, message.request);
        break;
    }
  } catch (error) {
    const text = error instanceof Error ? error.message : String(error);
    post('ERROR', { message: text });
  }
}

scope.onmessage = (event: MessageEvent<WorkerRequest>) => {
  void handle(event.data);
};
