// Downloads the Pyodide runtime and the required wheels into public/pyodide
// so the app loads them from disk instead of the CDN.
//
// Usage: bun scripts/fetch-pyodide.mjs [--force]

import { mkdir, stat, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const VERSION = '314.0.7';
const ROOT = `https://cdn.jsdelivr.net/pyodide/v${VERSION}/full/`;
const PACKAGES = [
  'numpy',
  'pandas',
  'python-calamine',
  'pyarrow',
  'duckdb',
  'scipy',
  'pyodide-unix-timezones',
  'packaging',
];
const CORE = [
  'pyodide.mjs',
  'pyodide.asm.mjs',
  'pyodide.asm.wasm',
  'python_stdlib.zip',
  'pyodide-lock.json',
];

const here = dirname(fileURLToPath(import.meta.url));
const target = join(here, '..', 'public', 'pyodide');
const force = process.argv.includes('--force');

async function exists(path) {
  try {
    const info = await stat(path);
    return info.size > 0;
  } catch {
    return false;
  }
}

async function download(name) {
  const path = join(target, name);
  if (!force && (await exists(path))) {
    return 'cached';
  }

  const response = await fetch(ROOT + name);
  if (!response.ok) {
    throw new Error(`${name}: HTTP ${response.status}`);
  }

  const buffer = new Uint8Array(await response.arrayBuffer());
  await writeFile(path, buffer);
  return `${(buffer.byteLength / 1024 / 1024).toFixed(1)} MB`;
}

const lockResponse = await fetch(ROOT + 'pyodide-lock.json');
if (!lockResponse.ok) {
  throw new Error(`pyodide-lock.json: HTTP ${lockResponse.status}`);
}
const lock = await lockResponse.json();

const files = new Set(CORE);
const missing = [];

function visit(name) {
  const pkg = lock.packages[name];
  if (!pkg) {
    missing.push(name);
    return;
  }
  if (files.has(pkg.file_name)) {
    return;
  }
  files.add(pkg.file_name);
  for (const dependency of pkg.depends ?? []) {
    visit(dependency);
  }
}

for (const name of PACKAGES) {
  visit(name);
}

if (missing.length > 0) {
  console.warn('not in the pyodide index:', missing.join(', '));
}

await mkdir(target, { recursive: true });

let total = 0;
for (const name of [...files].sort()) {
  const result = await download(name);
  console.log(String(name).padEnd(44), result);
  if (result.endsWith('MB')) {
    total += Number.parseFloat(result);
  }
}

console.log(`\n${files.size} files, ${total.toFixed(1)} MB downloaded to public/pyodide`);
