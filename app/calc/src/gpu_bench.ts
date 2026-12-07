import type { GPU } from 'gpu.js';

import type { ActivePayload } from './types';

export interface GpuBenchResult {
  nx: number;
  nz: number;
  steps: number;
  cpuMs: number;
  gpuMs: number | null;
  backend: string;
  renderer: string;
  error?: string;
}

function webglRenderer(): string {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') ?? canvas.getContext('webgl');
    if (!gl) return 'WebGL недоступен';
    const extension = gl.getExtension('WEBGL_debug_renderer_info');
    const value = extension
      ? gl.getParameter(extension.UNMASKED_RENDERER_WEBGL)
      : gl.getParameter(gl.RENDERER);
    return typeof value === 'string' ? value : 'WebGL';
  } catch {
    return 'WebGL недоступен';
  }
}

function benchmarkDimensions(active: ActivePayload | null): { nx: number; nz: number } {
  const nx = Math.min(2048, Math.max(64, active?.layers[0]?.x.length ?? 1024));
  const nz = Math.min(1024, Math.max(4, active?.layers.length ?? 1024));
  return { nx, nz };
}

function makeField(nx: number, nz: number): number[][] {
  const field: number[][] = [];
  for (let k = 0; k < nz; k += 1) {
    const row: number[] = [];
    for (let i = 0; i < nx; i += 1) {
      row.push(Math.sin(i * 0.05) * Math.cos(k * 0.13));
    }
    field.push(row);
  }
  return field;
}

function timeKernel(gpu: GPU, nx: number, nz: number, steps: number): number {
  const kernel = gpu
    .createKernel(function (
      this: any,
      field: number[][],
      alpha: number,
      dt: number,
      dx: number,
      dz: number,
    ) {
      const i = this.thread.x;
      const k = this.thread.y;
      const center = field[k][i];
      const left = i > 0 ? field[k][i - 1] : center;
      const right = i < this.constants.nx - 1 ? field[k][i + 1] : center;
      const up = k > 0 ? field[k - 1][i] : center;
      const down = k < this.constants.nz - 1 ? field[k + 1][i] : center;
      return (
        center +
        alpha *
          dt *
          ((left + right - 2 * center) / (dx * dx) +
            (up + down - 2 * center) / (dz * dz))
      );
    })
    .setOutput([nx, nz])
    .setConstants({ nx, nz })
    .setPipeline(true)
    .setImmutable(true);

  const readKernel = gpu
    .createKernel(function (this: any, field: number[][]) {
      return field[this.thread.y][this.thread.x];
    })
    .setOutput([nx, nz]);

  const alpha = 1.0e-6;
  const dt = 1.0e8;
  const dx = 33.0;
  const dz = 50.0;
  const initial = makeField(nx, nz);

  let texture = kernel(initial, alpha, dt, dx, dz);
  for (let step = 0; step < 2; step += 1) {
    texture = kernel(texture, alpha, dt, dx, dz);
  }

  const start = performance.now();
  for (let step = 0; step < steps; step += 1) {
    texture = kernel(texture, alpha, dt, dx, dz);
  }
  const result = readKernel(texture);
  const elapsed = performance.now() - start;

  if (!Array.isArray(result) || result.length === 0) {
    throw new Error('GPU.js вернул пустой результат');
  }
  return elapsed;
}

export async function runGpuBench(
  active: ActivePayload | null,
  steps = 80,
): Promise<GpuBenchResult> {
  const { GPU } = await import('gpu.js');
  const { nx, nz } = benchmarkDimensions(active);
  const result: GpuBenchResult = {
    nx,
    nz,
    steps,
    cpuMs: 0,
    gpuMs: null,
    backend: 'cpu',
    renderer: webglRenderer(),
  };

  const cpu = new GPU({ mode: 'cpu' });
  try {
    result.cpuMs = timeKernel(cpu, nx, nz, steps);
  } finally {
    await cpu.destroy();
  }

  let lastError: string | undefined;
  for (const mode of ['webgpu', 'gpu'] as const) {
    try {
      const gpu = new GPU({ mode });
      try {
        result.gpuMs = timeKernel(gpu, nx, nz, steps);
        result.backend = gpu.mode;
        lastError = undefined;
        break;
      } finally {
        await gpu.destroy();
      }
    } catch (error) {
      lastError = error instanceof Error ? error.message : String(error);
    }
  }

  if (result.gpuMs === null) {
    result.error = lastError ?? 'GPU.js не смог запустить GPU-бэкенд';
  }
  return result;
}
