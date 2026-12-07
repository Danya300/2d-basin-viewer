import type { ActivePayload, BurialPayload, DisplayMode } from './types';
import { colorForT, colormapLut, normalize } from './colormap';
import {
  burialGeometry,
  burialIndexRange,
  forEachQuad,
  sectionArea,
  type BurialView,
  type SectionView,
} from './renderer';
import { CanvasFillRenderer, type FillRenderer } from './fills';

const SECTION_SHADER = /* wgsl */ `
struct Uniforms {
  sx: f32,
  tx: f32,
  sy: f32,
  ty: f32,
};

@group(0) @binding(0) var<uniform> transform: Uniforms;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) color: vec4f,
};

@vertex
fn vs(
  @location(0) point: vec2f,
  @location(1) color: vec4f,
) -> VertexOut {
  var out: VertexOut;
  out.position = vec4f(
    point.x * transform.sx + transform.tx,
    point.y * transform.sy + transform.ty,
    0.0,
    1.0,
  );
  out.color = color;
  return out;
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4f {
  return in.color;
}
`;

const BURIAL_SHADER = /* wgsl */ `
struct Uniforms {
  vMin: f32,
  vMax: f32,
  pad0: f32,
  pad1: f32,
};

@group(0) @binding(0) var fieldTexture: texture_2d<f32>;
@group(0) @binding(1) var paletteTexture: texture_2d<f32>;
@group(0) @binding(2) var<uniform> scale: Uniforms;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs(
  @location(0) point: vec2f,
  @location(1) uv: vec2f,
) -> VertexOut {
  var out: VertexOut;
  out.position = vec4f(point, 0.0, 1.0);
  out.uv = uv;
  return out;
}

fn fieldAt(coord: vec2i, dims: vec2i) -> f32 {
  let clamped = clamp(coord, vec2i(0, 0), dims - vec2i(1, 1));
  return textureLoad(fieldTexture, clamped, 0).r;
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(fieldTexture));
  let size = vec2f(dims);
  let coord = in.uv * (size - vec2f(1.0, 1.0));
  let base = vec2i(floor(coord));
  let frac = fract(coord);

  let w00 = (1.0 - frac.x) * (1.0 - frac.y);
  let w10 = frac.x * (1.0 - frac.y);
  let w01 = (1.0 - frac.x) * frac.y;
  let w11 = frac.x * frac.y;

  let v00 = fieldAt(base, dims);
  let v10 = fieldAt(base + vec2i(1, 0), dims);
  let v01 = fieldAt(base + vec2i(0, 1), dims);
  let v11 = fieldAt(base + vec2i(1, 1), dims);

  var sum = 0.0;
  var weights = 0.0;

  if (v00 == v00) { sum = sum + v00 * w00; weights = weights + w00; }
  if (v10 == v10) { sum = sum + v10 * w10; weights = weights + w10; }
  if (v01 == v01) { sum = sum + v01 * w01; weights = weights + w01; }
  if (v11 == v11) { sum = sum + v11 * w11; weights = weights + w11; }

  if (weights <= 0.0) {
    discard;
  }

  let value = sum / weights;
  let range = max(scale.vMax - scale.vMin, 1e-9);
  let t = clamp((value - scale.vMin) / range, 0.0, 1.0);
  let index = i32(round(t * 255.0));

  return textureLoad(paletteTexture, vec2i(index, 0), 0);
}
`;

const SECTION_VERTEX_FLOATS = 6;
const SECTION_VERTEX_BYTES = SECTION_VERTEX_FLOATS * 4;
const QUAD_VERTEX_BYTES = 4 * 4;
const BACKGROUND: GPUColor = { r: 30 / 255, g: 30 / 255, b: 30 / 255, a: 1 };

interface SectionCache {
  payload: ActivePayload;
  mode: DisplayMode;
  buffer: GPUBuffer | null;
  vertexCount: number;
}

interface BurialCache {
  payload: BurialPayload;
  texture: GPUTexture;
  bindGroup: GPUBindGroup;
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

export class GpuFillRenderer implements FillRenderer {
  readonly kind = 'webgpu';

  private readonly device: GPUDevice;
  private readonly format: GPUTextureFormat;

  private readonly sectionPipeline: GPURenderPipeline;
  private readonly sectionUniform: GPUBuffer;
  private readonly sectionBindGroup: GPUBindGroup;

  private readonly burialPipeline: GPURenderPipeline;
  private readonly burialUniform: GPUBuffer;
  private readonly paletteTexture: GPUTexture;
  private readonly paletteView: GPUTextureView;
  private readonly quadBuffer: GPUBuffer;

  private readonly contexts = new WeakMap<HTMLCanvasElement, GPUCanvasContext>();
  private readonly configured = new WeakMap<
    HTMLCanvasElement,
    { width: number; height: number }
  >();

  private sectionCache: SectionCache | null = null;
  private burialCache: BurialCache | null = null;

  static async create(): Promise<GpuFillRenderer | null> {
    if (!navigator.gpu) return null;

    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });

      if (!adapter) return null;

      const device = await adapter.requestDevice();
      return new GpuFillRenderer(device);
    } catch {
      return null;
    }
  }

  private constructor(device: GPUDevice) {
    this.device = device;
    this.format = navigator.gpu.getPreferredCanvasFormat();

    const sectionModule = device.createShaderModule({ code: SECTION_SHADER });
    const burialModule = device.createShaderModule({ code: BURIAL_SHADER });

    this.sectionUniform = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.sectionPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: sectionModule,
        entryPoint: 'vs',
        buffers: [
          {
            arrayStride: SECTION_VERTEX_BYTES,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x2' },
              { shaderLocation: 1, offset: 8, format: 'float32x4' },
            ],
          },
        ],
      },
      fragment: {
        module: sectionModule,
        entryPoint: 'fs',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.sectionBindGroup = device.createBindGroup({
      layout: this.sectionPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.sectionUniform } }],
    });

    this.burialUniform = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.quadBuffer = device.createBuffer({
      size: 6 * QUAD_VERTEX_BYTES,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    this.paletteTexture = this.createPaletteTexture();
    this.paletteView = this.paletteTexture.createView();

    this.burialPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: burialModule,
        entryPoint: 'vs',
        buffers: [
          {
            arrayStride: QUAD_VERTEX_BYTES,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x2' },
              { shaderLocation: 1, offset: 8, format: 'float32x2' },
            ],
          },
        ],
      },
      fragment: {
        module: burialModule,
        entryPoint: 'fs',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  private createPaletteTexture(): GPUTexture {
    const lut = colormapLut();
    const pixels = new Uint8Array(256 * 4);

    for (let i = 0; i < 256; i++) {
      pixels[i * 4] = lut[i * 3];
      pixels[i * 4 + 1] = lut[i * 3 + 1];
      pixels[i * 4 + 2] = lut[i * 3 + 2];
      pixels[i * 4 + 3] = 255;
    }

    const texture = this.device.createTexture({
      size: { width: 256, height: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    this.device.queue.writeTexture(
      { texture },
      pixels,
      { bytesPerRow: 256 * 4, rowsPerImage: 1 },
      { width: 256, height: 1 },
    );

    return texture;
  }

  private contextFor(canvas: HTMLCanvasElement): GPUCanvasContext {
    const existing = this.contexts.get(canvas);
    if (existing) return existing;

    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('WebGPU canvas context is unavailable');

    this.contexts.set(canvas, context);
    return context;
  }

  private prepare(canvas: HTMLCanvasElement): {
    context: GPUCanvasContext;
    deviceWidth: number;
    deviceHeight: number;
    cssWidth: number;
    cssHeight: number;
    dpr: number;
  } | null {
    const cssWidth = canvas.clientWidth;
    const cssHeight = canvas.clientHeight;

    if (cssWidth <= 0 || cssHeight <= 0) return null;

    const dpr = window.devicePixelRatio || 1;
    const deviceWidth = Math.max(1, Math.round(cssWidth * dpr));
    const deviceHeight = Math.max(1, Math.round(cssHeight * dpr));

    if (canvas.width !== deviceWidth) canvas.width = deviceWidth;
    if (canvas.height !== deviceHeight) canvas.height = deviceHeight;

    const context = this.contextFor(canvas);
    const previous = this.configured.get(canvas);

    if (
      !previous ||
      previous.width !== deviceWidth ||
      previous.height !== deviceHeight
    ) {
      context.configure({
        device: this.device,
        format: this.format,
        alphaMode: 'opaque',
      });
      this.configured.set(canvas, {
        width: deviceWidth,
        height: deviceHeight,
      });
    }

    return { context, deviceWidth, deviceHeight, cssWidth, cssHeight, dpr };
  }

  section(
    canvas: HTMLCanvasElement,
    payload: ActivePayload | null,
    view: SectionView,
    mode: DisplayMode,
  ): void {
    const prepared = this.prepare(canvas);
    if (!prepared) return;

    const { context, deviceWidth, deviceHeight, cssWidth, cssHeight, dpr } =
      prepared;

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          clearValue: BACKGROUND,
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });

    if (payload) {
      const area = sectionArea(canvas, view);
      const cache = this.ensureSectionBuffer(payload, mode);

      if (cache.buffer && cache.vertexCount > 0) {
        const xSpan = view.xMax - view.xMin;
        const zSpan = view.zMax - view.zMin;

        if (xSpan > 0 && zSpan > 0) {
          const scaleX = (2 * area.width) / (cssWidth * xSpan);
          const offsetX = (2 * area.left) / cssWidth - 1 - view.xMin * scaleX;
          const scaleY = (-2 * area.height) / (cssHeight * zSpan);
          const offsetY =
            1 - (2 * area.top) / cssHeight - view.zMin * scaleY;

          this.device.queue.writeBuffer(
            this.sectionUniform,
            0,
            new Float32Array([scaleX, offsetX, scaleY, offsetY]),
          );
        }

        const left = Math.max(0, Math.floor(area.left * dpr));
        const top = Math.max(0, Math.floor(area.top * dpr));
        const right = Math.min(
          deviceWidth,
          Math.ceil((area.left + area.width) * dpr),
        );
        const bottom = Math.min(
          deviceHeight,
          Math.ceil((area.top + area.height) * dpr),
        );

        if (right > left && bottom > top) {
          pass.setPipeline(this.sectionPipeline);
          pass.setBindGroup(0, this.sectionBindGroup);
          pass.setVertexBuffer(0, cache.buffer);
          pass.setScissorRect(left, top, right - left, bottom - top);
          pass.draw(cache.vertexCount);
        }
      }
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private ensureSectionBuffer(
    payload: ActivePayload,
    mode: DisplayMode,
  ): SectionCache {
    if (
      this.sectionCache &&
      this.sectionCache.payload === payload &&
      this.sectionCache.mode === mode
    ) {
      return this.sectionCache;
    }

    let quads = 0;
    for (const layer of payload.layers) {
      quads += Math.max(0, layer.x.length - 1) * (mode === 1 ? 3 : 1);
    }

    const data = new Float32Array(quads * 6 * SECTION_VERTEX_FLOATS);
    const { min, max } = valueRange(payload);

    let offset = 0;

    const push = (
      x: number,
      y: number,
      r: number,
      g: number,
      b: number,
    ): void => {
      data[offset] = x;
      data[offset + 1] = y;
      data[offset + 2] = r;
      data[offset + 3] = g;
      data[offset + 4] = b;
      data[offset + 5] = 1;
      offset += SECTION_VERTEX_FLOATS;
    };

    forEachQuad(payload, mode, (ax, ay, bx, by, cx, cy, dx, dy, value) => {
      const [r, g, b] = colorForT(normalize(value, min, max));
      const cr = r / 255;
      const cg = g / 255;
      const cb = b / 255;

      push(ax, ay, cr, cg, cb);
      push(bx, by, cr, cg, cb);
      push(cx, cy, cr, cg, cb);

      push(ax, ay, cr, cg, cb);
      push(cx, cy, cr, cg, cb);
      push(dx, dy, cr, cg, cb);
    });

    const byteLength = Math.max(24, offset * 4);
    let buffer = this.sectionCache?.buffer ?? null;

    if (!buffer || buffer.size < byteLength) {
      buffer?.destroy();
      buffer = this.device.createBuffer({
        size: byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
    }

    if (offset > 0) {
      this.device.queue.writeBuffer(
        buffer,
        0,
        data.buffer,
        data.byteOffset,
        offset * 4,
      );
    }

    this.sectionCache = {
      payload,
      mode,
      buffer,
      vertexCount: offset / SECTION_VERTEX_FLOATS,
    };

    return this.sectionCache;
  }

  burial(
    canvas: HTMLCanvasElement,
    payload: BurialPayload | null,
    view?: BurialView | null,
  ): void {
    const prepared = this.prepare(canvas);
    if (!prepared) return;

    const { context } = prepared;

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          clearValue: BACKGROUND,
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });

    if (payload && payload.nAge > 0 && payload.nDepth > 0) {
      const cache = this.ensureField(payload);

      this.device.queue.writeBuffer(
        this.burialUniform,
        0,
        new Float32Array([payload.vMin, payload.vMax, 0, 0]),
      );

      const geometry = burialGeometry(canvas, payload, view);
      const { area } = geometry;

      const left = area.left;
      const right = area.left + area.width;
      const top = area.top;
      const bottom = area.top + area.height;

      const range = view
        ? burialIndexRange(payload, view)
        : {
            ageMinIndex: 0,
            ageMaxIndex: payload.nAge - 1,
            depthMinIndex: 0,
            depthMaxIndex: payload.nDepth - 1,
          };

      const uMin = payload.nDepth > 1 ? range.depthMinIndex / (payload.nDepth - 1) : 0;
      const uMax = payload.nDepth > 1 ? range.depthMaxIndex / (payload.nDepth - 1) : 1;
      const vMin = payload.nAge > 1 ? range.ageMinIndex / (payload.nAge - 1) : 0;
      const vMax = payload.nAge > 1 ? range.ageMaxIndex / (payload.nAge - 1) : 1;

      const toNdcX = (px: number): number => (px / prepared.cssWidth) * 2 - 1;
      const toNdcY = (py: number): number => 1 - (py / prepared.cssHeight) * 2;

      const vertices = new Float32Array([
        toNdcX(left), toNdcY(top), uMin, vMax,
        toNdcX(right), toNdcY(top), uMin, vMin,
        toNdcX(right), toNdcY(bottom), uMax, vMin,

        toNdcX(left), toNdcY(top), uMin, vMax,
        toNdcX(right), toNdcY(bottom), uMax, vMin,
        toNdcX(left), toNdcY(bottom), uMax, vMax,
      ]);

      this.device.queue.writeBuffer(this.quadBuffer, 0, vertices);

      pass.setPipeline(this.burialPipeline);
      pass.setBindGroup(0, cache.bindGroup);
      pass.setVertexBuffer(0, this.quadBuffer);
      pass.draw(6);
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private ensureField(payload: BurialPayload): BurialCache {
    if (this.burialCache && this.burialCache.payload === payload) {
      return this.burialCache;
    }

    this.burialCache?.texture.destroy();

    const width = payload.nDepth;
    const height = payload.nAge;

    const texture = this.device.createTexture({
      size: { width, height },
      format: 'r32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    const rowBytes = width * 4;
    const alignedRowBytes = Math.ceil(rowBytes / 256) * 256;

    let data = payload.field;

    if (alignedRowBytes !== rowBytes) {
      const padded = new Uint8Array(alignedRowBytes * height);

      for (let row = 0; row < height; row++) {
        padded.set(
          data.subarray(row * rowBytes, (row + 1) * rowBytes),
          row * alignedRowBytes,
        );
      }

      data = padded;
    }

    this.device.queue.writeTexture(
      { texture },
      data,
      { bytesPerRow: alignedRowBytes, rowsPerImage: height },
      { width, height },
    );

    const bindGroup = this.device.createBindGroup({
      layout: this.burialPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: texture.createView() },
        { binding: 1, resource: this.paletteView },
        { binding: 2, resource: { buffer: this.burialUniform } },
      ],
    });

    this.burialCache = { payload, texture, bindGroup };
    return this.burialCache;
  }
}

export async function createFillRenderer(): Promise<FillRenderer> {
  const gpu = await GpuFillRenderer.create();
  return gpu ?? new CanvasFillRenderer();
}
