import type { ActivePayload, BurialPayload, DisplayMode } from './types';
import type { BurialView, SectionView } from './renderer';
import { drawBurialField2D, drawSectionFills2D } from './renderer';

export interface FillRenderer {
  readonly kind: 'webgpu' | 'canvas2d';
  section(
    canvas: HTMLCanvasElement,
    payload: ActivePayload | null,
    view: SectionView,
    mode: DisplayMode,
  ): void;
  burial(
    canvas: HTMLCanvasElement,
    payload: BurialPayload | null,
    view?: BurialView | null,
  ): void;
}

export class CanvasFillRenderer implements FillRenderer {
  readonly kind = 'canvas2d';

  section(
    canvas: HTMLCanvasElement,
    payload: ActivePayload | null,
    view: SectionView,
    mode: DisplayMode,
  ): void {
    drawSectionFills2D(canvas, payload, view, mode);
  }

  burial(
    canvas: HTMLCanvasElement,
    payload: BurialPayload | null,
    view?: BurialView | null,
  ): void {
    drawBurialField2D(canvas, payload, view);
  }
}
