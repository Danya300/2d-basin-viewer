export interface Ranges {
  zMin: number;
  zMax: number;
  vMin: number;
  vMax: number;
}

export interface LayerArrays {
  name: string;
  x: number[];
  zTop: number[];
  zBot: number[];
  vTop: number[];
  vBot: number[];
  vAver: number[];
}

export interface Summary {
  properties: string[];
  units: Record<string, string>;
  times: Record<string, number[]>;
  ranges: Record<string, Ranges>;
  skipped: Array<{ name: string; reason: string }>;
}

export interface ActivePayload {
  prop: string;
  time: number;
  unit: string;
  ranges: Ranges;
  layers: LayerArrays[];
}

export interface BurialHorizon {
  name: string;
  t: number[];
  zTop: number[];
  zBot: number[];
}

export interface BurialPayload {
  prop: string;
  x: number;
  unit: string;
  title: string;
  ages: number[];
  depths: number[];
  field: Uint8Array;
  nAge: number;
  nDepth: number;
  vMin: number;
  vMax: number;
  horizons: BurialHorizon[];
}

export type DisplayMode = 0 | 1;

export interface FileBlob {
  name: string;
  data: string;
}

export interface LoadFile {
  name: string;
  bytes: Uint8Array;
}

export type WorkerRequest =
  | { type: 'INIT' }
  | { type: 'LOAD_FILES'; id?: number; files: LoadFile[] }
  | { type: 'PRELOAD' }
  | { type: 'ACTIVE'; id: number; request: { prop: string; time: number } }
  | {
      type: 'BURIAL';
      id: number;
      request: { prop: string; x: number; useLapack: boolean };
    }
  | {
      type: 'QUERY';
      id: number;
      request: { sql: string; limit?: number; engine?: 'duckdb' | 'polars' };
    };

export interface QueryResult {
  columns: string[];
  rows: Array<Array<string | number | boolean | null>>;
  rowCount: number;
  truncated: boolean;
  error?: string;
}

export interface SolveResult {
  files: string[];
  outDir: string;
  engine: string;
}

export interface WorkerResponse {
  type:
    | 'READY'
    | 'PROGRESS'
    | 'LOADED'
    | 'ACTIVE'
    | 'BURIAL'
    | 'QUERY'
    | 'PACKAGES'
    | 'ERROR';
  id?: number;
  payload?: unknown;
}
