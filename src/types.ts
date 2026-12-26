/** Shapes of the files written by pipeline/build.py (see docs/FORMAT.md). */

export interface ModelIndexEntry {
  id: string;
  title: string;
  icon: string;
  kind: 'human' | 'animal';
  triangles: number;
  bytes: number;
  muscularity: boolean;
}

export interface SystemEntry {
  id: string;
  label: string;
  color: string;
  file: string;
  /** [first, end) global part indices */
  parts: [number, number];
  visible: boolean;
  vertexCount: number;
  indexCount: number;
  streams: Record<'pos' | 'nrm' | 'idx', [number, number]> & Partial<Record<'dlt' | 'dnm' | 'dln' | 'uv' | 'fib', [number, number]>>;
  bytes: number;
  gzipBytes: number;
  deltaScale: number;
  deltaScaleNeg?: number;
  texture?: string;
}

export interface PartEntry {
  id: string;
  name: string;
  sys: string;
  group: string;
  c: [number, number, number];
  r: number;
  color: string;
  side?: 'left' | 'right';
  region?: string;
  fma?: string;
  src?: number;
  /** default opacity when shown (see-through structures such as the cornea) */
  a?: number;
  /** depth under the body surface (mm): orders the deep-to-superficial layer sliders */
  d?: number;
}

export interface Manifest {
  id: string;
  title: string;
  kind: 'human' | 'animal';
  /** fur pattern of the skin layer (animals): plain | tabby | patches */
  coat?: string;
  front: [number, number, number];
  quant: { lo: [number, number, number]; extent: number };
  bounds: [[number, number, number], [number, number, number]];
  muscularity: boolean;
  triangles: number;
  vertices: number;
  systems: SystemEntry[];
  parts: PartEntry[];
  sources: { name: string; url?: string; license?: string }[];
}

export interface PartInfo {
  latin?: string;
  summary?: string;
  keyPoints?: string[];
  concepts?: string[];
}

export interface DecodedSystem {
  pos: Uint16Array;
  nrm: Int8Array;
  idx: Uint32Array;
  dlt?: Int8Array;
  dnm?: Int8Array;
  dln?: Int8Array;
  uv?: Uint16Array;
  fib?: Int8Array;
}
