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
  streams: Record<'pos' | 'nrm' | 'idx', [number, number]> & Partial<Record<'dlt' | 'dnm' | 'dln' | 'uv' | 'fib' | 'skn' | 'cor' | 'cix', [number, number]>>;
  bytes: number;
  gzipBytes: number;
  deltaScale: number;
  deltaScaleNeg?: number;
  corScale?: number;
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
  /** body zone (forearm, thigh...): set in the app by quiz/zones.ts, not by the pipeline */
  zone?: string;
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
  /** articulation rig (humans): body segments and the joints that rotate them */
  rig?: Rig;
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
  skn?: Uint8Array;
  cor?: Int16Array;
  cix?: Uint32Array;
}

export interface RigDof {
  id: string;
  label: string;
  /** rotation axis (model space, rest pose); positive angle = the second motion in the label */
  axis: [number, number, number];
  min: number;
  max: number;
}

export interface RigJoint {
  id: string;
  label: string;
  /** segment rotated by this joint (about the segment's pivot) */
  seg: number;
  dofs: RigDof[];
  /** a movement of the spine (trunk, neck) or of the pelvis over the hips, see Rig.spine */
  spine?: boolean;
  /** shoulder girdle following the arm: clavicle / scapula rotation tables over (elevation, plane), see pipeline/shoulder.py */
  rhythm?: { clav: number; scap: number; sx: number; theta: number[]; phi: number[]; qc: number[]; qs: number[] };
}

export interface Rig {
  segments: { name: string; parent: number | null; pivot: [number, number, number] }[];
  joints: RigJoint[];
  /** the trunk bending at the 25 joints of the spine (see pipeline/spine.py): per vertex a level
   * along the spine (file: one byte per vertex, scale * level, the rigged systems from their offsets) */
  spine?: {
    file: string;
    scale: number;
    offsets: Record<string, number>;
    /** level the arms hang from (the sternoclavicular joints) */
    arm: number;
    joints: { name: string; group: 'trunk' | 'neck'; c: number[]; up: number[]; lat: number[]; fwd: number[]; w: [number, number, number, number] }[];
    hips: number[][];
  };
  /** baked soft-tissue correctives (see pipeline/posebake.py) */
  corr?: { file: string; width: number; height: number; dofs: { g: number; joint: string; dof: string; angles: number[] }[] };
  /** bone-collision grids and samples (see pipeline/collide.py) */
  collide?: {
    file: string;
    step: number;
    unit: number;
    grids: { seg: number; origin: [number, number, number]; dims: [number, number, number]; offset: number }[];
    gridBytes: number;
    samples: number;
    ignore?: [number, number][];
    threshold?: number;
  };
}
