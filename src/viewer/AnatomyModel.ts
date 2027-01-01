import * as THREE from 'three';
import type { DecodedSystem, Manifest, PartEntry, PartInfo, SystemEntry } from '../types';
import { COAT, makeMaterial, matForSystem, MAT, MAX_DOFS, type SharedUniforms } from './materials';
import DecodeWorker from './decode.worker?worker';
import { computeBones, computeDofs, identityBones, SPINE_LEVELS, withoutSpine, type Pose } from './pose';
import { BoneCollider, type Conflict } from './collide';
import { reportProblem } from '../ui/problems';

// ---------------------------------------------------------------------------------------------
// Worker pool shared by all models.
interface Job {
  url: string;
  system: SystemEntry;
  resolve: (d: DecodedSystem) => void;
  reject: (e: Error) => void;
  /** bytes downloaded so far (unzipped bytes if the server sent it gzip-encoded) */
  progress?: (bytes: number, encoded: boolean) => void;
}
class DecodePool {
  private workers: Worker[] = [];
  private idle: Worker[] = [];
  private queue: Job[] = [];
  private pending = new Map<number, Job & { worker: Worker }>();
  private nextId = 1;

  constructor(size = Math.max(2, Math.min(4, (navigator.hardwareConcurrency || 4) - 1))) {
    for (let i = 0; i < size; i++) {
      const w = new DecodeWorker();
      w.onmessage = (ev) => {
        const { jobId, ok, data, error, progress, encoded } = ev.data;
        const job = this.pending.get(jobId);
        if (!job) return;
        if (progress !== undefined) return job.progress?.(progress, encoded);
        this.pending.delete(jobId);
        this.idle.push(job.worker);
        if (ok) job.resolve(data);
        else job.reject(new Error(error));
        this.pump();
      };
      this.workers.push(w);
      this.idle.push(w);
    }
  }

  decode(url: string, system: SystemEntry, priority = false, progress?: (bytes: number, encoded: boolean) => void): Promise<DecodedSystem> {
    return new Promise((resolve, reject) => {
      const job = { url, system, resolve, reject, progress };
      if (priority) this.queue.unshift(job);
      else this.queue.push(job);
      this.pump();
    });
  }

  private pump() {
    while (this.idle.length && this.queue.length) {
      const w = this.idle.pop()!;
      const job = this.queue.shift()!;
      const jobId = this.nextId++;
      this.pending.set(jobId, { ...job, worker: w });
      w.postMessage({ jobId, url: job.url, system: job.system });
    }
  }
}
let pool: DecodePool | null = null;

// ---------------------------------------------------------------------------------------------

export interface SystemRuntime {
  entry: SystemEntry;
  state: 'idle' | 'loading' | 'ready' | 'error';
  /** bytes downloaded so far */
  loaded?: number;
  opaque?: THREE.Mesh;
  ghost?: THREE.Mesh;
  pick?: THREE.Mesh;
  shells?: THREE.Mesh[];
  texture?: THREE.Texture;
  ghostCount: number;
  load?: Promise<void>;
}

const OPAQUE = 255;

export class AnatomyModel {
  readonly group = new THREE.Group();
  readonly pickGroup = new THREE.Group();
  readonly systems = new Map<string, SystemRuntime>();
  readonly parts: PartEntry[];
  readonly partIndex = new Map<string, number>();
  /** current opacity per part, 0..255 */
  readonly alpha: Uint8Array;
  /** user-chosen ghost opacity used by 'ghost' actions */
  ghostAlpha = 40;
  readonly selected = new Set<number>();
  readonly shared: SharedUniforms;
  readonly center = new THREE.Vector3();
  readonly size: number;
  onChange: () => void = () => {};
  onSystemLoaded: (s: SystemRuntime) => void = () => {};
  private info: Promise<Record<string, PartInfo>> | null = null;
  private stateTex: THREE.DataTexture;
  private centerTex: THREE.DataTexture;
  private stateData: Uint8Array;
  private centerData: Float32Array;
  private width: number;
  private disposed = false;

  constructor(
    readonly manifest: Manifest,
    readonly baseUrl: string,
  ) {
    pool ??= new DecodePool();
    this.parts = manifest.parts;
    this.parts.forEach((p, i) => this.partIndex.set(p.id, i));
    const n = this.parts.length;
    this.width = Math.min(1024, n);
    const h = Math.ceil(n / this.width);
    this.stateData = new Uint8Array(this.width * h * 4);
    this.centerData = new Float32Array(this.width * h * 4);
    this.alpha = new Uint8Array(n);
    const [lo, hi] = manifest.bounds;
    this.center.set((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
    this.size = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const sysVisible = new Map(manifest.systems.map((s) => [s.id, s.visible]));
    const tmp = new THREE.Color();
    this.parts.forEach((p, i) => {
      tmp.set(p.color);
      this.stateData.set([tmp.r * 255, tmp.g * 255, tmp.b * 255], i * 4);
      this.alpha[i] = sysVisible.get(p.sys) ? (p.a ?? OPAQUE) : 0;
      this.centerData.set([p.c[0], p.c[1], p.c[2], 0], i * 4);
    });
    this.stateTex = new THREE.DataTexture(this.stateData, this.width, h, THREE.RGBAFormat, THREE.UnsignedByteType);
    this.centerTex = new THREE.DataTexture(this.centerData, this.width, h, THREE.RGBAFormat, THREE.FloatType);
    for (const t of [this.stateTex, this.centerTex]) {
      t.magFilter = t.minFilter = THREE.NearestFilter;
      t.generateMipmaps = false;
      t.colorSpace = THREE.NoColorSpace;
    }
    this.shared = {
      uState: { value: this.stateTex },
      uCenters: { value: this.centerTex },
      uStateWidth: { value: this.width },
      uLo: { value: new THREE.Vector3(...manifest.quant.lo) },
      uScale: { value: manifest.quant.extent / 65535 },
      uMuscle: { value: 0 },
      uExplode: { value: 0 },
      uCenter: { value: this.center.clone() },
      uClip: { value: new THREE.Vector4(1, 0, 0, 1e9) },
      uClipOn: { value: 0 },
      uHover: { value: -1 },
      uSelColor: { value: new THREE.Color('#41d1ff').convertSRGBToLinear() },
      uTime: { value: 0 },
      uLightDir: { value: new THREE.Vector3(0.3, 0.8, 0.6) },
      uFillDir: { value: new THREE.Vector3(0.6, 0.2, 0.5) },
      uBones: { value: identityBones() },
      uCorr: { value: new THREE.DataTexture(new Uint16Array(4), 1, 1, THREE.RGBAFormat, THREE.HalfFloatType) },
      uCorrW: { value: 1 },
      uDofs: { value: Array.from({ length: MAX_DOFS }, () => new THREE.Vector4()) },
      uSpine: { value: identityBones(SPINE_LEVELS) },
    };
    for (const s of manifest.systems) {
      this.systems.set(s.id, { entry: s, state: 'idle', ghostCount: 0 });
      if (s.visible) this.downloads.set(s.file, [0, s.gzipBytes]);
    }
    this.flush();
  }

  /** Download progress by file: [bytes received, expected bytes]; the systems shown at start are
   * listed from the beginning, the other files once their download starts. */
  readonly downloads = new Map<string, [number, number]>();
  /** called as downloads progress (for a progress bar) */
  onDownload: () => void = () => {};
  private track(file: string, got: number, size: number) {
    this.downloads.set(file, [got, size || this.downloads.get(file)?.[1] || got]);
    this.onDownload();
  }

  /** lite: start with these systems only (a phone cannot draw all 3.7 M triangles smoothly); the
   * others load when they are first shown */
  static async load(baseUrl: string, onDownload?: (m: AnatomyModel) => void, lite?: Set<string>): Promise<AnatomyModel> {
    const res = await fetch(`${baseUrl}/manifest.json`);
    if (!res.ok) throw new Error(`Cannot load ${baseUrl}/manifest.json (${res.status})`);
    const manifest: Manifest = await res.json();
    if (lite && manifest.systems.some((s) => s.visible && lite.has(s.id)))
      for (const s of manifest.systems) if (!lite.has(s.id)) s.visible = false;
    const model = new AnatomyModel(manifest, baseUrl);
    if (onDownload) model.onDownload = () => onDownload(model);
    model.spineReady = model.loadSpine();
    await Promise.all([model.loadCorrectives(), model.loadCollider(), model.spineReady]);
    return model;
  }

  /** a file of the model, gunzipped, its download progress tracked (rawSize: its unzipped size,
   * to follow a download the server sends gzip-encoded, which arrives unzipped) */
  private async fetchGz(file: string, rawSize = 0): Promise<Uint8Array | null> {
    const r = await fetch(`${this.baseUrl}/${file}`);
    if (!r.ok || !r.body) return null;
    const encoded = !!r.headers.get('content-encoding');
    const size = Number(r.headers.get('content-length')) || rawSize;
    const share = (got: number) => Math.min(1, encoded ? (rawSize ? got / rawSize : 0.5) : size ? got / size : 0) * size;
    const reader = r.body.getReader();
    const chunks: Uint8Array[] = [];
    let got = 0;
    this.track(file, 0, size);
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      this.track(file, share(got), size);
    }
    this.track(file, size || got, size || got);
    const raw = new Uint8Array(got);
    let at = 0;
    for (const c of chunks) {
      raw.set(c, at);
      at += c.length;
    }
    return raw[0] === 0x1f && raw[1] === 0x8b
      ? new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())
      : raw;
  }

  /** Bone-collision checker (null for models without a rig). */
  collider: BoneCollider | null = null;
  /** Bone conflicts of the current pose, deepest first. */
  conflicts: Conflict[] = [];

  private async loadCollider() {
    const c = this.manifest.rig?.collide;
    if (!c) return;
    const bytes = await this.fetchGz(c.file);
    if (bytes) this.collider = new BoneCollider(c, bytes, this.manifest.rig!.segments.length);
  }

  private bonesOf(pose: Pose): THREE.Vector4[] {
    const bones = identityBones();
    computeBones(this.manifest.rig!, pose, bones);
    return bones;
  }

  /** Bone conflicts a pose would have (without applying it). */
  conflictsOf(pose: Pose): Conflict[] {
    if (!this.collider || !this.manifest.rig) return [];
    const bones = identityBones();
    computeBones(this.manifest.rig, withoutSpine(pose), bones);
    return this.collider.check(bones);
  }

  /** per-vertex spine levels, all rigged systems (see Rig.spine) */
  private spineLevels: Uint8Array | null = null;
  /** systems are built once the spine levels are in (their geometry takes them as an attribute) */
  private spineReady: Promise<void> = Promise.resolve();
  private async loadSpine() {
    const sp = this.manifest.rig?.spine;
    if (!sp) return;
    this.spineLevels = await this.fetchGz(sp.file);
  }

  private async loadCorrectives() {
    const c = this.manifest.rig?.corr;
    if (!c) return;
    const bytes = await this.fetchGz(c.file, c.width * c.height * 8);
    if (!bytes) return;
    const tex = new THREE.DataTexture(new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2), c.width, c.height, THREE.RGBAFormat, THREE.HalfFloatType);
    tex.needsUpdate = true;
    this.shared.uCorr.value = tex;
    this.shared.uCorrW.value = c.width;
    this.hasCorr = true;
  }

  private hasCorr = false;

  /** Load every system that is currently visible (others load lazily when shown). */
  loadVisible(): Promise<void> {
    const order = [...this.systems.values()].sort((a, b) => prio(a.entry.id) - prio(b.entry.id));
    return Promise.all(order.filter((s) => this.systemAlphaMax(s.entry.id) > 0).map((s) => this.ensureSystem(s.entry.id))).then(() => {});
  }

  ensureSystem(id: string, priority = false): Promise<void> {
    const s = this.systems.get(id)!;
    if (s.load) return s.load;
    s.state = 'loading';
    const tex = s.entry.texture ? this.loadTexture(`${this.baseUrl}/${s.entry.texture}`) : Promise.resolve(null);
    s.load = Promise.all([pool!.decode(new URL(`${this.baseUrl}/${s.entry.file}`, location.href).href, s.entry, priority, (b, encoded) => {
      // as a share of the file: its unzipped size is where its last stream ends
      const raw = Math.max(...Object.values(s.entry.streams).map((v) => (v ? v[0] + v[1] : 0)));
      const f = Math.min(1, b / (encoded ? raw : s.entry.gzipBytes));
      s.loaded = f * s.entry.gzipBytes;
      this.track(s.entry.file, s.loaded, s.entry.gzipBytes);
    }), tex, this.spineReady])
      .then(([data, texture]) => {
        if (this.disposed) {
          texture?.dispose();
          return;
        }
        if (texture) s.texture = texture;
        this.buildSystem(s, data);
        s.state = 'ready';
        this.onSystemLoaded(s);
        this.onChange();
      })
      .catch((e) => {
        s.state = 'error';
        reportProblem(`Could not load the ${s.entry.id} system: ${(e as Error)?.message ?? e}`);
        this.onSystemLoaded(s);
      });
    return s.load;
  }

  private loadTexture(url: string): Promise<THREE.Texture> {
    return new THREE.TextureLoader().loadAsync(url).then((t) => {
      t.flipY = false;
      t.colorSpace = THREE.NoColorSpace; // the shader linearises
      t.anisotropy = 8;
      t.minFilter = THREE.LinearMipmapLinearFilter;
      return t;
    });
  }

  private buildSystem(s: SystemRuntime, d: DecodedSystem) {
    const g = new THREE.BufferGeometry();
    const free = function (this: THREE.BufferAttribute) {
      // geometry lives on the GPU only: drop the CPU copy after upload
      (this as unknown as { array: unknown }).array = null;
    };
    const attr = (name: string, a: THREE.BufferAttribute) => {
      a.onUpload(free);
      g.setAttribute(name, a);
    };
    attr('position', new THREE.BufferAttribute(d.pos, 4, false));
    attr('normal', new THREE.BufferAttribute(d.nrm, 4, true));
    const hasDelta = !!(d.dlt && d.dnm);
    if (hasDelta) {
      attr('delta', new THREE.BufferAttribute(d.dlt!, 4, true));
      attr('dnormal', new THREE.BufferAttribute(d.dnm!, 4, true));
    }
    if (d.dln) attr('dneg', new THREE.BufferAttribute(d.dln, 4, true));
    if (d.uv) attr('uv', new THREE.BufferAttribute(d.uv, 2, true));
    if (d.fib) attr('fiber', new THREE.BufferAttribute(d.fib, 4, true));
    if (d.skn) {
      // 4 segments + 4 weights per vertex, interleaved
      const ib = new THREE.InterleavedBuffer(d.skn, 8);
      ib.onUpload(free);
      g.setAttribute('skin', new THREE.InterleavedBufferAttribute(ib, 4, 0, false));
      g.setAttribute('skinw', new THREE.InterleavedBufferAttribute(ib, 4, 4, true));
    }
    const sp = this.manifest.rig?.spine;
    const spOff = sp?.offsets[s.entry.id];
    const hasSpine = !!(d.skn && this.spineLevels && spOff != null);
    if (hasSpine) attr('spine', new THREE.BufferAttribute(this.spineLevels!.subarray(spOff!, spOff! + s.entry.vertexCount), 1, false));
    if (d.skn && d.cor) attr('cor', new THREE.BufferAttribute(d.cor, 4, true));
    const hasCorr = this.hasCorr && !!d.cix;
    if (hasCorr) {
      const a = new THREE.BufferAttribute(d.cix!, 1, false);
      a.gpuType = THREE.IntType;
      attr('corr', a);
    }
    const index = new THREE.BufferAttribute(d.idx, 1);
    index.onUpload(free);
    g.setIndex(index);
    g.boundingSphere = new THREE.Sphere(this.center.clone(), this.size);
    const opts = {
      mat: matForSystem(s.entry.id, this.manifest.kind === 'animal'),
      hasDelta,
      deltaScale: s.entry.deltaScale,
      hasNeg: !!d.dln,
      deltaScaleNeg: s.entry.deltaScaleNeg,
      texture: s.texture ?? null,
      hasUv: !!d.uv,
      hasFiber: !!d.fib,
      hasSkin: !!d.skn,
      spineScale: hasSpine ? sp!.scale : 0,
      corScale: d.skn && d.cor ? s.entry.corScale ?? 0 : 0,
      hasCorr,
      coat: COAT[this.manifest.coat ?? 'plain'] ?? 0,
    };
    s.opaque = new THREE.Mesh(g, makeMaterial(this.shared, 0, opts));
    s.ghost = new THREE.Mesh(g, makeMaterial(this.shared, 1, opts));
    s.pick = new THREE.Mesh(g, makeMaterial(this.shared, 2, { ...opts, mat: MAT.generic }));
    if (opts.mat === MAT.fur) {
      // fur: a few offset shells drawn over the skin, strands discarded per shell
      const N = 12;
      const len = this.size * 0.006;
      s.shells = [];
      for (let k = 1; k <= N; k++) {
        const m = new THREE.Mesh(g, makeMaterial(this.shared, 0, { ...opts, shell: (len * k) / N, shellK: k / N }));
        m.frustumCulled = false;
        m.matrixAutoUpdate = false;
        m.renderOrder = 1;
        s.shells.push(m);
        this.group.add(m);
      }
    }
    for (const m of [s.opaque, s.ghost, s.pick]) {
      m.frustumCulled = false;
      m.matrixAutoUpdate = false;
    }
    s.ghost.renderOrder = 10;
    this.group.add(s.opaque, s.ghost);
    this.pickGroup.add(s.pick);
    this.updateGhostVisibility();
  }

  // ---- pose ----------------------------------------------------------------------------------

  /** Current joint angles (degrees); empty = anatomical position. */
  pose: Pose = {};

  setPose(pose: Pose) {
    this.pose = { ...pose };
    if (this.manifest.rig) {
      computeBones(this.manifest.rig, this.pose, this.shared.uBones.value, this.shared.uSpine.value);
      computeDofs(this.manifest.rig, this.pose, this.shared.uDofs.value);
      const bent = Object.keys(this.pose).some((k) => (k.startsWith('trunk/') || k.startsWith('neck/')) && this.pose[k]);
      this.conflicts = this.collider ? this.collider.check(bent ? this.bonesOf(withoutSpine(this.pose)) : this.shared.uBones.value) : [];
    }
    this.onChange();
  }

  // ---- state ---------------------------------------------------------------------------------

  /** Push the CPU state into the GPU textures (call after any batch of changes). */
  flush() {
    for (let i = 0; i < this.parts.length; i++) {
      this.stateData[i * 4 + 3] = this.alpha[i];
      this.centerData[i * 4 + 3] = this.selected.has(i) ? 1 : 0;
    }
    this.stateTex.needsUpdate = true;
    this.centerTex.needsUpdate = true;
    this.updateGhostVisibility();
    // lazily load systems that just became visible
    for (const s of this.systems.values()) if (s.state === 'idle' && this.systemAlphaMax(s.entry.id) > 0) this.ensureSystem(s.entry.id, true);
    this.onChange();
  }

  private updateGhostVisibility() {
    for (const s of this.systems.values()) {
      const [a, b] = s.entry.parts;
      let ghosts = 0,
        opaque = 0;
      for (let i = a; i < b; i++) {
        const v = this.alpha[i];
        if (v === OPAQUE) opaque++;
        else if (v > 0) ghosts++;
      }
      s.ghostCount = ghosts;
      if (s.ghost) s.ghost.visible = ghosts > 0;
      if (s.opaque) s.opaque.visible = opaque > 0;
      if (s.shells) for (const m of s.shells) m.visible = opaque > 0;
      if (s.pick) s.pick.visible = opaque > 0;
    }
  }

  systemAlphaMax(id: string): number {
    const [a, b] = this.systems.get(id)!.entry.parts;
    let m = 0;
    for (let i = a; i < b; i++) if (this.alpha[i] > m) m = this.alpha[i];
    return m;
  }

  /** 'shown' | 'hidden' | 'ghost' | 'mixed' */
  systemMode(id: string): 'shown' | 'hidden' | 'ghost' | 'mixed' {
    const [a, b] = this.systems.get(id)!.entry.parts;
    let shown = 0,
      hidden = 0,
      ghost = 0;
    for (let i = a; i < b; i++) {
      const v = this.alpha[i];
      if (v === OPAQUE) shown++;
      else if (v === 0) hidden++;
      else ghost++;
    }
    const n = b - a;
    if (shown === n) return 'shown';
    if (hidden === n) return 'hidden';
    if (ghost === n) return 'ghost';
    return 'mixed';
  }

  setAlpha(ids: Iterable<number>, a: number) {
    for (const i of ids) this.alpha[i] = a;
    this.flush();
  }

  setSystemAlpha(id: string, a: number) {
    const [s, e] = this.systems.get(id)!.entry.parts;
    // parts that are see-through by nature (cornea...) stay so when their layer is shown
    for (let i = s; i < e; i++) this.alpha[i] = a === OPAQUE ? (this.parts[i].a ?? OPAQUE) : a;
    this.flush();
  }

  private depthOrders = new Map<string, number[]>();

  /** Parts of a system from deepest to most superficial. */
  depthOrder(id: string): number[] {
    let o = this.depthOrders.get(id);
    if (!o) {
      const [s, e] = this.systems.get(id)!.entry.parts;
      o = Array.from({ length: e - s }, (_, k) => s + k);
      o.sort((x, y) => (this.parts[y].d ?? 0) - (this.parts[x].d ?? 0) || x - y);
      this.depthOrders.set(id, o);
    }
    return o;
  }

  /** Fraction (0..1) of a system's parts shown, counted from the deepest. */
  depthLevel(id: string): number {
    const o = this.depthOrder(id);
    let n = 0;
    for (const i of o) if (this.alpha[i] > 0) n++;
    return o.length ? n / o.length : 0;
  }

  /** Show the deepest fraction t of a system's parts and hide the rest (dissection in reverse). */
  setDepthLevel(id: string, t: number) {
    const o = this.depthOrder(id);
    const k = Math.round(Math.max(0, Math.min(1, t)) * o.length);
    o.forEach((i, j) => (this.alpha[i] = j < k ? this.defaultAlpha(i) : 0));
    this.flush();
  }

  /** Parts of several systems together, from deepest to most superficial. */
  depthOrderOf(ids: string[]): number[] {
    const o = ids.flatMap((id) => this.depthOrder(id));
    return o.sort((x, y) => (this.parts[y].d ?? 0) - (this.parts[x].d ?? 0) || x - y);
  }

  /** depthLevel over several systems at once (their parts ranked together by depth). */
  depthLevelOf(ids: string[]): number {
    const o = this.depthOrderOf(ids);
    let n = 0;
    for (const i of o) if (this.alpha[i] > 0) n++;
    return o.length ? n / o.length : 0;
  }

  /** setDepthLevel over several systems at once: one dissection through all of them. */
  setDepthLevelOf(ids: string[], t: number) {
    const o = this.depthOrderOf(ids);
    const k = Math.round(Math.max(0, Math.min(1, t)) * o.length);
    o.forEach((i, j) => (this.alpha[i] = j < k ? this.defaultAlpha(i) : 0));
    this.flush();
  }

  hideAll() {
    this.alpha.fill(0);
    this.flush();
  }

  /** opacity of part i when its layer is shown */
  defaultAlpha(i: number) {
    return this.parts[i].a ?? OPAQUE;
  }

  showAll() {
    for (let i = 0; i < this.alpha.length; i++) this.alpha[i] = this.defaultAlpha(i);
    const skin = this.systems.get('integumentary');
    if (skin) this.alpha.fill(0, ...skin.entry.parts);
    this.flush();
  }

  isolate(ids: Set<number>) {
    for (let i = 0; i < this.alpha.length; i++) if (!ids.has(i)) this.alpha[i] = 0;
    for (const i of ids) this.alpha[i] = OPAQUE;
    this.flush();
  }

  /** Ghost everything except ids (x-ray around the selection). */
  ghostOthers(ids: Set<number>) {
    for (let i = 0; i < this.alpha.length; i++) if (!ids.has(i) && this.alpha[i] > 0) this.alpha[i] = this.ghostAlpha;
    for (const i of ids) this.alpha[i] = OPAQUE;
    this.flush();
  }

  private tinted = new Set<number>();

  /** Paint parts in a colour (null: back to their own colour), e.g. quiz feedback. */
  tint(ids: Iterable<number>, color: string | null) {
    const c = new THREE.Color();
    for (const i of ids) {
      c.set(color ?? this.parts[i].color);
      this.stateData[i * 4] = c.r * 255;
      this.stateData[i * 4 + 1] = c.g * 255;
      this.stateData[i * 4 + 2] = c.b * 255;
      if (color) this.tinted.add(i);
      else this.tinted.delete(i);
    }
    this.stateTex.needsUpdate = true;
    this.onChange();
  }

  clearTint() {
    if (this.tinted.size) this.tint([...this.tinted], null);
  }

  setSelection(ids: Iterable<number>) {
    this.selected.clear();
    for (const i of ids) this.selected.add(i);
    this.flush();
  }

  snapshot(): Uint8Array {
    return this.alpha.slice();
  }

  restore(s: Uint8Array) {
    this.alpha.set(s);
    this.flush();
  }

  /** Bounding sphere of parts (in rest pose, ignoring explode). */
  sphereOf(ids: Iterable<number>): THREE.Sphere {
    const box = new THREE.Box3();
    const v = new THREE.Vector3();
    for (const i of ids) {
      const p = this.parts[i];
      v.set(...p.c);
      box.expandByPoint(v.clone().addScalar(-p.r * 0.7));
      box.expandByPoint(v.addScalar(p.r * 0.7));
    }
    const s = new THREE.Sphere();
    box.getBoundingSphere(s);
    // account for the current explode offset
    const ex = this.shared.uExplode.value;
    if (ex) s.center.add(s.center.clone().sub(this.center).multiplyScalar(ex));
    return s;
  }

  getInfo(): Promise<Record<string, PartInfo>> {
    this.info ??= fetch(`${this.baseUrl}/info.json`).then((r) => (r.ok ? r.json() : {}));
    return this.info;
  }

  loadedTriangles(): number {
    let t = 0;
    for (const s of this.systems.values()) if (s.state === 'ready') t += s.entry.indexCount / 3;
    return t;
  }

  dispose() {
    this.disposed = true;
    for (const s of this.systems.values()) {
      if (!s.opaque) continue;
      s.opaque.geometry.dispose();
      for (const m of [s.opaque, s.ghost!, s.pick!, ...(s.shells ?? [])]) (m.material as THREE.Material).dispose();
      s.texture?.dispose();
    }
    this.stateTex.dispose();
    this.centerTex.dispose();
    this.group.removeFromParent();
    this.pickGroup.removeFromParent();
  }
}

const PRIORITY = ['muscular', 'skeletal', 'integumentary', 'cardiac', 'digestive', 'respiratory', 'nervous', 'urinary', 'reproductive', 'endocrine', 'sensory', 'connective', 'arterial', 'venous', 'lymphatic'];
function prio(id: string) {
  const i = PRIORITY.indexOf(id);
  return i < 0 ? 99 : i;
}
