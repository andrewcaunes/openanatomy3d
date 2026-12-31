import * as THREE from 'three';
import type { AnatomyModel } from '../viewer/AnatomyModel';
import type { Viewer } from '../viewer/Viewer';
import type { Pose } from '../viewer/pose';
import { h } from '../ui/dom';
import { LANG, t, tf, tn } from '../i18n';
import { wikiSummary } from '../ui/wiki';
import { checkFacts, checkName, normalize } from './match';
import { MUSCLES, type Fact, type MuscleFacts } from './muscleData';
import { CORE, CORE_SYSTEMS } from './core';
import { GROUPS, type StructureGroup } from './groups';
import { REGIONS, REGION_OF, coarseRegion } from './zones';

/**
 * Learning quizzes on the 3D model. The structure asked about is staged on its own: coloured,
 * with the structures around it kept for orientation and the ones in front of it (found by an
 * off-screen id render from the destination view) turned to ghosts.
 */

const OPAQUE = 255;
const FAINT = 14;
const TARGET = '#29c8ff';
const ANSWER = '#3ccf78';
const ORGANS = ['cardiac', 'respiratory', 'digestive', 'urinary', 'reproductive', 'endocrine', 'lymphatic', 'sensory'];
const CATEGORIES: { id: string; label: string; sys: string[] }[] = [
  { id: 'muscles', label: 'Muscles', sys: ['muscular'] },
  { id: 'bones', label: 'Bones & cartilages', sys: ['skeletal'] },
  { id: 'connective', label: 'Tendons & ligaments', sys: ['connective'] },
  { id: 'arteries', label: 'Arteries', sys: ['arterial'] },
  { id: 'veins', label: 'Veins', sys: ['venous'] },
  { id: 'nerves', label: 'Nerves & brain', sys: ['nervous'] },
  { id: 'organs', label: 'Organs', sys: ['cardiac', 'respiratory', 'digestive', 'urinary', 'reproductive', 'endocrine', 'lymphatic'] },
  { id: 'senses', label: 'Eye & ear', sys: ['sensory'] },
];
/** the coarse regions, in an animal's words */
const ANIMAL_REGION_LABEL: Record<string, string> = { 'upper-limb': 'Forelimb', 'lower-limb': 'Hind limb' };
const DIFFS: [string, number, string][] = [
  ['Easy', 0.3, 'The large, well-known structures'],
  ['Medium', 0.58, 'Most structures a student learns'],
  ['Hard', 1.01, 'Everything in the model, down to the smallest branches'],
];
const LENGTHS: [string, number][] = [
  ['10', 10],
  ['20', 20],
  ['50', 50],
  ['∞', Infinity],
];

type Mode = 'type' | 'choice' | 'find' | 'mixed' | 'groups' | 'landmark' | 'attach' | 'action' | 'nerve';
type Ask = 'type' | 'choice' | 'find' | 'facts' | 'select';
const FACT_MODES: Mode[] = ['attach', 'action', 'nerve'];
const MODES: { id: Mode; icon: string; label: string; help: string }[] = [
  { id: 'type', icon: '⌨', label: 'Name it', help: 'A structure lights up: type its name (small typos are fine, left / right not needed).' },
  { id: 'choice', icon: '☰', label: 'Multiple choice', help: 'A structure lights up: pick its name among four neighbours or look-alikes (keys 1–4).' },
  { id: 'find', icon: '⌖', label: 'Find it', help: 'A name is given: click that structure on the model. Alt+click peels away what is in the way.' },
  { id: 'mixed', icon: '🔀', label: 'Mixed', help: 'Name it, multiple choice and find it, shuffled.' },
  { id: 'groups', icon: '⬚', label: 'Groups', help: 'Select every member of a group on the model (all the hamstrings, the rotator cuff, the carpal bones…), then Check. Alt+click peels away what hides them.' },
  { id: 'landmark', icon: '◎', label: 'Bone landmarks', help: 'A bone is shown with an area circled: name the landmark (process, tubercle, condyle…). Choices are there if you are stuck.' },
  { id: 'attach', icon: '⚓', label: 'Attachments', help: 'A muscle is shown: type its origin and insertion (e.g. "coracoid process, supraglenoid tubercle"). The bones light up on the answer.' },
  { id: 'action', icon: '↻', label: 'Actions', help: 'A muscle is shown: type what it does (e.g. "elbow flexion, supination"). Play the movements on the model afterwards.' },
  { id: 'nerve', icon: 'ϟ', label: 'Innervation', help: 'A muscle is shown: name the nerve that supplies it.' },
];
const ORIGIN = '#3ccf78';
const INSERTION = '#ff9f40';

interface Landmark {
  name: string;
  bone: string;
  side: string | null;
  p: [number, number, number];
  r: number;
}

/** accepted answers for a landmark: "Spinous process of L3" also as "spinous process", the
 * parts of "Vertebra prominens (spinous process of C7)", "femoral head" for "head of femur" */
function landmarkNames(name: string): string[] {
  const out = [name];
  const paren = name.match(/^(.+?) \((.+)\)$/);
  if (paren) out.push(paren[1], paren[2]);
  for (const n of [...out]) {
    const of = n.match(/^(.+?) of (?:the )?(\w+)$/);
    if (of) {
      out.push(of[1]);
      const adj: Record<string, string> = { femur: 'femoral', humerus: 'humeral', radius: 'radial', ulna: 'ulnar', tibia: 'tibial', fibula: 'fibular', scapula: 'scapular', talus: 'talar', mandible: 'mandibular', patella: 'patellar' };
      if (adj[of[2]]) out.push(`${adj[of[2]]} ${of[1]}`);
    }
  }
  return out;
}

export interface QuizHost {
  readonly viewer: Viewer;
  model(): AnatomyModel | null;
  /** redraw the layers panel */
  refresh(): void;
  /** current pose, and a pose to show (animated) */
  pose(): Pose;
  setPose(p: Pose, animate?: boolean): void;
  /** select structures and open their info card */
  explore(ids: number[]): void;
  /** quiz on / names hidden: the host hides the panels and tooltips that would give answers away */
  lock(on: boolean, hideNames: boolean): void;
}

interface Item {
  key: string;
  sys: string;
  name: string;
  /** part indices by side ('' for midline structures) */
  sides: Map<string, number[]>;
  centres: THREE.Vector3[];
  r: number;
  region: string;
  /** body zone (forearm, thigh...; '' for the animals) */
  zone: string;
  /** 0 (large, short name) .. 1 (tiny, long name) within its system */
  diff: number;
  /** bone landmark items: the landmark by side (sides then hold the bone's parts) */
  lms?: Map<string, Landmark>;
  /** whole-muscle items of the fact games */
  mf?: MuscleFacts;
  /** groups game */
  grp?: StructureGroup;
}

interface Question {
  item: Item;
  ids: number[];
  label: string;
  mode: Ask;
  lm?: Landmark;
  /** fact games: what the answer named, per list */
  hits?: Record<string, boolean[]>;
  /** groups game: group names selected (lower case) */
  sel?: Set<string>;
  options?: Item[];
  /** side of the structure shown ('' for midline) */
  side: string;
  hints: number;
  tries: number;
  removed: Set<number>;
  score: number;
  given: string;
  done: boolean;
  /** best score still possible after the hints taken */
  cap?: number;
}

interface Stats {
  items: Record<string, [number, number]>;
  answered: number;
  correct: number;
}

const STORE = 'oa3d.quiz.v1';
/** a group member's names: "Celiac trunk|Celiac artery" */
const alts = (n: string) => n.toLowerCase().split('|');
const CFG_STORE = 'oa3d.quiz.cfg.v1';

function loadStats(): Stats {
  try {
    const s = JSON.parse(localStorage.getItem(STORE) ?? '');
    if (s && s.items) return s;
  } catch {}
  return { items: {}, answered: 0, correct: 0 };
}

const cap = (s: string) => s[0].toUpperCase() + s.slice(1);
/** a name inside a sentence: all lower case in English, only its first letter in French (accents, eponyms) */
const low = (s: string) => (LANG === 'fr' ? s.charAt(0).toLowerCase() + s.slice(1) : s.toLowerCase());
/** singular for n (French: 0 and 1) */
const one = (n: number) => (LANG === 'fr' ? n <= 1 : n === 1);
/** t() with nodes in the placeholders (a name in bold inside a sentence) */
function tx(en: string, nodes: Record<string, Node | string>): (Node | string)[] {
  return t(en)
    .split(/(\{\w+\})/)
    .map((p) => (/^\{\w+\}$/.test(p) && p.slice(1, -1) in nodes ? nodes[p.slice(1, -1)] : p))
    .filter((p) => p !== '');
}
const shuffle = <T>(a: T[]) => {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
};

export class Quiz {
  readonly el = h('div.overlay.quiz', { style: { display: 'none' } });
  active = false;
  private state: 'setup' | 'question' | 'feedback' | 'end' = 'setup';
  private items: Item[] = [];
  private itemsOf: AnatomyModel | null = null;
  private cfg = { mode: 'type' as Mode, cats: ['muscles'], zones: [] as string[], diff: 0, len: 10 };
  private stats = loadStats();
  private seq: Item[] = [];
  private pos = 0;
  private q: Question | null = null;
  private log: Question[] = [];
  private total = 0;
  private streak = 0;
  private best = 0;
  private t0 = 0;
  private saved: { alpha: Uint8Array; pose: Pose } | null = null;
  private stageToken = 0;
  private landmarks: Landmark[] = [];
  private lmItems: Item[] = [];
  private mfItems: Item[] = [];
  private grpItems: Item[] = [];
  /** muscle facts by the model's muscle group name */
  private mfByGroup = new Map<string, MuscleFacts>();
  /** projected overlay: the circled landmark, the answer's label */
  readonly overlay = h('div.overlay.qmark', { style: { display: 'none' } }, h('div.ring'), h('div.tag'));
  private mark: { p: THREE.Vector3; r: number; ring: boolean; text: string } | null = null;

  constructor(private host: QuizHost) {
    try {
      const saved = JSON.parse(localStorage.getItem(CFG_STORE) ?? '{}');
      // a config saved before the zones: its regions become all of their zones
      if (Array.isArray(saved.regions) && !saved.zones) saved.zones = REGIONS.filter((r) => saved.regions.includes(r.id)).flatMap((r) => r.zones.map((z) => z[0]));
      delete saved.regions;
      Object.assign(this.cfg, saved);
      if (!this.cfg.len) this.cfg.len = Infinity;
    } catch {}
    // a config saved by an older version: unknown values fall back to the defaults
    if (!MODES.some((md) => md.id === this.cfg.mode)) this.cfg.mode = 'type';
    if (!Array.isArray(this.cfg.cats)) this.cfg.cats = ['muscles'];
    if (!Array.isArray(this.cfg.zones)) this.cfg.zones = [];
    if (!DIFFS[this.cfg.diff]) this.cfg.diff = 0;
    window.addEventListener('keydown', this.onKey, true);
  }

  // ---------------------------------------------------------------------------------------------
  toggle() {
    if (this.active) this.exit();
    else this.open();
  }

  open() {
    const m = this.host.model();
    if (!m) return;
    this.active = true;
    this.host.lock(true, false);   // first: it ends the explorer's own temporary states
    if (!this.saved) this.saved = { alpha: m.snapshot(), pose: { ...this.host.pose() } };
    this.el.style.display = '';
    const cw = this.host.viewer.container.clientWidth;
    // the panel covers the left of a wide stage, the top of a narrow one
    this.host.viewer.setShift(cw > 900 ? 190 : 0, cw <= 760 ? Math.round(this.host.viewer.container.clientHeight * 0.17) : 0);
    this.state = 'setup';
    this.render();
    if (this.lmOf !== m) this.loadLandmarks(m);
  }

  private lmOf: AnatomyModel | null = null;
  private async loadLandmarks(m: AnatomyModel) {
    this.lmOf = m;
    this.lmItems = [];
    let data;
    try {
      const r = await fetch(`${m.baseUrl}/landmarks.json`);
      if (!r.ok) return;
      data = await r.json();
    } catch {
      return;
    }
    if (this.host.model() !== m) return;   // another model was loaded meanwhile
    this.landmarks = data;
    const byKey = new Map<string, Item>();
    for (const lm of this.landmarks) {
      const ids = m.parts.map((p, i) => (p.sys === 'skeletal' && p.group.toLowerCase() === lm.bone.toLowerCase() && (!lm.side || !p.side || p.side === lm.side) ? i : -1)).filter((i) => i >= 0);
      if (!ids.length) continue;
      let it = byKey.get(lm.name);
      if (!it) byKey.set(lm.name, (it = { key: `lm|${lm.name}`, sys: 'skeletal', name: lm.name, sides: new Map(), centres: [], r: lm.r, region: coarseRegion(m.parts[ids[0]]), zone: m.parts[ids[0]].zone ?? '', diff: 0, lms: new Map() }));
      it.sides.set(lm.side ?? '', ids);
      it.lms!.set(lm.side ?? '', lm);
      it.centres.push(new THREE.Vector3(...lm.p));
    }
    this.lmItems = [...byKey.values()];
    if (this.active && this.state === 'setup') this.render();
  }

  /** keep the circled landmark and the answer label on their 3D point (called every frame) */
  onFrame() {
    const mk = this.mark;
    if (!mk || !this.active) return;
    const V = this.host.viewer;
    const cam = V.camera;
    const w = V.container.clientWidth;
    const hh = V.container.clientHeight;
    const a = mk.p.clone().project(cam);
    const right = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0);
    const b = mk.p.clone().addScaledVector(right, mk.r).project(cam);
    const x = ((a.x + 1) / 2) * w;
    const y = ((1 - a.y) / 2) * hh;
    const rad = Math.max(10, Math.abs(((b.x - a.x) / 2) * w));
    const ring = this.overlay.firstChild as HTMLElement;
    const tag = this.overlay.lastChild as HTMLElement;
    this.overlay.style.display = a.z < 1 ? '' : 'none';
    ring.style.display = mk.ring ? '' : 'none';
    Object.assign(ring.style, { left: `${x - rad}px`, top: `${y - rad}px`, width: `${2 * rad}px`, height: `${2 * rad}px` });
    tag.style.display = mk.text ? '' : 'none';
    tag.textContent = mk.text;
    // not under the quiz panel
    const panel = this.el.getBoundingClientRect();
    const stage = V.container.getBoundingClientRect();
    const minX = panel.width && panel.right - stage.left < w * 0.6 ? panel.right - stage.left + tag.offsetWidth / 2 + 8 : 0;
    Object.assign(tag.style, { left: `${Math.max(x, minX)}px`, top: `${y + (mk.ring ? rad + 6 : 0)}px` });
  }

  private setMark(mk: Quiz['mark']) {
    this.mark = mk;
    if (!mk) this.overlay.style.display = 'none';
    this.host.viewer.requestRender();
  }

  exit() {
    const m = this.host.model();
    this.active = false;
    this.stageToken++;
    this.clearTimers();
    this.q = null;
    this.el.style.display = 'none';
    this.setMark(null);
    this.host.viewer.setShift(0);
    this.host.lock(false, false);
    if (m && this.saved) {
      m.clearTint();
      m.setSelection([]);
      m.restore(this.saved.alpha);
      this.host.setPose(this.saved.pose, true);
      this.host.viewer.setView('front');
    }
    this.saved = null;
    this.host.explore([]);   // no stale info card
    this.host.refresh();
  }

  /** the model changed (another one was loaded): back to the setup screen */
  modelChanged() {
    this.items = [];
    this.itemsOf = null;
    this.lmItems = [];
    this.lmOf = null;
    this.stageToken++;
    this.clearTimers();
    this.q = null;
    this.setMark(null);
    if (!this.active) return;
    this.saved = null;
    this.open();
  }

  /** names must not show (tooltips, info card, layer list) while a question is open */
  get hidesNames() {
    return this.active && this.state === 'question';
  }

  /** A click on the model: returns true when the quiz used it. */
  onPick(id: number): boolean {
    if (!this.active || this.state !== 'question' || !this.q) return false;
    if (this.q.mode === 'find' && id >= 0) this.findClick(id);
    if (this.q.mode === 'select' && id >= 0) this.toggleSelect(id);
    return true;
  }

  // ---------------------------------------------------------------------------------------------
  // Pool

  private ensureItems(m: AnatomyModel) {
    if (this.itemsOf === m) return;
    this.itemsOf = m;
    const map = new Map<string, Item>();
    m.parts.forEach((p, i) => {
      if (p.sys === 'integumentary') return;
      const key = `${p.sys}|${p.group}`;
      let it = map.get(key);
      if (!it) map.set(key, (it = { key, sys: p.sys, name: cap(p.group), sides: new Map(), centres: [], r: 0, region: coarseRegion(p), zone: p.zone ?? '', diff: 0 }));
      const s = p.side ?? '';
      let arr = it.sides.get(s);
      if (!arr) it.sides.set(s, (arr = []));
      arr.push(i);
      it.r = Math.max(it.r, p.r);
    });
    const bySys = new Map<string, Item[]>();
    for (const it of map.values()) {
      for (const ids of it.sides.values()) it.centres.push(m.sphereOf(ids).center);
      let l = bySys.get(it.sys);
      if (!l) bySys.set(it.sys, (l = []));
      l.push(it);
    }
    for (const list of bySys.values()) {
      list.sort((a, b) => b.r - a.r);
      list.forEach((it, k) => {
        const words = it.name.split(/\s+/).length;
        const ofs = (it.name.match(/\bof\b/g) ?? []).length;
        // small, long-named, and branches / tributaries / segments of something: harder
        it.diff =
          0.55 * (k / Math.max(1, list.length - 1)) +
          0.25 * Math.min(1, (words - 1) / 6) +
          0.15 * Math.min(1, ofs / 2) +
          (/branch|tributar|segment|ramus|twig|plexus|proper|part of .+ (artery|vein|nerve)/i.test(it.name) ? 0.45 : 0);
        // vessels and nerves: the well-known ones are Easy, the rest at least Medium
        if (CORE_SYSTEMS.has(it.sys) && m.manifest.kind === 'human') it.diff = CORE.has(it.name.toLowerCase()) ? Math.min(it.diff, 0.2) : Math.max(it.diff, 0.31);
      });
    }
    this.items = [...map.values()];
    // whole muscles for the fact games: human anatomy textbooks (a dog's biceps is another story)
    const human = m.manifest.kind === 'human';
    this.mfByGroup.clear();
    if (human) for (const mf of MUSCLES) for (const g of mf.parts) this.mfByGroup.set(g.toLowerCase(), mf);
    this.mfItems = [];
    for (const mf of human ? MUSCLES : []) {
      const groups = new Set(mf.parts.map((g) => g.toLowerCase()));
      const it: Item = { key: `mf|${mf.name}`, sys: 'muscular', name: mf.name, sides: new Map(), centres: [], r: 0, region: REGION_OF[mf.zone], zone: mf.zone, diff: 0, mf };
      m.parts.forEach((p, i) => {
        if (p.sys !== 'muscular' || !groups.has(p.group.toLowerCase())) return;
        const sd = p.side ?? '';
        let arr = it.sides.get(sd);
        if (!arr) it.sides.set(sd, (arr = []));
        arr.push(i);
        it.r = Math.max(it.r, p.r);
      });
      if (!it.sides.size) continue;
      for (const ids of it.sides.values()) it.centres.push(m.sphereOf(ids).center);
      this.mfItems.push(it);
    }
    this.mfItems.sort((a, b) => b.r - a.r).forEach((it, k, l) => (it.diff = k / Math.max(1, l.length - 1)));
    this.grpItems = [];
    for (const g of human ? GROUPS : []) {
      const names = new Set([...g.members, ...(g.optional ?? [])].flatMap(alts));
      const it: Item = { key: `grp|${g.name}`, sys: g.sys, name: g.name, sides: new Map(), centres: [], r: 0, region: REGION_OF[g.zone], zone: g.zone, diff: 0, grp: g };
      m.parts.forEach((p, i) => {
        if (p.sys !== g.sys || !names.has(p.group.toLowerCase())) return;
        const sd = p.side ?? '';
        let arr = it.sides.get(sd);
        if (!arr) it.sides.set(sd, (arr = []));
        arr.push(i);
      });
      // midline members (lumbar vertebrae) join each side
      const mid = it.sides.get('');
      if (mid && it.sides.size > 1) {
        it.sides.delete('');
        for (const arr of it.sides.values()) arr.push(...mid);
      }
      if (g.side) for (const sd of [...it.sides.keys()]) if (sd !== g.side) it.sides.delete(sd);
      // playable only if every required member is in this model
      const present = new Set(m.parts.filter((p) => p.sys === g.sys).map((p) => p.group.toLowerCase()));
      if (it.sides.size && g.members.every((n) => alts(n).some((a) => present.has(a)))) this.grpItems.push(it);
    }
  }

  /** the items of the chosen zones (all of them with `anyZone`) */
  private pool(anyZone = false): Item[] {
    const zones = new Set(anyZone ? [] : this.cfg.zones);
    const regions = new Set([...zones].map((z) => REGION_OF[z as keyof typeof REGION_OF]));
    // the animals have no zones: their coarse region decides
    const inRegion = (it: Item) => !zones.size || (it.zone ? zones.has(it.zone) : regions.has(it.region));
    if (FACT_MODES.includes(this.cfg.mode)) {
      const lim = DIFFS[this.cfg.diff][1] + 0.12;
      return this.mfItems.filter((it) => it.diff <= lim && inRegion(it));
    }
    if (this.cfg.mode === 'groups') return this.grpItems.filter(inRegion);
    if (this.cfg.mode === 'landmark') return this.lmItems.filter(inRegion);
    const sys = new Set(CATEGORIES.filter((c) => !this.cfg.cats.length || this.cfg.cats.includes(c.id)).flatMap((c) => c.sys));
    const lim = DIFFS[this.cfg.diff][1];
    let pool = this.items.filter((it) => sys.has(it.sys) && it.diff <= lim && inRegion(it));
    if (sys.has('muscular') && this.cfg.diff < 2) {
      // Easy / Medium: whole muscles ("deltoid"), not their parts ("acromial part of deltoid")
      const split = new Set(this.mfItems.filter((it) => it.mf!.parts.length > 1).flatMap((it) => it.mf!.parts.map((g) => `muscular|${g}`.toLowerCase())));
      pool = pool.filter((it) => !split.has(it.key.toLowerCase()));
      pool.push(...this.mfItems.filter((it) => it.mf!.parts.length > 1 && it.diff <= lim + 0.12 && inRegion(it)));
    }
    return pool;
  }

  /** stats key: the fact games keep their own record of a muscle (a missed nerve is not a missed name) */
  private statKey(it: Item): string {
    return FACT_MODES.includes(this.cfg.mode) ? `${this.cfg.mode}|${it.key}` : it.key;
  }

  /** Weighted shuffle: structures missed before come back sooner. */
  private order(pool: Item[]): Item[] {
    return pool
      .map((it) => {
        const s = this.stats.items[this.statKey(it)];
        const miss = s ? 1 - s[1] / Math.max(1, s[0]) : 0.4;
        const w = 0.4 + 2 * miss;
        return { it, k: Math.pow(Math.random(), 1 / w) };
      })
      .sort((a, b) => b.k - a.k)
      .map((x) => x.it);
  }

  // ---------------------------------------------------------------------------------------------
  // Game flow

  private start(items?: Item[]) {
    const m = this.host.model();
    if (!m) return;
    this.ensureItems(m);
    try {
      localStorage.setItem(CFG_STORE, JSON.stringify({ ...this.cfg, len: Number.isFinite(this.cfg.len) ? this.cfg.len : 0 }));
    } catch {}
    const pool = items ?? this.pool();
    if (!pool.length) return;
    this.custom = !!items;
    this.seq = items ? shuffle([...items]) : this.order(pool);
    if (Number.isFinite(this.cfg.len) && !items) this.seq = this.seq.slice(0, this.cfg.len);
    this.pos = 0;
    this.log = [];
    this.total = 0;
    this.streak = 0;
    this.best = 0;
    this.t0 = performance.now();
    if (Object.keys(this.host.pose()).length) this.host.setPose({}, false);
    this.ask();
  }

  private ask() {
    this.clearTimers();
    const m = this.host.model()!;
    if (this.pos >= this.seq.length) {
      if (!Number.isFinite(this.cfg.len) && !this.custom) {
        this.seq = this.order(this.pool());
        this.pos = 0;
      } else return this.finish();
    }
    const item = this.seq[this.pos++];
    const sides = [...item.sides.keys()];
    const side = sides[Math.floor(Math.random() * sides.length)];
    const ids = item.sides.get(side)!;
    const lm = item.lms?.get(side);
    const label = lm ? lm.name : ids.length === 1 ? m.parts[ids[0]].name : side && !item.grp?.side ? `${cap(side)} ${item.name[0].toLowerCase()}${item.name.slice(1)}` : item.name;
    const cm = this.cfg.mode;
    const mode: Ask = cm === 'mixed' ? (['type', 'choice', 'find'] as Ask[])[Math.floor(Math.random() * 3)] : cm === 'landmark' ? 'type' : cm === 'groups' ? 'select' : FACT_MODES.includes(cm) ? 'facts' : (cm as Ask);
    if (Object.keys(this.host.pose()).length) this.host.setPose({}, false);
    this.q = { item, ids, label, mode, lm, side, hints: 0, tries: 0, removed: new Set(), score: 0, given: '', done: false, sel: mode === 'select' ? new Set() : undefined };
    if (mode === 'choice') this.q.options = shuffle([item, ...this.distractors(item, ids)]);
    this.state = 'question';
    this.host.lock(true, true);
    m.clearTint();
    this.setMark(null);
    this.render();
    if (lm) this.stageLandmark(ids, lm);
    else this.stage(ids, mode === 'find', mode === 'select');
  }

  private answer(score: number, given: string) {
    const q = this.q;
    if (!q || q.done) return;
    q.done = true;
    q.score = Math.max(0, Math.min(score, q.cap ?? 1));
    q.given = given;
    this.total += q.score;
    this.streak = q.score >= 1 ? this.streak + 1 : 0;
    this.best = Math.max(this.best, this.streak);
    this.log.push(q);
    const s = (this.stats.items[this.statKey(q.item)] ??= [0, 0]);
    s[0]++;
    s[1] += q.score >= 1 ? 1 : 0;
    this.stats.answered++;
    if (q.score >= 1) this.stats.correct++;
    try {
      localStorage.setItem(STORE, JSON.stringify(this.stats));
    } catch {}
    this.state = 'feedback';
    this.host.lock(true, false);
    const m = this.host.model()!;
    if (q.mode === 'find') {
      m.clearTint();
      this.stage(q.ids, false).then(() => this.q === q && m.tint(q.ids, ANSWER));
    }
    if (q.mode === 'select') {
      // tints set by submitSelection
    } else if (q.lm) this.setMark({ p: new THREE.Vector3(...q.lm.p), r: q.lm.r, ring: true, text: tn(q.lm.name) });
    else if (q.mode === 'facts') {
      m.tint(q.ids, ANSWER);
      this.setMark({ p: m.sphereOf(q.ids).center, r: 0, ring: false, text: tn(q.item.name) });
      if (this.cfg.mode === 'attach') {
        this.showBones(q, q.item.mf!.origin, ORIGIN);
        this.showBones(q, q.item.mf!.insertion, INSERTION);
      }
    } else {
      m.tint(q.ids, ANSWER);
      this.setMark({ p: m.sphereOf(q.ids).center, r: 0, ring: false, text: tn(q.item.name) });
    }
    m.setSelection(q.lm || q.mode === 'select' ? [] : q.ids);
    this.render();
  }

  private next() {
    if (this.state === 'feedback') this.ask();
  }

  private finish() {
    this.clearTimers();
    if (Object.keys(this.host.pose()).length) this.host.setPose({}, false);   // a ▶ cut short
    this.state = 'end';
    this.q = null;
    this.stageToken++;
    this.setMark(null);
    const m = this.host.model()!;
    m.setSelection([]);
    m.clearTint();
    if (this.saved) m.restore(this.saved.alpha);
    this.host.viewer.setView('front');
    this.host.refresh();
    this.host.lock(true, false);
    this.render();
  }

  // ---------------------------------------------------------------------------------------------
  // Answers

  private submitTyped(text: string) {
    const q = this.q!;
    if (!text.trim()) return;
    const v = checkName(text, q.lm ? landmarkNames(q.lm.name) : [q.item.name, q.label], this.rivalNames(q));
    const capMax = 1 - 0.25 * q.hints;
    this.verdictNote =
      v.score >= 1 && v.typo ? t('Watch the spelling.') : v.score === 0.5 ? t('Half a point: that names the whole structure, this is one of its parts.') : v.close ? t('Close, but not quite.') : '';
    if (q.hints && v.score > capMax) this.verdictNote += ' ' + t(one(q.hints) ? '{n} hint used.' : '{n} hints used.', { n: q.hints });
    this.answer(Math.min(v.score, capMax), text);
  }
  private verdictNote = '';

  private choose(k: number) {
    const q = this.q!;
    if (!q.options || q.done || q.removed.has(k) || k >= q.options.length) return;
    const ok = q.options[k] === q.item;
    this.verdictNote = '';
    this.answer(ok ? 1 - 0.5 * q.hints : 0, tn(q.options[k].name));
  }

  /** fact games: score the named facts */
  private submitFacts(texts: Record<string, string>) {
    const q = this.q!;
    const mf = q.item.mf!;
    if (!Object.values(texts).some((t) => t.trim())) return;
    const frac = (hits: boolean[]) => (hits.length ? hits.filter(Boolean).length / hits.length : 1);
    let score = 0;
    q.hits = {};
    if (this.cfg.mode === 'attach') {
      q.hits.origin = checkFacts(texts.origin ?? '', mf.origin);
      q.hits.insertion = checkFacts(texts.insertion ?? '', mf.insertion);
      score = (frac(q.hits.origin) + frac(q.hits.insertion)) / 2;
    } else if (this.cfg.mode === 'action') {
      q.hits.actions = checkFacts(texts.actions ?? '', mf.actions);
      score = Math.min(1, q.hits.actions.filter(Boolean).length / Math.min(2, mf.actions.length));
    } else {
      q.hits.nerve = checkFacts(texts.nerve ?? '', mf.nerve);
      score = q.hits.nerve.some(Boolean) ? 1 : 0;
    }
    score = Math.round(score * 4) / 4;
    this.verdictNote = q.hints && score > 0.5 ? t('Hint used: half a point at most.') : '';
    this.answer(Math.min(score, q.hints ? 0.5 : 1), Object.values(texts).filter((t) => t.trim()).join(' · '));
  }

  /** bones a list of attachments is on (same side as the muscle shown), made visible and tinted */
  private showBones(q: Question, facts: Fact[], color: string) {
    const m = this.host.model()!;
    const side = m.parts[q.ids[0]].side;
    const names = new Set(facts.flatMap((f) => f.bones ?? []).map((b) => b.toLowerCase()));
    const ids = m.parts.map((p, i) => ((p.sys === 'skeletal' || p.sys === 'connective') && names.has(p.group.toLowerCase()) && (!p.side || !side || p.side === side) ? i : -1)).filter((i) => i >= 0);
    for (const i of ids) m.alpha[i] = OPAQUE;
    m.flush();
    m.tint(ids, color);
  }

  /** play an action's movement on the model, then come back */
  private playMove(f: Fact, q: Question) {
    if (!f.move) return;
    const m = this.host.model()!;
    const sd = m.parts[q.ids[0]].side === 'right' ? 'R' : 'L';
    this.host.setPose({ [`${f.move.joint}.${sd}/${f.move.dof}`]: f.move.angle }, true);
    const token = ++this.playToken;
    this.later(() => this.q === q && token === this.playToken && this.host.setPose({}, true), 1700);
  }

  /** groups game: a click (de)selects that structure (all its parts on the side shown) */
  private toggleSelect(id: number) {
    const q = this.q!;
    const m = this.host.model()!;
    const p = m.parts[id];
    const key = p.group.toLowerCase();
    const side = m.parts[q.ids[0]].side;
    const ids = m.parts.map((x, i) => (x.group.toLowerCase() === key && x.sys === p.sys && (!x.side || x.side === (p.side ?? side)) ? i : -1)).filter((i) => i >= 0);
    if (q.sel!.has(key)) {
      q.sel!.delete(key);
      m.tint(ids, null);
    } else {
      q.sel!.add(key);
      m.tint(ids, TARGET);
    }
    this.render();
  }

  private submitSelection() {
    const q = this.q!;
    const g = q.item.grp!;
    const m = this.host.model()!;
    const R = g.members.map(alts);
    const req = new Set(R.flat());
    const opt = new Set((g.optional ?? []).flatMap(alts));
    const sel = q.sel!;
    const hit = R.map((a) => a.some((x) => sel.has(x)));
    const tp = hit.filter(Boolean).length;
    const fp = [...sel].filter((k) => !req.has(k) && !opt.has(k));
    q.hits = { members: hit };
    this.wrongPicks = fp.map((k) => cap(m.parts.find((p) => p.group.toLowerCase() === k)?.group ?? k));
    const score = Math.min(q.hints ? 0.5 : 1, Math.round(Math.max(0, (tp - fp.length) / R.length) * 4) / 4);
    this.verdictNote = g.note ? t(g.note) : '';
    this.answer(score, t('{n} selected', { n: sel.size }));
    // members: found green, missed yellow (shown), wrong picks red
    const side = m.parts[q.ids[0]].side;
    const ofGroup = (k: string) => m.parts.map((x, i) => (x.sys === g.sys && x.group.toLowerCase() === k && (!x.side || !side || x.side === side) ? i : -1)).filter((i) => i >= 0);
    m.clearTint();
    R.forEach((a, k) => {
      const ids = a.flatMap(ofGroup);
      for (const i of ids) m.alpha[i] = OPAQUE;
      m.tint(ids, hit[k] ? ANSWER : '#ffd23f');
    });
    for (const n of opt) if (sel.has(n)) m.tint(ofGroup(n), ANSWER);
    const ofAny = (k: string) => m.parts.map((x, i) => (x.group.toLowerCase() === k && (!x.side || !side || x.side === side) ? i : -1)).filter((i) => i >= 0);
    for (const k of fp) m.tint(ofAny(k), '#ff6b5e');
    m.flush();
    this.setMark(null);
    this.render();
  }
  private wrongPicks: string[] = [];
  /** a set list (my mistakes, retry the missed): it ends when done, whatever the length setting */
  private custom = false;
  private playToken = 0;

  /** the other structures a misspelt answer might be meant for */
  private rivalNames(q: Question): string[] {
    if (q.lm) return this.lmItems.filter((it) => it.name !== q.lm!.name).map((it) => it.name);
    return this.items.filter((it) => it !== q.item && it.sys === q.item.sys).map((it) => it.name);
  }

  /** name it: stuck? four choices instead, for half a point */
  private showChoices() {
    const q = this.q!;
    if (q.done || q.mode !== 'type') return;
    q.options = shuffle([q.item, ...this.distractors(q.item, q.ids)]);
    q.mode = 'choice';
    // letters already shown keep their cost
    q.cap = Math.min(q.cap ?? 1, 1 - 0.25 * q.hints, 0.5);
    q.hints = 1;
    this.render();
  }

  private findClick(id: number) {
    const q = this.q!;
    const m = this.host.model()!;
    q.tries++;
    // any part of the structure, either side (whole muscles span several groups)
    if ([...q.item.sides.values()].some((a) => a.includes(id))) {
      this.verdictNote = q.tries > 1 ? t('Found on try {n}.', { n: q.tries }) : '';
      this.answer(([1, 0.5, 0.25][q.tries - 1] ?? 0) * (q.hints ? 0.5 : 1), '');
      return;
    }
    m.tint([id], '#e0605a');
    this.wrongName = m.parts[id].name;
    if (q.tries >= 3) {
      this.verdictNote = t('Three misses: the last one was the {name}.', { name: low(tn(this.wrongName)) });
      this.answer(0, tn(this.wrongName));
      return;
    }
    this.render();
  }
  private wrongName = '';
  private timers: number[] = [];
  private later(fn: () => void, ms: number) {
    this.timers.push(window.setTimeout(fn, ms));
  }
  private clearTimers() {
    this.timers.forEach((t) => clearTimeout(t));
    this.timers = [];
  }

  private hint() {
    const q = this.q!;
    if (q.done) return;
    if (q.mode === 'choice' && q.options) {
      const wrong = q.options.map((o, k) => (o !== q.item && !q.removed.has(k) ? k : -1)).filter((k) => k >= 0);
      if (wrong.length <= 1) return;
      // two out, but never all of them
      q.removed.add(wrong[Math.floor(Math.random() * wrong.length)]);
      if (wrong.length > 2) q.removed.add(wrong.filter((k) => !q.removed.has(k))[0]);
      q.hints = 1;
    } else if (q.mode === 'select') {
      if (q.hints) return;
      q.hints = 1;
      const g = q.item.grp!;
      this.verdictNote = '';
      const m = this.host.model()!;
      const missing = g.members.map(alts).find((a) => !a.some((x) => q.sel!.has(x))) ?? [];
      const ids = q.ids.filter((i) => missing.includes(m.parts[i].group.toLowerCase()));
      if (ids.length) {
        m.setSelection(ids);
        this.later(() => this.q === q && !q.done && m.setSelection([]), 2500);
      }
    } else if (q.mode === 'facts') {
      if (q.hints) return;
      q.hints = 1;
      const mf = q.item.mf!;
      if (this.cfg.mode === 'attach') this.showBones(q, [...mf.origin, ...mf.insertion], '#ffd23f');
    } else if (q.mode === 'find') {
      if (q.hints) return;
      q.hints = 1;
      // the side of the body and the system, then a pulse of the neighbourhood
      this.host.viewer.focus(q.ids);
    } else {
      if (q.hints >= 3) return;
      q.hints++;
    }
    this.render();
  }

  private masked(name: string, level: number): string {
    return name
      .split(' ')
      .map((w) => {
        const keep = level >= 3 ? Math.ceil(w.length / 2) : level === 2 ? Math.min(3, w.length) : 1;
        return w.slice(0, keep) + w.slice(keep).replace(/\p{L}/gu, '·');
      })
      .join(' ');
  }

  private distractors(item: Item, ids: number[]): Item[] {
    const m = this.host.model()!;
    const lm = this.q?.lm;
    const c0 = lm ? new THREE.Vector3(...lm.p) : m.sphereOf(ids).center;
    const lim = Math.min(1.01, DIFFS[this.cfg.diff][1] + 0.25);
    const own = normalize(item.name);
    const cands = (item.lms ? this.lmItems : item.mf ? [...this.mfItems, ...this.items.filter((o) => o.sys === 'muscular' && !this.mfByGroup.get(o.name.toLowerCase())?.parts.length)] : this.items).filter((o) => o.sys === item.sys && o !== item && o.diff <= lim && normalize(o.name) !== own);
    const near = cands
      // landmarks: the same bone's first (an arm hangs beside the pelvis)
      .map((o) => ({ o, d: Math.min(...o.centres.map((c) => c.distanceTo(c0))) + (lm && o.lms && [...o.lms.values()][0].bone !== lm.bone ? 1 : 0) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 7)
      .map((x) => x.o);
    const words = new Set(own.split(' ').filter((w) => w.length > 3));
    const similar = cands
      .map((o) => {
        const ws = normalize(o.name).split(' ');
        return { o, s: ws.filter((w) => words.has(w)).length / Math.sqrt(ws.length + words.size) };
      })
      .filter((x) => x.s > 0)
      .sort((a, b) => b.s - a.s)
      .slice(0, 5)
      .map((x) => x.o);
    const out: Item[] = [];
    const take = (list: Item[], n: number) => {
      for (const o of shuffle([...list])) if (out.length < n && !out.includes(o)) out.push(o);
    };
    take(similar, 1);
    take(near, 3);
    take(cands, 3);
    return out;
  }

  // ---------------------------------------------------------------------------------------------
  // Staging

  private contextSystems(sys: string): Set<string> {
    if (sys === 'skeletal') return new Set(['skeletal', 'connective']);
    if (sys === 'muscular' || sys === 'connective') return new Set(['skeletal', 'muscular', 'connective']);
    if (sys === 'arterial' || sys === 'venous' || sys === 'nervous') return new Set(['skeletal', 'muscular', sys, ...ORGANS]);
    return new Set(['skeletal', 'muscular', 'arterial', 'venous', ...ORGANS]);
  }

  /** View direction: from the bones around the structure out through it (a muscle is seen from
   * the side away from its bone), else from the front, turned toward the structure's side. */
  private viewDir(m: AnatomyModel, ids: number[], tc: THREE.Vector3, tr: number): THREE.Vector3 {
    const T = new Set(ids);
    const front = new THREE.Vector3(...m.manifest.front).normalize();
    const acc = new THREE.Vector3();
    let W = 0;
    const v = new THREE.Vector3();
    if (m.parts[ids[0]].sys !== 'skeletal')
      m.parts.forEach((p, i) => {
        if (p.sys !== 'skeletal' || T.has(i)) return;
        v.set(...p.c);
        const d = v.distanceTo(tc);
        if (d > tr + 0.1 + p.r * 0.5) return;
        const w = p.r / (d + 0.03);
        acc.addScaledVector(v, w);
        W += w;
      });
    const dir = new THREE.Vector3();
    if (W) {
      dir.copy(tc).sub(acc.divideScalar(W));
      dir.y *= 0.75;
    }
    if (dir.length() < Math.max(0.01, tr * 0.25)) {
      const side = tc.x - m.center.x;
      dir.copy(front).add(new THREE.Vector3(Math.abs(side) > 0.03 ? Math.sign(side) * 0.6 : 0, 0, 0));
    }
    dir.normalize();
    if (dir.dot(front) > -0.5) dir.addScaledVector(front, 0.3);
    dir.y += 0.12;
    return dir.normalize();
  }

  /** a bone with one of its landmarks circled; the bones around it as ghosts */
  private async stageLandmark(ids: number[], lm: Landmark) {
    const token = ++this.stageToken;
    const m = this.host.model()!;
    const V = this.host.viewer;
    const p = new THREE.Vector3(...lm.p);
    const bs = m.sphereOf(ids);
    const T = new Set(ids);
    m.alpha.fill(0);
    m.clearTint();
    m.setSelection([]);
    m.parts.forEach((q, i) => {
      if (q.sys !== 'skeletal') return;
      if (T.has(i)) m.alpha[i] = OPAQUE;
      else if (Math.hypot(q.c[0] - bs.center.x, q.c[1] - bs.center.y, q.c[2] - bs.center.z) < bs.radius + q.r * 0.5 + 0.03) m.alpha[i] = 45;
    });
    m.flush();
    this.host.refresh();
    await m.ensureSystem('skeletal', true);
    if (token !== this.stageToken) return;
    const front = new THREE.Vector3(...m.manifest.front).normalize();
    const dir = p.clone().sub(bs.center);
    dir.y *= 0.5;
    if (dir.length() < 1e-3) dir.copy(front);
    dir.normalize();
    if (dir.dot(front) > -0.5) dir.addScaledVector(front, 0.25);
    dir.y += 0.1;
    dir.normalize();
    V.flyTo(bs.center.clone().lerp(p, 0.5), Math.max(bs.radius * 0.6, 0.05), dir);
    V.animateFor(1200);
    this.setMark({ p, r: lm.r, ring: true, text: '' });
  }

  private async stage(ids: number[], find: boolean, group = false) {
    const token = ++this.stageToken;
    const m = this.host.model()!;
    const V = this.host.viewer;
    const T = new Set(ids);
    const sph = m.sphereOf(ids);
    let tc = sph.center.clone();
    let tr = Math.max(sph.radius, 0.006);
    if (group) {
      // frame the members' bodies, not their tendons out to the fingertips
      const cs = ids.map((i) => new THREE.Vector3(...m.parts[i].c));
      tc = cs.reduce((a, b) => a.add(b), new THREE.Vector3()).divideScalar(cs.length);
      const rs = ids.map((i) => m.parts[i].r).sort((a, b) => a - b);
      tr = Math.min(tr, Math.max(...cs.map((c) => c.distanceTo(tc))) + rs[rs.length >> 1] * 0.6);
    }
    const p0 = m.parts[ids[0]];
    const ctx = this.contextSystems(p0.sys);
    const R = Math.min(0.22, Math.max(0.05, tr * 1.8 + 0.03)) * (find ? 1.5 : 1);
    const dt = Math.min(...ids.map((i) => m.parts[i].d ?? 0));
    const region = p0.region;
    const tree = ['arterial', 'venous', 'nervous', 'lymphatic'].includes(p0.sys);
    m.alpha.fill(0);
    m.clearTint();
    m.parts.forEach((p, i) => {
      if (p.sys === 'skeletal') m.alpha[i] = FAINT;
      if (!ctx.has(p.sys)) return;
      const d = Math.hypot(p.c[0] - tc.x, p.c[1] - tc.y, p.c[2] - tc.z);
      // other body regions only right next to it (not the thigh beside a hanging hand)
      if (p.region === region ? d > R + p.r * 0.6 : d > R * 0.35 + p.r * 0.15) return;
      // find it: the layers over the structure are dissected away (not ghosted: that would point at it)
      if (find && p.sys !== 'skeletal' && (p.d ?? 0) < dt - 2) return;
      // a vessel or nerve among its look-alike neighbours: they stay, see-through
      m.alpha[i] = tree && p.sys === p0.sys && !group && !find ? 110 : m.defaultAlpha(i);   // (find it, groups: they must stay clickable and not give it away)
    });
    for (const i of ids) m.alpha[i] = OPAQUE;
    if (!find && !group) m.tint(ids, TARGET);
    m.setSelection(find || group ? [] : ids);
    this.host.refresh();
    const need = new Set<string>();
    m.parts.forEach((p, i) => m.alpha[i] > 0 && need.add(p.sys));
    await Promise.all([...need].map((s) => m.ensureSystem(s, true)));
    if (token !== this.stageToken) return;
    const gv = (this.q?.item ?? this.reviewed?.item)?.grp?.view;
    const dir = group && gv ? new THREE.Vector3(p0.side === 'right' ? -gv[0] : gv[0], gv[1], gv[2]).normalize() : this.viewDir(m, ids, tc, tr);
    const radius = Math.max(tr * (group ? 1.25 : find ? 2.2 : 1.9), find ? 0.09 : 0.045);
    let center = tc;
    if (find && !group) {
      // not centred on the answer
      const right = new THREE.Vector3(0, 1, 0).cross(dir).normalize();
      center = tc.clone().addScaledVector(right, (Math.random() - 0.5) * radius * 0.7).add(new THREE.Vector3(0, (Math.random() - 0.5) * radius * 0.5, 0));
    }
    if (!find) this.ghostOccluders(m, V.cameraAt(center, radius, dir), T);
    V.flyTo(center, radius, dir.clone());
    V.animateFor(1200);
    this.host.refresh();
  }

  /** Parts in front of the target in the destination view become ghosts (layer after layer). */
  private ghostOccluders(m: AnatomyModel, cam: THREE.PerspectiveCamera, T: Set<number>) {
    const V = this.host.viewer;
    const w = 200;
    const hh = Math.max(64, Math.round(w / cam.aspect));
    const save = m.snapshot();
    for (let i = 0; i < m.alpha.length; i++) if (!T.has(i) && m.alpha[i] === OPAQUE) m.alpha[i] = 0;
    m.flush();
    const fp = V.renderIds(cam, w, hh);
    m.restore(save);
    const mask: number[] = [];
    fp.forEach((id, k) => T.has(id) && mask.push(k));
    if (!mask.length) return;
    for (let it = 0; it < 10; it++) {
      const ids = V.renderIds(cam, w, hh);
      const count = new Map<number, number>();
      for (const k of mask) {
        const id = ids[k];
        if (id >= 0 && !T.has(id)) count.set(id, (count.get(id) ?? 0) + 1);
      }
      let n = 0;
      for (const [id, c] of count)
        if (c >= 2 || mask.length < 50) {
          // the outer layer a ghost, for context; the ones under it gone (stacked ghosts veil the target)
          m.alpha[id] = it === 0 ? m.ghostAlpha : 0;
          n++;
        }
      if (!n) break;
      m.flush();
    }
  }

  // ---------------------------------------------------------------------------------------------
  // UI

  private onKey = (e: KeyboardEvent) => {
    if (!this.active) return;
    const t = e.target as HTMLElement;
    const typing = t.tagName === 'INPUT' && (t as HTMLInputElement).type === 'text';
    const k = e.key.toLowerCase();
    if (this.state === 'feedback' && e.key === 'Enter' && t.tagName !== 'BUTTON') {
      e.preventDefault();
      e.stopPropagation();
      return this.next();
    }
    if (this.state !== 'question' || typing) return;
    if (this.q?.mode === 'choice' && /^[1-4]$/.test(k)) {
      e.preventDefault();
      e.stopPropagation();
      return this.choose(Number(k) - 1);
    }
    // explorer shortcuts that would hide the structure asked about or name it
    if (['h', 'i', 'g', 'p', 'x', 'delete', 'backspace', 'escape', '/', 'a'].includes(k) || ((e.ctrlKey || e.metaKey) && (k === 'z' || k === 'y'))) e.stopPropagation();
  };

  private renderedQ: Question | null = null;
  private render() {
    const el = this.el;
    const typed = this.state === 'question' && this.q && this.renderedQ === this.q ? [...el.querySelectorAll<HTMLInputElement>('input[type=text]')].map((i) => i.value) : null;
    this.renderedQ = this.state === 'question' ? this.q : null;
    el.replaceChildren();
    if (typed) queueMicrotask(() => el.querySelectorAll<HTMLInputElement>('input[type=text]').forEach((inp, k) => typed[k] && (inp.value = typed[k])));
    const close = h('button.tog.close', { onclick: () => this.exit(), title: t('Leave the quiz (Q)') }, '✕');
    if (this.state === 'setup') return el.append(close, ...this.renderSetup().filter((n): n is Node => !!n));
    if (this.state === 'end') return el.append(close, ...this.renderEnd());
    el.append(close, ...this.renderQuestion());
  }

  private renderSetup(): (Node | null)[] {
    const m = this.host.model()!;
    this.ensureItems(m);
    const present = new Set(m.manifest.systems.map((s) => s.id));
    const cats = CATEGORIES.filter((c) => c.sys.some((s) => present.has(s)));
    const count = h('span.count');
    const startBtn = h('button.primary', { onclick: () => this.start() }, t('Start')) as HTMLButtonElement;
    // structures of this selection answered wrong more often than right: a session of just those
    const missed = () =>
      this.pool().filter((it) => {
        const st = this.stats.items[this.statKey(it)];
        return st && st[1] < st[0] * 0.5;
      });
    const mistakesBtn = h('button', { title: t('Only the structures you got wrong more often than right') }) as HTMLButtonElement;
    mistakesBtn.onclick = () => {
      const l = missed();
      if (l.length) this.start(this.order(l).slice(0, Number.isFinite(this.cfg.len) ? this.cfg.len : l.length));
    };
    const refresh = () => {
      drawAreas();
      const n = this.pool().length;
      count.textContent = many(n);
      startBtn.disabled = n === 0;
      const k = missed().length;
      mistakesBtn.textContent = t('↺ My mistakes ({n})', { n: k });
      mistakesBtn.style.display = k ? '' : 'none';
    };
    const many = (n: number) => t(one(n) ? '{n} structure' : '{n} structures', { n });
    const seg = <T>(opts: [string, T, string?][], get: () => T, set: (v: T) => void) => {
      const box = h('div.seg');
      const draw = () =>
        box.replaceChildren(
          ...opts.map(([lbl, v, tip]) =>
            h('button', { class: get() === v ? 'on' : '', title: tip ?? '', onclick: () => (set(v), draw(), refresh()) }, lbl),
          ),
        );
      draw();
      return box;
    };
    const chips = (opts: [string, string][], list: () => string[], set: (l: string[]) => void, allLabel: string) => {
      const box = h('div.chips');
      const draw = () => {
        const cur = list();
        box.replaceChildren(
          h('button', { class: cur.length === 0 || cur.length === opts.length ? 'on' : '', onclick: () => (set(opts.map((o) => o[0])), draw(), refresh()) }, allLabel),
          ...opts.map(([id, lbl]) =>
            h(
              'button',
              {
                class: cur.includes(id) && cur.length !== opts.length ? 'on' : '',
                onclick: () => {
                  const l = cur.length === opts.length ? [] : cur.filter((x) => x !== id);
                  if (!cur.includes(id) || cur.length === opts.length) l.push(id);
                  set(l.length ? l : [id]);
                  draw();
                  refresh();
                },
              },
              lbl,
            ),
          ),
        );
      };
      draw();
      return box;
    };
    const modeHelp = h('div.help');
    const lmMode = this.cfg.mode === 'landmark';
    // categories only for the identification games; no level for the curated lists
    const noCats = lmMode || this.cfg.mode === 'groups' || FACT_MODES.includes(this.cfg.mode);
    const noLevel = lmMode || this.cfg.mode === 'groups';
    const modes = h('div.modes');
    const drawModes = () => {
      modes.replaceChildren(
        ...MODES.map((md) => {
          // a mode with nothing to ask on this model (landmarks of the animals...) is greyed out
          const empty = md.id === 'landmark' ? !this.lmItems.length : md.id === 'groups' ? !this.grpItems.length : FACT_MODES.includes(md.id) ? !this.mfItems.length : false;
          return h(
            'button.mode',
            { class: (this.cfg.mode === md.id ? 'on ' : '') + (empty ? 'empty' : ''), title: empty ? t('Not available for this model yet') : '', onclick: () => ((this.cfg.mode = md.id), this.render()) },
            h('span.ico', {}, md.icon),
            t(md.label),
          );
        }),
      );
      modeHelp.textContent = t(MODES.find((md) => md.id === this.cfg.mode)!.help);
    };
    drawModes();
    // body areas: a region selects all of its zones; each zone shows how many structures it holds
    const human = m.parts.some((p) => p.zone);
    const areas = h('div.areas', { class: human ? '' : 'flat' });
    const drawAreas = () => {
      const nz = new Map<string, number>();
      const nr = new Map<string, number>();
      for (const it of this.pool(true)) {
        if (it.zone) nz.set(it.zone, (nz.get(it.zone) ?? 0) + 1);
        nr.set(it.region, (nr.get(it.region) ?? 0) + 1);
      }
      const cur = new Set(this.cfg.zones);
      const setZones = (l: Set<string>) => ((this.cfg.zones = [...l]), refresh());
      areas.replaceChildren(
        h('button.all', { class: cur.size ? '' : 'on', onclick: () => setZones(new Set()) }, t('Whole body')),
        ...REGIONS.map((r) => {
          const ids = r.zones.map((z) => z[0]);
          // (an animal's region stands for any of its zones: the forearm chosen on a human is its forelimb)
          const allOn = human ? ids.every((z) => cur.has(z)) : ids.some((z) => cur.has(z));
          const n = human ? ids.reduce((a, z) => a + (nz.get(z) ?? 0), 0) : nr.get(r.id) ?? 0;
          const head = h(
            'button.reg',
            {
              class: (allOn ? 'on ' : '') + (n ? '' : 'empty'),
              title: t(allOn ? 'Unselect {region} · {count}' : 'All of the {region} · {count}', { region: low(t(r.label)), count: many(n) }),
              onclick: () => {
                const l = new Set(cur);
                for (const z of ids) allOn ? l.delete(z) : l.add(z);
                setZones(l);
              },
            },
            t(human ? r.label : ANIMAL_REGION_LABEL[r.id] ?? r.label),
          );
          if (!human) return head;
          return h(
            'div.area',
            {},
            head,
            h(
              'div.zones',
              {},
              ...r.zones.map(([z, lbl, tip]) => {
                const k = nz.get(z) ?? 0;
                return h(
                  'button',
                  {
                    class: (cur.has(z) ? 'on ' : '') + (k ? '' : 'empty'),
                    title: `${t(tip)} · ${many(k)}`,
                    onclick: () => {
                      const l = new Set(cur);
                      if (!l.delete(z)) l.add(z);
                      setZones(l);
                    },
                  },
                  t(lbl),
                  h('span.n', {}, String(k)),
                );
              }),
            ),
          );
        }),
      );
    };
    const s = this.stats;
    refresh();
    return [
      h('h3', {}, t('🎓 Anatomy quiz')),
      modes,
      modeHelp,
      noCats ? null : h('div.lbl', {}, t('Structures')),
      noCats
        ? null
        : chips(
            cats.map((c) => [c.id, t(c.label)]),
            () => this.cfg.cats,
            (l) => (this.cfg.cats = l),
            t('All'),
          ),
      h('div.lbl', {}, t('Body area')),
      areas,
      h('div.row2', {}, noLevel ? null : h('div', {}, h('div.lbl', {}, t('Level')), seg(DIFFS.map(([l, , tip], k) => [t(l), k, t(tip)] as [string, number, string]), () => this.cfg.diff, (v) => (this.cfg.diff = v))), h('div', {}, h('div.lbl', {}, t('Questions')), seg(LENGTHS.map(([l, v]) => [l, v] as [string, number]), () => this.cfg.len, (v) => (this.cfg.len = v)))),
      h('div.go', {}, count, mistakesBtn, startBtn),
      s.answered ? h('div.stat', {}, t(one(s.answered) ? '{n} answer so far · {pct} % right · missed structures come back more often' : '{n} answers so far · {pct} % right · missed structures come back more often', { n: s.answered, pct: Math.round((100 * s.correct) / s.answered) })) : null,
    ];
  }

  private header(): Node {
    const n = Number.isFinite(this.cfg.len) ? this.seq.length : 0;
    const done = this.log.length;
    return h(
      'div.progress',
      {},
      h('span', {}, n ? `${Math.min(this.pos, n)} / ${n}` : `#${done + (this.state === 'question' ? 1 : 0)}`),
      h('span', {}, done ? t('Score {score} / {n}', { score: fmt(this.total), n: done }) : t('Score {score}', { score: fmt(this.total) })),
      this.streak >= 2 ? h('span.streak', {}, `🔥 ${this.streak}`) : h('span'),
      n ? h('div.bar', {}, h('div', { style: { width: `${(100 * done) / n}%` } })) : done ? h('button.mini.endless-end', { onclick: () => this.finish(), title: t('End the session and see the results') }, t('End')) : null,
    );
  }

  private renderQuestion(): Node[] {
    const q = this.q!;
    const m = this.host.model()!;
    const sysLabel = tn(m.manifest.systems.find((s) => s.id === q.item.sys)?.label ?? q.item.sys);
    const out: Node[] = [this.header()];
    const feedback = this.state === 'feedback';
    if (q.mode === 'find') {
      out.push(h('div.prompt', {}, tx('Find the {name}', { name: h('b', {}, low(tn(q.item.name))) })), h('div.sub', {}, t('{system} · click it on the model · Alt+click peels away what hides it', { system: sysLabel })));
      const left = 3 - q.tries;
      if (!feedback && q.tries) out.push(h('div.miss', {}, t(one(left) ? '✗ That is the {name}. {n} more try.' : '✗ That is the {name}. {n} more tries.', { name: low(tn(this.wrongName)), n: left })));
    } else if (q.mode === 'select') {
      out.push(h('div.prompt', {}, tx('Select all the {name}', { name: h('b', {}, low(t(q.item.name))) })), h('div.sub', {}, t('Click to select or unselect · Alt+click peels away · {n} selected', { n: q.sel!.size })));
    } else if (q.mode === 'facts') {
      const ask = { attach: 'where does it attach?', action: 'what does it do?', nerve: 'which nerve supplies it?' }[this.cfg.mode as 'attach'];
      out.push(h('div.prompt', {}, h('b', {}, this.shown(q)), h('span.ask', {}, ` — ${t(ask)}`)), h('div.sub', {}, t('Several answers: separate them with commas')));
    } else if (q.lm) out.push(h('div.prompt', {}, t('Name the circled landmark')), h('div.sub', {}, tn(q.lm.side ? cap(q.lm.side) + ' ' + q.lm.bone.toLowerCase() : q.lm.bone)));
    else out.push(h('div.prompt', {}, t('What is the highlighted structure?')), h('div.sub', {}, sysLabel));
    if (!feedback) {
      if (q.mode === 'select') {
        out.push(h('div.answer', {}, h('span.grow'), h('button.primary', { onclick: () => this.submitSelection() }, t('Check'))));
      } else if (q.mode === 'facts') {
        const fields = this.cfg.mode === 'attach' ? [['origin', 'Origin'], ['insertion', 'Insertion']] : this.cfg.mode === 'action' ? [['actions', 'Actions, e.g. elbow flexion, supination']] : [['nerve', 'Nerve']];
        const inputs = fields.map(([k, ph]) => [k, h('input', { type: 'text', placeholder: t(ph) + '…', spellcheck: false, autocomplete: 'off' }) as HTMLInputElement] as const);
        const submit = () => this.submitFacts(Object.fromEntries(inputs.map(([k, inp]) => [k, inp.value])));
        inputs.forEach(([, inp], k) =>
          inp.addEventListener('keydown', (e) => {
            if (e.key !== 'Enter') return;
            if (k < inputs.length - 1) inputs[k + 1][1].focus();
            else submit();
          }),
        );
        out.push(h('div.fields', {}, inputs.map(([k, inp]) => h('label', {}, h('span', {}, t(cap(k))), inp))), h('div.answer', {}, h('span.grow'), h('button.primary', { onclick: submit }, t('Check'))));
        if (q.hints) {
          const mf = q.item.mf!;
          out.push(h('div.hint', {}, this.cfg.mode === 'attach' ? t('The bones it attaches to are lit in yellow.') : (this.cfg.mode === 'action' ? mf.actions : mf.nerve).slice(0, 2).map((f) => this.masked(tf(f.label), 1)).join(' · ')));
        }
        setTimeout(() => inputs[0][1].focus(), 0);
      } else if (q.mode === 'type') {
        const inp = h('input', { type: 'text', placeholder: t('Name…'), spellcheck: false, autocomplete: 'off' }) as HTMLInputElement;
        inp.addEventListener('keydown', (e) => {
          if (e.key === 'Enter') this.submitTyped(inp.value);
        });
        out.push(h('div.answer', {}, inp, h('button.primary', { onclick: () => this.submitTyped(inp.value) }, t('Check'))));
        if (q.hints) out.push(h('div.hint', {}, this.masked(tn(q.item.name), q.hints)));
        setTimeout(() => inp.focus(), 0);
      } else if (q.mode === 'choice') {
        out.push(
          h(
            'div.options',
            {},
            q.options!.map((o, k) => h('button', { disabled: q.removed.has(k), onclick: () => this.choose(k) }, h('kbd', {}, k + 1), tn(o.name))),
          ),
        );
      }
      out.push(
        h(
          'div.qbtns',
          {},
          h('button', { onclick: () => this.hint(), title: t(q.mode === 'choice' ? 'Remove two wrong answers (half a point)' : q.mode === 'find' ? 'Zoom to the area' : q.mode === 'facts' ? 'A clue (half a point at most)' : 'Show some letters (−¼ point each)') }, t('💡 Hint')),
          q.mode === 'type' ? h('button', { onclick: () => this.showChoices(), title: t('Pick among four names instead (half a point)') }, t('☰ Choices')) : null,
          h('button', { onclick: () => (q.mode === 'select' ? (q.sel!.clear(), this.submitSelection()) : ((this.verdictNote = ''), this.answer(0, ''))) }, t("I don't know")),
        ),
      );
      return out;
    }
    const ok = q.score >= 1;
    out.push(
      h(
        'div.verdict',
        { class: ok ? 'ok' : q.score > 0 ? 'part' : 'bad' },
        h('div.v', {}, ok ? t('✓ Correct') : q.score > 0 ? t('◐ {score} point', { score: fmt(q.score) }) : q.given ? t('✗ Not quite') : t('— Answer')),
        h('div.name', {}, this.shown(q)),
        q.given && !ok && q.mode !== 'find' && q.mode !== 'facts' && q.mode !== 'select' ? h('div.given', {}, tx('Your answer: {answer}', { answer: h('s', {}, q.given) })) : null,
        this.verdictNote ? h('div.note', {}, this.verdictNote) : null,
      ),
    );
    if (q.mode === 'select') {
      const g = q.item.grp!;
      const names = (l: string[]) => l.map((n) => low(tn(cap(n)))).join(', ');
      out.push(
        h(
          'div.facts',
          {},
          h('div.lbl', {}, t('Members')),
          g.members.map((n, k) => h('div.fact', { class: q.hits?.members[k] ? 'hit' : 'miss' }, h('span.mk', {}, q.hits?.members[k] ? '✓' : '·'), h('span', {}, tn(cap(n.split('|')[0]))))),
          g.optional?.length ? h('div.fact', {}, h('span.mk', {}, '+'), h('span', { style: { color: 'var(--muted)' } }, g.optional.length > 6 ? t('Also accepted: {list} and {n} smaller branches', { list: names(g.optional.slice(0, 5)), n: g.optional.length - 5 }) : t('Also accepted: {list}', { list: names(g.optional) }))) : null,
          this.wrongPicks.length ? h('div.fact.miss', {}, h('span.mk', { style: { color: '#ff8f86' } }, '✗'), h('span', {}, t('Not in the group: {list}', { list: names(this.wrongPicks) }))) : null,
        ),
        h('div.legend', {}, h('i', { style: { background: ANSWER } }), t('found') + ' ', h('i', { style: { background: '#ffd23f' } }), t('missed') + ' ', h('i', { style: { background: '#ff6b5e' } }), t('wrong')),
      );
      const nextBtn = h('button.primary', { onclick: () => this.next() }, this.pos >= this.seq.length && (Number.isFinite(this.cfg.len) || this.custom) ? t('Results ⏎') : t('Next ⏎'));
      out.push(h('div.qbtns', {}, h('span.tip', {}, t('Hover the model to name them')), nextBtn));
      setTimeout(() => nextBtn.focus(), 0);
      return out;
    }
    const mf = q.item.mf ?? (q.item.sys === 'muscular' ? this.mfByGroup.get(q.item.name.toLowerCase()) : undefined);
    if (q.mode === 'facts' && mf) {
      const list = (title: string, facts: Fact[], hits: boolean[] | undefined, color?: string) =>
        h(
          'div.facts',
          {},
          h('div.lbl', {}, color ? h('i', { style: { background: color } }) : null, t(title)),
          facts.map((f, k) =>
            h(
              'div.fact',
              { class: hits?.[k] ? 'hit' : 'miss' },
              h('span.mk', {}, hits?.[k] ? '✓' : '·'),
              h('span', {}, tf(f.label)),
              f.move ? h('button.play', { onclick: () => this.playMove(f, q), title: t('Play this movement on the model') }, '▶') : null,
            ),
          ),
        );
      if (this.cfg.mode === 'attach') out.push(list('Origin', mf.origin, q.hits?.origin, ORIGIN), list('Insertion', mf.insertion, q.hits?.insertion, INSERTION));
      if (this.cfg.mode === 'action') out.push(list('Actions', mf.actions, q.hits?.actions));
      if (this.cfg.mode === 'nerve') out.push(list('Nerve', mf.nerve, q.hits?.nerve));
      const nextBtn = h('button.primary', { onclick: () => this.next() }, this.pos >= this.seq.length && (Number.isFinite(this.cfg.len) || this.custom) ? t('Results ⏎') : t('Next ⏎'));
      out.push(h('div.qbtns', {}, nextBtn));
      setTimeout(() => nextBtn.focus(), 0);
      return out;
    }
    if (mf) out.push(h('div.mf', {}, h('b', {}, t('Action') + ' '), mf.actions[0] ? tf(mf.actions[0].label) : '', h('br'), h('b', {}, t('Nerve') + ' '), mf.nerve.map((f) => tf(f.label)).join(', ')));
    const desc = h('div.desc');
    out.push(desc);
    wikiSummary(q.item.name).then((w) => {
      if (!w || this.q !== q) return;
      const short = w.extract.split(/(?<=\.)\s+/).slice(0, 2).join(' ');
      desc.replaceChildren(h('p', {}, short), h('a', { href: w.url, target: '_blank', rel: 'noopener' }, 'Wikipedia ↗'));
    });
    const nextBtn = h('button.primary', { onclick: () => this.next() }, this.pos >= this.seq.length && (Number.isFinite(this.cfg.len) || this.custom) ? t('Results ⏎') : t('Next ⏎'));
    out.push(h('div.qbtns', {}, h('span.tip', {}, t('Hover the model to name the neighbours')), nextBtn));
    setTimeout(() => nextBtn.focus(), 0);
    return out;
  }

  /** the review row's note: the answer to learn for the fact games, else the wrong guess */
  private reviewNote(q: Question): Node | null {
    const mf = q.item.mf;
    if (q.mode === 'facts' && mf) {
      const f = this.cfg.mode === 'nerve' ? mf.nerve : this.cfg.mode === 'action' ? mf.actions : [...mf.origin, ...mf.insertion];
      return h('small.learn', {}, f.map((x) => tf(x.label).replace(/\s*\(.*?\)/g, '')).slice(0, 2).join(' · '));
    }
    return q.given && q.mode !== 'select' ? h('small', {}, q.given) : null;
  }

  private renderEnd(): Node[] {
    const n = this.log.length;
    const pct = n ? Math.round((100 * this.total) / n) : 0;
    const secs = Math.round((performance.now() - this.t0) / 1000);
    const missed = this.log.filter((q) => q.score < 1);
    const medal = pct >= 90 ? '🏆' : pct >= 70 ? '🥈' : pct >= 50 ? '👍' : '📚';
    return [
      h('h3', {}, `${medal} ${fmt(this.total)} / ${n}`),
      h('div.sub', {}, t('{pct} % · best streak {best} · {min} min {s} s', { pct, best: this.best, min: Math.floor(secs / 60), s: secs % 60 })),
      missed.length
        ? h(
            'div.missed',
            {},
            h('div.lbl', {}, t('To review (click to see it)')),
            missed.map((q) =>
              h('button', { onclick: () => this.review(q) }, h('span', {}, q.score > 0 ? '◐' : '✗'), this.shown(q), this.reviewNote(q)),
            ),
          )
        : h('p', {}, t('Flawless!')),
      h(
        'div.qbtns',
        {},
        missed.length ? h('button', { onclick: () => this.start(missed.map((q) => q.item)) }, t('↻ Retry the missed')) : null,
        h('button', { onclick: () => ((this.state = 'setup'), this.render()) }, t('New quiz')),
        h('button.primary', { onclick: () => this.start() }, t('Play again')),
      ),
    ];
  }

  /** the name asked about, to show: a group's name with its side, a structure's name */
  private shown(q: Question): string {
    const g = q.item.grp;
    if (!g) return tn(q.label);
    if (q.label === q.item.name) return t(g.name);
    const name = t(g.name);
    return t(q.side === 'right' ? 'Right {group}' : 'Left {group}', { group: low(name), Group: name });
  }

  private reviewed: Question | null = null;
  private review(q: Question) {
    const m = this.host.model()!;
    this.reviewed = q;
    if (q.lm) {
      // the bone with the landmark ringed and named
      this.stageLandmark(q.ids, q.lm).then(() => this.state === 'end' && this.setMark({ p: new THREE.Vector3(...q.lm!.p), r: q.lm!.r, ring: true, text: tn(q.lm!.name) }));
      return;
    }
    this.stage(q.ids, false, !!q.item.grp).then(() => {
      if (this.state !== 'end') return;
      if (q.item.grp) m.tint(q.ids, ANSWER);
      this.setMark({ p: m.sphereOf(q.ids).center, r: 0, ring: false, text: this.shown(q) });
    });
    if (!q.item.grp) this.host.explore(q.ids);
  }
}

function fmt(x: number) {
  const s = Number.isInteger(x) ? String(x) : x.toFixed(2).replace(/0$/, '');
  return LANG === 'fr' ? s.replace('.', ',') : s;
}
