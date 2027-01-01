import * as THREE from 'three';
import type { AnatomyModel } from '../viewer/AnatomyModel';
import { computeBones, identityBones, levelAt, movesSpine, posePoint, spineLevelOfBone, SPINE_LEVELS, type Pose } from '../viewer/pose';
import { h } from '../ui/dom';
import { LANG, t, tn } from '../i18n';
import type { QuizHost } from '../quiz/Quiz';

/**
 * Clinic: pathology cards and clinical tests on the 3D body.
 *
 * A condition card lights up the structures it affects (red) and those around it that matter
 * (amber), circles the bone landmarks, and plays the movement that provokes it. A test card puts
 * the arm through the test and lights up what it tests. Two games: a case (story → diagnosis →
 * click the injured structure) and "name the test" (the body does a test, which one is it?).
 *
 * The content lives in public/clinic/<region>.json, in English and French side by side; structures
 * are named by their English group names (manifest), landmarks by their landmarks.json names, and
 * positions are rig poses (right side).
 */

const BASE = import.meta.env.BASE_URL.replace(/\/$/, '');
/** in the list's order: the musculoskeletal regions from head to foot, then the other domains */
const REGION_FILES = ['shoulder', 'elbow', 'hand', 'neck', 'lumbar', 'hip', 'knee', 'ankle', 'brain', 'nerves', 'lungs', 'heart', 'pelvic', 'head', 'general'];
const DOMAINS: [string, string][] = [
  ['msk', 'Musculoskeletal'],
  ['neuro', 'Neurology'],
  ['cardioresp', 'Heart & lungs'],
  ['other', 'More'],
];
/** cumulative, as in the anatomy games: Medium also asks the Easy ones */
const LEVELS: [string, string][] = [
  ['Easy', 'The frequent conditions and tests every student learns first'],
  ['Medium', 'The standard physiotherapy syllabus'],
  ['Hard', 'Everything, with the rarer and specialist conditions'],
];
const CFG_STORE = 'oa3d.clinic.cfg.v1';
const OPAQUE = 255;
const AFFECTED = '#ff4d3d';
const AFFECTED_SOFT = '#ff9d90';
const INVOLVED = '#ffb340';
const SECTIONS: [string, string][] = [
  ['causes', 'Causes & risk factors'],
  ['symptoms', 'Symptoms'],
  ['exam', 'Examination'],
  ['imaging', 'Imaging'],
  ['differential', 'Differential diagnosis'],
  ['treatment', 'Treatment'],
  ['redflags', 'Red flags'],
];
/** the rig segment carrying each landmark bone (the rest is the trunk, which never moves) */
const BONE_SEG: Record<string, string> = {
  Humerus: 'humerus',
  Scapula: 'girdle',
  Clavicle: 'clavicle',
  Radius: 'forearm',
  Ulna: 'forearm',
  Femur: 'femur',
  Tibia: 'leg',
  Fibula: 'leg',
  Patella: 'leg',
  Talus: 'foot',
  Calcaneus: 'foot',
  'Fifth metatarsal bone': 'foot',
  'Navicular bone of foot': 'foot',
  'First metatarsal bone': 'foot',
  'Second metatarsal bone': 'foot',
  Scaphoid: 'hand',
  Pisiform: 'hand',
  Hamate: 'hand',
};

interface Text {
  name: string;
  aka?: string;
  summary: string;
  sections: Record<string, string[] | string>;
  case: string;
}
/** a structure: its group name, on the right side (or midline); "name@L" the left one, "name@B" both */
type Struct = string;
/** the bones around: translucent (the brain in the skull), hidden, or only the limb's own (no ribs by the elbow) */
type Bones = 'faint' | 'none' | 'limb';
interface Condition {
  id: string;
  region: string;
  /** 1 Easy, 2 Medium, 3 Hard */
  level?: number;
  radius?: number;
  bones?: Bones;
  affected: string[];
  involved: string[];
  marks: string[];
  move?: { frames: Pose[]; hot?: number[]; en: string; fr: string };
  tests?: string[];
  refs?: string[];
  view?: [number, number, number];
  en: Text;
  fr?: Text;
}
interface TestText {
  name: string;
  aka?: string;
  purpose: string;
  how: string[];
  positive: string;
  notes?: string[];
}
interface Test {
  id: string;
  region: string;
  level?: number;
  radius?: number;
  bones?: Bones;
  tested: string[];
  involved: string[];
  marks: string[];
  frames: Pose[];
  conditions: string[];
  refs?: string[];
  view?: [number, number, number];
  en: TestText;
  fr?: TestText;
}
/** the limb a region's movements swing: its bones (always shown), the two segments whose pivots
 * frame a movement (elbow and wrist, knee and ankle), how far the hand or foot reaches past the
 * last pivot, and the segment the camera follows while a condition's movement plays */
interface Limb {
  /** without segments, the camera follows `follow` in the tests too, at `radius` */
  segs?: [string, string];
  tip?: number;
  radius?: number;
  /** also frame this far up the segment above (0.4: the lower part of the thigh) */
  above?: number;
  /** and this much (m) around it all (the pelvis above the hip) */
  pad?: number;
  bones: string;
  follow?: string;
}
interface Region {
  id: string;
  en: string;
  fr: string;
  domain?: string;
  limb?: Limb;
  /** the nearby bones: translucent (the brain in the skull, the lungs in the ribs) or hidden */
  bones?: Bones;
}
interface Landmark {
  name: string;
  bone: string;
  side: string | null;
  p: [number, number, number];
  r: number;
}
interface CaseState {
  c: Condition;
  options: Condition[];
  step: 'diagnosis' | 'structure' | 'done';
  picked?: Condition;
  clicks: number;
  found?: boolean;
}
interface TestQuizState {
  t: Test;
  options: Test[];
  picked?: Test;
}
interface Mark {
  p: THREE.Vector3;
  seg: number;
  /** on the trunk: its level along the spine */
  lv: number | null;
  r: number;
  text: string;
}
/** what to light up and where to look */
interface Scene {
  red: string[];
  amber: string[];
  marks: string[];
  view?: [number, number, number];
  radius: number;
  hide?: boolean;
  /** frame the whole movement: where the elbow and hand (knee and foot) go in these poses */
  frames?: Pose[];
  limb?: Limb;
  bones?: Bones;
}

/** a rest-pose point carried by segment `seg` in the posed body (bones: dual quaternions) */
function posedPoint(bones: THREE.Vector4[], seg: number, p: THREE.Vector3): THREE.Vector3 {
  return posePoint(bones, null, Math.max(0, seg), p);
}

const txt = (c: Condition): Text => (LANG === 'fr' && c.fr) || c.en;
const ttx = (x: Test): TestText => (LANG === 'fr' && x.fr) || x.en;
const lang = (o: { en: string; fr: string }) => (LANG === 'fr' ? o.fr : o.en);
const lvl = (o: { level?: number }) => o.level ?? 2;
const bare = (n: Struct) => n.split('@')[0];
const shuffle = <T>(a: T[]) => a.map((x) => [Math.random(), x] as const).sort((p, q) => p[0] - q[0]).map((p) => p[1]);

export class Clinic {
  readonly el = h('div.overlay.quiz.clinic', { style: { display: 'none' } });
  /** circled landmarks with their names, projected every frame */
  readonly overlay = h('div.overlay.qmark.cmarks', { style: { display: 'none' } });
  active = false;
  private regions: Region[] = [];
  private conditions: Condition[] = [];
  private tests: Test[] = [];
  private loading: Promise<void> | null = null;
  private landmarks: Landmark[] = [];
  private lmOf: AnatomyModel | null = null;
  private state: 'list' | 'card' | 'test' | 'case' | 'tquiz' = 'list';
  private cur: Condition | null = null;
  private curTest: Test | null = null;
  /** the condition a test card was opened from (its back link) */
  private from: Condition | null = null;
  private case: CaseState | null = null;
  private tq: TestQuizState | null = null;
  private score = { right: 0, total: 0 };
  private tscore = { right: 0, total: 0 };
  private saved: { alpha: Uint8Array; pose: Pose } | null = null;
  private marks: Mark[] = [];
  private playToken = 0;
  private playing = false;
  private hot = false;
  private timers: number[] = [];
  private stageToken = 0;
  /** the camera follows this segment's pivot while a movement plays (knee) */
  private follow: { seg: number; pivot: THREE.Vector3; last: THREE.Vector3 } | null = null;
  /** the list's filters: a region ('' all), a level (0 Easy .. 2 Hard), a search */
  private cfg = { region: '', level: 0 };
  private query = '';
  private search = h('input.csearch', { type: 'search', placeholder: '', oninput: () => ((this.query = this.search.value), this.drawList()) }) as HTMLInputElement;
  private listBox = h('div.cbody');

  constructor(private host: QuizHost) {
    window.addEventListener('keydown', this.onKey, true);
    try {
      const c = JSON.parse(localStorage.getItem(CFG_STORE) ?? '{}');
      if (typeof c.region === 'string') this.cfg.region = c.region;
      if ([0, 1, 2].includes(c.level)) this.cfg.level = c.level;
    } catch {
      /* first visit */
    }
  }

  private saveCfg() {
    try {
      localStorage.setItem(CFG_STORE, JSON.stringify(this.cfg));
    } catch {
      /* private mode */
    }
  }

  private onKey = (e: KeyboardEvent) => {
    if (!this.active || (e.target as HTMLElement).tagName === 'INPUT') return;
    const k = /^[1-4]$/.test(e.key) ? Number(e.key) - 1 : -1;
    const cs = this.case;
    const tq = this.tq;
    const stop = () => (e.preventDefault(), e.stopPropagation());
    if (this.state === 'case' && cs?.step === 'diagnosis' && k >= 0 && cs.options[k]) stop(), this.caseChoose(cs.options[k]);
    else if (this.state === 'tquiz' && tq && !tq.picked && k >= 0 && tq.options[k]) stop(), this.testChoose(tq.options[k]);
    else if (e.key === 'Enter' && (e.target as HTMLElement).tagName !== 'BUTTON' && ((this.state === 'case' && cs?.step === 'done') || (this.state === 'tquiz' && tq?.picked)))
      stop(), this.state === 'case' ? this.newCase() : this.newTestQuiz();
    // explorer shortcuts that would hide what a card shows, or give a game away
    else if (['h', 'i', 'g', 'x', 'delete', 'backspace', '/', 'a'].includes(e.key.toLowerCase()) && this.state !== 'list') e.stopPropagation();
  };

  /** a human model with a rig: the cards are about people */
  available(m: AnatomyModel | null): boolean {
    return !!m && m.manifest.kind === 'human';
  }

  toggle() {
    if (this.active) this.exit();
    else this.open();
  }

  get hidesNames() {
    return this.active && ((this.state === 'case' && this.case?.step !== 'done') || (this.state === 'tquiz' && !this.tq?.picked));
  }

  async open() {
    const m = this.host.model();
    if (!this.available(m)) return;
    this.active = true;
    this.host.lock(true, false);
    document.body.classList.add('clinic-on');
    if (!this.saved) this.saved = { alpha: m!.snapshot(), pose: { ...this.host.pose() } };
    this.el.style.display = '';
    const cw = this.host.viewer.container.clientWidth;
    this.host.viewer.setShift(cw > 900 ? 190 : 0, cw <= 760 ? Math.round(this.host.viewer.container.clientHeight * 0.17) : 0);
    this.state = 'list';
    this.cur = this.curTest = null;
    this.render();
    await Promise.all([this.load(), this.loadLandmarks(m!)]);
    if (!this.active) return;
    this.render();
  }

  exit() {
    const m = this.host.model();
    this.active = false;
    document.body.classList.remove('clinic-on');
    this.stageToken++;
    this.follow = null;
    this.stopMove();
    this.el.style.display = 'none';
    this.setMarks([]);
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
    this.host.explore([]);
    this.host.refresh();
  }

  /** another model was loaded */
  modelChanged() {
    this.lmOf = null;
    this.landmarks = [];
    if (this.active) {
      this.saved = null;
      this.exit();
    }
  }

  /** a click on the model while the clinic is open: true when the clinic used it */
  onPick(id: number): boolean {
    if (!this.active) return false;
    if (this.state === 'case' && this.case?.step === 'structure') {
      if (id >= 0) this.caseClick(id);
      return true;
    }
    return false;
  }

  /** keep the circled landmarks on their bones, wherever the pose has taken them (every frame) */
  onFrame() {
    if (!this.active) return;
    const V = this.host.viewer;
    const bones = this.host.model()?.shared.uBones.value;
    const spine = this.host.model()?.shared.uSpine.value ?? null;
    if (this.follow && bones) {
      const p = posedPoint(bones, this.follow.seg, this.follow.pivot);
      const d = p.clone().sub(this.follow.last);
      if (d.lengthSq() > 1e-10) {
        V.camera.position.add(d);
        V.controls.target.add(d);
        this.follow.last.copy(p);
        V.requestRender();
      }
    }
    if (!this.marks.length) return;
    const cam = V.camera;
    const w = V.container.clientWidth;
    const hh = V.container.clientHeight;
    const right = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0);
    this.marks.forEach((mk, k) => {
      const el = this.overlay.children[k] as HTMLElement;
      const p = bones ? posePoint(bones, spine, mk.seg, mk.p, mk.lv) : mk.p;
      const a = p.clone().project(cam);
      const b = p.clone().addScaledVector(right, mk.r).project(cam);
      const x = ((a.x + 1) / 2) * w;
      const y = ((1 - a.y) / 2) * hh;
      const rad = Math.max(8, Math.abs(((b.x - a.x) / 2) * w));
      el.style.display = a.z < 1 ? '' : 'none';
      const ring = el.firstChild as HTMLElement;
      const tag = el.lastChild as HTMLElement;
      Object.assign(ring.style, { left: `${x - rad}px`, top: `${y - rad}px`, width: `${2 * rad}px`, height: `${2 * rad}px` });
      // labels alternate below and above their rings: nearby landmarks keep readable names
      Object.assign(tag.style, { left: `${x}px`, top: k % 2 ? `${y - rad - 22}px` : `${y + rad + 4}px` });
    });
  }

  // ---------------------------------------------------------------------------------------------
  // Data

  private load(): Promise<void> {
    this.loading ??= (async () => {
      const files = await Promise.all(
        REGION_FILES.map((f) =>
          fetch(`${BASE}/clinic/${f}.json`)
            .then((r) => (r.ok ? r.json() : null))
            .catch(() => null),
        ),
      );
      for (const d of files) {
        if (!d) continue;
        this.regions.push(d.region);
        for (const c of d.conditions) this.conditions.push({ ...c, region: d.region.id });
        for (const x of d.tests ?? []) this.tests.push({ ...x, region: d.region.id });
      }
      // a condition's tests: its own list and every test that names it (tests serve several regions)
      for (const x of this.tests)
        for (const id of x.conditions) {
          const c = this.conditions.find((v) => v.id === id);
          if (c && !(c.tests ??= []).includes(x.id)) c.tests.push(x.id);
        }
      if (!this.conditions.length) this.loading = null;   // offline at first open: try again next time
      else if (this.cfg.region && !this.regions.some((r) => r.id === this.cfg.region)) this.cfg.region = '';
    })();
    return this.loading;
  }

  private async loadLandmarks(m: AnatomyModel) {
    if (this.lmOf === m) return;
    this.lmOf = m;
    try {
      const r = await fetch(`${m.baseUrl}/landmarks.json`);
      if (r.ok && this.lmOf === m) this.landmarks = await r.json();
    } catch {
      this.lmOf = null;
    }
  }

  /** the parts of the listed groups on the right side (the cards show the right shoulder, knee...) */
  private partsOf(m: AnatomyModel, groups: Struct[]): number[] {
    const want = new Set(groups.map((g) => g.toLowerCase()));
    const out: number[] = [];
    m.parts.forEach((p, i) => {
      const g = p.group.toLowerCase();
      if (want.has(`${g}@b`) || (!p.side && (want.has(g) || want.has(`${g}@l`))) || want.has(p.side === 'left' ? `${g}@l` : g)) out.push(i);
    });
    return out;
  }

  private landmarksOf(names: string[]): Landmark[] {
    return names.map((n) => this.landmarks.find((l) => l.name === n && (!l.side || l.side === 'right'))).filter((l): l is Landmark => !!l);
  }

  private testById(id: string) {
    return this.tests.find((x) => x.id === id);
  }

  // ---------------------------------------------------------------------------------------------
  // Staging

  private async stage(s: Scene) {
    const token = ++this.stageToken;
    const m = this.host.model()!;
    const V = this.host.viewer;
    const red = this.partsOf(m, s.red);
    const amber = this.partsOf(m, s.amber);
    const lms = this.landmarksOf(s.marks);
    // centred on the landmarks when there are some (the iliotibial tract's centre is mid-thigh)
    const pts = lms.length ? lms.map((l) => new THREE.Vector3(...l.p)) : [...red, ...amber].map((i) => new THREE.Vector3(...m.parts[i].c));
    if (!pts.length) return;
    const tc = pts.reduce((a, b) => a.add(b), new THREE.Vector3()).divideScalar(pts.length);
    // the view: around the structures, or around everything the arm sweeps through
    let center = tc;
    let radius = s.radius;
    const rig = m.manifest.rig;
    const seg = (n: string) => (rig ? rig.segments.findIndex((x) => x.name === n) : -1);
    this.follow = null;
    if (s.limb?.follow && (!s.frames || !s.limb.segs) && rig && seg(s.limb.follow) > 0) {
      const k = seg(s.limb.follow);
      const pivot = new THREE.Vector3(...rig.segments[k].pivot);
      this.follow = { seg: k, pivot, last: posedPoint(m.shared.uBones.value, k, pivot) };
      center = center.clone().add(this.follow.last.clone().sub(pivot));   // wherever the limb is posed now
    }
    if (s.frames?.length && rig?.spine && s.frames.some(movesSpine)) {
      // the trunk or the neck moves: frame where the structures go in every pose
      const box = new THREE.Box3();
      const bones = identityBones();
      const spine = identityBones(SPINE_LEVELS);
      const lv: (number | null)[] = [
        ...lms.map((l) => spineLevelOfBone(rig, l.bone) ?? levelAt(rig, new THREE.Vector3(...l.p))),
        ...[...red, ...amber].map((i) => (m.parts[i].sys === 'skeletal' ? spineLevelOfBone(rig, m.parts[i].group) : null) ?? levelAt(rig, new THREE.Vector3(...m.parts[i].c))),
      ];
      const all = [...lms.map((l) => new THREE.Vector3(...l.p)), ...[...red, ...amber].map((i) => new THREE.Vector3(...m.parts[i].c))];
      const segOfPt = all.map(() => 0);
      // and the body that moves: the head, the thorax, the limbs' joints
      const keys = [...new Set(s.frames.flatMap((f) => Object.keys(f)))];
      const sj = rig.spine.joints;
      const jc = (i: number) => new THREE.Vector3(...sj[i].c);
      const add = (p: THREE.Vector3, sg: number, l: number | null) => (all.push(p), segOfPt.push(sg), lv.push(l));
      if (keys.some((k) => /^(neck|trunk|pelvis)\//.test(k))) add(jc(sj.length - 1).add(new THREE.Vector3(0, 0.08, 0.02)), 0, SPINE_LEVELS - 1);
      if (keys.some((k) => /^(trunk|pelvis)\//.test(k))) [0, 6, 17].forEach((i) => add(jc(i), 0, i + 0.5));
      for (const k of keys) {
        const j = rig.joints.find((x) => !x.spine && x.id === k.split('/')[0]);
        if (!j) continue;
        for (const sg of [j.seg, ...rig.segments.flatMap((x, i) => (x.parent === j.seg ? [i] : []))]) add(new THREE.Vector3(...rig.segments[sg].pivot), sg, null);
      }
      for (const f of [{}, ...s.frames]) {
        computeBones(rig, f, bones, spine);
        all.forEach((p, k) => box.expandByPoint(posePoint(bones, spine, segOfPt[k], p, lv[k])));
      }
      center = box.getCenter(new THREE.Vector3());
      radius = Math.max(s.radius, (box.getSize(new THREE.Vector3()).length() / 2) * 0.95);
    } else if (s.frames?.length && s.limb && !s.limb.segs && s.limb.radius) radius = s.limb.radius;
    else if (s.frames?.length && rig && s.limb?.segs && seg(s.limb.segs[0]) > 0 && seg(s.limb.segs[1]) > 0) {
      const fa = seg(s.limb.segs[0]),
        ha = seg(s.limb.segs[1]);
      const tip = s.limb.tip ?? 0;
      const box = new THREE.Box3();
      const bones = identityBones();
      // the structures go where their segment takes them (a test of the wrist lifts the hand to the face)
      const carry = pts.map((p) => this.carrier(rig, [ha, fa, rig.segments[fa].parent ?? 0], p));
      for (const f of [{}, ...s.frames]) {
        computeBones(rig, f, bones);
        pts.forEach((p, k) => box.expandByPoint(posedPoint(bones, carry[k], p)));
        const el = posedPoint(bones, fa, new THREE.Vector3(...rig.segments[fa].pivot));
        const wr = posedPoint(bones, ha, new THREE.Vector3(...rig.segments[ha].pivot));
        box.expandByPoint(el).expandByPoint(wr).expandByPoint(wr.clone().add(wr.clone().sub(el).setLength(tip)));
        const up = rig.segments[fa].parent;
        if (s.limb.above && up != null) box.expandByPoint(el.clone().lerp(posedPoint(bones, up, new THREE.Vector3(...rig.segments[up].pivot)), s.limb.above));
      }
      box.expandByScalar(s.limb.pad ?? 0);
      center = box.getCenter(new THREE.Vector3());
      radius = Math.max(0.2, box.getSize(new THREE.Vector3()).length() / 2) * 1.12;   // a margin: the camera looks down on it
    }
    const R = s.frames?.length ? 0.3 : Math.max(0.16, s.radius * 0.7);
    const limbBone = s.limb?.bones ? new RegExp(s.limb.bones, 'i') : null;
    // a lesion of the left side (a left hemisphere stroke) or of both (the lungs) shows the left half too
    const left = [...s.red, ...s.amber].some((n) => /@[lb]$/i.test(n));
    const boneAlpha = s.bones === 'none' ? 0 : s.bones === 'faint' ? 60 : OPAQUE;
    const near = (d: number, r: number) => s.bones !== 'limb' && d < R + r * 0.5;
    m.alpha.fill(0);
    m.clearTint();
    m.setSelection([]);
    m.parts.forEach((p, i) => {
      if (p.side === 'left' && !left) return;   // the cards show the right side; the left would hide its inner face
      const d = Math.hypot(p.c[0] - tc.x, p.c[1] - tc.y, p.c[2] - tc.z);
      // the bones are the map (wider for a test: where the limb goes), the limb's bones too
      if (p.sys === 'skeletal' && (near(d, p.r) || (p.side !== 'left' && limbBone?.test(p.name)))) m.alpha[i] = boneAlpha;
      // the muscles around: faint context (in the games, plain and clickable)
      else if (p.sys === 'muscular' && d < R * 0.6 + p.r * 0.25) m.alpha[i] = s.hide ? m.defaultAlpha(i) : 22;
    });
    if (!s.hide) {
      for (const i of [...red, ...amber]) m.alpha[i] = OPAQUE;
      m.tint(amber, INVOLVED);
      m.tint(red, AFFECTED);
    }
    m.flush();
    this.host.refresh();
    const need = new Set<string>();
    m.parts.forEach((p, i) => m.alpha[i] > 0 && need.add(p.sys));
    await Promise.all([...need].map((sys) => m.ensureSystem(sys, true)));
    if (token !== this.stageToken) return;
    // the right side of the body is at -x, its front at +z: seen from the front and outside
    const dir = new THREE.Vector3(...(s.view ?? [-0.75, 0.3, 0.6])).normalize();
    V.flyTo(center, radius, dir);
    V.animateFor(1200);
    this.setMarks(s.hide ? [] : lms.map((l) => ({ p: new THREE.Vector3(...l.p), seg: this.segOf(l), lv: this.levelOf(l), r: Math.max(0.008, l.r * 0.6), text: tn(l.name) })));
    this.host.refresh();
  }

  /**
   * The segment of a limb chain (distal first) that carries a rest-pose point: the first whose
   * bone, from its pivot towards the next one, passes close to it; 0 (the trunk) for none.
   */
  private carrier(rig: NonNullable<AnatomyModel['manifest']['rig']>, chain: number[], p: THREE.Vector3): number {
    const piv = (k: number) => new THREE.Vector3(...rig.segments[k].pivot);
    for (let i = 0; i < chain.length; i++) {
      const k = chain[i];
      if (k <= 0) continue;
      const a = piv(k);
      // towards the next pivot down the chain; the last segment carries on in its parent's direction
      const b = i > 0 ? piv(chain[i - 1]) : a.clone().add(a.clone().sub(piv(chain[i + 1] ?? 0)));
      const axis = b.clone().sub(a);
      const len = axis.length();
      axis.normalize();
      const v = p.clone().sub(a);
      const t = v.dot(axis);
      if (t > -0.03 && t < len + 0.05 && v.addScaledVector(axis, -t).length() < 0.13) return k;
    }
    return 0;
  }

  /** the spine level of a landmark on the trunk */
  private levelOf(l: Landmark): number | null {
    const rig = this.host.model()?.manifest.rig;
    if (!rig?.spine || this.segOf(l) > 0) return null;
    return spineLevelOfBone(rig, l.bone) ?? levelAt(rig, new THREE.Vector3(...l.p));
  }

  private segOf(l: Landmark): number {
    const rig = this.host.model()?.manifest.rig;
    const s = BONE_SEG[l.bone];
    if (!rig || !s) return 0;
    return Math.max(0, rig.segments.findIndex((x) => x.name === `${s}.${l.side === 'left' ? 'L' : 'R'}`));
  }

  private conditionScene(c: Condition, hide = false): Scene {
    return { red: c.affected, amber: c.involved, marks: c.marks, view: c.view, radius: c.radius ?? 0.15, hide, limb: this.limbOf(c.region), bones: c.bones ?? this.regionOf(c.region)?.bones };
  }

  private testScene(x: Test, hide = false): Scene {
    return {
      red: x.tested,
      amber: x.involved,
      marks: x.marks,
      view: x.view ?? [-0.6, 0.25, 0.75],
      radius: x.radius ?? (x.frames.length ? 0.36 : 0.15),
      hide,
      frames: x.frames,
      limb: this.limbOf(x.region),
      bones: x.bones ?? this.regionOf(x.region)?.bones,
    };
  }

  private regionOf(id: string): Region | undefined {
    return this.regions.find((r) => r.id === id);
  }

  private limbOf(region: string): Limb | undefined {
    return this.regionOf(region)?.limb;
  }

  private setMarks(marks: Mark[]) {
    this.marks = marks;
    this.overlay.replaceChildren(...marks.map((mk) => h('div.cm', {}, h('div.ring'), h('div.tag', {}, mk.text))));
    this.overlay.style.display = marks.length ? '' : 'none';
    this.host.viewer.requestRender();
  }

  /**
   * Play a sequence of poses (about a second each). `hot` frames light the affected parts up (the
   * painful part of a movement); `back` returns to the anatomical position at the end.
   */
  private play(frames: Pose[], opts: { hot?: number[]; red?: number[]; back?: boolean } = {}) {
    const token = ++this.playToken;
    const red = opts.red ?? [];
    const m = this.host.model()!;
    this.clearTimers();
    this.playing = true;
    if (opts.hot && red.length) (this.hot = true), this.setHot(false, red);
    const step = (k: number) => {
      if (token !== this.playToken || !this.active) return;
      if (k >= frames.length) {
        this.playing = false;
        if (opts.back) this.host.setPose({}, true);
        if (opts.hot && red.length) {
          this.hot = false;
          m.tint(red, AFFECTED);
          this.el.querySelector('.painbadge')?.classList.remove('on');
        }
        this.host.viewer.requestRender();
        this.render();
        return;
      }
      this.host.setPose(frames[k], true);
      if (opts.hot) this.setHot(opts.hot.includes(k), red);
      this.timers.push(window.setTimeout(() => step(k + 1), 1150));
    };
    if (Object.keys(this.host.pose()).length && frames.length && !opts.back) this.host.setPose({}, false);
    step(0);
    this.render();
  }

  private setHot(on: boolean, red: number[]) {
    if (this.hot === on) return;
    this.hot = on;
    const m = this.host.model();
    if (m && red.length) m.tint(red, on ? AFFECTED : AFFECTED_SOFT);
    this.el.querySelector('.painbadge')?.classList.toggle('on', on);
    this.host.viewer.requestRender();
  }

  private stopMove() {
    this.playToken++;
    this.playing = false;
    this.clearTimers();
    this.hot = false;
  }

  private clearTimers() {
    for (const id of this.timers) clearTimeout(id);
    this.timers = [];
  }

  // ---------------------------------------------------------------------------------------------
  // Navigation

  private reset() {
    this.stopMove();
    this.stageToken++;
    this.follow = null;
    if (Object.keys(this.host.pose()).length) this.host.setPose({}, false);
  }

  private openCard(c: Condition) {
    this.reset();
    this.cur = c;
    this.curTest = null;
    this.from = null;
    this.state = 'card';
    this.host.lock(true, false);
    this.render();
    this.el.scrollTop = 0;
    this.stage(this.conditionScene(c));
  }

  private openTest(x: Test, from: Condition | null = null) {
    this.reset();
    this.curTest = x;
    this.from = from;
    this.state = 'test';
    this.host.lock(true, false);
    this.render();
    this.el.scrollTop = 0;
    this.stage(this.testScene(x));
    if (x.frames.length) this.timers.push(window.setTimeout(() => this.state === 'test' && this.curTest === x && this.play(x.frames), 700));
  }

  private back() {
    if (this.state === 'test' && this.from) return this.openCard(this.from);
    this.reset();
    this.state = 'list';
    this.cur = this.curTest = this.from = null;
    this.case = null;
    this.tq = null;
    this.setMarks([]);
    const m = this.host.model();
    if (m && this.saved) {
      m.clearTint();
      m.restore(this.saved.alpha);
      this.host.viewer.setView('front');
    }
    this.host.lock(true, false);
    this.host.refresh();
    this.render();
  }

  // ---------------------------------------------------------------------------------------------
  // Case game

  /** the conditions and tests the list's filters keep (region and level; not the search) */
  private inFilter<T extends { region: string; level?: number }>(l: T[]): T[] {
    return l.filter((x) => (!this.cfg.region || x.region === this.cfg.region) && lvl(x) <= this.cfg.level + 1);
  }

  /** the tests the body can do: those with a movement */
  private quizTests() {
    return this.inFilter(this.tests).filter((x) => x.frames.length);
  }

  private newCase() {
    let pool = this.inFilter(this.conditions);
    if (pool.length < 2) pool = this.conditions.filter((x) => !this.cfg.region || x.region === this.cfg.region);
    if (pool.length < 2) return;
    let c = pool[Math.floor(Math.random() * pool.length)];
    if (this.case && pool.length > 2) while (c === this.case.c) c = pool[Math.floor(Math.random() * pool.length)];
    // the other options from the same region first: a knee story with shoulder answers is too easy
    const all = this.conditions;
    const others = [
      ...shuffle(pool.filter((x) => x !== c && x.region === c.region)),
      ...shuffle(all.filter((x) => x !== c && x.region === c.region && !pool.includes(x))),
      ...shuffle(all.filter((x) => x.region !== c.region && this.regionOf(x.region)?.domain === this.regionOf(c.region)?.domain)),
      ...shuffle(all.filter((x) => x.region !== c.region)),
    ]
      .filter((x, k, a) => a.indexOf(x) === k)
      .slice(0, 3);
    this.reset();
    this.case = { c, options: shuffle([c, ...others]), step: 'diagnosis', clicks: 0 };
    this.state = 'case';
    this.host.lock(true, true);
    this.stage(this.conditionScene(c, true));
    this.render();
  }

  private caseChoose(o: Condition) {
    const cs = this.case!;
    cs.picked = o;
    this.score.total++;
    if (o === cs.c) this.score.right++;
    const m = this.host.model()!;
    if (o === cs.c && this.partsOf(m, cs.c.affected).length) cs.step = 'structure';
    else this.caseDone();
    this.render();
  }

  private caseClick(id: number) {
    const cs = this.case!;
    const m = this.host.model()!;
    const aff = new Set(this.partsOf(m, cs.c.affected));
    cs.clicks++;
    if (aff.has(id)) {
      cs.found = true;
      this.caseDone();
    } else {
      m.tint([id], '#7a8699');
      if (cs.clicks >= 3) {
        cs.found = false;
        this.caseDone();
      }
    }
    this.render();
  }

  private caseDone() {
    const cs = this.case!;
    cs.step = 'done';
    this.host.lock(true, false);
    this.stage(this.conditionScene(cs.c));
  }

  // ---------------------------------------------------------------------------------------------
  // Name-the-test game

  private newTestQuiz() {
    let pool = this.quizTests();
    if (pool.length < 2) pool = this.tests.filter((x) => x.frames.length && (!this.cfg.region || x.region === this.cfg.region));
    if (pool.length < 2) return;
    let x = pool[Math.floor(Math.random() * pool.length)];
    if (this.tq && pool.length > 2) while (x === this.tq.t) x = pool[Math.floor(Math.random() * pool.length)];
    // distractors: tests of the same structures first, they are the instructive confusions
    const all = this.tests.filter((o) => o.frames.length);
    const same = shuffle(pool.filter((o) => o !== x && o.tested.some((g) => x.tested.includes(g))));
    const rest = [
      ...shuffle(pool.filter((o) => o !== x && !same.includes(o) && o.region === x.region)),
      ...shuffle(all.filter((o) => o !== x && !same.includes(o) && o.region === x.region && !pool.includes(o))),
      ...shuffle(all.filter((o) => o.region !== x.region && !same.includes(o))),
    ];
    this.reset();
    this.tq = { t: x, options: shuffle([x, ...[...same.slice(0, 2), ...rest].slice(0, 3)]) };
    this.state = 'tquiz';
    this.host.lock(true, true);
    this.stage(this.testScene(x, true));
    this.timers.push(window.setTimeout(() => this.state === 'tquiz' && this.tq?.t === x && this.play(x.frames), 700));
    this.render();
  }

  private testChoose(o: Test) {
    const q = this.tq!;
    q.picked = o;
    this.tscore.total++;
    if (o === q.t) this.tscore.right++;
    this.host.lock(true, false);
    const pose = { ...this.host.pose() };
    this.stage(this.testScene(q.t)).then(() => Object.keys(pose).length && this.host.setPose(pose, false));
    this.render();
  }

  // ---------------------------------------------------------------------------------------------
  // UI

  private render() {
    const close = h('button.tog.close', { onclick: () => this.exit(), title: t('Close the clinic') }, '✕');
    const body =
      this.state === 'card' && this.cur
        ? this.renderCard(this.cur)
        : this.state === 'test' && this.curTest
          ? this.renderTest(this.curTest)
          : this.state === 'case' && this.case
            ? this.renderCase(this.case)
            : this.state === 'tquiz' && this.tq
              ? this.renderTestQuiz(this.tq)
              : this.renderList();
    this.el.replaceChildren(close, ...body.filter((n): n is Node => !!n));
  }

  private renderList(): (Node | null)[] {
    if (!this.conditions.length) return [h('h3', {}, t('🩺 Clinic')), h('div.sub', {}, this.loading ? t('Loading…') : t('The pathology cards could not be loaded (offline?).'))];
    const seg = h('div.seg');
    const drawSeg = () =>
      seg.replaceChildren(
        ...LEVELS.map(([l, tip], k) => h('button', { class: this.cfg.level === k ? 'on' : '', title: t(tip), onclick: () => ((this.cfg.level = k), this.saveCfg(), drawSeg(), this.drawList()) }, t(l))),
      );
    drawSeg();
    const chips = h('div.cregions');
    const drawChips = () => {
      const chip = (id: string, label: string) => h('button', { class: this.cfg.region === id ? 'on' : '', onclick: () => ((this.cfg.region = id), this.saveCfg(), drawChips(), this.drawList()) }, label);
      chips.replaceChildren(
        h('div.chips', {}, chip('', t('All'))),
        ...DOMAINS.filter(([d]) => this.regions.some((r) => (r.domain ?? 'msk') === d)).map(([d, label]) =>
          h('div.dom', {}, h('span', {}, t(label)), h('div.chips', {}, this.regions.filter((r) => (r.domain ?? 'msk') === d).map((r) => chip(r.id, lang(r))))),
        ),
      );
    };
    drawChips();
    this.search.placeholder = t('Search a condition or a test…');
    this.drawList();
    return [
      h('h3', {}, t('🩺 Clinic')),
      h('div.help', {}, t('Common conditions and the clinical tests that find them, shown on the body.')),
      h('div.lbl', {}, t('Level')),
      seg,
      h('div.lbl', {}, t('Region')),
      chips,
      this.search,
      this.listBox,
      h('div.stat', {}, t('Educational summaries for students, not medical advice.')),
    ];
  }

  /** the games and the cards the filters keep; redrawn alone while typing in the search */
  private drawList() {
    const q = this.query.trim().toLowerCase();
    const hit = (...xs: (string | undefined)[]) => !q || xs.some((x) => x?.toLowerCase().includes(q));
    const conds = this.inFilter(this.conditions).filter((c) => hit(txt(c).name, txt(c).aka, c.en.name, c.en.aka));
    const tests = this.inFilter(this.tests).filter((x) => hit(ttx(x).name, ttx(x).aka, x.en.name, x.en.aka));
    const dot = (o: { level?: number }) => h(`i.lv.lv${lvl(o)}`, { title: t(LEVELS[lvl(o) - 1][0]) });
    const cbtn = (c: Condition) => h('button', { onclick: () => this.openCard(c) }, h('b', {}, dot(c), txt(c).name), txt(c).aka ? h('small', {}, txt(c).aka) : null);
    const tbtn = (x: Test) => h('button', { onclick: () => this.openTest(x), title: ttx(x).purpose }, dot(x), ttx(x).name);
    const nq = this.quizTests().length;
    const out: (Node | null)[] = [
      h(
        'div.games',
        {},
        h('button.primary', { onclick: () => this.newCase(), title: t('Cases from the region and level chosen above') }, t('🎲 Case quiz')),
        nq > 1 ? h('button.primary', { onclick: () => this.newTestQuiz(), title: t('Tests from the region and level chosen above') }, t('🎲 Name the test')) : null,
      ),
      h('div.sub.count', {}, t('{c} conditions · {t} tests', { c: conds.length, t: tests.length })),
    ];
    const one = this.cfg.region || q;
    for (const r of this.regions) {
      const cs = conds.filter((c) => c.region === r.id);
      const ts = tests.filter((x) => x.region === r.id);
      if (!cs.length && !ts.length) continue;
      const body = [
        cs.length ? h('div.clist', {}, cs.map(cbtn)) : null,
        ts.length ? h('div.lbl', {}, t('Clinical tests')) : null,
        ts.length ? h('div.tlist', {}, ts.map(tbtn)) : null,
      ];
      // one region (or a search): open; the whole body: one closed section per region
      out.push(
        one
          ? h('div.cregion', {}, this.cfg.region ? null : h('div.lbl', {}, lang(r)), ...body)
          : h('details.cregion', {}, h('summary', {}, lang(r), h('small', {}, t('{c} conditions · {t} tests', { c: cs.length, t: ts.length }))), ...body),
      );
    }
    if (!conds.length && !tests.length) out.push(h('div.sub', {}, t('Nothing found.')));
    this.listBox.replaceChildren(...out.filter((n): n is Node => !!n));
  }

  private legend(red: number, amber: number, marks: number, redLabel: string) {
    return h(
      'div.legend',
      {},
      red ? h('span', {}, h('i', { style: { background: AFFECTED } }), redLabel) : null,
      amber ? h('span', {}, h('i', { style: { background: INVOLVED } }), t('involved')) : null,
      marks ? h('span', {}, h('i.ringdot'), t('landmarks')) : null,
    );
  }

  private renderCard(c: Condition): (Node | null)[] {
    const x = txt(c);
    const m = this.host.model()!;
    const red = this.partsOf(m, c.affected);
    const sec = (id: string, label: string) => {
      const v = x.sections[id];
      if (!v) return null;
      return h('details', { open: id === 'symptoms' || id === 'exam' || id === 'treatment' }, h('summary', {}, t(label)), Array.isArray(v) ? h('ul', {}, v.map((s) => h('li', {}, s))) : h('p', {}, v));
    };
    const tests = (c.tests ?? []).map((id) => this.testById(id)).filter((v): v is Test => !!v);
    return [
      h('button.link.backlink', { onclick: () => this.back() }, t('← All conditions')),
      h('h3', {}, x.name),
      x.aka ? h('div.sub', {}, x.aka) : null,
      h('div.sub.lvrow', {}, h(`i.lv.lv${lvl(c)}`), t(LEVELS[lvl(c) - 1][0]), ' · ', lang(this.regionOf(c.region) ?? { en: '', fr: '' })),
      this.legend(red.length, this.partsOf(m, c.involved).length, c.marks.length, t('affected')),
      h('p.summary', {}, x.summary),
      c.move
        ? h(
            'div.move',
            {},
            h(
              'div.mrow',
              {},
              h('button.primary', { onclick: () => (this.playing ? (this.stopMove(), this.host.setPose({}, true), this.stage(this.conditionScene(c)), this.render()) : this.play(c.move!.frames, { hot: c.move!.hot, red, back: true })) }, this.playing ? t('■ Stop') : t('▶ Show the movement')),
              h('span.painbadge', {}, t('⚡ painful')),
            ),
            h('div.sub', {}, lang(c.move)),
          )
        : null,
      tests.length ? h('div.lbl', {}, t('Clinical tests')) : null,
      tests.length ? h('div.tlist', {}, tests.map((v) => h('button', { onclick: () => this.openTest(v, c), title: ttx(v).purpose }, ttx(v).name))) : null,
      ...SECTIONS.map(([id, label]) => sec(id, label)),
      typeof x.sections.prognosis === 'string' ? h('details', {}, h('summary', {}, t('Outlook')), h('p', {}, x.sections.prognosis)) : null,
      c.refs?.length ? h('details', {}, h('summary', {}, t('Sources')), h('ul.refs', {}, c.refs.map((r) => h('li', {}, r)))) : null,
      h('div.stat', {}, t('Educational summaries for students, not medical advice.')),
    ];
  }

  private testBody(v: Test, open = true): (Node | null)[] {
    const x = ttx(v);
    const m = this.host.model()!;
    return [
      this.legend(this.partsOf(m, v.tested).length, this.partsOf(m, v.involved).length, v.marks.length, t('tested')),
      h('div.purpose', {}, v.tested.length ? [h('span', {}, t('Tests')), ' '] : null, x.purpose),   // a decision rule tests no structure
      h('details', { open }, h('summary', {}, t('How to do it')), h('ol', {}, x.how.map((s) => h('li', {}, s)))),
      h('details', { open }, h('summary', {}, t('Positive if')), h('p', {}, x.positive)),
      x.notes?.length ? h('details', { open }, h('summary', {}, t('Interpretation')), h('ul', {}, x.notes.map((s) => h('li', {}, s)))) : null,
    ];
  }

  private renderTest(v: Test): (Node | null)[] {
    const x = ttx(v);
    const conds = v.conditions.map((id) => this.conditions.find((c) => c.id === id)).filter((c): c is Condition => !!c);
    return [
      h('button.link.backlink', { onclick: () => this.back() }, this.from ? t('← {name}', { name: txt(this.from).name }) : t('← All conditions')),
      h('h3', {}, x.name),
      x.aka ? h('div.sub', {}, x.aka) : null,
      v.frames.length ? h('div.move', {}, h('div.mrow', {}, h('button.primary', { onclick: () => (this.playing ? (this.stopMove(), this.render()) : this.play(v.frames)) }, this.playing ? t('■ Stop') : t('▶ Show the test')))) : null,
      ...this.testBody(v),
      conds.length ? h('div.lbl', {}, t('Used for')) : null,
      conds.length ? h('div.tlist', {}, conds.map((c) => h('button', { onclick: () => this.openCard(c) }, txt(c).name))) : null,
      v.refs?.length ? h('details', {}, h('summary', {}, t('Sources')), h('ul.refs', {}, v.refs.map((r) => h('li', {}, r)))) : null,
      h('div.stat', {}, t('Educational summaries for students, not medical advice.')),
    ];
  }

  private renderCase(cs: CaseState): (Node | null)[] {
    const out: (Node | null)[] = [
      h('button.link.backlink', { onclick: () => this.back() }, t('← All conditions')),
      h('div.progress', {}, h('span', {}, t('🎲 Case quiz')), h('span', {}, t('Score {score} / {n}', { score: this.score.right, n: this.score.total }))),
      h('p.case', {}, txt(cs.c).case),
    ];
    if (cs.step === 'diagnosis') {
      out.push(h('div.prompt', {}, t('What is the most likely diagnosis?')));
      out.push(h('div.options', {}, cs.options.map((o, k) => h('button', { onclick: () => this.caseChoose(o) }, h('kbd', {}, k + 1), txt(o).name))));
    } else if (cs.step === 'structure') {
      out.push(h('div.verdict.ok', {}, h('div.v', {}, t('✓ Right')), h('div.name', {}, txt(cs.c).name)));
      out.push(h('div.prompt', {}, t('Now click the structure that is injured.')));
      out.push(h('div.sub', {}, t('{n} tries left · Alt+click peels away what hides it', { n: 3 - cs.clicks })));
    } else {
      const right = cs.picked === cs.c;
      out.push(
        h(
          `div.verdict.${right ? (cs.found === false ? 'part' : 'ok') : 'bad'}`,
          {},
          h('div.v', {}, right ? (cs.found === false ? t('Right diagnosis, but not the structure') : t('✓ Right')) : t('✗ Not quite')),
          h('div.name', {}, txt(cs.c).name),
          !right && cs.picked ? h('div.given', {}, t('Your answer: {name}', { name: txt(cs.picked).name })) : null,
          cs.c.affected.length ? h('div.note', {}, t('Injured: {names}', { names: [...new Set(cs.c.affected.map((n) => tn(bare(n))))].join(', ') })) : null,
        ),
      );
      out.push(h('div.qbtns', {}, h('button', { onclick: () => this.openCard(cs.c) }, t('Open the card')), h('button.primary', { onclick: () => this.newCase() }, t('Next case'))));
    }
    return out;
  }

  private renderTestQuiz(q: TestQuizState): (Node | null)[] {
    const out: (Node | null)[] = [
      h('button.link.backlink', { onclick: () => this.back() }, t('← All conditions')),
      h('div.progress', {}, h('span', {}, t('🎲 Name the test')), h('span', {}, t('Score {score} / {n}', { score: this.tscore.right, n: this.tscore.total }))),
      h('div.mrow', {}, h('button', { class: 'replay', onclick: () => (this.reset(), this.play(q.t.frames)) }, t('↻ Watch again'))),
    ];
    if (!q.picked) {
      out.push(h('div.prompt', {}, t('Which clinical test is the body doing?')));
      out.push(h('div.options', {}, q.options.map((o, k) => h('button', { onclick: () => this.testChoose(o) }, h('kbd', {}, k + 1), ttx(o).name))));
    } else {
      const right = q.picked === q.t;
      out.push(
        h(
          `div.verdict.${right ? 'ok' : 'bad'}`,
          {},
          h('div.v', {}, right ? t('✓ Right') : t('✗ Not quite')),
          h('div.name', {}, ttx(q.t).name),
          !right ? h('div.given', {}, t('Your answer: {name}', { name: ttx(q.picked).name })) : null,
        ),
      );
      out.push(...this.testBody(q.t, false));
      out.push(h('div.qbtns', {}, h('button', { onclick: () => this.openTest(q.t) }, t('Open the card')), h('button.primary', { onclick: () => this.newTestQuiz() }, t('Next test'))));
    }
    return out;
  }
}
