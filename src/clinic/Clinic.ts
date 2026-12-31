import * as THREE from 'three';
import type { AnatomyModel } from '../viewer/AnatomyModel';
import type { Pose } from '../viewer/pose';
import { h } from '../ui/dom';
import { LANG, t, tn } from '../i18n';
import type { QuizHost } from '../quiz/Quiz';

/**
 * Clinic: pathology cards on the 3D body. Each condition lights up the structures it affects (red)
 * and those around it that matter (amber), circles the bone landmarks, and plays the movement that
 * provokes it. A case game asks for the diagnosis from a short story, then the structure.
 *
 * The content lives in public/clinic/<region>.json, in English and French side by side; structures
 * are named by their English group names (manifest), landmarks by their landmarks.json names.
 */

const BASE = import.meta.env.BASE_URL.replace(/\/$/, '');
const REGION_FILES = ['shoulder'];
const OPAQUE = 255;
const AFFECTED = '#ff4d3d';
const AFFECTED_SOFT = '#ff8f80';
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

interface Text {
  name: string;
  aka?: string;
  summary: string;
  sections: Record<string, string[] | string>;
  case: string;
}
interface Condition {
  id: string;
  region: string;
  affected: string[];
  involved: string[];
  marks: string[];
  move?: { frames: Pose[]; hot?: number[]; en: string; fr: string };
  refs?: string[];
  view?: [number, number, number];
  en: Text;
  fr?: Text;
}
interface Region {
  id: string;
  en: string;
  fr: string;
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

const txt = (c: Condition): Text => (LANG === 'fr' && c.fr) || c.en;
const lang = (o: { en: string; fr: string }) => (LANG === 'fr' ? o.fr : o.en);

export class Clinic {
  readonly el = h('div.overlay.quiz.clinic', { style: { display: 'none' } });
  /** circled landmarks with their names, projected every frame */
  readonly overlay = h('div.overlay.qmark.cmarks', { style: { display: 'none' } });
  active = false;
  private regions: Region[] = [];
  private conditions: Condition[] = [];
  private loading: Promise<void> | null = null;
  private landmarks: Landmark[] = [];
  private lmOf: AnatomyModel | null = null;
  private state: 'list' | 'card' | 'case' = 'list';
  private cur: Condition | null = null;
  private case: CaseState | null = null;
  private score = { right: 0, total: 0 };
  private saved: { alpha: Uint8Array; pose: Pose } | null = null;
  private marks: { p: THREE.Vector3; r: number; text: string }[] = [];
  private marksHidden = false;
  private playToken = 0;
  private hot = false;
  private timers: number[] = [];
  private stageToken = 0;

  constructor(private host: QuizHost) {
    window.addEventListener('keydown', this.onKey, true);
  }

  private onKey = (e: KeyboardEvent) => {
    if (!this.active || (e.target as HTMLElement).tagName === 'INPUT') return;
    const cs = this.case;
    if (this.state === 'case' && cs?.step === 'diagnosis' && /^[1-4]$/.test(e.key) && cs.options[Number(e.key) - 1]) {
      e.preventDefault();
      e.stopPropagation();
      this.caseChoose(cs.options[Number(e.key) - 1]);
    } else if (this.state === 'case' && cs?.step === 'done' && e.key === 'Enter' && (e.target as HTMLElement).tagName !== 'BUTTON') {
      e.preventDefault();
      this.newCase();
    }
    // explorer shortcuts that would hide what the card shows, or give the case away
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
    return this.active && this.state === 'case' && this.case?.step !== 'done';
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
    if (!this.cur) this.state = 'list';
    this.render();
    await Promise.all([this.load(), this.loadLandmarks(m!)]);
    if (!this.active) return;
    this.render();
    if (this.state === 'card' && this.cur) this.stage(this.cur);
  }

  exit() {
    const m = this.host.model();
    this.active = false;
    document.body.classList.remove('clinic-on');
    this.stageToken++;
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

  /** keep the circled landmarks on their 3D points (called every frame) */
  onFrame() {
    if (!this.active || !this.marks.length || this.marksHidden) return;
    const V = this.host.viewer;
    const cam = V.camera;
    const w = V.container.clientWidth;
    const hh = V.container.clientHeight;
    const right = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0);
    this.marks.forEach((mk, k) => {
      const el = this.overlay.children[k] as HTMLElement;
      const a = mk.p.clone().project(cam);
      const b = mk.p.clone().addScaledVector(right, mk.r).project(cam);
      const x = ((a.x + 1) / 2) * w;
      const y = ((1 - a.y) / 2) * hh;
      const rad = Math.max(8, Math.abs(((b.x - a.x) / 2) * w));
      el.style.display = a.z < 1 ? '' : 'none';
      const ring = el.firstChild as HTMLElement;
      const tag = el.lastChild as HTMLElement;
      Object.assign(ring.style, { left: `${x - rad}px`, top: `${y - rad}px`, width: `${2 * rad}px`, height: `${2 * rad}px` });
      Object.assign(tag.style, { left: `${x}px`, top: `${y + rad + 4}px` });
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
      }
      if (!this.conditions.length) this.loading = null;   // offline at first open: try again next time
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
  private partsOf(m: AnatomyModel, groups: string[]): number[] {
    const want = new Set(groups.map((g) => g.toLowerCase()));
    const out: number[] = [];
    m.parts.forEach((p, i) => want.has(p.group.toLowerCase()) && (!p.side || p.side === 'right') && out.push(i));
    return out;
  }

  private landmarksOf(c: Condition): Landmark[] {
    return c.marks.map((n) => this.landmarks.find((l) => l.name === n && (!l.side || l.side === 'right'))).filter((l): l is Landmark => !!l);
  }

  // ---------------------------------------------------------------------------------------------
  // Staging

  private async stage(c: Condition, opts: { hideAnswer?: boolean } = {}) {
    const token = ++this.stageToken;
    const m = this.host.model()!;
    const V = this.host.viewer;
    this.stopMove();
    if (Object.keys(this.host.pose()).length) this.host.setPose({}, false);
    const aff = this.partsOf(m, c.affected);
    const inv = this.partsOf(m, c.involved);
    const lms = this.landmarksOf(c);
    const pts = [...lms.map((l) => new THREE.Vector3(...l.p)), ...[...aff, ...inv].map((i) => new THREE.Vector3(...m.parts[i].c))];
    if (!pts.length) return;
    const tc = pts.reduce((a, b) => a.add(b), new THREE.Vector3()).divideScalar(pts.length);
    const R = 0.16;
    const T = new Set([...aff, ...inv]);
    m.alpha.fill(0);
    m.clearTint();
    m.setSelection([]);
    m.parts.forEach((p, i) => {
      const d = Math.hypot(p.c[0] - tc.x, p.c[1] - tc.y, p.c[2] - tc.z);
      if (p.sys === 'skeletal' && d < R + p.r * 0.5) m.alpha[i] = OPAQUE;
      // the muscles around: faint context (in the case game, plain and clickable)
      else if (p.sys === 'muscular' && d < R * 0.6 + p.r * 0.25) m.alpha[i] = opts.hideAnswer ? m.defaultAlpha(i) : 22;
    });
    if (!opts.hideAnswer) {
      for (const i of T) m.alpha[i] = OPAQUE;
      m.tint(inv, INVOLVED);
      m.tint(aff, AFFECTED);
    }
    m.flush();
    this.host.refresh();
    const need = new Set<string>();
    m.parts.forEach((p, i) => m.alpha[i] > 0 && need.add(p.sys));
    await Promise.all([...need].map((s) => m.ensureSystem(s, true)));
    if (token !== this.stageToken) return;
    // the right side of the body is at -x, its front at +z: seen from the front and outside
    const dir = new THREE.Vector3(...(c.view ?? [-0.75, 0.3, 0.6])).normalize();
    const radius = 0.15;
    // (no ghosting pass: the muscles around are already faint, and the bones are the map)
    V.flyTo(tc, radius, dir);
    V.animateFor(1200);
    this.setMarks(opts.hideAnswer ? [] : lms.map((l) => ({ p: new THREE.Vector3(...l.p), r: Math.max(0.008, l.r * 0.6), text: tn(l.name) })));
    this.host.refresh();
  }

  private setMarks(marks: Clinic['marks']) {
    this.marks = marks;
    this.marksHidden = false;
    this.overlay.replaceChildren(...marks.map((mk) => h('div.cm', {}, h('div.ring'), h('div.tag', {}, mk.text))));
    this.overlay.style.display = marks.length ? '' : 'none';
    this.host.viewer.requestRender();
  }

  /** play the provoking movement; the landmarks (rest positions) are hidden while the bones move */
  private playMove(c: Condition) {
    const mv = c.move;
    if (!mv) return;
    const token = ++this.playToken;
    const m = this.host.model()!;
    const aff = this.partsOf(m, c.affected);
    this.clearTimers();
    this.marksHidden = true;
    this.overlay.style.display = 'none';
    const step = (k: number) => {
      if (token !== this.playToken || !this.active) return;
      if (k >= mv.frames.length) {
        this.playToken++;
        this.marksHidden = false;
        this.overlay.style.display = this.marks.length ? '' : 'none';
        this.setHot(false, aff);
        this.render();
        return;
      }
      this.host.setPose(mv.frames[k], true);
      this.setHot(!!mv.hot?.includes(k), aff);
      this.timers.push(window.setTimeout(() => step(k + 1), k === mv.frames.length - 1 ? 900 : 1100));
    };
    step(0);
    this.render();
  }

  private setHot(on: boolean, aff: number[]) {
    if (this.hot === on) return;
    this.hot = on;
    const m = this.host.model();
    if (m && aff.length) m.tint(aff, on ? AFFECTED : AFFECTED_SOFT);
    this.el.querySelector('.painbadge')?.classList.toggle('on', on);
    this.host.viewer.requestRender();
  }

  private stopMove() {
    this.playToken++;
    this.clearTimers();
    this.hot = false;
    this.marksHidden = false;
  }

  private clearTimers() {
    for (const id of this.timers) clearTimeout(id);
    this.timers = [];
  }

  // ---------------------------------------------------------------------------------------------
  // Case game

  private newCase() {
    const pool = this.conditions;
    if (pool.length < 2) return;
    let c = pool[Math.floor(Math.random() * pool.length)];
    if (this.case && pool.length > 2) while (c === this.case.c) c = pool[Math.floor(Math.random() * pool.length)];
    const others = pool.filter((x) => x !== c).sort(() => Math.random() - 0.5).slice(0, 3);
    this.case = { c, options: [c, ...others].sort(() => Math.random() - 0.5), step: 'diagnosis', clicks: 0 };
    this.state = 'case';
    this.host.lock(true, true);
    this.stage(c, { hideAnswer: true });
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
    this.stage(cs.c);
  }

  // ---------------------------------------------------------------------------------------------
  // UI

  private openCard(c: Condition) {
    this.cur = c;
    this.state = 'card';
    this.host.lock(true, false);
    this.render();
    this.el.scrollTop = 0;
    this.stage(c);
  }

  private back() {
    this.stopMove();
    this.stageToken++;
    this.state = 'list';
    this.cur = null;
    this.case = null;
    this.setMarks([]);
    const m = this.host.model();
    if (m && this.saved) {
      m.clearTint();
      m.restore(this.saved.alpha);
      if (Object.keys(this.host.pose()).length) this.host.setPose({}, true);
      this.host.viewer.setView('front');
    }
    this.host.lock(true, false);
    this.host.refresh();
    this.render();
  }

  private render() {
    const close = h('button.tog.close', { onclick: () => this.exit(), title: t('Close the clinic') }, '✕');
    const body = this.state === 'card' && this.cur ? this.renderCard(this.cur) : this.state === 'case' && this.case ? this.renderCase(this.case) : this.renderList();
    this.el.replaceChildren(close, ...body.filter((n): n is Node => !!n));
  }

  private renderList(): (Node | null)[] {
    if (!this.conditions.length) return [h('h3', {}, t('🩺 Clinic')), h('div.sub', {}, this.loading ? t('Loading…') : t('The pathology cards could not be loaded (offline?).'))];
    const out: (Node | null)[] = [
      h('h3', {}, t('🩺 Clinic')),
      h('div.help', {}, t('Common conditions, with the structures involved shown on the body and the movement that provokes them.')),
      h('div.go', {}, h('span.count', {}, t('{n} conditions', { n: this.conditions.length })), h('button.primary', { onclick: () => this.newCase() }, t('🎲 Case quiz'))),
    ];
    for (const r of this.regions) {
      out.push(h('div.lbl', {}, lang(r)));
      out.push(
        h(
          'div.clist',
          {},
          this.conditions
            .filter((c) => c.region === r.id)
            .map((c) => h('button', { onclick: () => this.openCard(c) }, h('b', {}, txt(c).name), txt(c).aka ? h('small', {}, txt(c).aka) : null)),
        ),
      );
    }
    out.push(h('div.stat', {}, t('Educational summaries for students, not medical advice.')));
    return out;
  }

  private renderCard(c: Condition): (Node | null)[] {
    const x = txt(c);
    const m = this.host.model()!;
    const playing = this.playToken > 0 && this.timers.length > 0;
    const legend = h(
      'div.legend',
      {},
      this.partsOf(m, c.affected).length ? h('span', {}, h('i', { style: { background: AFFECTED } }), t('affected')) : null,
      this.partsOf(m, c.involved).length ? h('span', {}, h('i', { style: { background: INVOLVED } }), t('involved')) : null,
      c.marks.length ? h('span', {}, h('i.ringdot'), t('landmarks')) : null,
    );
    const sec = (id: string, label: string) => {
      const v = x.sections[id];
      if (!v) return null;
      return h('details', { open: id === 'symptoms' || id === 'exam' || id === 'treatment' }, h('summary', {}, t(label)), Array.isArray(v) ? h('ul', {}, v.map((s) => h('li', {}, s))) : h('p', {}, v));
    };
    return [
      h('button.link.backlink', { onclick: () => this.back() }, t('← All conditions')),
      h('h3', {}, x.name),
      x.aka ? h('div.sub', {}, x.aka) : null,
      legend,
      h('p.summary', {}, x.summary),
      c.move
        ? h(
            'div.move',
            {},
            h('div.mrow', {}, h('button.primary', { onclick: () => (playing ? (this.stopMove(), this.host.setPose({}, true), this.render()) : this.playMove(c)), disabled: false }, playing ? t('■ Stop') : t('▶ Show the movement')), h('span.painbadge', {}, t('⚡ painful'))),
            h('div.sub', {}, lang(c.move)),
          )
        : null,
      ...SECTIONS.map(([id, label]) => sec(id, label)),
      typeof x.sections.prognosis === 'string' ? h('details', {}, h('summary', {}, t('Outlook')), h('p', {}, x.sections.prognosis)) : null,
      c.refs?.length ? h('details', {}, h('summary', {}, t('Sources')), h('ul.refs', {}, c.refs.map((r) => h('li', {}, r)))) : null,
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
          cs.c.affected.length ? h('div.note', {}, t('Injured: {names}', { names: cs.c.affected.map((n) => tn(n)).join(', ') })) : null,
        ),
      );
      out.push(h('div.qbtns', {}, h('button', { onclick: () => this.openCard(cs.c) }, t('Open the card')), h('button.primary', { onclick: () => this.newCase() }, t('Next case'))));
    }
    return out;
  }
}
