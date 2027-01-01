import * as THREE from 'three';
import type { ModelIndexEntry, PartEntry } from './types';
import { AnatomyModel } from './viewer/AnatomyModel';
import type { Pose } from './viewer/pose';
import { Viewer, type ViewName } from './viewer/Viewer';
import { h } from './ui/dom';
import { icon } from './ui/icons';
import { wikiSummary } from './ui/wiki';
import { checkGraphics } from './ui/problems';
import { LANG, LANGS, loadNames, namesFr, setLang, t, tf, tn, type Lang } from './i18n';

/** a phone (touch, small screen): its graphics chip cannot draw the whole human body smoothly, so it
 * starts with the muscles and the skeleton; the other systems load when shown from the Layers list */
const PHONE = matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 600;
const PHONE_LAYERS = new Set(['muscular', 'skeletal']);
import { Quiz, type QuizHost } from './quiz/Quiz';
import { Clinic } from './clinic/Clinic';
import { assignZones, ZONE_LABEL, type Zone } from './quiz/zones';
import { MUSCLES, type Fact, type MuscleFacts } from './quiz/muscleData';

/** model group name (lower case) -> textbook muscle facts */
const MUSCLE_OF = new Map<string, MuscleFacts>(MUSCLES.flatMap((mf) => mf.parts.map((g) => [g.toLowerCase(), mf] as [string, MuscleFacts])));
const ORIGIN_C = '#3ccf78';
const INSERTION_C = '#ff9f40';

const BASE = import.meta.env.BASE_URL.replace(/\/$/, '');
const OPAQUE = 255;

/** muscularity as a signed percentage: "+40%" ("+40 %" in French) */
function musclePct(v: number) {
  const n = Math.round(v * 100);
  return t('{n}%', { n: (n > 0 ? '+' : n < 0 ? '−' : '') + Math.abs(n) });
}

interface HashState {
  model?: string;
  m?: number;
  sel?: string;
  pose?: Pose;
}
function readHash(): HashState {
  const p = new URLSearchParams(location.hash.slice(1));
  let pose: Pose | undefined;
  if (p.has('pose')) {
    pose = {};
    for (const kv of p.get('pose')!.split(',')) {
      const [k, v] = kv.split(':');
      if (k && v && isFinite(Number(v))) pose[k] = Number(v);
    }
  }
  return { model: p.get('model') ?? undefined, m: p.has('m') ? Number(p.get('m')) : undefined, sel: p.get('sel') ?? undefined, pose };
}

/** Whole-body poses (degrees); `*` = both sides. */
const POSE_PRESETS: [string, Pose][] = [
  ['Anatomical', {}],
  ['Arms up', { 'shoulder.*/abd': 170, 'elbow.*/flex': 10 }],
  ['T-pose', { 'shoulder.*/abd': 90 }],
  ['Biceps', { 'shoulder.*/abd': 90, 'shoulder.*/rot': 80, 'elbow.*/flex': 120, 'wrist.*/flex': 20 }],
  ['Reach', { 'shoulder.*/flex': 90, 'shoulder.*/rot': -20, 'elbow.*/flex': 15, 'wrist.*/flex': -10 }],
  ['Sitting', { 'hip.*/flex': 90, 'knee.*/flex': 90, 'shoulder.*/flex': 15, 'elbow.*/flex': 60 }],
  ['Squat', { 'hip.*/flex': 110, 'hip.*/abd': 15, 'hip.*/rot': 15, 'knee.*/flex': 125, 'ankle.*/flex': 18, 'shoulder.*/flex': 90 }],
  ['Side split', { 'hip.*/abd': 85, 'hip.*/rot': 20, 'shoulder.*/abd': 90 }],
  ['High kick', { 'hip.L/flex': 150, 'ankle.L/flex': -30, 'shoulder.*/abd': 80 }],
  ['Stride', { 'hip.L/flex': 35, 'knee.L/flex': 10, 'hip.R/flex': -15, 'knee.R/flex': 20, 'ankle.R/flex': -15, 'shoulder.L/flex': -25, 'shoulder.R/flex': 30, 'elbow.*/flex': 30 }],
];
function expandPose(p: Pose): Pose {
  const out: Pose = {};
  for (const [k, v] of Object.entries(p)) {
    if (k.includes('.*')) {
      out[k.replace('.*', '.L')] = v;
      out[k.replace('.*', '.R')] = v;
    } else out[k] = v;
  }
  return out;
}

export class App {
  private viewer: Viewer;
  private model: AnatomyModel | null = null;
  private models: ModelIndexEntry[] = [];
  private undoStack: Uint8Array[] = [];
  private openSystems = new Set<string>();   // every list starts closed: the names flood the panel
  private peel = false;
  private muscularity = 0;
  private loadToken = 0;
  private hover = -1;
  private hoverPending = false;
  private lastPointer = { x: 0, y: 0 };
  private lastTap: { t: number; x: number; y: number } | null = null;
  private tapFocusAt = 0;
  private installPrompt: (Event & { prompt: () => Promise<void>; userChoice: Promise<unknown> }) | null = null;
  private quiz!: Quiz;
  private clinic!: Clinic;
  private fitInsets = () => {};
  private bodyOpen = localStorage.getItem('oa3d.body') ? localStorage.getItem('oa3d.body') === '1' : matchMedia('(min-width: 1200px)').matches;
  private adjustOpen = localStorage.getItem('oa3d.adjust') === '1';

  // dom
  private el = {
    models: h('div.models'),
    modelPick: h('select.model-pick.only-mobile', { title: t('Model'), 'aria-label': t('Model') }) as HTMLSelectElement,
    layers: h('div.layers'),
    search: h('input', { type: 'search', placeholder: t('Search structures…  ( / )'), spellcheck: false }) as HTMLInputElement,
    results: h('div.results', { style: { display: 'none' } }),
    stage: h('main.stage'),
    info: h('div.overlay.info', { style: { display: 'none' } }),
    tooltip: h('div.tooltip'),
    loading: h('div.overlay.loading', {}, h('div', {}, t('Loading…')), h('div.bar', {}, h('div'))),
    stats: h('div.overlay.stats'),
    musclePanel: h('div.overlay.muscle-panel', { style: { display: 'none' } }),
    clinicBtn: h('button.clinic-btn', { onclick: () => this.toggleClinic(), title: t('Clinic: pathology cards on the body, and a case quiz') }, icon('clinic', 19), h('span', {}, t('Clinic'))),
    muscleSlider: h('input', { type: 'range', min: -0.5, max: 1.5, step: 0.01, value: 0, title: t('Leaner or more muscular (double-click: back to average)') }) as HTMLInputElement,
    muscleVal: h('span.val'),
    posePanel: h('div.pose', { style: { display: 'none' } }),
    explode: h('input', { type: 'range', min: 0, max: 1.2, step: 0.01, value: 0, title: t('Explode') }) as HTMLInputElement,
    clipAxis: h('select', { title: t('Cross-section') }, h('option', { value: '' }, t('No section')), h('option', { value: 'x' }, t('Sagittal')), h('option', { value: 'z' }, t('Coronal')), h('option', { value: 'y' }, t('Transverse'))) as HTMLSelectElement,
    clipPos: h('input', { type: 'range', min: 0, max: 1, step: 0.002, value: 0.5, title: t('Section position'), disabled: true }) as HTMLInputElement,
    clipFlip: h('button.icon-btn', { title: t('Flip section side'), 'aria-label': t('Flip section side') }, icon('flip', 17)),
    clipBox: h('span.tl.clip'),
    peelBtn: h('button.icon-btn', { title: t('Peel mode: a click hides the structure under it (or Alt+click)') }, icon('scissors', 17), h('span.t', {}, t('Peel'))),
    help: h('div.modal'),
    bodySum: h('span.sum'),
    bodyTitle: h('span.ttl', {}, t('Body & pose')),
    installBtn: h('button.icon-btn.install', { style: { display: 'none' }, title: t('Install the app on this device (works offline afterwards)') }, icon('install', 17), h('span', {}, t('Install'))),
  };

  constructor(root: HTMLElement) {
    const { el } = this;
    const header = h(
      'header',
      {},
      h('button.icon-btn.only-mobile.side-btn', { onclick: () => document.body.classList.toggle('side-open'), title: t('Layers & search'), 'aria-label': t('Layers and search') }, icon('layers', 20)),
      h('div.brand', {}, 'OpenAnatomy', h('span', {}, '3D')),
      el.models,
      el.modelPick,
      h('div.spacer'),
      el.installBtn,
      el.clinicBtn,
      h('button.quiz-btn', { onclick: () => this.toggleQuiz(), title: t('Quiz yourself: name, pick or find structures (Q)') }, icon('cap', 19), h('span', {}, t('Quiz'))),
      langPick(),
      h('button.icon-btn.round', { onclick: () => this.showHelp(), title: t('Help, controls & credits'), 'aria-label': t('Help') }, icon('help', 19)),
    );
    const side = h('aside.side', {}, h('div.search', {}, el.search, el.results), el.layers);
    const scrim = h('div.scrim.only-mobile', { onclick: () => document.body.classList.remove('side-open') });
    // muscularity panel
    // body panel: muscularity + pose, collapsible to its title bar
    const head = h(
      'button.panel-head',
      { onclick: () => this.setBodyOpen(!this.bodyOpen), title: t('Show / hide the body & pose controls'), 'aria-expanded': String(this.bodyOpen) },
      icon('body', 18),
      el.bodyTitle,
      el.bodySum,
      h('span.chev', {}, icon('chevron', 16)),
    );
    el.musclePanel.append(
      head,
      h(
        'div.panel-body',
        {},
        h('div.sec', {}, h('div.sec-t', {}, h('span', {}, t('Muscularity')), el.muscleVal), el.muscleSlider),
        el.posePanel,
      ),
    );
    el.muscleSlider.addEventListener('dblclick', () => this.setMuscularity(0, true));
    el.muscleSlider.addEventListener('input', () => this.setMuscularity(Number(el.muscleSlider.value)));
    this.setBodyOpen(this.bodyOpen);
    // toolbar
    const views: [string, ViewName, string][] = [[t('Front'), 'front', '1'], [t('Back'), 'back', '2'], [t('Left side'), 'left', '3'], [t('Right side'), 'right', '4'], [t('Top'), 'top', '5'], [t('Bottom'), 'bottom', '6']];
    const viewMenu = h('div.menu', { role: 'menu' }, ...views.map(([label, v, key]) => h('button', { role: 'menuitem', onclick: () => (this.viewer.setView(v), viewWrap.classList.remove('open')) }, label, h('kbd', {}, key))));
    const viewWrap = h(
      'div.menu-wrap',
      {},
      h('button.icon-btn', { onclick: (e: Event) => (e.stopPropagation(), viewWrap.classList.toggle('open')), title: t('Camera views (1–6; double-click the background: front)'), 'aria-haspopup': 'menu' }, icon('cube', 17), h('span.t', {}, t('View')), icon('chevron', 13)),
      viewMenu,
    );
    document.addEventListener('pointerdown', (e) => {
      if (!viewWrap.contains(e.target as Node)) viewWrap.classList.remove('open');
    });
    el.clipBox.append(icon('slice', 17), el.clipAxis, el.clipPos, el.clipFlip);
    const toolbar = h(
      'div.overlay.toolbar',
      {},
      viewWrap,
      h('div.sep'),
      h('label.tl', { title: t('Explode: spread the structures apart') }, icon('explode', 17), h('span.t', {}, t('Explode')), el.explode),
      h('div.sep'),
      el.clipBox,
      h('div.sep'),
      el.peelBtn,
      h('button.icon-btn', { onclick: () => this.xray(), title: t('X-ray: make every visible structure see-through (X)') }, icon('xray', 17), h('span.t', {}, t('X-ray'))),
      h('div.sep'),
      h('button.icon-btn', { onclick: () => this.undo(), title: t('Undo (Ctrl+Z)'), 'aria-label': t('Undo') }, icon('undo', 17)),
      h('button.icon-btn', { onclick: () => this.reset(), title: t('Show everything & reset (Shift+H)'), 'aria-label': t('Reset') }, icon('reset', 17)),
      h('button.icon-btn', { onclick: () => this.screenshot(), title: t('Save a screenshot'), 'aria-label': t('Save a screenshot') }, icon('camera', 17)),
    );
    el.stage.append(el.musclePanel, toolbar, el.info, el.tooltip, el.loading, el.stats);
    root.append(header, side, scrim, el.stage, el.help);
    this.viewer = new Viewer(el.stage);
    this.viewer.onFrame = () => (this.updateStats(), this.quiz?.onFrame(), this.clinic?.onFrame());
    // phones: the body card and the toolbar span the stage; the standard views fit between them
    const insets = () => {
      const W = el.stage.clientWidth;
      const card = el.musclePanel;
      const spans = (e: HTMLElement) => e.offsetWidth > W * 0.6;   // across the stage, not in a corner
      const top = card.style.display !== 'none' && (spans(card) || W <= 760) ? card.offsetTop + (card.querySelector('.panel-head') as HTMLElement).offsetHeight + 6 : 0;
      const bottom = spans(toolbar) ? el.stage.clientHeight - toolbar.offsetTop + 6 : 0;
      this.viewer.fitInsets = { top, bottom };
    };
    new ResizeObserver(insets).observe(el.stage);
    new ResizeObserver(insets).observe(toolbar);
    this.fitInsets = insets;
    el.stage.prepend(this.viewer.renderer.domElement);
    const host: QuizHost = {
      viewer: this.viewer,
      model: () => this.model,
      refresh: () => this.renderLayers(),
      pose: () => this.model?.pose ?? {},
      setPose: (p, animate) => {
        if (animate) this.animatePose(p);
        else {
          this.cancelPoseAnim();
          this.model?.setPose(p);
          this.showConflicts();
          this.renderPoseSliders();
          this.updateBodySummary();
          this.viewer.requestRender();
        }
      },
      explore: (ids) => this.select(ids),
      lock: (on, hideNames) => {
        if (on) {
          this.endBoneShow();
          if (this.peel) this.el.peelBtn.click();   // peel would swallow the quiz's clicks
          this.cancelPoseAnim();
          if (this.playBefore && this.model) this.model.setPose(this.playBefore);   // a ▶ still playing
          this.playBefore = null;
        }
        document.body.classList.toggle('quiz-on', on);
        document.body.classList.toggle('quiz-q', hideNames);
        this.el.search.disabled = on;
        if (hideNames) {
          this.setHover(-1);
          this.el.info.style.display = 'none';
        }
        if (on) {
          this.el.explode.value = '0';
          if (this.model) this.model.shared.uExplode.value = 0;
          this.el.clipAxis.value = '';
          this.el.clipPos.disabled = true;
          this.el.clipBox.classList.remove('on');
          this.viewer.setClip(null, 0, false);
        }
      },
    };
    this.quiz = new Quiz(host);
    this.clinic = new Clinic(host);
    el.stage.append(this.quiz.el, this.quiz.overlay, this.clinic.el, this.clinic.overlay);
    // installable web app: offer "Install" where the browser supports it
    window.addEventListener('beforeinstallprompt', (e) => {
      e.preventDefault();
      this.installPrompt = e as typeof this.installPrompt;
      el.installBtn.style.display = '';
    });
    window.addEventListener('appinstalled', () => (el.installBtn.style.display = 'none'));
    el.installBtn.addEventListener('click', async () => {
      const p = this.installPrompt;
      if (!p) return;
      this.installPrompt = null;
      el.installBtn.style.display = 'none';
      await p.prompt();
    });
    this.bindEvents();
    this.init();
  }

  /** Origin, insertion, actions (playable on the rig) and nerve of the selected muscle. */
  private muscleFacts(mf: MuscleFacts, ids: number[]): Node {
    const m = this.model!;
    const p = m.parts[ids[0]];
    const side = p.side;
    const whole = mf.parts.length > 1;
    const allIds = whole ? m.parts.map((x, i) => (x.sys === 'muscular' && mf.parts.some((g) => g.toLowerCase() === x.group.toLowerCase()) && (!side || !x.side || x.side === side) ? i : -1)).filter((i) => i >= 0) : [];
    let shown = !!this.boneShow;
    const showBtn = h('button.mini', { class: shown ? 'on' : '' }, t('Show on the bones'));
    const bonesOf = (facts: Fact[]) => {
      const names = new Set(facts.flatMap((f) => f.bones ?? []).map((b) => b.toLowerCase()));
      return m.parts.map((x, i) => ((x.sys === 'skeletal' || x.sys === 'connective') && names.has(x.group.toLowerCase()) && (!x.side || !side || x.side === side) ? i : -1)).filter((i) => i >= 0);
    };
    showBtn.onclick = async () => {
      shown = !shown;
      showBtn.classList.toggle('on', shown);
      const o = bonesOf(mf.origin);
      const ins = bonesOf(mf.insertion);
      if (!shown) {
        this.endBoneShow();
      } else {
        await m.ensureSystem('skeletal', true);
        // clicked again, another model, the quiz opened, or already shown while loading
        if (!shown || m !== this.model || this.quiz.active || this.boneShow) return;
        this.boneShow = m.snapshot();
        const keep = new Set([...m.selected, ...o, ...ins]);
        m.parts.forEach((x, i) => {
          if (keep.has(i)) m.alpha[i] = 255;
          else if (x.sys !== 'skeletal' && m.alpha[i] > m.ghostAlpha) m.alpha[i] = m.ghostAlpha;
        });
        m.flush();
        m.tint(o, ORIGIN_C);
        m.tint(ins, INSERTION_C);
        this.renderLayers();
        // from the front and the muscle's side: origin and insertion both in view
        const sph = m.sphereOf([...m.selected, ...o, ...ins]);
        const sx = side === 'right' ? -1 : side === 'left' ? 1 : 0;
        const f = m.manifest.front;
        this.viewer.flyTo(sph.center, sph.radius * 0.9, new THREE.Vector3(f[0] * 0.35 + sx, f[1] + 0.15, f[2] * 0.35).normalize());
        this.viewer.animateFor(1500);
      }
      this.viewer.requestRender();
    };
    const play = (f: Fact) => {
      if (!f.move) return;
      const before = this.playBefore ?? { ...(m.pose ?? {}) };   // (a ▶ still playing: back to the pose before it)
      const sd = side === 'right' ? 'R' : 'L';
      this.animatePose({ ...before, [`${f.move.joint}.${sd}/${f.move.dof}`]: f.move.angle });
      clearTimeout(this.playTimer);
      this.playBefore = before;
      this.playTimer = window.setTimeout(() => ((this.playBefore = null), this.animatePose(before)), 1700);
    };
    const list = (title: string, facts: Fact[], color?: string, playable = false) =>
      h(
        'div.mf-sec',
        {},
        h('div.mf-t', {}, color ? h('i', { style: { background: color } }) : null, title),
        facts.map((f) => h('div.mf-l', {}, h('span', {}, tf(f.label)), playable && f.move ? h('button.play', { onclick: () => play(f), title: t('Play this movement') }, '▶') : null)),
      );
    return h(
      'div.mfacts',
      {},
      whole ? h('div.mf-whole', {}, t('Part of the {muscle}', { muscle: LANG === 'en' ? mf.name.toLowerCase() : tn(mf.name) }), ids.length < allIds.length ? h('button.mini', { onclick: () => this.select(allIds) }, t('Select whole muscle')) : null) : null,
      list(t('Origin'), mf.origin, ORIGIN_C),
      list(t('Insertion'), mf.insertion, INSERTION_C),
      h('div.mf-btns', {}, showBtn),
      list(t('Actions'), mf.actions, undefined, true),
      list(t('Nerve'), mf.nerve),
    );
  }

  // ---------------------------------------------------------------------------------------------
  private async init() {
    try {
      const [r] = await Promise.all([fetch(`${BASE}/models/index.json`), loadNames(BASE)]);
      this.models = (await r.json()).models;
    } catch {
      this.el.loading.firstChild!.textContent = t('No models found. Run `npm run models` (see README).');
      return;
    }
    for (const m of this.models) this.el.modelPick.append(h('option', { value: m.id }, `${m.icon} ${tn(m.title)}`));
    this.el.modelPick.addEventListener('change', () => this.loadModel(this.el.modelPick.value));
    for (const m of this.models)
      this.el.models.append(
        h('button', { 'data-id': m.id, onclick: () => this.loadModel(m.id), title: t('{model} · {tri}M triangles · {mb} MB download', { model: tn(m.title), tri: num(m.triangles / 1e6, 1), mb: num(m.bytes / 1e6, 0) }), 'aria-label': tn(m.title) }, h('span.ico', {}, m.icon), h('span.mt', {}, tn(m.title))),
      );
    const st = readHash();
    await this.loadModel(st.model && this.models.some((m) => m.id === st.model) ? st.model : this.models[0].id, st);
  }

  private async loadModel(id: string, st: HashState = {}) {
    const token = ++this.loadToken;
    this.boneShow = null;
    for (const b of this.el.models.querySelectorAll('button')) b.classList.toggle('active', (b as HTMLElement).dataset.id === id);
    this.el.modelPick.value = id;
    this.el.loading.style.display = '';
    this.el.loading.firstChild!.textContent = t('Loading…');
    this.setProgress(0);
    this.el.info.style.display = 'none';
    // the bar follows the bytes: a phone can take a minute for the ~40 MB of the human body
    const onDownload = (m: AnatomyModel) => {
      if (token !== this.loadToken) return;
      let got = 0;
      let all = 0;
      for (const [g, size] of m.downloads.values()) {
        got += Math.min(g, size);
        all += size;
      }
      this.setProgress(all ? got / all : 0);
      this.el.loading.firstChild!.textContent = t('Loading the model… {got} / {all} MB', { got: num(got / 1e6, 1), all: num(all / 1e6, 0) });
    };
    const heavy = (this.models.find((m) => m.id === id)?.triangles ?? 0) > 1.5e6;   // the human bodies, not the animals
    const [model] = await Promise.all([AnatomyModel.load(`${BASE}/models/${id}`, onDownload, PHONE && heavy ? PHONE_LAYERS : undefined), loadNames(BASE)]);
    if (token !== this.loadToken) return model.dispose();
    assignZones(model.manifest);
    this.model = model;
    this.undoStack = [];
    this.viewer.setModel(model);
    this.quiz.modelChanged();   // now: the quiz must not touch the new model with the old one's indices
    this.clinic.modelChanged();
    this.el.clinicBtn.style.display = this.clinic.available(model) ? '' : 'none';
    this.el.explode.value = '0';
    this.el.clipAxis.value = '';
    this.el.clipPos.disabled = true;
    this.el.clipBox.classList.remove('on');
    const hasM = model.manifest.muscularity;
    this.el.musclePanel.style.display = hasM ? '' : 'none';
    this.fitInsets();
    this.viewer.setView('front', false);
    this.setMuscularity(hasM ? (st.m ?? this.muscularity) : 0);
    this.buildPosePanel(st.pose ?? {});
    this.el.bodyTitle.textContent = model.manifest.rig ? t('Body & pose') : t('Body');
    const total = model.manifest.systems.filter((s) => s.visible).reduce((a, s) => a + s.gzipBytes, 0);
    let done = 0;
    model.onSystemLoaded = (s) => {
      if (token !== this.loadToken) return;
      if (s.entry.visible) done += s.entry.gzipBytes;
      if (done >= total * 0.5) this.el.loading.style.display = 'none';
      this.renderLayers();
    };
    this.renderLayers();
    if (st.sel && model.partIndex.has(st.sel)) this.select([model.partIndex.get(st.sel)!], true);
    await model.loadVisible();
    if (token !== this.loadToken) return;
    this.el.loading.style.display = 'none';
    setTimeout(checkGraphics, 1000);   // after a few frames have been drawn
    this.writeHash();
  }

  private setProgress(f: number) {
    (this.el.loading.querySelector('.bar > div') as HTMLElement).style.width = `${Math.round(f * 100)}%`;
  }

  private updateStats() {
    if (!this.model) return;
    const tri = this.model.loadedTriangles();
    this.el.stats.textContent = t('{tri}M triangles · {ms} ms CPU/frame · renders only on change', { tri: num(tri / 1e6, 2), ms: num(this.viewer.stats.lastFrameMs, 1) });
  }

  // ---------------------------------------------------------------------------------------------
  // ---------------------------------------------------------------------------------------------
  // Pose panel: joint picker, one slider per degree of freedom, mirror, whole-body presets
  private poseJoint = 'shoulder';
  private poseMirror = true;
  private poseStop = true;
  private conflictEl = h('div.conflict');

  /** Bone names for the conflict warning. */
  private segLabel(name: string) {
    const [kind, side] = name.split('.');
    const n: Record<string, string> = {
      trunk: 'spine, ribs or pelvis',
      clavicle: 'clavicle',
      girdle: 'scapula',
      humerus: 'humerus',
      forearm: 'radius / ulna',
      hand: 'hand bones',
      femur: 'femur',
      leg: 'tibia / fibula',
      foot: 'foot bones',
    };
    const bone = n[kind] ?? kind;
    if (kind === 'trunk' || !side) return t(bone);
    return t(side === 'L' ? 'left {bone}' : 'right {bone}', { bone: t(bone) });
  }

  private showConflicts() {
    const m = this.model!;
    const segs = m.manifest.rig?.segments ?? [];
    const seen = new Set<string>();
    const items: string[] = [];
    for (const c of m.conflicts) {
      const k = [c.a, c.b].sort().join(',');
      if (seen.has(k)) continue;
      seen.add(k);
      items.push(`${this.segLabel(segs[c.a].name)} ↔ ${this.segLabel(segs[c.b].name)} (${Math.round(c.depth * 1000)} mm)`);
    }
    this.conflictEl.textContent = items.length ? t('⚠ Bones collide: {list}', { list: items.slice(0, 3).join(', ') }) : '';
    this.conflictEl.style.display = items.length ? '' : 'none';
  }

  /**
   * With "Stop at bone contact": the furthest point on the way from `from` to `to` that does not
   * push any pair of bones deeper into each other than they already are (bisection).
   */
  private limitPose(from: Pose, to: Pose): Pose {
    const m = this.model!;
    if (!this.poseStop || !m.collider) return to;
    const base = new Map<string, number>();
    for (const c of m.conflictsOf(from)) base.set(`${c.a},${c.b}`, c.depth);
    const keys = new Set([...Object.keys(from), ...Object.keys(to)]);
    const at = (t: number) => {
      const p: Pose = {};
      for (const k of keys) p[k] = (from[k] ?? 0) + ((to[k] ?? 0) - (from[k] ?? 0)) * t;
      return p;
    };
    const bad = (p: Pose) => m.conflictsOf(p).some((c) => c.depth > (base.get(`${c.a},${c.b}`) ?? 0) + 0.0005);
    if (!bad(to)) return to;
    let lo = 0,
      hi = 1;
    for (let i = 0; i < 12; i++) {
      const mid = (lo + hi) / 2;
      if (bad(at(mid))) hi = mid;
      else lo = mid;
    }
    const p = at(lo);
    for (const k of keys) p[k] = Math.round(p[k] * 10) / 10;
    return p;
  }

  private buildPosePanel(initial: Pose) {
    const m = this.model!;
    const box = this.el.posePanel;
    box.replaceChildren();
    const rig = m.manifest.rig;
    if (!rig) {
      box.style.display = 'none';
      return;
    }
    box.style.display = '';
    m.setPose(initial);
    this.showConflicts();
    const kinds = [...new Set(rig.joints.map((j) => j.id.split('.')[0]))];
    const label = (k: string) => t(k[0].toUpperCase() + k.slice(1));
    const sel = h('select', { title: t('Joint') }, ...kinds.map((k) => h('option', { value: k }, label(k)))) as HTMLSelectElement;
    sel.value = kinds.includes(this.poseJoint) ? this.poseJoint : kinds[0];
    const mirror = h('label.chk', { title: t('Move left and right together') }, h('input', { type: 'checkbox', checked: this.poseMirror }), t('Both sides')) as HTMLElement;
    const stop = h(
      'label.chk',
      { title: t('Stop a movement where bones would run into each other (a warning is shown either way)') },
      h('input', { type: 'checkbox', checked: this.poseStop, onchange: (e: Event) => (this.poseStop = (e.target as HTMLInputElement).checked) }),
      t('Stop at bone contact'),
    ) as HTMLElement;
    if (!m.collider) stop.style.display = 'none';
    const sliders = h('div.dofs');
    const presets = h('div.presets');
    for (const [name, p] of POSE_PRESETS) presets.append(h('button', { onclick: () => this.animatePose(expandPose(p)), 'data-name': name }, t(name)));
    const render = () => {
      this.poseJoint = sel.value;
      sliders.replaceChildren();
      const mid = rig.joints.find((x) => x.id === sel.value);
      mirror.style.display = mid ? 'none' : '';
      const sides = mid ? [''] : this.poseMirror ? ['L'] : ['L', 'R'];
      for (const side of sides) {
        const j = mid ?? rig.joints.find((x) => x.id === `${sel.value}.${side}`);
        if (!j) continue;
        if (!this.poseMirror && !mid) sliders.append(h('div.side', {}, side === 'L' ? t('Left') : t('Right')));
        for (const d of j.dofs) {
          const key = `${j.id}/${d.id}`;
          const val = h('span.val');
          const inp = h('input', { type: 'range', min: d.min, max: d.max, step: 1, value: m.pose[key] ?? 0 }) as HTMLInputElement;
          const show = () => (val.textContent = `${Math.round(Number(inp.value))}°`);
          show();
          inp.addEventListener('input', () => {
            const v = Number(inp.value);
            let next = { ...m.pose, [key]: v };
            if (this.poseMirror && !mid) next[key.replace('.L/', '.R/')] = v;
            next = this.limitPose(m.pose, next);
            if (next[key] !== v) inp.value = String(next[key]);
            m.setPose(next);
            this.showConflicts();
            show();
            this.updateBodySummary();
            this.viewer.requestRender();
          });
          inp.addEventListener('change', () => this.writeHash());
          inp.addEventListener('dblclick', () => {
            inp.value = '0';
            inp.dispatchEvent(new Event('input'));
            this.writeHash();
          });
          sliders.append(h('div.dof', { title: t('{dof} (double-click: 0°)', { dof: tn(d.label) }) }, h('span.lbl', {}, tn(d.label)), h('div.dof-row', {}, inp, val)));
        }
      }
    };
    sel.addEventListener('change', render);
    (mirror.querySelector('input') as HTMLInputElement).addEventListener('change', (e) => {
      this.poseMirror = (e.target as HTMLInputElement).checked;
      render();
    });
    this.renderPoseSliders = render;
    const adjust = h(
      'details.adjust',
      { open: this.adjustOpen, ontoggle: () => localStorage.setItem('oa3d.adjust', (this.adjustOpen = adjust.open) ? '1' : '0') },
      h('summary', {}, t('Move one joint')),
      h('div.row', {}, sel, mirror),
      sliders,
      h('div.row.opts', {}, stop),
    ) as HTMLDetailsElement;
    box.append(h('div.sec-t', {}, h('span', {}, t('Pose')), h('button.link', { onclick: () => this.animatePose({}), title: t('Back to the anatomical position') }, t('Reset'))), presets, this.conflictEl, adjust);
    this.posePresets = presets;
    render();
    this.updateBodySummary();
  }

  private posePresets: HTMLElement | null = null;
  /** name of the preset the current pose matches, if any */
  private poseName(): string | null {
    const cur = this.model?.pose ?? {};
    for (const [name, p] of POSE_PRESETS) {
      const e = expandPose(p);
      const keys = new Set([...Object.keys(cur), ...Object.keys(e)]);
      if ([...keys].every((k) => Math.abs((cur[k] ?? 0) - (e[k] ?? 0)) < 0.6)) return name;
    }
    return null;
  }
  private updateBodySummary() {
    const name = this.model?.manifest.rig ? this.poseName() : null;
    for (const b of this.posePresets?.querySelectorAll('button') ?? []) b.classList.toggle('active', (b as HTMLElement).dataset.name === name);
    const pose = this.model?.manifest.rig ? ` · ${name ? t(name) : t('custom pose')}` : '';
    this.el.bodySum.textContent = t('Muscles {pct}', { pct: musclePct(this.muscularity) }) + pose;
  }
  private setBodyOpen(open: boolean) {
    this.bodyOpen = open;
    localStorage.setItem('oa3d.body', open ? '1' : '0');
    this.el.musclePanel.classList.toggle('collapsed', !open);
    this.el.musclePanel.querySelector('.panel-head')?.setAttribute('aria-expanded', String(open));
  }

  private renderPoseSliders = () => {};

  private poseAnim = 0;
  private playTimer = 0;
  private playBefore: Pose | null = null;
  /** stop a running pose animation (an explicit pose wins) */
  private cancelPoseAnim() {
    this.poseAnim++;
    clearTimeout(this.playTimer);
  }
  private animatePose(target: Pose) {
    const m = this.model!;
    const tok = ++this.poseAnim;
    const from = { ...m.pose };
    target = this.limitPose(from, target);
    const keys = new Set([...Object.keys(from), ...Object.keys(target)]);
    const t0 = performance.now(),
      dur = 700;
    const step = () => {
      if (tok !== this.poseAnim || m !== this.model) return;
      const k = Math.min(1, (performance.now() - t0) / dur);
      const e = k * k * (3 - 2 * k);
      const p: Pose = {};
      for (const key of keys) p[key] = (from[key] ?? 0) + ((target[key] ?? 0) - (from[key] ?? 0)) * e;
      m.setPose(p);
      this.showConflicts();
      this.viewer.requestRender();
      if (k < 1) requestAnimationFrame(step);
      else {
        this.renderPoseSliders();
        this.updateBodySummary();
        this.writeHash();
      }
    };
    step();
  }

  private setMuscularity(v: number, animate = false) {
    if (!this.model) return;
    const u = this.model.shared.uMuscle;
    const apply = (x: number) => {
      u.value = x;
      this.muscularity = x;
      this.el.muscleSlider.value = String(x);
      this.el.muscleVal.textContent = musclePct(x);
      this.updateBodySummary();
      this.viewer.requestRender();
    };
    if (!animate) {
      apply(v);
      this.writeHash();
      return;
    }
    const from = u.value,
      t0 = performance.now(),
      dur = 600;
    const step = () => {
      const k = Math.min(1, (performance.now() - t0) / dur);
      apply(from + (v - from) * (1 - Math.pow(1 - k, 3)));
      if (k < 1) requestAnimationFrame(step);
      else this.writeHash();
    };
    step();
  }

  // ---------------------------------------------------------------------------------------------
  // Layers panel

  private groupsOf(sys: string) {
    const m = this.model!;
    const [a, b] = m.systems.get(sys)!.entry.parts;
    const groups = new Map<string, number[]>();
    for (let i = a; i < b; i++) {
      const g = m.parts[i].group;
      let arr = groups.get(g);
      if (!arr) groups.set(g, (arr = []));
      arr.push(i);
    }
    return [...groups.entries()].sort((x, y) => tn(x[0]).localeCompare(tn(y[0]), LANG));
  }

  private renderLayers() {
    const m = this.model;
    if (!m) return;
    const L = this.el.layers;
    const scroll = L.scrollTop;
    L.replaceChildren(
      h(
        'h4',
        {},
        t('Layers'),
        h(
          'span.hbtns',
          {},
          h('button', { onclick: () => (this.pushUndo(), m.hideAll(), this.renderLayers()), title: t('Hide every structure (Shift+A)') }, t('Hide all')),
          h('button', { onclick: () => this.reset(), title: t('Show the default layers (Shift+H)') }, t('Show all')),
        ),
      ),
      this.globalDepthSlider(),
    );
    for (const s of m.manifest.systems) {
      const rt = m.systems.get(s.id)!;
      const mode = m.systemMode(s.id);
      const open = this.openSystems.has(s.id);
      const n = s.parts[1] - s.parts[0];
      const status = rt.state === 'loading' ? ' ⏳' : rt.state === 'error' ? ' ⚠' : '';
      const row = h(
        'div.sys',
        { class: open ? 'open' : '', onclick: () => this.toggleOpen(s.id) },
        h('span.caret', {}, '▶'),
        h('span.sw', { style: { background: s.color } }),
        h('span.lbl', {}, tn(s.label), h('span.st', {}, status)),
        h('span.cnt', {}, n),
        h('button.tog.ghost', { class: mode === 'ghost' ? 'on' : '', title: mode === 'ghost' ? t('Make this layer solid again') : t('See-through: ghost this layer'), 'aria-label': t('Ghost {layer}', { layer: tn(s.label) }), 'aria-pressed': String(mode === 'ghost'), onclick: (e: Event) => (e.stopPropagation(), this.toggleSystem(s.id, 'ghost')) }, icon('ghost', 18)),
        h('button.tog.eye', { class: mode === 'hidden' ? '' : 'on', title: mode === 'hidden' ? t('Show this layer') : t('Hide this layer'), 'aria-label': t('Show or hide {name}', { name: tn(s.label) }), 'aria-pressed': String(mode !== 'hidden'), onclick: (e: Event) => (e.stopPropagation(), this.toggleSystem(s.id, 'eye')) }, icon(mode === 'hidden' ? 'eyeOff' : mode === 'mixed' ? 'eyeHalf' : 'eye', 18)),
      );
      L.append(row);
      if (n > 3) L.append(this.depthSlider(s.id));
      if (open) L.append(this.renderGroups(s.id));
    }
    L.scrollTop = scroll;
  }

  /** Layers the global depth slider drives: those showing something, else the default ones. */
  private depthTargets(): string[] {
    const m = this.model!;
    const sys = m.manifest.systems;
    const on = sys.filter((s) => m.systemMode(s.id) !== 'hidden').map((s) => s.id);
    return on.length ? on : sys.filter((s) => s.visible).map((s) => s.id);
  }

  /** One deep-to-superficial slider for all the layers in view, ranked together by depth under
   * the skin: drag it down to dissect the whole body from the surface inwards. */
  private globalDepthSlider() {
    const m = this.model!;
    let targets = this.depthTargets();
    const input = h('input', {
      type: 'range',
      min: '0',
      max: '1000',
      step: '1',
      value: String(Math.round(m.depthLevelOf(targets) * 1000)),
      title: t('All layers in view at once: build the body up from the deepest structures to the surface'),
      'aria-label': t('Depth of all layers'),
    }) as HTMLInputElement;
    const start = () => {
      this.pushUndo();
      targets = this.depthTargets();
    };
    input.addEventListener('pointerdown', start);
    input.addEventListener('keydown', start);
    input.addEventListener('input', () => m.setDepthLevelOf(targets, Number(input.value) / 1000));
    input.addEventListener('change', () => this.renderLayers());
    return h('div.depth.all', {}, h('span.all-lbl', {}, t('All layers')), h('span', {}, t('deep')), input, h('span', {}, t('surface')));
  }

  /** Deep-to-superficial slider: 0 = nothing, 1 = the whole layer, adding structures from the deepest. */
  private depthSlider(sys: string) {
    const m = this.model!;
    const input = h('input', {
      type: 'range',
      min: '0',
      max: '1000',
      step: '1',
      value: String(Math.round(m.depthLevel(sys) * 1000)),
      title: t('Build the layer up from the deepest structures to the most superficial'),
      'aria-label': t('Layer depth'),
    }) as HTMLInputElement;
    input.addEventListener('pointerdown', () => this.pushUndo());
    input.addEventListener('keydown', () => this.pushUndo());
    input.addEventListener('input', () => m.setDepthLevel(sys, Number(input.value) / 1000));
    input.addEventListener('change', () => this.renderLayers());
    return h('div.depth', {}, h('span', { title: t('deep') }, t('deep')), input, h('span', { title: t('superficial') }, t('surface')));
  }

  private renderGroups(sys: string) {
    const m = this.model!;
    const wrap = h('div.groups');
    const groups = this.groupsOf(sys);
    const list = h('div');
    const filter = h('input', { type: 'search', placeholder: t('Filter {n} structures…', { n: groups.length }) }) as HTMLInputElement;
    const draw = () => {
      const q = fold(filter.value.trim());
      const frag = document.createDocumentFragment();
      for (const [name, ids] of groups) {
        if (q && !fold(name).includes(q) && !fold(tn(name)).includes(q)) continue;
        const visible = ids.some((i) => m.alpha[i] > 0);
        const sel = ids.some((i) => m.selected.has(i));
        frag.append(
          h(
            'div.grp',
            {
              class: `${visible ? '' : 'off'} ${sel ? 'sel' : ''}`,
              title: ids.length > 1 ? t('{name} ({n} parts)', { name: tn(name), n: ids.length }) : tn(m.parts[ids[0]].name),
              onclick: (e: MouseEvent) => this.select(ids, false, e.ctrlKey || e.metaKey || e.shiftKey),
              ondblclick: () => this.viewer.focus(ids),
            },
            h('span.sw', { style: { background: m.parts[ids[0]].color } }),
            h('span.lbl', {}, tn(name), ids.length > 1 ? h('span.cnt', {}, ` ×${ids.length}`) : null),
            h('button.tog.eye', { class: visible ? 'on' : '', title: visible ? t('Hide') : t('Show'), 'aria-label': t('Show or hide {name}', { name: tn(name) }), onclick: (e: Event) => (e.stopPropagation(), this.pushUndo(), m.setAlpha(ids, visible ? 0 : OPAQUE), this.renderLayers()) }, icon(visible ? 'eye' : 'eyeOff', 16)),
          ),
        );
      }
      list.replaceChildren(frag);
    };
    filter.addEventListener('input', draw);
    if (groups.length > 12) wrap.append(h('div.filter', {}, filter));
    wrap.append(list);
    draw();
    return wrap;
  }

  private toggleOpen(id: string) {
    if (this.openSystems.has(id)) this.openSystems.delete(id);
    else this.openSystems.add(id);
    this.renderLayers();
  }

  private toggleSystem(id: string, what: 'eye' | 'ghost') {
    const m = this.model!;
    this.pushUndo();
    const mode = m.systemMode(id);
    if (what === 'eye') m.setSystemAlpha(id, mode === 'hidden' ? OPAQUE : 0);
    else m.setSystemAlpha(id, mode === 'ghost' ? OPAQUE : m.ghostAlpha);
    this.renderLayers();
  }

  // ---------------------------------------------------------------------------------------------
  // Selection & info

  private boneShow: ReturnType<AnatomyModel['snapshot']> | null = null;
  private endBoneShow() {
    const m = this.model;
    if (!this.boneShow || !m) return;
    m.restore(this.boneShow);
    m.clearTint();
    this.boneShow = null;
    this.renderLayers();
    this.viewer.requestRender();
  }

  private toggleQuiz() {
    if (this.clinic.active) this.clinic.exit();
    this.quiz.toggle();
  }

  private toggleClinic() {
    if (this.quiz.active) this.quiz.exit();
    this.clinic.toggle();
  }

  private select(ids: number[], focus = false, additive = false) {
    const m = this.model!;
    this.endBoneShow();
    let next: Set<number>;
    if (additive) {
      next = new Set(m.selected);
      const allIn = ids.every((i) => next.has(i));
      for (const i of ids) allIn ? next.delete(i) : next.add(i);
    } else next = new Set(ids);
    m.setSelection(next);
    this.viewer.animateFor(1500);
    if (focus && next.size) this.viewer.focus(next);
    this.renderInfo();
    this.renderLayers();
    this.writeHash();
  }

  private renderInfo() {
    const m = this.model!;
    const box = this.el.info;
    const ids = [...m.selected];
    if (!ids.length || this.quiz.hidesNames || this.clinic.hidesNames) {
      box.style.display = 'none';
      return;
    }
    box.style.display = '';
    const p = m.parts[ids[0]];
    const sys = m.manifest.systems.find((s) => s.id === p.sys)!;
    const actions = h(
      'div.actions',
      {},
      h('button', { onclick: () => this.hideSelected() }, t('Hide'), h('kbd', {}, 'H')),
      h('button', { onclick: () => this.isolateSelected() }, t('Isolate'), h('kbd', {}, 'I')),
      h('button', { onclick: () => this.ghostOthers() }, t('X-ray others'), h('kbd', {}, 'G')),
      h('button', { onclick: () => this.viewer.focus(m.selected) }, t('Focus'), h('kbd', {}, 'F')),
    );
    const close = h('button.tog.close', { onclick: () => this.select([]), title: t('Close (Esc)'), 'aria-label': t('Close') }, icon('close', 18));
    if (ids.length > 1) {
      const same = ids.every((i) => m.parts[i].group === p.group);
      box.replaceChildren(
        close,
        h('h3', {}, same ? tn(p.group) : t('{n} structures', { n: ids.length })),
        h('div.multi', {}, same ? t('{n} parts', { n: ids.length }) : ids.slice(0, 8).map((i) => tn(m.parts[i].name)).join(', ') + (ids.length > 8 ? '…' : '')),
        actions,
      );
      if (!same) return;
    } else {
      const pair = this.groupsOf(p.sys).find(([g]) => g === p.group)?.[1] ?? [];
      if (pair.length > 1) actions.append(h('button', { onclick: () => this.select(pair) }, t('Select all {n}', { n: pair.length })));
      const chips = h(
        'div.meta',
        {},
        h('span.chip', {}, h('i', { style: { background: sys.color } }), tn(sys.label)),
        p.zone ? h('span.chip', { title: t(p.region?.replace(/-/g, ' ') ?? '') }, t(ZONE_LABEL[p.zone as Zone])) : p.region ? h('span.chip', {}, t(p.region.replace(/-/g, ' ')).replace(/^./, (c) => c.toUpperCase())) : null,
        p.side ? h('span.chip', {}, t(p.side)) : null,
        p.fma ? h('span.chip', { title: t('Foundational Model of Anatomy ID') }, p.fma) : null,
      );
      box.replaceChildren(close, h('h3', {}, tn(p.name)), h('div.latin'), chips, actions);
    }
    const mf = m.manifest.kind === 'human' && p.sys === 'muscular' ? MUSCLE_OF.get(p.group.toLowerCase()) : undefined;
    if (mf) box.append(this.muscleFacts(mf, ids));
    const desc = h('div', {}, h('p', { style: { color: 'var(--muted)' } }, '…'));
    box.append(desc);
    const src = p.src !== undefined ? m.manifest.sources[p.src] : m.manifest.kind === 'human' ? m.manifest.sources[0] : null;
    if (src) box.append(h('div.src', {}, t('Model: '), src.url ? h('a', { href: src.url, target: '_blank', rel: 'noopener' }, src.name) : src.name, src.license ? ` · ${src.license}` : ''));
    const token = ids.join(',');
    m.getInfo().then(async (info) => {
      if ([...m.selected].join(',') !== token) return;
      const inf = info[p.id] ?? {};
      const latin = box.querySelector('.latin');
      if (latin) latin.textContent = inf.latin ?? '';
      if (inf.summary) {
        desc.replaceChildren(h('p', {}, inf.summary), inf.keyPoints?.length ? h('ul', {}, inf.keyPoints.map((k) => h('li', { innerHTML: mdInline(k) }))) : '');
        return;
      }
      const w = await wikiSummary(ids.length > 1 ? p.group : p.name);
      if ([...m.selected].join(',') !== token) return;
      if (!w) {
        desc.replaceChildren(inf.concepts?.length ? h('p.src', {}, t('Part of: ') + inf.concepts.map(tn).join(', ')) : '');
        return;
      }
      desc.replaceChildren(
        h('p', {}, w.extract),
        h('div.src', {}, t('From '), h('a', { href: w.url, target: '_blank', rel: 'noopener' }, `Wikipedia: ${w.title}`), w.lang !== LANG ? t(' (in English)') : '', ' · CC BY-SA 4.0'),
        inf.concepts?.length ? h('p.src', { style: { marginTop: '6px' } }, t('Part of: ') + inf.concepts.map(tn).join(', ')) : '',
      );
    });
  }

  // ---------------------------------------------------------------------------------------------
  // Actions

  private pushUndo() {
    if (!this.model) return;
    this.undoStack.push(this.model.snapshot());
    if (this.undoStack.length > 100) this.undoStack.shift();
  }
  private undo() {
    const s = this.undoStack.pop();
    if (s && this.model) {
      this.model.restore(s);
      this.renderLayers();
    }
  }
  private hideSelected() {
    const m = this.model!;
    if (!m.selected.size) return;
    this.pushUndo();
    m.setAlpha(m.selected, 0);
    m.setSelection([]);
    this.renderInfo();
    this.renderLayers();
  }
  private isolateSelected() {
    const m = this.model!;
    if (!m.selected.size) return;
    this.pushUndo();
    m.isolate(m.selected);
    this.viewer.focus(m.selected);
    this.renderLayers();
  }
  private ghostOthers() {
    const m = this.model!;
    if (!m.selected.size) return;
    this.pushUndo();
    m.ghostOthers(m.selected);
    this.renderLayers();
  }
  private xray() {
    const m = this.model!;
    this.pushUndo();
    const anyOpaque = m.alpha.some((a) => a === OPAQUE);
    for (let i = 0; i < m.alpha.length; i++) {
      if (anyOpaque && m.alpha[i] === OPAQUE && !m.selected.has(i)) m.alpha[i] = m.ghostAlpha;
      else if (!anyOpaque && m.alpha[i] > 0) m.alpha[i] = OPAQUE;
    }
    m.flush();
    this.renderLayers();
  }
  private reset() {
    const m = this.model!;
    this.pushUndo();
    const defaults = new Map(m.manifest.systems.map((s) => [s.id, s.visible]));
    m.parts.forEach((p, i) => (m.alpha[i] = defaults.get(p.sys) ? m.defaultAlpha(i) : 0));
    m.flush();
    this.el.explode.value = '0';
    m.shared.uExplode.value = 0;
    this.el.clipAxis.value = '';
    this.el.clipPos.disabled = true;
    this.el.clipBox.classList.remove('on');
    this.viewer.setClip(null, 0, false);
    this.renderLayers();
  }
  private screenshot() {
    const url = this.viewer.screenshot();
    const a = h('a', { href: url, download: `anatomy-${this.model?.manifest.id ?? 'view'}.png` });
    a.click();
  }

  // ---------------------------------------------------------------------------------------------
  // Search

  private runSearch(q: string) {
    const m = this.model;
    const box = this.el.results;
    q = fold(q.trim());
    if (!m || q.length < 2) {
      box.style.display = 'none';
      return;
    }
    const words = q.split(/\s+/);
    const hits: { p: PartEntry; i: number; score: number }[] = [];
    m.parts.forEach((p, i) => {
      const n = fold(tn(p.name));
      const en = LANG === 'en' ? n : fold(p.name);   // English names are found too
      const old = LANG === 'en' ? '' : fold(namesFr(p.name).slice(1).join(' | '));   // and the older French ones (omoplate, rotule…)
      const has = (x: string) => words.every((w) => x.includes(w) || p.id.toLowerCase() === w || p.fma?.toLowerCase() === w);
      if (!has(n) && !has(en) && !has(old)) return;
      hits.push({ p, i, score: (n.startsWith(q) ? 0 : en.startsWith(q) ? 2 : has(n) ? 10 : 12) + n.length / 100 });
    });
    // collapse left/right into groups
    const groups = new Map<string, { ids: number[]; score: number; p: PartEntry }>();
    for (const x of hits.sort((a, b) => a.score - b.score)) {
      const key = x.p.sys + '|' + x.p.group;
      const g = groups.get(key);
      if (g) g.ids.push(x.i);
      else groups.set(key, { ids: [x.i], score: x.score, p: x.p });
    }
    const list = [...groups.values()].slice(0, 60);
    const sysLabel = new Map(m.manifest.systems.map((s) => [s.id, tn(s.label)]));
    box.replaceChildren(
      ...(list.length
        ? list.map((g) =>
            h(
              'div',
              { onclick: () => this.pickResult(g.ids) },
              h('span.sw', { style: { background: g.p.color, width: '9px', height: '9px', borderRadius: '2px', flex: 'none', display: 'inline-block' } }),
              g.ids.length > 1 ? `${tn(g.p.group)} (×${g.ids.length})` : tn(g.p.name),
              h('small', {}, sysLabel.get(g.p.sys) ?? ''),
            ),
          )
        : [h('div', { style: { color: 'var(--muted)', cursor: 'default' } }, t('No match'))]),
    );
    box.style.display = '';
  }

  private pickResult(ids: number[]) {
    const m = this.model!;
    // make sure the structures are visible
    if (ids.some((i) => m.alpha[i] === 0)) {
      this.pushUndo();
      m.setAlpha(ids, OPAQUE);
    }
    this.el.results.style.display = 'none';
    this.el.search.blur();
    document.body.classList.remove('side-open');
    this.select(ids, true);
  }

  // ---------------------------------------------------------------------------------------------
  // Events

  private bindEvents() {
    const canvas = this.viewer.renderer.domElement;
    let down: { x: number; y: number; t: number } | null = null;
    canvas.addEventListener('pointerdown', (e) => {
      down = { x: e.clientX, y: e.clientY, t: performance.now() };
      this.el.results.style.display = 'none';
    });
    canvas.addEventListener('pointerup', (e) => {
      if (!down || !this.model) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      const quick = performance.now() - down.t < 500;
      down = null;
      if (moved > 5 || !quick || e.button !== 0) return;
      const id = this.viewer.pick(e.clientX, e.clientY);
      if (!(this.peel || e.altKey) && (this.quiz.onPick(id) || this.clinic.onPick(id))) return;
      if ((this.peel || e.altKey) && id >= 0) {
        this.pushUndo();
        this.model.setAlpha([id], 0);
        this.model.selected.delete(id);
        this.renderLayers();
        this.setHover(-1);
        return;
      }
      // touch: a second tap on the same spot focuses it (or, on the background, the front view)
      if (e.pointerType !== 'mouse' && !this.quiz.active) {
        const now = performance.now();
        const lt = this.lastTap;
        if (lt && now - lt.t < 350 && Math.hypot(e.clientX - lt.x, e.clientY - lt.y) < 30) {
          this.lastTap = null;
          this.tapFocusAt = now;
          if (id >= 0) this.viewer.focus([id]);
          else this.viewer.setView('front');
          return;
        }
        this.lastTap = { t: now, x: e.clientX, y: e.clientY };
      }
      if (id < 0) {
        if (!(e.ctrlKey || e.metaKey || e.shiftKey)) this.select([]);
        return;
      }
      this.select([id], false, e.ctrlKey || e.metaKey || e.shiftKey);
    });
    canvas.addEventListener('dblclick', (e) => {
      if (performance.now() - this.tapFocusAt < 600) return;   // already handled as a double tap
      const id = this.viewer.pick(e.clientX, e.clientY);
      if (id >= 0) this.viewer.focus([id]);
      else if (this.model) this.viewer.setView('front');
    });
    canvas.addEventListener('pointermove', (e) => {
      this.lastPointer = { x: e.clientX, y: e.clientY };
      if (e.buttons || e.pointerType === 'touch') {
        if (this.hover >= 0) this.setHover(-1);
        return;
      }
      if (!this.hoverPending) {
        this.hoverPending = true;
        setTimeout(() => {
          this.hoverPending = false;
          this.setHover(this.viewer.pick(this.lastPointer.x, this.lastPointer.y));
        }, 60);
      }
    });
    canvas.addEventListener('pointerleave', () => this.setHover(-1));

    this.el.search.addEventListener('input', () => this.runSearch(this.el.search.value));
    this.el.search.addEventListener('focus', () => this.runSearch(this.el.search.value));
    this.el.search.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') (this.el.results.querySelector('div') as HTMLElement | null)?.click();
      if (e.key === 'Escape') {
        this.el.search.value = '';
        this.runSearch('');
        this.el.search.blur();
      }
    });
    this.el.explode.addEventListener('input', () => {
      if (!this.model) return;
      this.model.shared.uExplode.value = Number(this.el.explode.value);
      this.viewer.requestRender();
    });
    let flip = false;
    const clip = () => {
      const ax = (this.el.clipAxis.value || null) as 'x' | 'y' | 'z' | null;
      this.el.clipPos.disabled = !ax;
      this.el.clipBox.classList.toggle('on', !!ax);
      this.viewer.setClip(ax, Number(this.el.clipPos.value), flip);
    };
    this.el.clipAxis.addEventListener('change', clip);
    this.el.clipPos.addEventListener('input', clip);
    this.el.clipFlip.addEventListener('click', () => ((flip = !flip), clip()));
    this.el.peelBtn.addEventListener('click', () => {
      this.peel = !this.peel;
      this.el.peelBtn.classList.toggle('on', this.peel);
    });
    window.addEventListener('keydown', (e) => {
      const t = e.target as HTMLElement;
      if (t.tagName === 'INPUT' && (t as HTMLInputElement).type !== 'range') return;
      if (t.tagName === 'SELECT') return;
      const k = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && k === 'z') return e.preventDefault(), this.undo();
      if (e.ctrlKey || e.metaKey) return;
      if (k === '/') return e.preventDefault(), this.el.search.focus();
      if (k === 'q') return this.toggleQuiz();
      if (!this.model) return;
      if (k === 'h' && e.shiftKey) return this.reset();
      if (k === 'a' && e.shiftKey) return this.pushUndo(), this.model.hideAll(), this.renderLayers();
      if (k === 'h' || k === 'delete' || k === 'backspace') return this.hideSelected();
      if (k === 'i') return this.isolateSelected();
      if (k === 'g') return this.ghostOthers();
      if (k === 'x') return this.xray();
      if (k === 'f') return this.model.selected.size ? this.viewer.focus(this.model.selected) : this.viewer.setView('front');
      if (k === 'p') return this.el.peelBtn.click();
      if (k === 'escape') return this.select([]);
      const views: Record<string, ViewName> = { '1': 'front', '2': 'back', '3': 'left', '4': 'right', '5': 'top', '6': 'bottom' };
      if (views[k]) return this.viewer.setView(views[k]);
      if (k === '?') return this.showHelp();
    });
    window.addEventListener('hashchange', () => {
      const st = readHash();
      if (st.model && st.model !== this.model?.manifest.id) this.loadModel(st.model, st);
    });
  }

  private setHover(id: number) {
    if (!this.model || id === this.hover) return;
    this.hover = id;
    this.model.shared.uHover.value = id;
    this.viewer.requestRender();
    const tt = this.el.tooltip;
    if (id < 0) {
      tt.style.display = 'none';
      return;
    }
    const rect = this.el.stage.getBoundingClientRect();
    if (this.quiz.hidesNames || this.clinic.hidesNames) {
      tt.style.display = 'none';
      return;
    }
    tt.textContent = tn(this.model.parts[id].name);
    tt.style.left = `${this.lastPointer.x - rect.left}px`;
    tt.style.top = `${this.lastPointer.y - rect.top}px`;
    tt.style.display = 'block';
  }

  private writeHash() {
    const m = this.model;
    if (!m) return;
    const p = new URLSearchParams();
    p.set('model', m.manifest.id);
    if (m.manifest.muscularity && Math.abs(this.muscularity) > 0.005) p.set('m', this.muscularity.toFixed(2));
    if (m.selected.size === 1) p.set('sel', m.parts[[...m.selected][0]].id);
    const pose = Object.entries(m.pose).filter(([, v]) => Math.abs(v) >= 0.5);
    if (pose.length) p.set('pose', pose.map(([k, v]) => `${k}:${Math.round(v)}`).join(','));
    history.replaceState(null, '', '#' + p.toString());
  }

  private showHelp() {
    const m = this.model;
    const keys: [string, string][] = [
      ['Tap · double-tap', 'Touch screens: select · focus (double-tap the background: front view)'],
      ['1 finger · 2 fingers', 'Touch screens: rotate · pinch to zoom, drag to pan'],
      ['Click', 'Select a structure (Ctrl/Shift+click: add to selection)'],
      ['Double-click', 'Focus on a structure'],
      ['Alt+click / Peel', 'Hide the structure under the cursor (peel layers away)'],
      ['Drag · Right-drag · Wheel', 'Rotate · Pan · Zoom (to cursor)'],
      ['H / Delete', 'Hide selection'],
      ['Shift+H', 'Show everything (reset layers)'],
      ['Shift+A', 'Hide everything (then build up with the "All layers" depth slider or the layer toggles)'],
      ['I', 'Isolate selection'],
      ['G', 'X-ray everything except the selection'],
      ['X', 'X-ray toggle for all visible structures'],
      ['F', 'Focus selection'],
      ['Ctrl+Z', 'Undo visibility change'],
      ['1–6', 'Front, back, left, right, top, bottom views'],
      ['/', 'Search'],
      ['Esc', 'Clear selection'],
      ['Q', 'Anatomy quiz: name it, multiple choice, find it, groups, bone landmarks, attachments, actions, innervation'],
      ['Enter · 1–4', 'Quiz: check / next · pick a choice'],
    ];
    this.el.help.replaceChildren(
      h(
        'div.card',
        {},
        h('h2', {}, 'OpenAnatomy3D'),
        h('p', {}, t('A fast anatomy explorer. Show, hide or ghost (see-through) whole layers in the Layers list, click structures to read about them, peel them away to look underneath. On human models, the Body & pose card makes the muscles leaner or bigger and poses the skeleton; a selected muscle shows its origin, insertion, actions (▶ plays them on the model) and nerve. The Quiz button turns it all into games.')),
        h('table', {}, keys.map(([k, v]) => h('tr', {}, h('td', {}, t(k)), h('td', {}, t(v))))),
        h('h2', {}, t('Credits & licences')),
        m ? h('ul', {}, m.manifest.sources.map((s) => h('li', {}, s.url ? h('a', { href: s.url, target: '_blank', rel: 'noopener' }, s.name) : s.name, s.license ? ` · ${s.license}` : ''))) : null,
        h('p', { style: { color: 'var(--muted)' } }, t('The bodybuilder morph is procedural (an artistic approximation, not scanned anatomy). Descriptions of human structures come from Wikipedia (CC BY-SA); muscle attachments, actions and innervation follow standard anatomy textbooks. Educational use only, not for diagnosis.')),
        LANG === 'fr' ? h('p', { style: { color: 'var(--muted)' } }, t('French names: current international nomenclature (Terminologia Anatomica); the quiz also accepts the traditional French names and the English ones.')) : null,
        h('button.icon-btn', { onclick: () => this.el.help.classList.remove('show') }, t('Close')),
      ),
    );
    this.el.help.classList.add('show');
    this.el.help.onclick = (e) => {
      if (e.target === this.el.help) this.el.help.classList.remove('show');
    };
  }
}

/** **bold** and *italic* only (texts come from our own build) */
function mdInline(s: string) {
  const esc = s.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]!);
  return esc.replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/\*(.+?)\*/g, '<i>$1</i>');
}


/** lower case, accents off: "Fémur" is found by "femur" */
/** a number for display: decimal comma in French */
function num(x: number, d: number) {
  return x.toLocaleString(LANG, { minimumFractionDigits: d, maximumFractionDigits: d });
}

function fold(s: string) {
  return s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
}

/** the language picker of the header (the page reloads in the new language) */
function langPick() {
  const sel = h('select.lang', { title: 'Language · Langue', 'aria-label': 'Language · Langue' }, ...LANGS.map(([id, name]) => h('option', { value: id, title: name }, id.toUpperCase()))) as HTMLSelectElement;
  sel.value = LANG;
  sel.addEventListener('change', () => setLang(sel.value as Lang));
  return sel;
}
