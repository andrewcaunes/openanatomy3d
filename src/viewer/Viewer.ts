import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { AnatomyModel } from './AnatomyModel';
import { PostFX } from './PostFX';
import { watchRenderer } from '../ui/problems';

export type ViewName = 'front' | 'back' | 'left' | 'right' | 'top' | 'bottom';

/**
 * Renderer, camera, controls and picking. Renders on demand only: an idle viewer costs ~0 GPU.
 */
export class Viewer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly pickScene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  model: AnatomyModel | null = null;
  onFrame: (() => void) | null = null;
  stats = { frames: 0, lastFrameMs: 0 };
  private dirty = true;
  private animUntil = 0;
  private pickTarget = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: true });
  private pickBuf = new Uint8Array(4);
  private tween: { t0: number; dur: number; fromPos: THREE.Vector3; toPos: THREE.Vector3; fromTarget: THREE.Vector3; toTarget: THREE.Vector3 } | null = null;
  private lightLocal = new THREE.Vector3(-0.45, 0.65, 0.65).normalize();
  private fillLocal = new THREE.Vector3(0.7, -0.1, 0.5).normalize();
  /** atlas-style post pass (depth AO + contour lines); see PostFX */
  readonly post = new PostFX();
  private _postFX = true;
  /** toggle the illustration post pass (AO + outlines). Default on. */
  get postFX() {
    return this._postFX;
  }
  set postFX(on: boolean) {
    this._postFX = on;
    this.requestRender();
  }

  constructor(readonly container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance', preserveDrawingBuffer: false });
    this.renderer.setPixelRatio(this.fullRatio);
    this.renderer.setClearColor(0x000000, 0);
    container.appendChild(this.renderer.domElement);
    watchRenderer(this.renderer);
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.zoomToCursor = true;
    this.controls.screenSpacePanning = true;
    this.controls.rotateSpeed = 0.8;
    this.controls.addEventListener('change', () => this.requestRender());
    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
    const loop = (t: number) => {
      requestAnimationFrame(loop);
      this.frame(t);
    };
    requestAnimationFrame(loop);
  }

  requestRender() {
    this.dirty = true;
  }

  /** keep rendering for a while (selection pulse etc.) */
  animateFor(ms: number) {
    this.animUntil = Math.max(this.animUntil, performance.now() + ms);
  }

  setModel(model: AnatomyModel) {
    this.model?.dispose();
    this.model = model;
    this.scene.add(model.group);
    this.pickScene.add(model.pickGroup);
    model.onChange = () => this.requestRender();
    const s = model.size;
    this.camera.near = s / 500;
    this.camera.far = s * 20;
    this.camera.updateProjectionMatrix();
    this.controls.minDistance = s * 0.02;
    this.controls.maxDistance = s * 6;
    this.setView('front', false);
  }

  private resize() {
    const w = this.container.clientWidth,
      h = this.container.clientHeight;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / Math.max(h, 1);
    this.applyShift();
    this.requestRender();
  }

  private shift = 0;
  private shiftY = 0;
  /** stage pixels covered by panels at the top and bottom (phones): the standard views fit between */
  fitInsets = { top: 0, bottom: 0 };
  /** Move the picture right by px and down by py (a panel covers part of the stage); 0 = centred. */
  setShift(px: number, py = 0) {
    this.shift = px;
    this.shiftY = py;
    this.applyShift();
    this.requestRender();
  }
  private applyShift() {
    const w = this.container.clientWidth,
      h = this.container.clientHeight;
    if ((this.shift || this.shiftY) && w > 0 && h > 0) this.camera.setViewOffset(w, h, -this.shift, -this.shiftY, w, h);
    else this.camera.clearViewOffset();
    this.camera.updateProjectionMatrix();
  }

  // ---- lighter frames while moving, on devices too slow for the full pipeline ----
  /** pixel ratio of a still picture */
  private fullRatio = Math.min(window.devicePixelRatio, 2);
  /** 0: every frame full quality; 1: no outline/shading pass while moving; 2: also fewer pixels */
  private light = 0;
  private lastDrawAt = 0;
  private gaps: number[] = [];
  /** the last frame was a light one: draw a full one once the motion stops */
  private settle = false;
  private lowNow = false;

  /** frames drawn back to back are motion; their rate tells whether the device keeps up */
  private measure(now: number): boolean {
    const gap = now - this.lastDrawAt;
    this.lastDrawAt = now;
    const moving = gap < 120;
    if (!moving || this.light >= 2) return moving;
    this.gaps.push(gap);
    if (this.gaps.length >= 12) {
      const avg = this.gaps.reduce((a, b) => a + b, 0) / this.gaps.length;
      // below ~35 fps: lighten (straight to the lightest below ~22 fps)
      if (avg > 45) this.light = 2;
      else if (avg > 28) this.light++;
      this.gaps = [];
    }
    return moving;
  }

  private setLow(low: boolean) {
    if (low === this.lowNow) return;
    this.lowNow = low;
    const r = low && this.light >= 2 ? Math.max(0.75, this.fullRatio / 2) : this.fullRatio;
    if (r !== this.renderer.getPixelRatio()) this.renderer.setPixelRatio(r);
  }

  private frame(t: number) {
    const now = performance.now();
    // the motion stopped after light frames: one full-quality picture
    if (this.settle && now - this.lastDrawAt > 150) this.dirty = true;
    if (this.tween) {
      const k = Math.min(1, (now - this.tween.t0) / this.tween.dur);
      const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
      this.camera.position.lerpVectors(this.tween.fromPos, this.tween.toPos, e);
      this.controls.target.lerpVectors(this.tween.fromTarget, this.tween.toTarget, e);
      if (k >= 1) this.tween = null;
      this.dirty = true;
    }
    const moved = this.controls.update();
    if (!(this.dirty || moved || now < this.animUntil) || !this.model) return;
    this.dirty = false;
    const u = this.model.shared;
    u.uTime.value = t / 1000;
    u.uLightDir.value.copy(this.lightLocal).applyQuaternion(this.camera.quaternion);
    u.uFillDir.value.copy(this.fillLocal).applyQuaternion(this.camera.quaternion);
    const low = this.measure(now) && this.light > 0;
    this.setLow(low);
    this.settle = low;
    const t0 = performance.now();
    this.draw();
    this.stats.frames++;
    this.stats.lastFrameMs = performance.now() - t0;
    this.onFrame?.();
  }

  /** GPU picking: render part ids into a 1×1 target under the cursor. Returns part index or -1. */
  pick(clientX: number, clientY: number): number {
    if (!this.model) return -1;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const x = clientX - rect.left,
      y = clientY - rect.top;
    if (x < 0 || y < 0 || x > rect.width || y > rect.height) return -1;
    this.camera.setViewOffset(rect.width, rect.height, x - this.shift, y - this.shiftY, 1, 1);
    const prevClear = this.renderer.getClearAlpha();
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setRenderTarget(this.pickTarget);
    this.renderer.clear();
    this.renderer.render(this.pickScene, this.camera);
    this.renderer.readRenderTargetPixels(this.pickTarget, 0, 0, 1, 1, this.pickBuf);
    this.renderer.setRenderTarget(null);
    this.renderer.setClearColor(0x000000, prevClear);
    this.applyShift();
    const b = this.pickBuf;
    const id = b[0] + b[1] * 256 + b[2] * 65536 - 1;
    return id;
  }

  private axes() {
    const m = this.model!;
    const front = new THREE.Vector3(...m.manifest.front);
    const up = new THREE.Vector3(0, 1, 0);
    const right = new THREE.Vector3().crossVectors(up, front).normalize().negate();
    return { front, up, right };
  }

  setView(name: ViewName, animate = true) {
    if (!this.model) return;
    const m = this.model;
    const { front, up, right } = this.axes();
    const animal = m.manifest.kind === 'animal';
    const dir = {
      // animals look best from the side by default
      front: animal ? right.clone().negate().add(front.clone().multiplyScalar(0.35)).normalize() : front.clone(),
      back: front.clone().negate(),
      left: right.clone().negate(),
      right: right.clone(),
      top: up.clone().add(front.clone().multiplyScalar(0.001)).normalize(),
      bottom: up.clone().negate().add(front.clone().multiplyScalar(0.001)).normalize(),
    }[name];
    if (name === 'front' && animal) dir.y += 0.15;
    const [lo, hi] = m.manifest.bounds;
    const box = new THREE.Box3(new THREE.Vector3(...lo), new THREE.Vector3(...hi));
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const center = box.getCenter(new THREE.Vector3());
    dir.normalize();
    // fit the box as seen from there (a tall body fills a phone held upright; a sphere would not)
    let dist: number | undefined;
    if (Math.abs(dir.y) < 0.9) {
      const half = box.getSize(new THREE.Vector3()).multiplyScalar(0.5);
      const vr = new THREE.Vector3().crossVectors(up, dir).normalize();
      const vu = new THREE.Vector3().crossVectors(dir, vr);
      const ext = (a: THREE.Vector3) => Math.abs(half.x * a.x) + Math.abs(half.y * a.y) + Math.abs(half.z * a.z);
      const t = Math.tan((this.camera.fov * Math.PI) / 360);
      const H = Math.max(this.container.clientHeight, 1);
      const { top, bottom } = this.fitInsets;
      const free = Math.max(0.4, 1 - (top + bottom) / H);
      const fit = Math.max(ext(vu) / (t * free), ext(vr) / (t * this.camera.aspect)) * 1.08;
      dist = ext(dir) + fit;
      // centre the body in the strip between the panels (moving the target up moves the picture down)
      center.addScaledVector(vu, ((top - bottom) / 2) * ((2 * dist * t) / H));
    }
    this.flyTo(center, sphere.radius * 1.12, dir, animate, dist);
  }

  /** Frame a sphere, keeping the current view direction unless one is given. */
  flyTo(center: THREE.Vector3, radius: number, dir?: THREE.Vector3, animate = true, fitDist?: number) {
    const d = (dir ?? this.camera.position.clone().sub(this.controls.target)).clone().normalize();
    const fov = (this.camera.fov * Math.PI) / 180;
    const fitH = radius / Math.sin(fov / 2);
    const fitW = radius / Math.sin(Math.atan(Math.tan(fov / 2) * this.camera.aspect));
    const dist = fitDist ?? Math.max(fitH, fitW) * 1.05;
    const toPos = center.clone().add(d.multiplyScalar(dist));
    if (!animate) {
      this.camera.position.copy(toPos);
      this.controls.target.copy(center);
      this.tween = null;
      this.requestRender();
      return;
    }
    this.tween = {
      t0: performance.now(),
      dur: 550,
      fromPos: this.camera.position.clone(),
      toPos,
      fromTarget: this.controls.target.clone(),
      toTarget: center.clone(),
    };
  }

  /** Camera flyTo would end at (for off-screen renders of the destination view). */
  cameraAt(center: THREE.Vector3, radius: number, dir: THREE.Vector3): THREE.PerspectiveCamera {
    const cam = this.camera.clone();
    const fov = (cam.fov * Math.PI) / 180;
    const fitH = radius / Math.sin(fov / 2);
    const fitW = radius / Math.sin(Math.atan(Math.tan(fov / 2) * cam.aspect));
    cam.position.copy(center).add(dir.clone().normalize().multiplyScalar(Math.max(fitH, fitW) * 1.05));
    cam.up.set(0, 1, 0);
    cam.lookAt(center);
    cam.updateMatrixWorld();
    return cam;
  }

  private idTarget = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: true });

  /** Part index under every pixel of a small off-screen render (opaque parts only; -1 = none). */
  renderIds(cam: THREE.Camera, w: number, h: number): Int32Array {
    this.idTarget.setSize(w, h);
    const prevClear = this.renderer.getClearAlpha();
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setRenderTarget(this.idTarget);
    this.renderer.clear();
    this.renderer.render(this.pickScene, cam);
    const buf = new Uint8Array(w * h * 4);
    this.renderer.readRenderTargetPixels(this.idTarget, 0, 0, w, h, buf);
    this.renderer.setRenderTarget(null);
    this.renderer.setClearColor(0x000000, prevClear);
    const ids = new Int32Array(w * h);
    for (let i = 0; i < ids.length; i++) ids[i] = buf[i * 4] + buf[i * 4 + 1] * 256 + buf[i * 4 + 2] * 65536 - 1;
    return ids;
  }

  focus(ids: Iterable<number>) {
    if (!this.model) return;
    const s = this.model.sphereOf(ids);
    if (!isFinite(s.radius) || s.radius <= 0) return;
    this.flyTo(s.center, Math.max(s.radius, this.model.size * 0.03));
  }

  /** Cross-section plane: axis in model space, t in [0,1] across the bounds. */
  setClip(axis: 'x' | 'y' | 'z' | null, t: number, flip: boolean) {
    if (!this.model) return;
    const u = this.model.shared;
    if (!axis) {
      u.uClipOn.value = 0;
      this.requestRender();
      return;
    }
    const [lo, hi] = this.model.manifest.bounds;
    const k = { x: 0, y: 1, z: 2 }[axis];
    const n = new THREE.Vector3();
    n.setComponent(k, flip ? -1 : 1);
    const pos = lo[k] + (hi[k] - lo[k]) * t;
    u.uClip.value.set(n.x, n.y, n.z, flip ? -pos : pos);
    u.uClipOn.value = 1;
    this.requestRender();
  }

  /** draw the main scene to the screen (through the post pass when enabled) */
  private draw() {
    if (this._postFX && !this.post.failed && !this.lowNow) {
      this.post.render(this.renderer, this.scene, this.camera);
      if (this.post.failed) this.requestRender();   // outlines unavailable here: draw plainly next frame
    } else this.renderer.render(this.scene, this.camera);
  }

  screenshot(): string {
    this.setLow(false);
    this.draw();
    return this.renderer.domElement.toDataURL('image/png');
  }
}
