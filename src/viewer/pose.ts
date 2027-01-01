import * as THREE from 'three';
import type { Rig } from '../types';
import { MAX_SEGMENTS, SPINE_LEVELS } from './materials';

export { SPINE_LEVELS };

/** Joint angles in degrees, keyed `${jointId}/${dofId}` (missing = 0 = anatomical position). */
export type Pose = Record<string, number>;

export function identityBones(n = MAX_SEGMENTS): THREE.Vector4[] {
  const out: THREE.Vector4[] = [];
  for (let i = 0; i < n; i++) out.push(new THREE.Vector4(0, 0, 0, 1), new THREE.Vector4(0, 0, 0, 0));
  return out;
}

const _q = new THREE.Quaternion();
const _a = new THREE.Vector3();
const DOWN = new THREE.Vector3(0, -1, 0);

/**
 * Shoulder girdle for an arm pointing along `v` (trunk frame): the clavicle's rotation about the
 * sternoclavicular joint and the scapula's relative to it about the acromioclavicular joint,
 * bilinearly interpolated in (elevation, plane of elevation) from the table baked by
 * pipeline/shoulder.py (scapula gliding on the thorax, published scapulohumeral rhythm).
 */
export function rhythmLookup(rh: NonNullable<Rig['joints'][number]['rhythm']>, v: THREE.Vector3): [THREE.Quaternion, THREE.Quaternion] {
  const th = THREE.MathUtils.radToDeg(Math.acos(Math.min(1, Math.max(-1, -v.y))));
  const ph = THREE.MathUtils.radToDeg(Math.atan2(v.z, v.x * rh.sx));
  const T = rh.theta,
    P = rh.phi;
  const nt = T.length,
    np = P.length;
  const ft = Math.min(Math.max((th - T[0]) / (T[1] - T[0]), 0), nt - 1 - 1e-9);
  const fp = Math.min(Math.max((ph - P[0]) / (P[1] - P[0]), 0), np - 1 - 1e-9);
  const i = Math.floor(ft),
    k = Math.floor(fp);
  const a = ft - i,
    b = fp - k;
  const w = [(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b];
  const cells = [
    [i, k],
    [i + 1, k],
    [i, k + 1],
    [i + 1, k + 1],
  ];
  const out: THREE.Quaternion[] = [];
  for (const tab of [rh.qc, rh.qs]) {
    const q = new THREE.Quaternion(0, 0, 0, 0);
    cells.forEach(([ti, pi], c) => {
      const o = (ti * np + pi) * 4;
      q.x += w[c] * tab[o];
      q.y += w[c] * tab[o + 1];
      q.z += w[c] * tab[o + 2];
      q.w += w[c] * tab[o + 3];
    });
    out.push(q.normalize());
  }
  return [out[0], out[1]];
}

/** rigid transform x -> R x + T */
interface Xf {
  R: THREE.Quaternion;
  T: THREE.Vector3;
}
const compose = (a: Xf, b: Xf): Xf => ({ R: a.R.clone().multiply(b.R), T: b.T.clone().applyQuaternion(a.R).add(a.T) });
const about = (q: THREE.Quaternion, c: THREE.Vector3): Xf => ({ R: q, T: c.clone().sub(c.clone().applyQuaternion(q)) });
const V = (a: number[]) => new THREE.Vector3(a[0], a[1], a[2]);

function writeDQ(out: THREE.Vector4[], i: number, x: Xf) {
  const r = x.R,
    t = x.T;
  out[2 * i].set(r.x, r.y, r.z, r.w);
  // dual = 0.5 * (t, 0) * r
  out[2 * i + 1].set(
    0.5 * (t.x * r.w + t.y * r.z - t.z * r.y),
    0.5 * (-t.x * r.z + t.y * r.w + t.z * r.x),
    0.5 * (t.x * r.y - t.y * r.x + t.z * r.w),
    -0.5 * (t.x * r.x + t.y * r.y + t.z * r.z),
  );
}

/** The pelvis over the hips and the cumulative transform of each spine level (pelvis tilt included). */
export function spineTransforms(rig: Rig, pose: Pose): { P: Xf; levels: Xf[] } {
  const sp = rig.spine;
  let P: Xf = { R: new THREE.Quaternion(), T: new THREE.Vector3() };
  const tilt = pose['pelvis/tilt'] ?? 0;
  if (sp && tilt) {
    // the trunk turns about the line through both hip centres; the legs keep their place
    const a = V(sp.hips[0]),
      b = V(sp.hips[1]);
    const ax = a.clone().sub(b).normalize();
    if (ax.x < 0) ax.negate(); // +x: positive = forward
    P = about(new THREE.Quaternion().setFromAxisAngle(ax, THREE.MathUtils.degToRad(tilt)), a.clone().add(b).multiplyScalar(0.5));
  }
  const levels: Xf[] = [P];
  if (!sp) return { P, levels };
  let C: Xf = { R: new THREE.Quaternion(), T: new THREE.Vector3() };
  const q = new THREE.Quaternion();
  for (const j of sp.joints) {
    const g = j.group;
    const flex = pose[`${g}/flex`] ?? 0,
      lat = pose[`${g}/lat`] ?? 0,
      rot = pose[`${g}/rot`] ?? 0;
    if (flex || lat || rot) {
      const f = flex * (flex > 0 ? j.w[0] : j.w[1]),
        l = lat * j.w[2],
        r = rot * j.w[3];
      const Q = new THREE.Quaternion();
      if (f) Q.multiply(q.setFromAxisAngle(V(j.lat), THREE.MathUtils.degToRad(f)));
      if (l) Q.multiply(q.setFromAxisAngle(V(j.fwd), THREE.MathUtils.degToRad(l)));
      if (r) Q.multiply(q.setFromAxisAngle(V(j.up).negate(), THREE.MathUtils.degToRad(r)));
      C = compose(C, about(Q, V(j.c)));
    }
    levels.push(compose(P, C));
  }
  return { P, levels };
}

/** the transform at a fractional spine level (dual-quaternion blend of the two levels around it) */
export function spineAt(levels: Xf[], s: number): Xf {
  const k = Math.max(0, Math.min(levels.length - 1, Math.floor(s)));
  const k1 = Math.min(levels.length - 1, k + 1);
  const f = Math.max(0, Math.min(1, s - k));
  if (f < 1e-4 || k === k1) return levels[k];
  const a: THREE.Vector4[] = [new THREE.Vector4(), new THREE.Vector4(), new THREE.Vector4(), new THREE.Vector4()];
  writeDQ(a, 0, levels[k]);
  writeDQ(a, 1, levels[k1]);
  const sg = a[0].dot(a[2]) < 0 ? -1 : 1;
  const r = a[0].clone().multiplyScalar(1 - f).add(a[2].clone().multiplyScalar(f * sg));
  const d = a[1].clone().multiplyScalar(1 - f).add(a[3].clone().multiplyScalar(f * sg));
  const l = r.length();
  r.divideScalar(l);
  d.divideScalar(l);
  const R = new THREE.Quaternion(r.x, r.y, r.z, r.w);
  // t = 2 d conj(r)
  const t = new THREE.Quaternion(d.x, d.y, d.z, d.w).multiply(R.clone().invert());
  return { R, T: new THREE.Vector3(2 * t.x, 2 * t.y, 2 * t.z) };
}

/**
 * Per-segment rigid transforms from joint angles, written as dual quaternions into `bones`
 * (real part, dual part per segment). Each segment rotates about its rest pivot, composed down
 * the hierarchy; the shoulder girdle follows the arm (rhythmLookup) and the humerus takes the
 * rest, so the arm's final orientation is the one the angles ask for. The trunk bends along the
 * spine (spineTransforms, written into `spine` per level): the arms hang from it at the level of
 * the sternoclavicular joints, the legs from the pelvis, and they keep their place when the
 * pelvis tilts over the hips.
 */
export function computeBones(rig: Rig, pose: Pose, bones: THREE.Vector4[], spine?: THREE.Vector4[]) {
  const n = rig.segments.length;
  const local: THREE.Quaternion[] = Array.from({ length: n }, () => new THREE.Quaternion());
  for (const j of rig.joints) {
    if (j.spine) continue;
    const q = new THREE.Quaternion();
    for (const d of j.dofs) {
      const deg = pose[`${j.id}/${d.id}`] ?? 0;
      if (!deg) continue;
      _q.setFromAxisAngle(_a.set(d.axis[0], d.axis[1], d.axis[2]), THREE.MathUtils.degToRad(deg));
      q.multiply(_q); // first dof applied last (outermost), later dofs act in the bone's rest frame
    }
    if (j.rhythm) {
      const [qc, qs] = rhythmLookup(j.rhythm, DOWN.clone().applyQuaternion(q));
      local[j.rhythm.clav].copy(qc);
      local[j.rhythm.scap].copy(qs);
      q.premultiply(qc.clone().multiply(qs).invert()); // the arm keeps the orientation asked for
    }
    local[j.seg].copy(q);
  }
  const { P, levels } = spineTransforms(rig, pose);
  const arm = rig.spine ? spineAt(levels, rig.spine.arm) : P;
  const Pinv = P.R.clone().invert();
  if (spine) for (let k = 0; k < SPINE_LEVELS; k++) writeDQ(spine, k, levels[Math.min(k, levels.length - 1)]);
  // world transforms: x -> R x + t
  const W: Xf[] = [];
  const done = new Array<boolean>(n).fill(false);
  const visit = (i: number) => {
    if (done[i]) return;
    const s = rig.segments[i];
    const c = new THREE.Vector3(...s.pivot);
    if (s.parent == null) W[i] = P;
    else {
      visit(s.parent);
      let parent = W[s.parent];
      let q = local[i];
      if (s.parent === 0) {
        if (s.name.startsWith('clavicle')) parent = arm;
        else q = Pinv.clone().multiply(q); // a leg: stays where it is when the pelvis tilts
      }
      W[i] = compose(parent, about(q, c));
    }
    done[i] = true;
  };
  for (let i = 0; i < n; i++) visit(i);
  for (let i = 0; i < n; i++) writeDQ(bones, i, W[i]);
}

const ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth'];
const HEAD_RE = /frontal bone|parietal|occipital bone|temporal bone|sphenoid|ethmoid|maxilla|mandible|zygomatic|nasal bone|lacrimal|palatine|vomer/i;
const PELVIS_RE = /sacrum|coccyx|hip bone|femur|patella|tibia|fibula|talus|calcaneus|cuboid|navicular|cuneiform|metatarsal|toe\b/i;
const ARM_RE = /manubrium|sternum|xiphoid|clavicle|scapula|humerus|radius|ulna|scaphoid|lunate|triquetral|pisiform|trapezi|capitate|hamate|metacarpal|finger|thumb/i;

/** the spine level a bone moves with (as pipeline/spine.py assigns it), null if unknown */
export function spineLevelOfBone(rig: Rig, name: string): number | null {
  const n = name.toLowerCase();
  let m = n.match(/^(\w+) (lumbar|thoracic|cervical) vertebra$/);
  if (m) {
    const k = ORD.indexOf(m[1]) + 1;
    return m[2] === 'lumbar' ? 6 - k : m[2] === 'thoracic' ? 18 - k : 25 - k;
  }
  if (n === 'axis') return 23;
  if (n === 'atlas') return 24;
  m = n.match(/(\w+) rib$/);
  if (m && ORD.includes(m[1])) return 18 - (ORD.indexOf(m[1]) + 1);
  if (HEAD_RE.test(n)) return SPINE_LEVELS - 1;
  if (PELVIS_RE.test(n)) return 0;
  if (ARM_RE.test(n)) return rig.spine?.arm ?? 0;
  return null;
}

/** an estimate of the spine level of a rest-pose point: above which joints of the spine it lies */
export function levelAt(rig: Rig, p: THREE.Vector3): number {
  const sp = rig.spine;
  if (!sp) return 0;
  let s = 0;
  sp.joints.forEach((j, i) => {
    const d = (p.x - j.c[0]) * j.up[0] + (p.y - j.c[1]) * j.up[1] + (p.z - j.c[2]) * j.up[2];
    if (d > 0) s = i + 1;
  });
  return s;
}

const _r = new THREE.Quaternion();
const _d = new THREE.Quaternion();
/** a rest-pose point carried by segment `seg` in the posed body; on the trunk, at spine level `level` */
export function posePoint(bones: THREE.Vector4[], spine: THREE.Vector4[] | null, seg: number, p: THREE.Vector3, level: number | null = null): THREE.Vector3 {
  let br = bones[2 * seg],
    bd = bones[2 * seg + 1];
  if (seg === 0 && spine && level != null) {
    const k = Math.max(0, Math.min(SPINE_LEVELS - 1, Math.floor(level)));
    const k1 = Math.min(SPINE_LEVELS - 1, k + 1);
    const f = Math.max(0, Math.min(1, level - k));
    const sg = spine[2 * k].dot(spine[2 * k1]) < 0 ? -1 : 1;
    br = spine[2 * k].clone().multiplyScalar(1 - f).add(spine[2 * k1].clone().multiplyScalar(f * sg));
    bd = spine[2 * k + 1].clone().multiplyScalar(1 - f).add(spine[2 * k1 + 1].clone().multiplyScalar(f * sg));
    const l = br.length();
    br.divideScalar(l);
    bd.divideScalar(l);
  }
  _r.set(br.x, br.y, br.z, br.w);
  // x -> r x r* + 2 d r*
  _d.set(bd.x, bd.y, bd.z, bd.w).multiply(_r.clone().invert());
  return p.clone().applyQuaternion(_r).add(new THREE.Vector3(2 * _d.x, 2 * _d.y, 2 * _d.z));
}

/** does a pose move the spine or the pelvis? */
export const movesSpine = (pose: Pose) => Object.keys(pose).some((k) => /^(trunk|neck|pelvis)\//.test(k) && pose[k]);

/** the pose without the spine's movements (the bone collider checks the limbs against an unbent trunk) */
export function withoutSpine(pose: Pose): Pose {
  const out: Pose = {};
  for (const [k, v] of Object.entries(pose)) if (!k.startsWith('trunk/') && !k.startsWith('neck/')) out[k] = v;
  return out;
}

/**
 * Corrective interpolation state per global dof: (lo sample, hi sample, fraction). Sample 0 is
 * the implicit zero corrective at 0 degrees; stored samples are numbered 1..K in angle order.
 */
export function computeDofs(rig: Rig, pose: Pose, out: THREE.Vector4[]) {
  for (const v of out) v.set(0, 0, 0, 0);
  const c = rig.corr;
  if (!c) return;
  const tilt = pose['pelvis/tilt'] ?? 0;
  for (const d of c.dofs) {
    const deg = (pose[`${d.joint}/${d.dof}`] ?? 0) + (tilt && d.dof === 'flex' && d.joint.startsWith('hip.') ? tilt : 0);
    const pts: [number, number][] = [[0, 0] as [number, number], ...d.angles.map((a, i) => [a, i + 1] as [number, number])].sort((x, y) => x[0] - y[0]);
    let lo = pts[0],
      hi = pts[0],
      f = 0;
    if (deg <= pts[0][0]) lo = hi = pts[0];
    else if (deg >= pts[pts.length - 1][0]) lo = hi = pts[pts.length - 1];
    else
      for (let i = 0; i < pts.length - 1; i++)
        if (deg >= pts[i][0] && deg <= pts[i + 1][0]) {
          lo = pts[i];
          hi = pts[i + 1];
          f = (deg - lo[0]) / Math.max(hi[0] - lo[0], 1e-6);
          break;
        }
    out[d.g].set(lo[1], hi[1], f, 0);
  }
}
