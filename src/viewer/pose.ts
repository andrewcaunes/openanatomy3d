import * as THREE from 'three';
import type { Rig } from '../types';
import { MAX_SEGMENTS } from './materials';

/** Joint angles in degrees, keyed `${jointId}/${dofId}` (missing = 0 = anatomical position). */
export type Pose = Record<string, number>;

export function identityBones(): THREE.Vector4[] {
  const out: THREE.Vector4[] = [];
  for (let i = 0; i < MAX_SEGMENTS; i++) out.push(new THREE.Vector4(0, 0, 0, 1), new THREE.Vector4(0, 0, 0, 0));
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

/**
 * Per-segment rigid transforms from joint angles, written as dual quaternions into `bones`
 * (real part, dual part per segment). Each segment rotates about its rest pivot, composed down
 * the hierarchy; the shoulder girdle follows the arm (rhythmLookup) and the humerus takes the
 * rest, so the arm's final orientation is the one the angles ask for.
 */
export function computeBones(rig: Rig, pose: Pose, bones: THREE.Vector4[]) {
  const n = rig.segments.length;
  const local: THREE.Quaternion[] = Array.from({ length: n }, () => new THREE.Quaternion());
  for (const j of rig.joints) {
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
  // world transforms: x -> R x + t
  const R: THREE.Quaternion[] = [];
  const T: THREE.Vector3[] = [];
  const done = new Array<boolean>(n).fill(false);
  const visit = (i: number) => {
    if (done[i]) return;
    const s = rig.segments[i];
    const c = new THREE.Vector3(...s.pivot);
    // local: x -> q (x - c) + c
    const tl = c.clone().sub(c.clone().applyQuaternion(local[i]));
    if (s.parent == null) {
      R[i] = local[i].clone();
      T[i] = tl;
    } else {
      visit(s.parent);
      R[i] = R[s.parent].clone().multiply(local[i]);
      T[i] = tl.applyQuaternion(R[s.parent]).add(T[s.parent]);
    }
    done[i] = true;
  };
  for (let i = 0; i < n; i++) visit(i);
  for (let i = 0; i < n; i++) {
    const r = R[i],
      t = T[i];
    bones[2 * i].set(r.x, r.y, r.z, r.w);
    // dual = 0.5 * (t, 0) * r
    bones[2 * i + 1].set(
      0.5 * (t.x * r.w + t.y * r.z - t.z * r.y),
      0.5 * (-t.x * r.z + t.y * r.w + t.z * r.x),
      0.5 * (t.x * r.y - t.y * r.x + t.z * r.w),
      -0.5 * (t.x * r.x + t.y * r.y + t.z * r.z),
    );
  }
}

/**
 * Corrective interpolation state per global dof: (lo sample, hi sample, fraction). Sample 0 is
 * the implicit zero corrective at 0 degrees; stored samples are numbered 1..K in angle order.
 */
export function computeDofs(rig: Rig, pose: Pose, out: THREE.Vector4[]) {
  for (const v of out) v.set(0, 0, 0, 0);
  const c = rig.corr;
  if (!c) return;
  for (const d of c.dofs) {
    const deg = pose[`${d.joint}/${d.dof}`] ?? 0;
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
