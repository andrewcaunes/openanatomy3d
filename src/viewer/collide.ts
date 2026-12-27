import * as THREE from 'three';
import type { Rig } from '../types';

/** A bone conflict: bones of segment `a` sink `depth` metres into bones of segment `b`. */
export interface Conflict {
  a: number;
  b: number;
  depth: number;
}

type CollideDesc = NonNullable<Rig['collide']>;

/**
 * Bone-collision check for a pose (twin of pipeline/collide.py). Each segment's bone samples are
 * moved by its rigid transform, brought into the rest frame of every other segment and looked up
 * in that segment's signed-distance grid. Articular surfaces (already touching at rest) and the
 * scapula on the ribs are not tested.
 */
export class BoneCollider {
  private grid: Int8Array;
  private samples: Float32Array;
  private seg: Uint8Array;
  private excl: Uint8Array;
  private ranges: [number, number][] = [];
  private ignore = new Set<string>();
  private gridSphere: { c: THREE.Vector3; r: number }[] = [];
  private segSphere: { c: THREE.Vector3; r: number }[] = [];

  constructor(
    private desc: CollideDesc,
    bytes: Uint8Array,
    nseg: number,
  ) {
    const n = desc.samples;
    const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    this.grid = new Int8Array(buf, 0, desc.gridBytes);
    this.samples = new Float32Array(buf, desc.gridBytes, n * 3);
    const meta = new Uint8Array(buf, desc.gridBytes + n * 12, n * 2);
    this.seg = new Uint8Array(n);
    this.excl = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      this.seg[i] = meta[2 * i];
      this.excl[i] = meta[2 * i + 1];
    }
    for (const [a, b] of desc.ignore ?? []) {
      this.ignore.add(`${a},${b}`);
      this.ignore.add(`${b},${a}`);
    }
    // samples are stored grouped by segment
    for (let s = 0; s < nseg; s++) this.ranges.push([0, 0]);
    let i = 0;
    while (i < n) {
      const s = this.seg[i];
      let j = i;
      while (j < n && this.seg[j] === s) j++;
      this.ranges[s] = [i, j];
      i = j;
    }
    // rest bounding spheres
    for (let s = 0; s < nseg; s++) {
      const [a, b] = this.ranges[s];
      const box = new THREE.Box3();
      for (let k = a; k < b; k++) box.expandByPoint(new THREE.Vector3(this.samples[3 * k], this.samples[3 * k + 1], this.samples[3 * k + 2]));
      const sp = box.isEmpty() ? { c: new THREE.Vector3(), r: -1 } : { c: box.getCenter(new THREE.Vector3()), r: box.getSize(new THREE.Vector3()).length() / 2 };
      this.segSphere.push(sp);
    }
    for (const g of desc.grids) {
      const lo = new THREE.Vector3(...g.origin);
      const hi = lo.clone().add(new THREE.Vector3(...g.dims).multiplyScalar(desc.step));
      this.gridSphere[g.seg] = { c: lo.clone().add(hi).multiplyScalar(0.5), r: hi.distanceTo(lo) / 2 };
    }
  }

  /** Conflicts deeper than the threshold for the per-segment dual quaternions `bones`. */
  check(bones: THREE.Vector4[], threshold = this.desc.threshold ?? 0.003): Conflict[] {
    const nseg = this.ranges.length;
    // rigid transforms from the dual quaternions: R = real, t = 2 * dual * conj(real)
    const R: THREE.Quaternion[] = [];
    const Rinv: THREE.Quaternion[] = [];
    const T: THREE.Vector3[] = [];
    for (let s = 0; s < nseg; s++) {
      const r = bones[2 * s],
        d = bones[2 * s + 1];
      const q = new THREE.Quaternion(r.x, r.y, r.z, r.w);
      const dq = new THREE.Quaternion(d.x, d.y, d.z, d.w);
      const tq = dq.multiply(q.clone().conjugate());
      R.push(q);
      Rinv.push(q.clone().invert());
      T.push(new THREE.Vector3(2 * tq.x, 2 * tq.y, 2 * tq.z));
    }
    const posedSphere = (sp: { c: THREE.Vector3; r: number }, s: number) => ({ c: sp.c.clone().applyQuaternion(R[s]).add(T[s]), r: sp.r });
    const out: Conflict[] = [];
    const p = new THREE.Vector3();
    const { step, unit } = this.desc;
    for (const g of this.desc.grids) {
      const b = g.seg;
      const gs = posedSphere(this.gridSphere[b], b);
      const [nx, ny, nz] = g.dims;
      const [ox, oy, oz] = g.origin;
      for (let a = 0; a < nseg; a++) {
        if (a === b || this.ignore.has(`${a},${b}`)) continue;
        const ss = this.segSphere[a];
        if (ss.r < 0) continue;
        const ps = posedSphere(ss, a);
        if (ps.c.distanceTo(gs.c) > ps.r + gs.r) continue;
        // relative transform a -> b's rest frame
        const qab = Rinv[b].clone().multiply(R[a]);
        const tab = T[a].clone().sub(T[b]).applyQuaternion(Rinv[b]);
        let worst = 0;
        const [i0, i1] = this.ranges[a];
        for (let i = i0; i < i1; i++) {
          if (this.excl[i] === b) continue;
          p.set(this.samples[3 * i], this.samples[3 * i + 1], this.samples[3 * i + 2]).applyQuaternion(qab).add(tab);
          const qx = Math.round((p.x - ox) / step),
            qy = Math.round((p.y - oy) / step),
            qz = Math.round((p.z - oz) / step);
          if (qx < 0 || qy < 0 || qz < 0 || qx >= nx || qy >= ny || qz >= nz) continue;
          const dep = -this.grid[g.offset + (qx * ny + qy) * nz + qz] * unit;
          if (dep > worst) worst = dep;
        }
        if (worst > threshold) out.push({ a, b, depth: worst });
      }
    }
    return out.sort((x, y) => y.depth - x.depth);
  }
}
