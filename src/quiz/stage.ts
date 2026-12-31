import * as THREE from 'three';
import type { AnatomyModel } from '../viewer/AnatomyModel';
import type { Viewer } from '../viewer/Viewer';

/** Staging helpers shared by the quiz and the clinic: which systems give context around a
 * structure, the side to look at it from, and the parts in front of it to turn to ghosts. */

const OPAQUE = 255;
const ORGANS = ['cardiac', 'respiratory', 'digestive', 'urinary', 'reproductive', 'endocrine', 'lymphatic', 'sensory'];

/** The systems shown around a structure of system `sys` for orientation. */
export function contextSystems(sys: string): Set<string> {
  if (sys === 'skeletal') return new Set(['skeletal', 'connective']);
  if (sys === 'muscular' || sys === 'connective') return new Set(['skeletal', 'muscular', 'connective']);
  if (sys === 'arterial' || sys === 'venous' || sys === 'nervous') return new Set(['skeletal', 'muscular', sys, ...ORGANS]);
  return new Set(['skeletal', 'muscular', 'arterial', 'venous', ...ORGANS]);
}

/** View direction: from the bones around the structure out through it (a muscle is seen from
 * the side away from its bone), else from the front, turned toward the structure's side. */
export function viewDir(m: AnatomyModel, ids: number[], tc: THREE.Vector3, tr: number): THREE.Vector3 {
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

/** Parts in front of the target in the destination view become ghosts (layer after layer). */
export function ghostOccluders(V: Viewer, m: AnatomyModel, cam: THREE.PerspectiveCamera, T: Set<number>) {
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
