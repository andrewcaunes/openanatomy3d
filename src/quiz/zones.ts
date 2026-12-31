/**
 * Body zones for the quiz filters ("Forearm", "Thigh"...): computed here from the rig's joint
 * centres and a few landmark structures, so they need no rebuild of the models. Muscles take the
 * zone of their textbook section in muscleData; the rest goes by where its centre lies.
 */
import type { Manifest, PartEntry } from '../types';
import { MUSCLES } from './muscleData';

export type Zone =
  | 'head' | 'neck'
  | 'thorax' | 'abdomen' | 'back' | 'pelvis'
  | 'shoulder' | 'arm' | 'forearm' | 'hand'
  | 'hip' | 'thigh' | 'leg' | 'foot';

/** coarse regions (ids kept from the first version: 'head' is the head and neck) and their zones;
 * labels and descriptions in English, shown through t() (French in src/i18n/fr-quiz.ts) */
export const REGIONS: { id: string; label: string; zones: [Zone, string, string][] }[] = [
  { id: 'head', label: 'Head & neck', zones: [['head', 'Head', 'Skull, face, brain, eye and ear'], ['neck', 'Neck', 'Larynx, thyroid, cervical spine and the muscles around them']] },
  { id: 'trunk', label: 'Trunk', zones: [['thorax', 'Thorax', 'Chest wall, heart, lungs and mediastinum'], ['abdomen', 'Abdomen', 'Abdominal wall and organs, down to the pelvic brim'], ['back', 'Back', 'Thoracic and lumbar spine, back muscles'], ['pelvis', 'Pelvis', 'Pelvic cavity, pelvic floor and perineum']] },
  { id: 'upper-limb', label: 'Upper limb', zones: [['shoulder', 'Shoulder', 'Scapula, clavicle, deltoid, rotator cuff and axilla'], ['arm', 'Arm', 'Shoulder to elbow'], ['forearm', 'Forearm', 'Elbow to wrist'], ['hand', 'Hand', 'Wrist bones to fingertips']] },
  { id: 'lower-limb', label: 'Lower limb', zones: [['hip', 'Hip', 'Hip bone, hip joint and buttock'], ['thigh', 'Thigh', 'Hip to knee'], ['leg', 'Leg', 'Knee to ankle'], ['foot', 'Foot', 'Ankle bones to toes']] },
];
export const REGION_OF = Object.fromEntries(REGIONS.flatMap((r) => r.zones.map(([z]) => [z, r.id]))) as Record<Zone, string>;
export const ZONE_LABEL = Object.fromEntries(REGIONS.flatMap((r) => r.zones.map(([z, l]) => [z, l]))) as Record<Zone, string>;

/** the animals' own regions (thoracic limb, axial...), folded into the four coarse ones */
const ANIMAL_REGION: Record<string, string> = { head: 'head', neck: 'head', 'thoracic-limb': 'upper-limb', 'pelvic-limb': 'lower-limb' };

/** the coarse region of a part, for the quiz filters */
export function coarseRegion(p: PartEntry): string {
  if (p.zone) return REGION_OF[p.zone as Zone];
  return p.region ? ANIMAL_REGION[p.region] ?? 'trunk' : '';
}

type V = [number, number, number];
const sub = (a: V, b: V): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const dist = (a: V, b: V) => Math.hypot(...sub(a, b));
const add = (a: V, b: V, k = 1): V => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
/** distance from p to segment ab, and the unclamped position t along it */
function segDist(p: V, a: V, b: V): [number, number] {
  const ab = sub(b, a);
  const t = dot(sub(p, a), ab) / dot(ab, ab);
  return [dist(p, add(a, ab, Math.min(1, Math.max(0, t)))), t];
}
/** height at depth z of the line through p0, p1 (sagittal plane) */
const lineY = (z: number, p0: V, p1: V) => p0[1] + ((p1[1] - p0[1]) * (z - p0[2])) / (p1[2] - p0[2]);

const BONE_ZONE: [RegExp, Zone][] = [
  [/\b(scapula|clavicle)\b/, 'shoulder'],
  [/hip bone/, 'hip'],
  [/\b(rib|sternum|manubrium|xiphoid process|costal cartilage)\b/, 'thorax'],
  [/(thoracic|lumbar) vertebra|^intervertebral disk( of .*(thoracic|lumbar).*)?$/, 'back'],
  [/cervical vertebra|^atlas$|^axis$|disk of axis|hyoid/, 'neck'],
  [/sacrum|coccyx/, 'pelvis'],
];

let muscleZone: Map<string, Zone> | null = null;

/**
 * Sets `zone` and `region` on every part of a human model with a rig (the pipeline's own region
 * misplaces the hands of the hanging arms); the animals keep their own regions.
 */
export function assignZones(man: Manifest): void {
  const parts = man.parts;
  if (man.kind !== 'human' || !man.rig) return;
  if (!muscleZone) {
    muscleZone = new Map();
    for (const mf of MUSCLES) for (const g of mf.parts) muscleZone.set(g.toLowerCase(), mf.zone);
  }
  const seg = (n: string) => man.rig!.segments.find((s) => s.name === n)?.pivot;
  const byName = new Map(parts.map((p) => [p.name, p]));
  const at = (n: string) => byName.get(n)?.c;
  const S = seg('humerus.L'), E = seg('forearm.L'), W = seg('hand.L');
  const Hp = seg('femur.L'), K = seg('leg.L'), A = seg('foot.L');
  const atlas = at('Atlas'), hyoid = at('Hyoid bone'), T1 = at('First thoracic vertebra'), manu = at('Manubrium');
  const dia = at('Diaphragm'), L5 = at('Fifth lumbar vertebra'), hipb = at('Left hip bone'), scap = at('Left scapula');
  if (!S || !E || !W || !Hp || !K || !A || !atlas || !hyoid || !T1 || !manu || !dia || !L5 || !hipb || !scap) return;   // not the usual body: keep the pipeline's regions
  const s = (man.bounds[1][1] - man.bounds[0][1]) / 1.73;   // the measures below are for a 1.73 m body
  const u = sub(W, E);
  const ul = Math.hypot(...u);
  const W0 = add(W, u, (-0.025 * s) / ul);   // the wrist pivot is mid-carpus: the carpal bones belong to the hand
  const Hend = add(W, u, (0.2 * s) / ul);
  const F0 = add(A, [0, -0.03 * s, -0.06 * s]), F1 = add(A, [0.02 * s, -0.05 * s, 0.19 * s]);
  const hy = add(hyoid, [0, 0.005 * s, 0]), mtop = add(manu, [0, 0.025 * s, 0]);
  // the pelvic brim: from the sacral promontory down to the top of the pubic symphysis
  const pr0: V = [0, L5[1] - 0.025 * s, L5[2]], pr1: V = [0, hipb[1] - 0.045 * s, hipb[2] + 0.08 * s];
  const TA0: V = [0, Hp[1] - 0.04 * s, 0], TA1: V = [0, T1[1], 0];   // pubis to the root of the neck
  const yDia = dia[1] + 0.03 * s;
  // depth of the vertebral column by height: what lies behind it is the back
  const vert = parts.filter((p) => /(thoracic|lumbar) vertebra$/i.test(p.name)).map((p) => [p.c[1], p.c[2]]).sort((a, b) => a[0] - b[0]);
  const zSpine = (y: number) => {
    if (y <= vert[0][0]) return vert[0][1];
    for (let i = 1; i < vert.length; i++) if (y <= vert[i][0]) return vert[i - 1][1] + ((vert[i][1] - vert[i - 1][1]) * (y - vert[i - 1][0])) / (vert[i][0] - vert[i - 1][0]);
    return vert[vert.length - 1][1];
  };

  const zoneOf = (p: PartEntry): Zone => {
    const n = p.name.toLowerCase();
    if (p.sys === 'muscular') {
      const z = muscleZone!.get(p.group.toLowerCase());
      if (z) return z;
    }
    if (p.sys === 'skeletal') for (const [re, z] of BONE_ZONE) if (re.test(n)) return z;
    const q: V = [Math.abs(p.c[0]), p.c[1], p.c[2]];   // the .L pivots: mirror the right side
    if (q[1] > lineY(q[2], T1, mtop) && q[0] < 0.11 * s) return q[1] > (q[2] < atlas[2] ? atlas[1] : lineY(q[2], atlas, hy)) ? 'head' : 'neck';
    // the genital organs (the testes hang beside the thighs), the breasts
    if (p.sys === 'reproductive') return /breast|mammary|nipple|areola/.test(n) ? 'thorax' : 'pelvis';
    // nearest body segment, relative to its thickness
    const d: [string, number][] = [
      ['arm', segDist(q, S, E)[0] / 0.055],
      ['forearm', segDist(q, E, W0)[0] / 0.045],
      ['hand', segDist(q, W0, Hend)[0] / 0.04],
      ['thigh', segDist(q, Hp, K)[0] / 0.085],
      ['leg', segDist(q, K, A)[0] / 0.06],
      ['foot', segDist(q, F0, F1)[0] / 0.05],
      ['trunk', segDist(q, TA0, TA1)[0] / 0.15],
    ];
    const k = d.reduce((a, b) => (b[1] < a[1] ? b : a))[0];
    if (k === 'arm' && segDist(q, S, E)[1] < 0.15) return 'shoulder';
    if (k === 'trunk' && (dist(q, S) < 0.07 * s || dist(q, scap) < 0.06 * s)) return 'shoulder';
    if (k === 'thigh' && q[1] > Hp[1] - 0.06 * s) return 'hip';
    if ((k === 'leg' || k === 'thigh') && q[1] < A[1] + 0.02 * s) return 'foot';
    if (k !== 'trunk') return k as Zone;
    if (q[1] < lineY(q[2], pr0, pr1)) return q[0] > 0.075 * s ? 'hip' : 'pelvis';
    if ((p.sys === 'respiratory' || p.sys === 'cardiac') && !n.includes('spleen')) return 'thorax';
    if (((p.sys === 'digestive' || p.sys === 'urinary') && !/esophag|oesophag/.test(n)) || n.includes('spleen')) return 'abdomen';
    if (q[2] < zSpine(q[1]) - (q[0] < 0.035 * s ? 0.005 : 0.03) * s) return 'back';
    return q[1] > yDia ? 'thorax' : 'abdomen';
  };

  for (const p of parts) {
    if (p.sys === 'integumentary') continue;
    const z = zoneOf(p);
    p.zone = z;
    p.region = REGION_OF[z];
  }
}
