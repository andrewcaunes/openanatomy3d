/** Answer checking for the quizzes: forgiving name matching and fact (keyword) matching. */

const DROP = new Set(['left', 'right', 'the', 'a', 'an', 'of', 'muscle', 'muscles', 'm', 'mm', 'set', 'bone']);
const SYNONYMS: [RegExp, string][] = [
  [/\bperoneus\b/g, 'fibularis'],
  [/\bperoneal\b/g, 'fibular'],
  [/\b(coeliac|celiac) (trunk|artery)\b/g, 'celiac trunk'],
  [/\bbrachiocephalic (trunk|artery)\b/g, 'brachiocephalic trunk'],
  [/\bm\.\s*/g, ''],
  [/\bmusculus\b/g, ''],
  [/\bscm\b/g, 'sternocleidomastoid'],
  [/\btfl\b/g, 'tensor fasciae latae'],
  [/\bfasciae?\b/g, 'fascia'],
  [/\blats?\b/g, 'latissimus dorsi'],
  [/\bpecs?\b/g, 'pectoralis'],
  [/\btraps?\b/g, 'trapezius'],
  [/\bglutes?\b/g, 'gluteus'],
  [/\bdelts?\b/g, 'deltoid'],
  [/\bintervertebral dis[ck]\b/g, 'intervertebral disk'],
  [/\bdisc\b/g, 'disk'],
  [/\bmetacarpals?\b/g, 'metacarpal'],
  [/\bmetatarsals?\b/g, 'metatarsal'],
  [/\b(\d{1,2})(st|nd|rd|th)\b/g, '$1'],
  // T12, C7, L5
  [/\bt(\d{1,2})\b/g, 'thoracic vertebra $1'],
  [/\bc(\d)\b/g, 'cervical vertebra $1'],
  [/\bl(\d)\b/g, 'lumbar vertebra $1'],
];
/** Words that change which structure is meant: like numbers, they are never typos of each other. */
const CONTRASTS: string[][] = [
  ['superior', 'inferior'], ['anterior', 'posterior'], ['internal', 'external'], ['medial', 'lateral', 'intermediate'],
  ['major', 'minor'], ['maximus', 'medius', 'minimus'], ['longus', 'brevis', 'magnus'], ['long', 'short'],
  ['biceps', 'triceps', 'quadriceps'], ['abductor', 'adductor'], ['flexor', 'extensor'], ['pollicis', 'hallucis'],
  ['metacarpal', 'metatarsal'], ['index', 'middle', 'ring', 'little'], ['condyle', 'epicondyle'], ['ilium', 'ileum'],
  ['radial', 'ulnar'], ['deep', 'superficial'], ['proximal', 'distal'], ['greater', 'lesser'], ['upper', 'lower'],
  ['ascending', 'descending', 'transverse', 'sigmoid'], ['carpi', 'digitorum', 'digiti'], ['oblique', 'transverse'],
  ['common', 'internal', 'external'], ['vein', 'artery', 'nerve'], ['hand', 'foot'], ['palmar', 'plantar', 'dorsal'],
  ['tibial', 'fibular'], ['ulna', 'radius'], ['tibia', 'fibula'], ['humerus', 'femur'], ['scapula', 'clavicle'],
  ['medialis', 'lateralis', 'intermedius'], ['radialis', 'ulnaris'], ['superioris', 'inferioris'], ['capitis', 'cervicis', 'thoracis', 'lumborum'],
  ['profundus', 'superficialis'], ['anterius', 'posterius'], ['oculi', 'oris'], ['femoris', 'brachii'], ['ventricle', 'atrium'],
];
const CONTRAST_OF = new Map<string, string[][]>();
for (const g of CONTRASTS) for (const w of g) CONTRAST_OF.set(w, [...(CONTRAST_OF.get(w) ?? []), g]);
const ALL_CONTRAST = [...CONTRAST_OF.keys()];
/** the contrast word a typed word stands for: itself, or the one it is a one-letter slip of (closer than to any rival) */
function contrastWord(w: string): string | null {
  if (CONTRAST_OF.has(w)) return w;
  if (w.length < 4) return null;
  let best: string | null = null;
  let bd = 2;
  let tie = false;
  for (const c of ALL_CONTRAST) {
    if (c[0] !== w[0] || Math.abs(c.length - w.length) > 1) continue;
    const d = levenshtein(w, c);
    if (d < bd) [best, bd, tie] = [c, d, false];
    else if (d === bd) tie = true;
  }
  return bd <= 1 && !tie ? best : null;
}
const ORDINAL = ['zero', 'first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth'];

/** lower case, no accents, no punctuation, synonyms unified, filler words (left, muscle...) dropped */
const ROMAN = ['i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x', 'xi', 'xii'];

export function normalize(s: string): string {
  let t = s
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase()
    .replace(/[-_/]/g, ' ');
  for (const [re, by] of SYNONYMS) t = t.replace(re, by);
  // roman numerals (segment II, CN VI) and digits both become ordinal words
  t = t.replace(/\b(i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\b/g, (m) => String(ROMAN.indexOf(m) + 1));
  t = t.replace(/\b(\d{1,2})\b/g, (m, d) => ORDINAL[Number(d)] ?? m);
  t = t.replace(/[^a-z0-9 ]+/g, ' ');
  return t
    .split(/\s+/)
    .filter((w) => w && !DROP.has(w))
    .join(' ');
}

export function levenshtein(a: string, b: string): number {
  if (a === b) return 0;
  if (!a.length) return b.length;
  if (!b.length) return a.length;
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    prev = cur;
  }
  return prev[b.length];
}

/** 0 (identical) .. 1: edit distance relative to the expected length, also trying the words in any order */
function distance(answer: string, expected: string): number {
  const d1 = levenshtein(answer, expected);
  const sort = (s: string) => s.split(' ').sort().join(' ');
  const d2 = levenshtein(sort(answer), sort(expected));
  return Math.min(d1, d2) / Math.max(expected.length, 1);
}

/** The whole structure a part belongs to: "Acromial part of deltoid" -> "deltoid". */
export function parentName(name: string): string | null {
  const m = name.match(/^(?:.+? )?(?:part|head|belly|portion|fibres|fibers|segment|lobe|branch|tributary) of (?:the )?(.+)$/i);
  return m ? m[1] : null;
}

/** "Fibularis (peroneus) longus" -> itself, "Fibularis longus", "peroneus longus" */
export function nameVariants(name: string): string[] {
  const out = [name];
  const m = name.match(/^(.*?)(\S+) \(([^)]+)\)(.*)$/);
  if (m) out.push(`${m[1]}${m[2]}${m[4]}`, `${m[1]}${m[3]}${m[4]}`);
  return out;
}

export interface NameVerdict {
  /** 1 right, 0.5 partly right (the whole muscle for one of its parts), 0 wrong */
  score: number;
  /** spelling was off but close enough */
  typo: boolean;
  /** wrong but close (shown as a hint) */
  close: boolean;
}

/**
 * Typed name against the expected names (first = the structure's own name, then accepted
 * alternatives). Small typos pass; naming the whole muscle for one of its parts gets half.
 */
export function checkName(answer: string, names: string[], rivals: string[] = []): NameVerdict {
  const a = normalize(answer);
  // a misspelling counts only if no other structure is as close to it (axillary vs maxillary, molar vs premolar)
  const own = new Set(names.flatMap(nameVariants).map(normalize));
  const rivalNear = (d: number) => rivals.some((r) => {
    const rn = normalize(r);
    return !own.has(rn) && Math.abs(rn.length - a.length) <= d * Math.max(rn.length, 1) + 1 && distance(a, rn) <= d + 1e-9;
  });
  if (!a) return { score: 0, typo: false, close: false };
  const ok = (d: number, len: number) => d * len <= Math.max(1, Math.floor(len * 0.15));
  // numbers (segment II, third rib) and contrast words (major / minor) are not typos: they must match
  const ordinals = new Set(Object.values(ORDINAL));
  const sig = (x: string) =>
    x.split(' ').map((w) => (/^\d+$/.test(w) || ordinals.has(w) ? w : contrastWord(w))).filter(Boolean).sort().join(' ');
  const as = sig(a);
  // "common carotid" for the common carotid artery: the kind of structure may be left out
  const KIND = /\b(artery|arteries|vein|veins|nerve|nerves|sinus|ligament|tendon|gland|cartilage|bone)\b/;
  const bare = (x: string) => x.replace(new RegExp(KIND, 'g'), '').replace(/\s+/g, ' ').trim();
  let best = 1;
  for (const n of names.flatMap(nameVariants)) {
    const full = normalize(n);
    for (const nn of KIND.test(a) || !KIND.test(full) ? [full] : [full, bare(full)]) {
      const d = distance(a, nn);
      best = Math.min(best, d);
      if (ok(d, nn.length) && sig(nn) === as && (d === 0 || !rivalNear(d))) return { score: 1, typo: d > 0, close: false };
    }
  }
  const parent = parentName(names[0]);
  if (parent) {
    const pn = normalize(parent);
    const d = distance(a, pn);
    if (ok(d, pn.length) && sig(pn) === as && (d === 0 || !rivalNear(d))) return { score: 0.5, typo: d > 0, close: false };
  }
  return { score: 0, typo: false, close: best < 0.34 };
}

/** A fact to name: alternatives of stems that must all appear in one clause of the answer. */
export interface KeyedFact {
  label: string;
  keys: string[][];
}

const ACTION = /\b(flex|exten|abduct|adduct|rotat|elevat|depress|pronat|supinat|invert|evert|inver|ever|protract|retract|dorsiflex|plantarflex|deviat|oppos)\w*/g;
const JOINT = /\b(hip|knee|ankle|shoulder|elbow|wrist|arm|thigh|leg|foot|feet|hand|fingers?|thumb|toes?|digits?|trunk|spine|spinal|vertebral|neck|head|scapula|mandible|jaw|eye|eyeball|forearm|hallux|metacarpophalangeal|interphalangeal|mcp|pip|dip)\b/g;
const ORD_WORDS = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth'];

/** Clauses of a free-text answer: split on commas, semicolons, "+", new lines; and on "and" when
 * both sides are movements ("hip flexion and knee extension"), a side lacking the joint or the
 * movement borrowing it from its neighbour ("flexion and adduction of the shoulder"). */
export function clauses(answer: string): string[] {
  const out: string[] = [];
  const text = answer
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase()
    .replace(/peroneal/g, 'fibular')
    // cranial nerve numbers: "cn 7", "7th cranial nerve", "seventh cranial nerve" -> roman
    .replace(/\bcn\s*(\d{1,2})\b/g, (_, d) => `cn ${ROMAN[Number(d) - 1] ?? d}`)
    .replace(/\b(\d{1,2})(st|nd|rd|th)?(?= cranial)/g, (_, d) => ROMAN[Number(d) - 1] ?? d)
    .replace(new RegExp(`\\b(${ORD_WORDS.join('|')})(?= cranial)`, 'g'), (w) => ROMAN[ORD_WORDS.indexOf(w)]);
  for (const c of text.split(/[,;\n+]/).map((s) => s.trim()).filter(Boolean)) {
    const pieces = c.split(/\band\b|&/).map((s) => s.trim()).filter(Boolean);
    const acts = pieces.map((p) => p.match(ACTION) ?? []);
    const joints = pieces.map((p) => p.match(JOINT) ?? []);
    if (pieces.length < 2 || pieces.some((_, k) => !acts[k].length && !joints[k].length)) {
      out.push(c);
      continue;
    }
    const near = (k: number, of: string[][]) => {
      for (let d = 1; d < pieces.length; d++) for (const j of [k + d, k - d]) if (of[j]?.length) return of[j];
      return [];
    };
    pieces.forEach((p, k) => out.push([p, ...(acts[k].length ? [] : near(k, acts)), ...(joints[k].length ? [] : near(k, joints))].join(' ')));
  }
  return out;
}

function stemIn(stem: string, words: string[]): boolean {
  const s = stem.toLowerCase();
  // roman numerals and very short stems: whole words only (cn VI is not cn VII)
  if (/^[ivxl]+$/.test(s) || s.length <= 2) return words.includes(s);
  // a stem matches the start of a word (or the whole of a short one), or anywhere in a long word
  // with a one-letter slip allowed for stems of 6+ letters
  // (the slip keeps the first three letters and the last: adduct is not a slip of abduct, nor medial of median)
  return words.some(
    (w) =>
      w.startsWith(s) ||
      (s.length >= 4 && w.includes(s)) ||
      (s.length >= 6 && w.length >= s.length - 1 && w.slice(0, 3) === s.slice(0, 3) && w[s.length - 1] === s[s.length - 1] && levenshtein(w.slice(0, s.length), s) <= 1),
  );
}

/** Which facts the answer names (each clause may name several facts). */
export function checkFacts(answer: string, facts: KeyedFact[]): boolean[] {
  const cs = clauses(answer).map((c) => c.split(/[^a-z0-9]+/).filter(Boolean));
  const all = cs.flat();
  return facts.map((f) => f.keys.some((alt) => cs.some((words) => alt.every((st) => stemIn(st, words))) || (alt.length === 1 && stemIn(alt[0], all))));
}
