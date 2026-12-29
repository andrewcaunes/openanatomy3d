/** Answer checking for the quizzes: forgiving name matching and fact (keyword) matching. */

const DROP = new Set(['left', 'right', 'the', 'a', 'an', 'muscle', 'muscles', 'm', 'mm', 'set', 'bone']);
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
  [/\b1st\b/g, 'first'],
  [/\b2nd\b/g, 'second'],
  [/\b3rd\b/g, 'third'],
  [/\b(\d)th\b/g, '$1'],
];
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
export function checkName(answer: string, names: string[]): NameVerdict {
  const a = normalize(answer);
  if (!a) return { score: 0, typo: false, close: false };
  const ok = (d: number, len: number) => d * len <= Math.max(1, Math.floor(len * 0.15));
  // numbers (segment II, third rib) are not typos: they must match exactly
  const ordinals = new Set(Object.values(ORDINAL));
  const nums = (x: string) => x.split(' ').filter((w) => /^\d+$/.test(w) || ordinals.has(w)).sort().join(' ');
  const an = nums(a);
  let best = 1;
  for (const n of names.flatMap(nameVariants)) {
    const nn = normalize(n);
    const d = distance(a, nn);
    best = Math.min(best, d);
    if (ok(d, nn.length) && nums(nn) === an) return { score: 1, typo: d > 0, close: false };
  }
  const parent = parentName(names[0]);
  if (parent) {
    const pn = normalize(parent);
    const d = distance(a, pn);
    if (ok(d, pn.length)) return { score: 0.5, typo: d > 0, close: false };
  }
  return { score: 0, typo: false, close: best < 0.34 };
}

/** A fact to name: alternatives of stems that must all appear in one clause of the answer. */
export interface KeyedFact {
  label: string;
  keys: string[][];
}

/** Clauses of a free-text answer: split on commas, semicolons, "and", "+", new lines. */
export function clauses(answer: string): string[] {
  return answer
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase()
    .replace(/peroneal/g, 'fibular')
    // commas, not "and": "flexion and adduction of the shoulder" is one clause about the shoulder
    .split(/[,;\n+]/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function stemIn(stem: string, words: string[]): boolean {
  const s = stem.toLowerCase();
  // roman numerals and very short stems: whole words only (cn VI is not cn VII)
  if (/^[ivxl]+$/.test(s) || s.length <= 2) return words.includes(s);
  // a stem matches the start of a word (or the whole of a short one), or anywhere in a long word
  // with a one-letter slip allowed for stems of 6+ letters
  return words.some((w) => w.startsWith(s) || (s.length >= 4 && w.includes(s)) || (s.length >= 6 && w.length >= s.length - 1 && levenshtein(w.slice(0, s.length), s) <= 1));
}

/** Which facts the answer names (each clause may name several facts). */
export function checkFacts(answer: string, facts: KeyedFact[]): boolean[] {
  const cs = clauses(answer).map((c) => c.split(/[^a-z0-9]+/).filter(Boolean));
  const all = cs.flat();
  return facts.map((f) => f.keys.some((alt) => cs.some((words) => alt.every((st) => stemIn(st, words))) || (alt.length === 1 && stemIn(alt[0], all))));
}
