/** Answer checking for the quizzes: forgiving name matching and fact (keyword) matching.
 * In French, an answer is right if it names the structure in French (current or traditional name)
 * or in English: each language is checked with its own rules (FR below), the better verdict wins. */
import { LANG, factFr, namesFr, tn } from '../i18n';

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
  [/\b(lats|lat dorsi)\b/g, 'latissimus dorsi'],
  [/\blat\b/g, 'lateral'],
  [/\bmed\b/g, 'medial'],
  [/\bpecs?\b/g, 'pectoralis'],
  [/\btraps?\b/g, 'trapezius'],
  [/\bglutes?\b/g, 'gluteus'],
  [/\bdelts?\b/g, 'deltoid'],
  [/\bintervertebral dis[ck]\b/g, 'intervertebral disk'],
  [/\bdisc\b/g, 'disk'],
  [/\bmetacarpals?\b/g, 'metacarpal'],
  [/\bmetatarsals?\b/g, 'metatarsal'],
  [/\b(\d{1,2})(st|nd|rd|th)\b/g, '$1'],
  // supra- / infra- / sub- change the structure (suprascapular is not subscapular): make them words of their own
  [/\b(supra|infra|sub)(?=[a-z]{3,})/g, '$1 '],
  // T12, C7, L5
  [/\bt(\d{1,2})\b/g, 'thoracic vertebra $1'],
  [/\bc1\b/g, 'atlas'],
  [/\bc2\b/g, 'axis'],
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
  ['internus', 'externus'], ['interni', 'externi'], ['trapezium', 'trapezius', 'trapezoid'], ['basilar', 'basilic'],
  ['cerebral', 'cerebellar'], ['ileal', 'iliac'], ['carotid', 'parotid'], ['malleus', 'malleolus'], ['supra', 'infra', 'sub'],
  ['axillary', 'maxillary'], ['lingual', 'lingular'], ['carpal', 'tarsal'], ['perineal', 'peroneal'],
  ['precommunicating', 'postcommunicating'], ['molar', 'premolar'], ['brachial', 'bronchial', 'antebrachial'], ['cochlear', 'trochlear'], ['splenic', 'splenial'],
];
const contrastMap = (groups: string[][]) => {
  const m = new Map<string, string[][]>();
  for (const g of groups) for (const w of g) m.set(w, [...(m.get(w) ?? []), g]);
  return m;
};
const CONTRAST_OF = contrastMap(CONTRASTS);

/** the rules of one language for name matching */
interface Profile {
  drop: Set<string>;
  synonyms: [RegExp, string][];
  contrastOf: Map<string, string[][]>;
  allContrast: string[];
  /** the kind of structure, which may be left out ("common carotid" for the common carotid artery) */
  kind: RegExp;
  /** one spelling for the forms of a word (French: gender and number) */
  fold?: (w: string) => string;
}
const EN: Profile = {
  drop: DROP,
  synonyms: SYNONYMS,
  contrastOf: CONTRAST_OF,
  allContrast: [...CONTRAST_OF.keys()],
  kind: /\b(artery|arteries|vein|veins|nerve|nerves|sinus|ligament|tendon|gland|cartilage|bone|trunk)\b/,
};

// French ----------------------------------------------------------------------------------------
/** "supérieures", "supérieure" -> "superieur"; "latéraux" -> "lateral" (the word is already unaccented) */
function foldFr(w: string): string {
  if (w.length > 4 && w.endsWith('aux')) w = w.slice(0, -3) + 'al';
  if (w.length > 3 && /[sx]$/.test(w)) w = w.slice(0, -1);
  if (w.length > 3 && w.endsWith('e')) w = w.slice(0, -1);
  return FOLD_FIX[w] ?? w;
}
const FOLD_FIX: Record<string, string> = { longu: 'long', bref: 'brev', gross: 'gros', fraich: 'frai' };
const unaccent = (s: string) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/œ/g, 'oe').replace(/æ/g, 'ae').toLowerCase();
const ORD_FR = ['premier|premiere|1er|1re|1ere', 'deuxieme|second|seconde|2nd|2nde', 'troisieme', 'quatrieme', 'cinquieme', 'sixieme', 'septieme', 'huitieme', 'neuvieme', 'dixieme', 'onzieme', 'douzieme'];
const SYNONYMS_FR: [RegExp, string][] = [
  ...ORD_FR.map((w, i): [RegExp, string] => [new RegExp(`\\b(${w})\\b`, 'g'), String(i + 1)]),
  [/\b(\d{1,2})(e|eme|er|re|ere|nd|nde)\b/g, '$1'],
  [/\bm\.\s*/g, ''],
  [/\bmusculus\b/g, ''],
  [/\bscm\b/g, 'sternocleidomastoidien'],
  [/\btfl\b/g, 'tenseur du fascia lata'],
  [/\bpecs?\b/g, 'pectoral'],
  [/\bperoniers?\b/g, 'fibulaire'],
  // sus- and sous- are supra- and sub- (the infra-épineux keeps its old name "sous-épineux" as an alternative)
  [/\b(supra|infra|sub|sous|sus)(?=[a-z]{3,})/g, '$1 '],
  [/\bsus\b/g, 'supra'],
  [/\bsous\b/g, 'sub'],
  // T12, C7, L5
  [/\bt(\d{1,2})\b/g, 'vertebre thoracique $1'],
  [/\bc1\b/g, 'atlas'],
  [/\bc2\b/g, 'axis'],
  [/\bc(\d)\b/g, 'vertebre cervicale $1'],
  [/\bl(\d)\b/g, 'vertebre lombaire $1'],
];
const CONTRASTS_FR: string[][] = [
  ['supérieur', 'inférieur'], ['antérieur', 'postérieur'], ['interne', 'externe'], ['médial', 'latéral', 'intermédiaire'],
  ['majeur', 'mineur'], ['grand', 'moyen', 'petit'], ['gros', 'petit'], ['long', 'court'], ['biceps', 'triceps', 'quadriceps'],
  ['abducteur', 'adducteur'], ['fléchisseur', 'extenseur'], ['supinateur', 'pronateur'], ['élévateur', 'abaisseur'], ['pouce', 'hallux'],
  ['métacarpien', 'métatarsien'], ['index', 'majeur', 'annulaire', 'auriculaire'], ['condyle', 'épicondyle'], ['ilium', 'iléon'],
  ['radial', 'ulnaire'], ['profond', 'superficiel'], ['proximal', 'distal'], ['ascendant', 'descendant', 'transverse', 'sigmoïde'],
  ['oblique', 'transverse'], ['commun', 'interne', 'externe'], ['veine', 'artère', 'nerf'], ['main', 'pied'], ['palmaire', 'plantaire', 'dorsal'],
  ['tibial', 'fibulaire'], ['ulna', 'radius'], ['tibia', 'fibula'], ['humérus', 'fémur'], ['scapula', 'clavicule'],
  ['ventricule', 'atrium', 'oreillette'], ['trapèze', 'trapézoïde'], ['basilaire', 'basilique'], ['cérébral', 'cérébelleux'],
  ['iléal', 'iliaque'], ['carotide', 'parotide'], ['axillaire', 'maxillaire'], ['lingual', 'lingulaire'], ['carpien', 'tarsien'],
  ['précommunicant', 'postcommunicant'], ['molaire', 'prémolaire'], ['brachial', 'bronchique', 'antébrachial'], ['cochléaire', 'trochléaire'],
  ['splénique', 'splénial'], ['supra', 'infra', 'sub'], ['primaire', 'secondaire'], ['cervical', 'thoracique', 'lombaire', 'sacral'],
  ['tête', 'col', 'corps'], ['frontal', 'pariétal', 'temporal', 'occipital'],
].map((g) => g.map((w) => foldFr(unaccent(w))));
const CONTRAST_OF_FR = contrastMap(CONTRASTS_FR);
const FR: Profile = {
  drop: new Set(['le', 'la', 'l', 'de', 'du', 'd', 'un', 'une', 'des', 'les', 'et', 'en', 'au', 'aux', 'a', 'muscl', 'm', 'mm', 'os', 'gauch', 'ensembl']),   // folded forms
  synonyms: SYNONYMS_FR,
  contrastOf: CONTRAST_OF_FR,
  allContrast: [...CONTRAST_OF_FR.keys()],
  kind: /\b(arter|vein|nerf|sinu|ligament|tendon|gland|cartilag|tronc)\b/,
  fold: foldFr,
};
/** the contrast word a typed word stands for: itself, or the one it is a one-letter slip of (closer than to any rival) */
function contrastWord(w: string, P: Profile = EN): string | null {
  if (P.contrastOf.has(w)) return w;
  if (w.length < 4) return null;
  let best: string | null = null;
  let bd = 2;
  let tie = false;
  for (const c of P.allContrast) {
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

export function normalize(s: string, P: Profile = EN): string {
  // French compounds are one word whether typed with hyphens or not: "sterno-cléido-mastoïdien"
  let t = unaccent(s);
  t = P === FR ? t.replace(/(\w)-(?=\w)/g, '$1').replace(/[-_/'’]/g, ' ') : t.replace(/[-_/]/g, ' ');
  for (const [re, by] of P.synonyms) t = t.replace(re, by);
  // roman numerals (segment II, CN VI) and digits both become ordinal words
  t = t.replace(/\b(i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\b/g, (m) => String(ROMAN.indexOf(m) + 1));
  t = t.replace(/\b(\d{1,2})\b/g, (m, d) => ORDINAL[Number(d)] ?? m);
  t = t.replace(/[^a-z0-9 ]+/g, ' ');
  let words = t.split(/\s+/).filter(Boolean);
  if (P.fold) words = words.map(P.fold);
  // French: the side word ends the name ("droit fémoral droit"); "droit" elsewhere is part of the name
  if (P === FR) while (words.length && /^(gauch|droit)$/.test(words[words.length - 1])) words.pop();   // (folded: gauche, droite)
  return words.filter((w) => !P.drop.has(w)).join(' ');
}

const normalizeP = (s: string, P: Profile) => normalize(s, P);
const parentNameP = (s: string, P: Profile) => parentName(s, P);
const nameVariantsAll = (s: string) => nameVariants(s);
const contrastWordP = (w: string, P: Profile) => contrastWord(w, P);

/** edit distance where swapping two neighbouring letters counts as one slip (brachailis, brachialis) */
export function levenshtein(a: string, b: string): number {
  if (a === b) return 0;
  if (!a.length) return b.length;
  if (!b.length) return a.length;
  let prev2: number[] = [];
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) cur[j] = Math.min(cur[j], prev2[j - 2] + 1);
    }
    prev2 = prev;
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

/** A typo misspells words, it never swaps one for another (premolar for molar, splenial for splenic):
 * every word on each side must be a near spelling of a word on the other (or of two run together). */
function sameWords(a: string, b: string): boolean {
  if (a.replace(/ /g, '') === b.replace(/ /g, '')) return true;   // "sterno cleido mastoidien" / "sternocleidomastoidien"
  const near = (w: string, e: string) => levenshtein(w, e) <= Math.max(1, Math.floor(e.length / 4));
  // word k of `from` is fine if it is near a word of `to`, near two of them run together,
  // or if it run together with its neighbour is near a word of `to` (thoraco acromial / thoracoacromial)
  const covered = (from: string[], to: string[]) =>
    from.every((w, k) =>
      to.some((e, m) => near(w, e) || (m + 1 < to.length && near(w, e + to[m + 1]))) ||
      to.some((e) => (k + 1 < from.length && near(w + from[k + 1], e)) || (k > 0 && near(from[k - 1] + w, e))),
    );
  const A = a.split(' ').filter(Boolean);
  const B = b.split(' ').filter(Boolean);
  return covered(A, B) && covered(B, A);
}

/** The whole structure a part belongs to: "Acromial part of deltoid" -> "deltoid". */
export function parentName(name: string, P: Profile = EN): string | null {
  if (P === FR) {
    // "Partie abdominale du grand pectoral" -> "grand pectoral"
    const f = name.match(/^(?:partie|chef|ventre|portion|fibres|faisceau|segment|lobe|branche|rameau|affluent)\b.*?\s(?:du|de la|de l'|des|d')\s*(.+)$/i);
    return f ? f[1] : null;
  }
  const m = name.match(/^(?:.+? )?(?:part|head|belly|portion|fibres|fibers|segment|lobe|branch|tributary) of (?:the )?(.+)$/i);
  return m ? m[1] : null;
}

/** "Fibularis (peroneus) longus" -> itself, "Fibularis longus", "peroneus longus" */
export function nameVariants(name: string): string[] {
  const out = [name];
  const m = name.match(/^(.*?)(\S+) \(([^)]+)\)(.*)$/);
  if (m) out.push(`${m[1]}${m[2]}${m[4]}`, `${m[1]}${m[3]}${m[4]}`);
  // "Facial nerve VII": also "facial nerve", "cranial nerve VII", "CN VII"
  const cn = name.match(/^(.+ nerve) ([IVX]+)$/);
  if (cn) out.push(cn[1], `cranial nerve ${cn[2]}`, `CN ${cn[2]}`);
  // "Nerf facial (VII)", "Nerf facial gauche VII": also "nerf facial", "nerf crânien VII", "NC VII"
  const nf = name.match(/^(Nerf .+?)\s*\(?([IVX]+)\)?(\s+(?:gauche|droite?))?$/);
  if (nf) out.push(nf[1] + (nf[3] ?? ''), `nerf crânien ${nf[2]}`, `NC ${nf[2]}`);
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
  const en = checkNameIn(answer, names, rivals, EN);
  if (LANG !== 'fr' || en.score === 1) return en;
  const frNames = [...new Set(names.flatMap((n) => { const f = namesFr(n); return f.length ? f : [tn(n)]; }))];
  const fr = checkNameIn(answer, frNames, rivals.map(tn), FR);
  if (fr.score !== en.score) return fr.score > en.score ? fr : en;
  return { score: fr.score, typo: fr.typo && en.typo, close: fr.close || en.close };
}

function checkNameIn(answer: string, names: string[], rivals: string[], P: Profile): NameVerdict {
  const normalize = (x: string) => normalizeP(x, P);
  const nameVariants = (x: string) => nameVariantsAll(x);
  const parentName = (x: string) => parentNameP(x, P);
  const CONTRAST_OF = P.contrastOf;
  const contrastWord = (w: string) => contrastWordP(w, P);
  const a = normalize(answer);
  // a misspelling counts only if no other structure is as close to it (axillary vs maxillary, molar vs premolar)
  const own = new Set(names.flatMap(nameVariants).map(normalize));
  const rivalNear = (d: number) => rivals.some((r) => {
    const rn = normalize(r);
    return !own.has(rn) && Math.abs(rn.length - a.length) <= d * Math.max(rn.length, 1) + 1 && distance(a, rn) <= d + 1e-9;
  });
  if (!a) return { score: 0, typo: false, close: false };
  // the exact name of another structure is that structure (the words in another order included:
  // the superior branch of the medial segmental artery is not the medial branch of the superior one)
  const par = parentName(names[0]);
  if (!own.has(a) && (!par || normalize(par) !== a) && rivals.some((r) => normalize(r) === a)) return { score: 0, typo: false, close: true };
  const ok = (d: number, len: number) => d * len <= Math.max(1, Math.floor(len * 0.15));
  // numbers (segment II, third rib) and contrast words (major / minor) are not typos: they must match
  const ordinals = new Set(Object.values(ORDINAL));
  const keyOf = (w: string) => (/^\d+$/.test(w) || ordinals.has(w) ? w : contrastWord(w));
  // each number / contrast word of the name is in the answer (or misspelt by a letter, "scaplae" for
  // "scapulae", "eigth" for "eighth"), and the answer names no other one
  const sigMatch = (x: string, nn: string) => {
    const words = nn.split(' ');
    const exact = (w: string) => CONTRAST_OF.has(w) || /^\d+$/.test(w) || ordinals.has(w);
    // a word one slip from a contrast word is that word, unless it is as near a plain word of the name
    // ("digtal" in "palmar digital artery" is digital, not distal)
    const A = x.split(' ').map((w) => ({ w, k: !exact(w) && words.some((e) => !keyOf(e) && levenshtein(w, e) <= 1) ? null : keyOf(w) }));
    const E = words.map((w) => ({ w, k: keyOf(w) })).filter((e) => e.k);
    const used = new Set<number>();
    const left = E.filter((e) => {
      const i = A.findIndex((y, j) => !used.has(j) && y.k === e.k);
      if (i >= 0) used.add(i);
      return i < 0;
    });
    for (const e of left) {
      const i = A.findIndex((y, j) => !used.has(j) && !y.k && y.w.length >= 4 && levenshtein(y.w, e.w) <= 1);
      if (i < 0) return false;
      used.add(i);
    }
    return A.every((y, j) => !y.k || used.has(j));
  };
  // "common carotid" for the common carotid artery: the kind of structure may be left out
  const KIND = P.kind;
  const bare = (x: string) => x.replace(new RegExp(KIND, 'g'), '').replace(/\s+/g, ' ').trim();
  let best = 1;
  for (const n of names.flatMap(nameVariants)) {
    const full = normalize(n);
    for (const nn of KIND.test(a) || !KIND.test(full) ? [full] : [full, bare(full)]) {
      const d = distance(a, nn);
      best = Math.min(best, d);
      if (ok(d, nn.length) && sigMatch(a, nn) && (d === 0 || (sameWords(a, nn) && !rivalNear(d)))) return { score: 1, typo: d > 0, close: false };
    }
  }
  const parent = parentName(names[0]);
  if (parent) {
    const pn = normalize(parent);
    const d = distance(a, pn);
    if (ok(d, pn.length) && sigMatch(a, pn) && (d === 0 || (sameWords(a, pn) && !rivalNear(d)))) return { score: 0.5, typo: d > 0, close: false };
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
    .replace(/\bcranial nerves?\s*(\d{1,2})\b/g, (_, d) => `cranial nerve ${ROMAN[Number(d) - 1] ?? d}`)
    .replace(/\b(\d{1,2})(st|nd|rd|th)?(?= cranial)/g, (_, d) => ROMAN[Number(d) - 1] ?? d)
    .replace(new RegExp(`\\b(${ORD_WORDS.join('|')})(?= cranial)`, 'g'), (w) => ROMAN[ORD_WORDS.indexOf(w)]);
  // a list in brackets stays with its clause: "extension of the thumb (IP, MCP, CMC)"
  const flat = text.replace(/\(([^)]*)\)/g, (_, x: string) => `(${x.replace(/[,;+]/g, ' ')})`);
  for (const c of flat.split(/[,;\n+]/).map((s) => s.trim()).filter(Boolean)) {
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
  // "!marginal": the word must NOT be there (the marginal mandibular branch is the facial nerve's)
  if (stem.startsWith('!')) return !stemIn(stem.slice(1), words);
  const s = stem.toLowerCase();
  // roman numerals and very short stems: whole words only (cn VI is not cn VII)
  if (/^(i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)$/.test(s) || s.length <= 2) return words.includes(s);   // not "ili" (iliac)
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

/** movements and their opposites: an answer naming the opposite movement never names the fact */
const MOVES: [string, RegExp][] = [
  ['dorsiflex', /dorsi\s?flex/], ['plantarflex', /plantar\s?flex/],
  ['latflex', /lateral(ly)?\s+(flex|bend)|side\s?bend/],
  ['mrot', /(medial|internal)(ly)?\s+rotat/], ['lrot', /(lateral|external)(ly)?\s+rotat/],
  ['rdev', /radial(ly)?\s+deviat/], ['udev', /ulnar(ly)?\s+deviat/],
  ['flex', /flex/], ['exten', /exten/], ['abduct', /abduct/], ['adduct', /adduct/],
  ['elevat', /elevat|\braise/], ['depress', /depress|\blower/], ['pronat', /pronat/], ['supinat', /supinat/],
  ['inver', /\binver/], ['ever', /\bever(t|s|si)/], ['protract', /protra/], ['retract', /retra/],
];
const OPPOSITE: Record<string, string[]> = {
  dorsiflex: ['plantarflex'], plantarflex: ['dorsiflex'], mrot: ['lrot'], lrot: ['mrot'], rdev: ['udev'], udev: ['rdev'],
  flex: ['exten', 'latflex'], exten: ['flex'], latflex: ['flex'], abduct: ['adduct'], adduct: ['abduct'], elevat: ['depress'], depress: ['elevat'],
  pronat: ['supinat'], supinat: ['pronat'], inver: ['ever'], ever: ['inver'], protract: ['retract'], retract: ['protract'],
  sonlat: ['sonmed'], sonmed: ['sonlat'], intors: ['extors'], extors: ['intors'],
};
/** the movements a text names (not muscle names such as "adductor", nor states such as "the flexed knee") */
export function movesOf(text: string): Set<string> {
  let t = ` ${text.toLowerCase()} `.replace(/\b\w+(or|ors|ores|oris)\b/g, ' ').replace(/\b(flexed|extended|elevated|depressed|abducted|adducted|pronated|supinated|everted|inverted|protracted|retracted)\b/g, ' ');
  const out = new Set<string>();
  for (const [id, re] of MOVES) {
    const g = new RegExp(re.source, 'g');
    if (g.test(t)) {
      out.add(id);
      t = t.replace(g, ' ');   // dorsiflexion is not also a flexion
    }
  }
  return out;
}

// French facts ------------------------------------------------------------------------------------
const ACTION_FR = /\b(flex|flech|exten|etend|abduct|adduct|rotat|tourn|elev|abaiss|pronat|supinat|invers|evers|antepuls|retropuls|protract|retract|inclin|devi|opposi|ecart|rapproch)\w*/g;
const JOINT_FR = /\b(hanche|genou|cheville|epaule|coude|poignet|bras|cuisse|jambe|pied|main|doigts?|pouce|orteils?|tronc|rachis|colonne|vertebral\w*|cou|tete|scapula|omoplate|mandibule|machoire|oeil|globe|hallux|metacarpo\w*|interphalang\w*|mcp|ip|ipp|ipd)\b/g;
const ORD_WORDS_FR = ['premier', 'deuxieme', 'troisieme', 'quatrieme', 'cinquieme', 'sixieme', 'septieme', 'huitieme', 'neuvieme', 'dixieme', 'onzieme', 'douzieme'];

/** clauses() for a French answer: the same cuts, with " et " for "and" */
export function clausesFr(answer: string): string[] {
  const text = unaccent(answer)
    .replace(/['’-]/g, ' ')
    // cranial nerve numbers: "nc 7", "nerf crânien 7", "7e nerf crânien", "septième nerf crânien" -> roman
    .replace(/\bnc\s*(\d{1,2})\b/g, (_, d) => `nc ${ROMAN[Number(d) - 1] ?? d}`)
    .replace(/\bnerfs? craniens?\s*(\d{1,2})\b/g, (_, d) => `nerf cranien ${ROMAN[Number(d) - 1] ?? d}`)
    .replace(/\b(\d{1,2})(e|eme|er|ere)?(?= nerfs? cranien)/g, (_, d) => ROMAN[Number(d) - 1] ?? d)
    .replace(new RegExp(`\\b(${ORD_WORDS_FR.join('|')})(?= nerfs? cranien)`, 'g'), (w) => ROMAN[ORD_WORDS_FR.indexOf(w)]);
  const flat = text.replace(/\(([^)]*)\)/g, (_, x: string) => `(${x.replace(/[,;+]/g, ' ')})`);
  const out: string[] = [];
  for (const c of flat.split(/[,;\n+]/).map((x) => x.trim()).filter(Boolean)) {
    const pieces = c.split(/\bet\b|&/).map((x) => x.trim()).filter(Boolean);
    const acts = pieces.map((p) => p.match(ACTION_FR) ?? []);
    const joints = pieces.map((p) => p.match(JOINT_FR) ?? []);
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

const MOVES_FR: [string, RegExp][] = [
  ['dorsiflex', /flexion\s+dorsale|dorsi\s?flex|flechi\w*\s+dorsal/], ['plantarflex', /flexion\s+plantaire|plantar\s?flex|flechi\w*\s+plantaire/],
  ['latflex', /(inclinaison|flexion)\s+lateral|incline\w*\s+lateral|lateroflex/],
  ['mrot', /rotation\s+(medial|interne|en dedans)|rotat\w*\s+(medial|interne)|(medial|interne)\w*\s+rotat|tourn\w*\s+en dedans/],
  ['lrot', /rotation\s+(lateral|externe|en dehors)|rotat\w*\s+(lateral|externe)|(lateral|externe)\w*\s+rotat|tourn\w*\s+en dehors/],
  ['rdev', /(deviation|inclinaison)\s+radial/], ['udev', /(deviation|inclinaison)\s+(ulnaire|cubital)/],
  ['sonlat', /sonnette\s+lateral|sonnette\s+externe/], ['sonmed', /sonnette\s+medial|sonnette\s+interne/],
  ['intors', /intorsion/], ['extors', /extorsion/],
  ['flex', /flex|flech/], ['exten', /exten|etend/], ['abduct', /abduct|ecart/], ['adduct', /adduct|rapproch/],
  ['elevat', /elev|souleve|hausse/], ['depress', /abaiss|depress/], ['pronat', /pronat/], ['supinat', /supinat/],
  ['inver', /\binver/], ['ever', /\bever/], ['protract', /antepuls|protract|protrus|propuls/], ['retract', /retropuls|retract|retrus|\brecul/],
];
/** movesOf() for French text */
export function movesOfFr(text: string): Set<string> {
  let t = ` ${unaccent(text)} `.replace(/\b\w+(eur|eurs|rice|rices)\b/g, ' ').replace(/\b(flechie?s?|etendue?s?)\b/g, ' ');
  const out = new Set<string>();
  for (const [id, re] of MOVES_FR) {
    const g = new RegExp(re.source, 'g');
    if (g.test(t)) {
      out.add(id);
      t = t.replace(g, ' ');
    }
  }
  return out;
}

/** "a b | c" -> [['a','b'],['c']] */
const keysOf = (s: string): string[][] => s.split('|').map((a) => a.trim().toLowerCase().split(/\s+/).filter(Boolean)).filter((a) => a.length);

/** Which facts the answer names (each clause may name several facts); in French, in either language. */
export function checkFacts(answer: string, facts: KeyedFact[]): boolean[] {
  const en = checkFactsIn(answer, facts, false);
  if (LANG !== 'fr') return en;
  const fr = facts.map((f): KeyedFact => {
    const x = factFr(f.label);
    return x ? { label: x[0], keys: keysOf(x[1]) } : { label: f.label, keys: [] };
  });
  const frHits = checkFactsIn(answer, fr, true);
  return en.map((v, i) => v || frHits[i]);
}

function checkFactsIn(answer: string, facts: KeyedFact[], fr: boolean): boolean[] {
  const movesOfL = fr ? movesOfFr : movesOf;
  const raw = fr ? clausesFr(answer) : clauses(answer);
  const cs = raw.map((c) => c.split(/[^a-z0-9]+/).filter(Boolean));
  const mv = raw.map(movesOfL);
  return facts.map((f) => {
    const own = movesOfL(f.label);
    // a clause naming the opposite movement (and not this one) does not name this fact
    const against = (k: number) => [...mv[k]].some((x) => (OPPOSITE[x] ?? []).some((o) => own.has(o))) && ![...mv[k]].some((x) => own.has(x));
    const ok = cs.filter((_, k) => !against(k));
    return f.keys.some((alt) => ok.some((words) => alt.every((st) => stemIn(st, words))));
  });
}
