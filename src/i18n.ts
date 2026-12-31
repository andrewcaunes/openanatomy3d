/**
 * Languages: English (the source) and French.
 * - Interface text: t('English text', {vars}) looks the English up in the French table (src/i18n/fr.ts).
 * - Anatomical names stay English inside the app (the quiz data refers to them); tn(name) gives the
 *   name to show. The French names (public/i18n/fr/names.json, ~4,600 entries) load with the first model.
 * - Muscle facts of the quiz: factFr(label) gives the French label and answer keys.
 * Changing the language reloads the page.
 */
import { FR_UI } from './i18n/fr';

export type Lang = 'en' | 'fr';
export const LANGS: [Lang, string][] = [
  ['en', 'English'],
  ['fr', 'Français'],
];

function initialLang(): Lang {
  const saved = localStorage.getItem('oa3d.lang');
  if (saved === 'en' || saved === 'fr') return saved;
  return navigator.language?.toLowerCase().startsWith('fr') ? 'fr' : 'en';
}
export const LANG: Lang = initialLang();
document.documentElement.lang = LANG;

export function setLang(l: Lang) {
  if (l === LANG) return;
  localStorage.setItem('oa3d.lang', l);
  location.reload();
}

const missing = new Set<string>();
/** Interface text in the current language; {name} placeholders are filled from vars. */
export function t(en: string, vars?: Record<string, string | number>): string {
  let s = en;
  if (LANG === 'fr') {
    const f = FR_UI[en];
    if (f !== undefined) s = f;
    else if (import.meta.env.DEV && !missing.has(en)) {
      missing.add(en);
      console.debug('[i18n] missing French:', JSON.stringify(en));
    }
  }
  return vars ? s.replace(/\{(\w+)\}/g, (m, k: string) => (k in vars ? String(vars[k]) : m)) : s;
}
if (import.meta.env.DEV) (window as unknown as { i18nMissing: Set<string> }).i18nMissing = missing;

// ---------------------------------------------------------------------------
// anatomical names

/** English name -> [French, agreement of the side word (m, f, mp, fp or ''), ...accepted alternatives] */
type NameEntry = [string, string, ...string[]];
let NAMES: Record<string, NameEntry> = {};
/** English fact label -> [French label, French answer keys ("a b | c")] */
let FACTS: Record<string, [string, string]> = {};
let loading: Promise<void> | null = null;

/** Load the names and facts of the current language (nothing to load in English). */
export function loadNames(base: string): Promise<void> {
  if (LANG === 'en') return Promise.resolve();
  loading ??= Promise.all([
    fetch(`${base}/i18n/${LANG}/names.json`).then((r) => (r.ok ? r.json() : {})),
    fetch(`${base}/i18n/${LANG}/facts.json`).then((r) => (r.ok ? r.json() : {})),
  ])
    .then(([n, f]) => {
      NAMES = n;
      FACTS = f;
    })
    .catch(() => {
      loading = null;   // offline: names stay English, try again with the next model
    });
  return loading;
}

const SIDE_FR: Record<string, [string, string]> = {
  m: ['gauche', 'droit'],
  f: ['gauche', 'droite'],
  mp: ['gauches', 'droits'],
  fp: ['gauches', 'droites'],
};

/** "Head of left femur" -> ["Head of femur", "left"]; "Claws (left)" -> ["Claws", "left"];
 * "Branch of left middle cerebral artery to left angular gyrus": every side word goes */
function splitSide(en: string): [string, 'left' | 'right'] | null {
  const m = en.match(/^(.+) \((left|right)\)$/);
  if (m) return [m[1], m[2] as 'left' | 'right'];
  const w = en.match(/\b(left|right)\b/i);
  if (!w) return null;
  const g = en.replace(/\b(left|right) /gi, '');
  return [g[0].toUpperCase() + g.slice(1), w[1].toLowerCase() as 'left' | 'right'];
}

function withSide(fr: string, code: string, side: 'left' | 'right'): string {
  const w = (SIDE_FR[code] ?? SIDE_FR.m)[side === 'left' ? 0 : 1];
  if (fr.includes('{s}')) return fr.replace('{s}', w);
  const m = fr.match(/^(.*?)(\s*\([^()]*\))$/);   // before a final parenthesis
  return m ? `${m[1]} ${w}${m[2]}` : `${fr} ${w}`;
}

const nameCache = new Map<string, string>();
/** The name of a structure (or category, layer, joint...) to show in the current language. */
export function tn(en: string): string {
  if (LANG === 'en' || !en) return en;
  let out = nameCache.get(en);
  if (out !== undefined) return out;
  const e = NAMES[en];
  if (e) out = e[0].replace('{s}', '').replace(/\s+/g, ' ').trim();
  else {
    const s = splitSide(en);
    const g = s && NAMES[s[0]];
    out = g ? withSide(g[0], g[1], s![1]) : en;
  }
  if (Object.keys(NAMES).length) nameCache.set(en, out);
  return out;
}

/** French names the quiz accepts for a structure: its name and the traditional ones (with the side if it has one). */
export function namesFr(en: string): string[] {
  if (LANG === 'en') return [];
  // an alternative may carry its own agreement: "Péroné|m" (the fibula is feminine, the péroné masculine)
  const alt = (a: string) => a.split('|') as [string, string?];
  const e = NAMES[en];
  if (e) return [tn(en), ...e.slice(2).map((a) => alt(a)[0].replace('{s}', '').replace(/\s+/g, ' ').trim())];
  const s = splitSide(en);
  const g = s && NAMES[s[0]];
  return g ? [tn(en), ...g.slice(2).map((a) => withSide(alt(a)[0], alt(a)[1] ?? g[1], s![1]))] : [];
}

export function hasNames(): boolean {
  return Object.keys(NAMES).length > 0;
}

/** The French label and answer keys of a muscle fact, if translated. */
export function factFr(label: string): [string, string] | undefined {
  return LANG === 'en' ? undefined : FACTS[label];
}
/** A muscle fact's label to show. */
export function tf(label: string): string {
  return factFr(label)?.[0] ?? label;
}
