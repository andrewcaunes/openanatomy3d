/** Short Wikipedia summaries for human structures (CC BY-SA), cached in memory + sessionStorage.
 * In French: the French Wikipedia (from the French name), else the English one. */
import { LANG, namesFr, tn, type Lang } from '../i18n';

export interface WikiSummary {
  title: string;
  extract: string;
  url: string;
  thumb?: string;
  /** language of the article */
  lang: Lang;
}

const mem = new Map<string, Promise<WikiSummary | null>>();
const STORE = 'wiki6:';
const ANATOMY = /\b(anatom|muscl|bones?\b|arter|vein|nerv|organs?\b|human body|tissue|gland|brain|skull|cartilag|ligament|tendon|vertebra|spinal|spine|ventric|lobes?\b|cortex|cortical|nucle|gyrus|sulcus|ducts?\b|vessel|sinus|limb|foot|feet|hand|eyes?\b|eyeball|ears?\b|intestin|thora|abdom|pelvi|cranial|plexus|lymph|digest|respirat|urinar|reproduct|endocrin|skelet|carpal|tarsal|stern|ribs?\b|ganglion|fascia|mesenter|colon|bladder|kidney|liver|heart|lungs?\b|laryn|pharyn|tongue|tooth|teeth|genital|blood|cerebr|cerebell|retina|uvea|orbit)/i;
/** the same test on the French article (accents removed) */
const ANATOMY_FR = /\b(anatom|muscl|os\b|osseu|arter|vein|nerf|nerv|organes?\b|corps humain|tissu|glande|cerveau|crane|cartilag|ligament|tendon|vertebr|spinal|moelle|ventric|lobes?\b|cortex|cortical|noyau|gyrus|sillon|conduit|vaisseau|sinus|membre|pied|main\b|mains\b|oeil|yeux|oreille|intestin|thora|abdom|pelvi|bassin|cranien|plexus|lymph|digest|respirat|urinai|genital|reproduct|endocrin|squelet|carpe|tarse|sternum|cotes?\b|ganglion|fascia|mesent|colon|vessie|rein|foie|coeur|poumon|laryn|pharyn|langue|dents?\b|sang|cerebr|cervelet|retine|uvee|orbite)/i;
const GENERIC = new Set(['left', 'right', 'muscle', 'muscles', 'bone', 'bones', 'anatomy', 'artery', 'arteries', 'vein', 'veins', 'nerve', 'nerves', 'part', 'branch', 'branches', 'head', 'body', 'human',
  'gauche', 'droit', 'droite', 'artere', 'arteres', 'veine', 'veines', 'nerfs', 'partie', 'branche', 'rameau', 'corps', 'humain', 'anatomie', 'faisceau']);
const fold = (s: string) => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();

async function summary(title: string, lang: Lang): Promise<WikiSummary | null> {
  const r = await fetch(`https://${lang}.wikipedia.org/api/rest_v1/page/summary/` + encodeURIComponent(title.replace(/ /g, '_')) + '?redirect=true');
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(`wikipedia ${r.status}`);   // busy (429...): try again later, do not remember "none"
  const j = await r.json();
  if (/^(index|list|outline|glossary|liste) (of|des?) /i.test(j.title ?? '')) return null;
  if (j.type === 'disambiguation' || !j.extract || /\bmay (also )?refer to\b|\bpeut (faire référence|désigner)/i.test(j.extract.slice(0, 200))) return null;
  // the article must be about the body: not "Atlas" the book of maps, "Radius" the geometry, "Nasalis" the monkey
  if (!(lang === 'fr' ? ANATOMY_FR.test(fold(j.extract.slice(0, 400))) : ANATOMY.test(j.extract.slice(0, 400)))) return null;
  return { title: j.title, extract: j.extract, url: j.content_urls?.desktop?.page, thumb: j.thumbnail?.source, lang };
}

async function search(q: string, lang: Lang): Promise<string | null> {
  const u = `https://${lang}.wikipedia.org/w/api.php?action=query&list=search&format=json&origin=*&srlimit=1&srsearch=${encodeURIComponent(q + (lang === 'fr' ? ' anatomie' : ' anatomy'))}`;
  const r = await fetch(u);
  if (!r.ok) throw new Error(`wikipedia ${r.status}`);
  const j = await r.json();
  return j.query?.search?.[0]?.title ?? null;
}

/** Candidate titles from a BodyParts3D-style name ("Lateral head of right triceps brachii"...). */
function candidates(name: string): string[] {
  const out: string[] = [];
  const clean = name.replace(/\b(left|right)\b ?/gi, '').replace(/\s+/g, ' ').trim();
  out.push(clean);
  const m = clean.match(/^(?:.*? (?:part|head|belly|portion|fibers|segment) of )(.+)$/i);
  if (m) out.push(m[1]);
  const of = clean.match(/^.+? of (.+)$/i);
  if (of) out.push(of[1]);
  return [...new Set(out.map((s) => s[0].toUpperCase() + s.slice(1)))];
}

/** Candidate French titles: the French name without its side ("Chef latéral du triceps brachial"),
 * the whole it is part of ("Triceps brachial"); muscles also as "Muscle triceps brachial". */
function candidatesFr(name: string): string[] {
  const clean = tn(name.replace(/\b(left|right)\b ?/gi, '').replace(/ \((left|right)\)$/i, '').replace(/\s+/g, ' ').trim().replace(/^./, (c) => c.toUpperCase()));
  const out = [clean];
  const m = clean.match(/^(?:partie|chef|ventre|portion|faisceau|fibres|segment)\b.*? (?:du|de la|de l'|des|d')\s*(.+)$/i);
  if (m) out.push(m[1]);
  return [...new Set(out.map((s) => s.replace(/\s+(gauche|droite?)s?\b/gi, '')).map((s) => s[0].toUpperCase() + s.slice(1)))];
}

async function lookup(name: string, lang: Lang): Promise<WikiSummary | null> {
  const cands = lang === 'fr' ? candidatesFr(name) : candidates(name);
  if (lang === 'fr' && !namesFr(name).length) return null;   // no French name (Scapula, Tibia: same spelling is fine)
  // the name itself, then the anatomical article of that name ("Lens (anatomy)", "Nasalis muscle")
  const tries = cands.flatMap((c, k) =>
    k === 0 ? (lang === 'fr' ? [c, `${c} (anatomie)`, `Muscle ${c[0].toLowerCase()}${c.slice(1)}`] : [c, `${c} (anatomy)`, `${c} muscle`, `${c} bone`]) : [c],
  );
  for (const c of tries) {
    const res = await summary(c, lang);
    if (res) return res;
  }
  // a search hit only if it shares a word with the name (not "Atlas" for the cervical rotators)
  const t = await search(cands[0], lang);
  const stems = (x: string) => fold(x).split(/[^a-z]+/).filter((w) => w.length > 3 && !GENERIC.has(w)).map((w) => w.slice(0, 5));
  const own = new Set(stems(cands[0]));
  return t && stems(t).some((w) => own.has(w)) ? summary(t, lang) : null;
}

export function wikiSummary(name: string): Promise<WikiSummary | null> {
  const key = LANG + ':' + name.toLowerCase();
  let p = mem.get(key);
  if (p) return p;
  p = (async () => {
    try {
      const cached = sessionStorage.getItem(STORE + key);
      if (cached) return JSON.parse(cached);
    } catch {}
    let res: WikiSummary | null = null;
    try {
      if (LANG !== 'en') res = await lookup(name, LANG);
      res ??= await lookup(name, 'en');
    } catch {
      mem.delete(key);   // offline or busy: no answer now, ask again next time
      return null;
    }
    try {
      sessionStorage.setItem(STORE + key, JSON.stringify(res));
    } catch {}
    return res;
  })();
  mem.set(key, p);
  return p;
}
