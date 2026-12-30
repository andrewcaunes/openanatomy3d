/** Short Wikipedia summaries for human structures (CC BY-SA), cached in memory + sessionStorage. */
export interface WikiSummary {
  title: string;
  extract: string;
  url: string;
  thumb?: string;
}

const mem = new Map<string, Promise<WikiSummary | null>>();
const STORE = 'wiki4:';
const ANATOMY = /\b(anatom|muscl|bones?\b|arter|vein|nerv|organs?\b|human body|tissue|gland|brain|skull|cartilag|ligament|tendon|vertebra|spinal|spine|ventric|lobes?\b|cortex|cortical|nucle|gyrus|sulcus|ducts?\b|vessel|sinus|limb|foot|feet|hand|eyes?\b|eyeball|ears?\b|intestin|thora|abdom|pelvi|cranial|plexus|lymph|digest|respirat|urinar|reproduct|endocrin|skelet|carpal|tarsal|stern|ribs?\b|ganglion|fascia|mesenter|colon|bladder|kidney|liver|heart|lungs?\b|laryn|pharyn|tongue|tooth|teeth|genital|blood|cerebr|cerebell|retina|uvea|orbit)/i;
const API = 'https://en.wikipedia.org/api/rest_v1/page/summary/';
const GENERIC = new Set(['left', 'right', 'muscle', 'muscles', 'bone', 'bones', 'anatomy', 'artery', 'arteries', 'vein', 'veins', 'nerve', 'nerves', 'part', 'branch', 'branches', 'head', 'body', 'human']);

async function summary(title: string): Promise<WikiSummary | null> {
  const r = await fetch(API + encodeURIComponent(title.replace(/ /g, '_')) + '?redirect=true');
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(`wikipedia ${r.status}`);   // busy (429...): try again later, do not remember "none"
  const j = await r.json();
  if (/^(index|list|outline|glossary) of /i.test(j.title ?? '')) return null;
  if (j.type === 'disambiguation' || !j.extract || /\bmay (also )?refer to\b/i.test(j.extract.slice(0, 200))) return null;
  // the article must be about the body: not "Atlas" the book of maps, "Radius" the geometry, "Nasalis" the monkey
  if (!ANATOMY.test(j.extract.slice(0, 400))) return null;
  return { title: j.title, extract: j.extract, url: j.content_urls?.desktop?.page, thumb: j.thumbnail?.source };
}

async function search(q: string): Promise<string | null> {
  const u = `https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&origin=*&srlimit=1&srsearch=${encodeURIComponent(q + ' anatomy')}`;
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

export function wikiSummary(name: string): Promise<WikiSummary | null> {
  const key = name.toLowerCase();
  let p = mem.get(key);
  if (p) return p;
  p = (async () => {
    try {
      const cached = sessionStorage.getItem(STORE + key);
      if (cached) return JSON.parse(cached);
    } catch {}
    let res: WikiSummary | null = null;
    try {
      // the name itself, then the anatomical article of that name ("Lens (anatomy)", "Nasalis muscle")
      const tries = candidates(name).flatMap((c, k) => (k === 0 ? [c, `${c} (anatomy)`, `${c} muscle`, `${c} bone`] : [c]));
      for (const c of tries) {
        res = await summary(c);
        if (res) break;
      }
      if (!res) {
        // a search hit only if it shares a word with the name (not "Atlas" for the cervical rotators)
        const t = await search(candidates(name)[0]);
        const stems = (x: string) => x.toLowerCase().split(/[^a-z]+/).filter((w) => w.length > 3 && !GENERIC.has(w)).map((w) => w.slice(0, 5));
        const own = new Set(stems(name));
        if (t && stems(t).some((w) => own.has(w))) res = await summary(t);
      }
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
