/** Short Wikipedia summaries for human structures (CC BY-SA), cached in memory + sessionStorage. */
export interface WikiSummary {
  title: string;
  extract: string;
  url: string;
  thumb?: string;
}

const mem = new Map<string, Promise<WikiSummary | null>>();
const API = 'https://en.wikipedia.org/api/rest_v1/page/summary/';

async function summary(title: string): Promise<WikiSummary | null> {
  const r = await fetch(API + encodeURIComponent(title.replace(/ /g, '_')) + '?redirect=true');
  if (!r.ok) return null;
  const j = await r.json();
  if (j.type === 'disambiguation' || !j.extract) return null;
  return { title: j.title, extract: j.extract, url: j.content_urls?.desktop?.page, thumb: j.thumbnail?.source };
}

async function search(q: string): Promise<string | null> {
  const u = `https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&origin=*&srlimit=1&srsearch=${encodeURIComponent(q + ' anatomy')}`;
  const r = await fetch(u);
  if (!r.ok) return null;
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
      const cached = sessionStorage.getItem('wiki:' + key);
      if (cached) return JSON.parse(cached);
    } catch {}
    let res: WikiSummary | null = null;
    for (const c of candidates(name)) {
      res = await summary(c).catch(() => null);
      if (res) break;
    }
    if (!res) {
      const t = await search(candidates(name)[0]).catch(() => null);
      if (t) res = await summary(t).catch(() => null);
    }
    try {
      sessionStorage.setItem('wiki:' + key, JSON.stringify(res));
    } catch {}
    return res;
  })();
  mem.set(key, p);
  return p;
}
