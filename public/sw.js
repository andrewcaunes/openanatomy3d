// OpenAnatomy3D service worker: makes the app installable and usable offline.
// - /assets/* (content-hashed JS/CSS): cache first, never refetched.
// - everything else of ours (pages, models): revalidated with the server's ETag on every request;
//   the cached copy is served when unchanged (304) or when offline. A rebuilt model always
//   replaces its old files, so a manifest and its geometry never mix versions.
const SHELL = 'oa3d-shell-v1';
const DATA = 'oa3d-data-v1';

self.addEventListener('install', (e) => {
  self.skipWaiting();
  e.waitUntil(caches.open(SHELL).then((c) => c.addAll(['./', './manifest.webmanifest', './icons/icon-192.png'])).catch(() => {}));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith('oa3d-') && k !== SHELL && k !== DATA).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

async function cacheFirst(req) {
  const cache = await caches.open(SHELL);
  const hit = await cache.match(req);
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok) cache.put(req, res.clone());
  return res;
}

async function revalidate(req, cacheName) {
  const cache = await caches.open(cacheName);
  const hit = await cache.match(req, { ignoreSearch: req.mode === 'navigate' });
  const headers = new Headers();
  const etag = hit?.headers.get('ETag');
  const modified = hit?.headers.get('Last-Modified');
  if (etag) headers.set('If-None-Match', etag);
  else if (modified) headers.set('If-Modified-Since', modified);
  try {
    const res = await fetch(req.url, { headers, cache: 'no-store', credentials: 'same-origin' });
    if (res.status === 304 && hit) return hit;
    if (res.ok && res.status === 200) await cache.put(req.mode === 'navigate' ? './' : req, res.clone());
    return res;
  } catch (err) {
    if (hit) return hit;
    throw err;
  }
}

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET' || req.headers.has('range')) return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return; // Wikipedia summaries etc.: straight to the network
  if (url.pathname.includes('/assets/')) e.respondWith(cacheFirst(req));
  else e.respondWith(revalidate(req, url.pathname.includes('/models/') ? DATA : SHELL));
});
