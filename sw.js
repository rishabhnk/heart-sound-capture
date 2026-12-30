// Heart Phone offline support (service worker).
// The saved copy opens first, so a weak or filtered connection can't leave the app half loaded. A new version is fetched in the background,
// all its files together, and only replaces the old one when every file has arrived and they belong together.
const V = '66', CACHE = 'heartphone-v' + V;      // same number as APP_VER in index.html
const FILES = ['./', 'index.html', 'dsp.js', 'afnet.json', 'murnet.json', 'picnet.json', 'segnet.json', 'segfast.json', 'voice.json', 'manifest.webmanifest',
  'icon.svg', 'icon-32.png', 'icon-192.png', 'icon-512.png', 'apple-touch-icon.png'];
const DEV = self.location.port === '8765';       // the preview on the computer always shows the newest files

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => Promise.all(FILES.map(async f => {
    const res = await fetch(f + '?v=' + V, { cache: 'reload' }); if (!res.ok) throw new Error(f + ' ' + res.status);
    if ((f === './' || f === 'index.html') && !(await res.clone().text()).includes("APP_VER = '" + V + "'")) throw new Error('page and worker are different versions');      // the browser tries again later
    await c.put(f, res);
  }))).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k.startsWith('heartphone-') && k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener('fetch', e => {
  const req = e.request;
  if (DEV || req.method !== 'GET' || new URL(req.url).origin !== self.location.origin) return;
  e.respondWith((async () => {
    const c = await caches.open(CACHE), hit = await c.match(req, { ignoreSearch: true }); if (hit) return hit;
    try { const res = await fetch(req, { cache: 'no-cache' }); if (res.status === 200) { const copy = res.clone(); e.waitUntil(c.put(req, copy).catch(() => {})); } return res; }
    catch (err) { return (req.mode === 'navigate' && await c.match('index.html')) || Response.error(); }
  })());
});
