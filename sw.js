// Creator App service worker: makes the app installable on Android. It caches nothing, so you always see the
// latest version; it only shows a friendly page when the server can't be reached.
self.addEventListener('install', function () { self.skipWaiting(); });
self.addEventListener('activate', function (e) { e.waitUntil(self.clients.claim()); });
self.addEventListener('fetch', function (e) {
  if (e.request.mode !== 'navigate') return;
  e.respondWith(fetch(e.request).catch(function () {
    return new Response('<!doctype html><meta name="viewport" content="width=device-width, initial-scale=1">' +
      '<body style="font-family:system-ui,sans-serif;padding:48px 24px;background:#050505;color:#F4F4F7">' +
      '<h1 style="font-size:24px">Can\'t reach Creator App</h1><p style="color:#A6A6B8;line-height:1.5">' +
      'Check that your phone has internet, then pull down or reopen the app.</p>',
      { headers: { 'Content-Type': 'text/html; charset=utf-8' } });
  }));
});
