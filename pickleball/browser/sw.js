// App 版的離線快取：檔案第一次用到才下載，之後就算沒有網路也能開。每個檔案用內容的雜湊區分版本，更新時只重新下載改過的。
const FILES = {} /* build.mjs 填 */, STORE = "pickle.replay", at = (f) => new URL(`${f}?v=${FILES[f]}`, self.registration.scope).href;

// 畫面先存好；分析程式比較大（約 50 MB），用到的時候再存
self.addEventListener("install", (e) => e.waitUntil(Promise.all(["index.html", "style.css", "app.js", ...Object.keys(FILES).filter((f) => /\.(woff2|webmanifest|png)$|^(picker|store|live|corners|crew|coach|tactics)\.js$|^viewer\.txt$/.test(f))].map(load))));
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  const box = await caches.open(STORE), now = new Set(Object.keys(FILES).map(at));
  await Promise.all((await box.keys()).map((r) => now.has(r.url) || box.delete(r)));
  await self.clients.claim();
})()));

async function load(f) {
  const box = await caches.open(STORE), had = await box.match(at(f)); if (had) return had;
  const r = await fetch(at(f)); if (r.ok) await box.put(at(f), r.clone()).catch(() => {}); // 空間不夠：照樣能用，只是下次要再下載
  return r;
}
self.addEventListener("fetch", (e) => {
  const u = new URL(e.request.url), root = new URL(self.registration.scope); if (e.request.method !== "GET" || u.origin !== root.origin || !u.pathname.startsWith(root.pathname)) return;
  const f = u.pathname.slice(root.pathname.length) || "index.html"; if (Object.hasOwn(FILES, f)) e.respondWith(load(f));
});
