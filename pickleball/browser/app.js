// 手機版介面：選影片 → 選範圍 → 即時看著它分析 → 實際影片加上球路和數據（也能換成 3D 動畫）。分析在 engine.js（Python）和 net.js（神經網路）兩種 worker 裡進行。
import { Crew } from "./crew.js";
import { Live } from "./live.js";
import { Corners } from "./corners.js";
import { Picker } from "./picker.js";
import { Store } from "./store.js";
import { brief, follow, write } from "./coach.js";
import { TEAM, TYPE, ending, tactics } from "./tactics.js";
import { games, hinted } from "./score.js";

const $ = (s, e = document) => e.querySelector(s), body = document.body, still = matchMedia("(prefers-reduced-motion:reduce)").matches;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const kmh = (mph) => Math.round(mph * 1.609), esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const about = (s) => { if (s < 55) return `${Math.max(5, Math.ceil(s / 5) * 5)} 秒`; const h = Math.round(s / 30); return h > 9 || h % 2 === 0 ? `${Math.round(h / 2)} 分鐘` : `${(h - 1) / 2} 分半`; };
const exact = (s) => ((s = Math.round(s)) < 60 ? `${s} 秒` : `${Math.floor(s / 60)} 分 ${s % 60} 秒`);
const PLAYER = new URL("./player.js", import.meta.url).href; // 逐格放映：畫面上是哪一格，數據就算到哪一刻
const V = 2; // 分析結果的時間算法改過就加一：比這個舊的紀錄，球路和畫面可能對不上
const store = await new Store().open(), live = new Live($("#live")), clip = $("#clip");

function view(name) {
  if (name !== "done") hush(); body.dataset.view = name; for (const p of document.querySelectorAll("[data-for]")) p.hidden = p.dataset.for !== name;
  clip.hidden = name !== "clip"; if (name !== "clip") $("#peek").hidden = true;
  $("#live").hidden = name !== "run" && !(name === "fail" && shape) && !(name === "done" && result.fresh); // 3D 準備好之前，先留著光繪；失敗時留著最後看到的畫面
  $("#court").hidden = name !== "place"; $("#replay").hidden = !["home", "done"].includes(name); $("#cap").hidden = name !== "home" || !demo; size(); if (name !== "home") scrollTo({ top: 0, behavior: "instant" });
}

// 上半部的高度：影片要完整看得到；分析時下面再加上球路與俯視圖
function size() {
  const v = body.dataset.view, W = innerWidth, s = $("#stage"), k = shape || 9 / 16; if (v === "home") return void (s.style.height = ""); if (v === "fail" && !shape) return void (s.style.height = "76px");
  s.style.height = `${Math.round(v === "clip" ? Math.min(W * k, innerHeight * 0.5) : v === "place" ? Math.min(W * k + 64, innerHeight * 0.58) : v === "done" && body.classList.contains("talk") ? Math.min(W * 0.64, innerHeight * 0.4) : Math.min(W * k + 76 + W * 0.44, innerHeight * 0.62))}px`;
  body.style.setProperty("--top", body.classList.contains("talk") && W < 860 ? s.style.height : "0px");
}
addEventListener("resize", size);

// ---- 回放：整個檢視器放在一個 blob 網頁裡，關掉就能把記憶體還給手機
let shape = 0, page = null, frame = null, demo = false;
const safe = (o) => JSON.stringify(o).replace(/</g, "\\u003c");
async function viewer(text, options, note, extra = "") {
  page ??= await (await fetch("./viewer.txt")).text();
  return page.replace("__TITLE__", "匹克球影片分析").replace("__DESC__", "匹克球比賽分析：球路、球速、落點和戰術紀錄貼在實際影片上，也能換成 3D 動畫。")
    .replace('<script id="replay"', () => `<script>window.__OPTS__=${safe(options)};window.__NOTE__=${safe(note || "")}</script>\n${extra}<script id="replay"`).replace("__DATA__", () => text.replace(/</g, "\\u003c"));
}
async function show(text, options = {}, note = "") {
  close(); const box = $("#replay"), f = (frame = document.createElement("iframe")), url = URL.createObjectURL(new Blob([await viewer(text, { embed: true, hero: true, ...options }, note)], { type: "text/html" }));
  if (frame !== f) return; box.classList.add("wait"); f.title = "回放"; f.src = url; f.onload = () => URL.revokeObjectURL(url); box.replaceChildren(f);
}
function close() { body.classList.remove("full"); frame?.remove(); frame = later = null; }
const ask = (m) => frame?.contentWindow?.postMessage(m, "*"), tell = (m) => { if ($("#replay").classList.contains("wait")) later = m; else ask(m); }; // 還沒載入好就先記著
let later = null;
addEventListener("message", ({ source, data }) => {
  if (!frame || source !== frame.contentWindow || !data) return;
  if (data.ready) { $("#replay").classList.remove("wait"); if (later) ask(later), (later = null); setTimeout(() => { if (body.dataset.view === "done") $("#live").hidden = true, live.stop(); }, 900); }
  if (data.close) { body.classList.remove("full"); ask(filming ? { hero: true, play: true } : { hero: true }); (filming ? $("#film") : $("#open")).focus({ preventScroll: true }); filming = false; }
  if (data.need === "file" && file && result?.own) ask({ file }); // 逐格放映、存成影片都要用到原檔
  if (data.need === "clip") hand(data.k);
  if (data.save) save(data.save.name, data.save.blob, data.save.type ?? "video/mp4").then((saved) => ask({ saved }));
  if (data.score && result) scored(result).score = data.score, result.book ? store.put(result.book) : store.runs.has(result.run.id) && store.put(result.run), board();
});
const enlarge = () => { body.classList.add("full"); tell({ hero: false, play: true }); frame?.focus(); };
let filming = false; // 從結果頁直接打開「存成影片」，關掉時要回到結果頁
$("#film").onclick = () => { filming = true; body.classList.add("full"); tell({ film: result.whole ? "best" : 1 }); frame?.focus(); }; // 整場：把精華接成一支

// ---- 首頁
async function home() {
  view("home"); list(); if (frame && demo) return;
  try { const r = await fetch("./demo.json"); if (!r.ok) throw 0; const text = await r.text(); if (body.dataset.view !== "home") return; demo = true; $("#cap").textContent = text.includes('"simulated":true') ? "示範：電腦模擬的一球" : "示範：由一段真實影片還原"; $("#cap").hidden = false; await show(text, { auto: !still, bare: true }); } catch { /* 沒有示範檔就只留背景 */ }
}
const when = (ms) => { const d = new Date(ms), n = new Date(), hm = `${d.getHours()}:${String(d.getMinutes()).padStart(2, "0")}`; return d.toDateString() === n.toDateString() ? `今天 ${hm}` : `${d.getMonth() + 1} 月 ${d.getDate()} 日`; };
let thumbs = [];
function list() {
  const runs = store.list(); $("#past").hidden = !runs.length; thumbs.forEach((u) => URL.revokeObjectURL(u)); thumbs = [];
  $("#list").replaceChildren(...runs.map((r) => {
    const e = document.createElement("div"), src = r.thumb ? URL.createObjectURL(r.thumb) : ""; if (src) thumbs.push(src); e.className = "item";
    e.innerHTML = `<img alt="" ${src ? `src="${src}"` : ""}><button class="m"><strong>${esc(r.name)}</strong><small>${r.sum.rallies > 1 || r.book ? `<b>${r.sum.rallies}</b>${r.book?.found > r.sum.rallies ? ` / <b>${r.book.found}</b>` : ""} 個回合，` : ""}<b>${r.sum.shots}</b> 拍${r.sum.top ? `，最快 <b>${kmh(r.sum.top)}</b> km/h` : ""}</small><small>${when(r.made)}</small></button><button class="x" aria-label="刪除這筆紀錄"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 6h12M8 6V4h4v2M5.500 6l.7 10h7.600l.7-10M8.500 9v4.500M11.500 9v4.500"/></svg></button>`;
    $(".m", e).onclick = async () => { const s = $("small", e), was = s.innerHTML; if (r.parts?.length > 1) s.textContent = "整理中…"; await reopen(r); s.innerHTML = was; }; const x = $(".x", e), icon = x.innerHTML;
    x.onclick = async () => { if (!x.dataset.sure) { x.dataset.sure = 1; x.textContent = "刪除？"; x.style.color = "#ffb3a6"; setTimeout(() => { if (x.isConnected) delete x.dataset.sure, (x.innerHTML = icon), (x.style.color = ""); }, 3000); return; } await store.remove(r.id); list(); };
    return e;
  }));
}
async function reopen(r) { if (r.book) return watch(r); const [text, big] = await store.read(r.id); if (text) await present({ run: r, text, big }); }
/** 結果頁：數字在下面，實際影片在上面。own：原檔就在手上；不然就用當時留下來的片段 */
async function present(what, options = {}) { demo = false; close(); result = what; shape = what.run.shape; finish(); await show(what.text, { auto: !still, player: PLAYER, ...(what.own ? { video: src } : kept(what)), score: scored(what).score, ...options }); }
const scored = (what) => (what.whole ? what.book : what.run); // 使用者改過的比分記在哪一筆

// ---- 留著實際影片：每個回合分析完就剪一小段存起來，之後從紀錄打開，看到的也是實際影片
let cutter = null; const cuts = new Map(); // cuts：正在剪的 → { run：要記上 clip 的那一筆, owner：清單上的整筆, key }
/** r：分析結果；key：這個回合存在哪裡 */
function snip(run, owner, key, r) {
  const { start_s: s, crop } = r.meta.source, a = Math.max(0, s + r.rallies[0].start_t - 0.6), b = s + r.rallies.at(-1).end_t + 1.2, id = `${key}`; if (b - a > 300 || !store.db) return;
  if (!cutter) cutter = new Worker(new URL("./clip.js", import.meta.url), { type: "module" }), (cutter.onmessage = ({ data: d }) => trimmed(d)), (cutter.onerror = (e) => { console.warn("剪影片：", e.message); for (const q of cuts.values()) q.ok(); cuts.clear(); cutter = null; });
  const job = { run, owner, key }; job.done = new Promise((ok) => (job.ok = ok)); cuts.set(id, job); cutter.postMessage({ id, file, a, b, crop: crop ?? null });
}
async function trimmed(d) {
  const q = cuts.get(d.id); if (!q) return; if (d.why) console.warn("剪影片：", d.why);
  else if (store.runs.has(q.owner.id) && (q.owner === q.run || q.owner.parts.includes(q.run)) && (await store.film(q.key, d.buf))) { q.run.clip = { at: d.at, crop: d.crop, size: d.buf.byteLength }; await store.put(q.owner); if (result?.run === q.run && result.fresh) $("#told").textContent = fresh(result); }
  cuts.delete(d.id); q.ok(); if (!cuts.size) cutter?.terminate(), (cutter = null);
}
/** 每個回合留下來的片段：[在哪裡, clip]，沒有的是 null */
function reels({ run, book: b, whole, text }) { return (whole ? JSON.parse(text).meta.match.parts.map((q) => b.parts.find((p) => p.id === q.id)) : [run]).map((p) => p?.clip && [`${b ? `${b.id}/` : ""}${p.id}/clip`, p.clip]); }
function kept(what) { const list = (what.reels = reels(what)); return list.some(Boolean) ? { video: [], clips: list.map((q) => (q ? { at: q[1].at, crop: q[1].crop } : null)) } : {}; }
/** 回放要看第 k 段了：拿給它 */
async function hand(k) { const me = result, q = me?.reels?.[k], [blob] = q ? await store.read(q[0]).catch(() => []) : []; if (me === result) ask({ clip: k, file: blob ?? null }); }

// ---- 選影片、選範圍
let file = null, trim = null, src = "", crew = null, head = null; // trim：選範圍的介面，知道影片多長之後才有
$("#file").onchange = (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) choose(f); };
$("#other").onclick = $("#other2").onclick = $("#back").onclick = $("#fresh").onclick = () => { dismiss(); home(); $("#file").click(); };
for (const k of ["dragenter", "dragover"]) addEventListener(k, (e) => { e.preventDefault(); body.classList.add("over"); });
for (const k of ["dragleave", "drop"]) addEventListener(k, (e) => { e.preventDefault(); body.classList.remove("over"); });
addEventListener("drop", (e) => { const f = [...(e.dataTransfer?.files || [])].find((q) => q.type.startsWith("video/") || /\.(mov|mp4|mkv|webm|m4v)$/i.test(q.name)); if (f && ["home", "clip", "done", "fail"].includes(body.dataset.view)) choose(f); });

function dismiss() { if (state) release(); crew?.stop(); crew = head = null; live.stop(); place.close(); clip.onerror = null; clip.pause(); clip.removeAttribute("src"); clip.load(); if (src) URL.revokeObjectURL(src); src = ""; file = trim = book = sweep = null; bad = new Map(); picker.close(); shape = 0; if (!demo) close(); }
const THUMBS = 8;
function choose(f) {
  close(); demo = false; dismiss(); file = f; src = URL.createObjectURL(f); clip.src = src; $("#name").textContent = f.name.replace(/\.\w+$/, ""); $("#trim").hidden = $("#hunt").hidden = true; $("#len").textContent = "讀取影片中…"; $("#eta").textContent = ""; $("#err").hidden = true; $("#begin").disabled = true; $("#peek").hidden = true; view("clip");
  clip.onloadedmetadata = () => Number.isFinite(clip.duration) && known(clip.duration, clip.videoHeight / clip.videoWidth); clip.onerror = () => { $("#peek").hidden = false; if (trim) glance(trim.a); }; // 播不出來也沒關係：分析程式自己會解碼
  ready();
}
/** 趁使用者選範圍的時候先把分析程式載入好 */
function ready() {
  const me = (crew = new Crew(light ? 1 : undefined));
  me.hear = (d) => {
    if (d.kind === "opened") known(d.count / d.fps, d.height / d.width);
    else if (d.kind === "thumb") { if (d.tag) picker.thumb(d.i, d.n, d.shot); else { const c = $("#peek"); c.width = d.shot.width; c.height = d.shot.height; c.getContext("2d").drawImage(d.shot, 0, 0); } d.shot.close(); }
    else if (d.kind === "rallies") { if (d.detail) console.warn("找回合：", d.detail); picker.heard(d); mark(); }
    else if (d.kind === "failed") oops(d.why);
  };
  me.open(file); // 播放器讀不懂的影片，由分析程式告訴我們有多長
}
const picker = new Picker($("[data-for=clip]"), {
  jump, cost: (s) => (queueMicrotask(choice), pace.total(s)), about, strip: (from, to) => crew?.peek({ file, times: [], tag: THUMBS, width: 90, height: 116, from, to }),
  verb: () => (had() ? "看這個回合" : null), all: () => all(),
});
/** 要不要做 3D 動畫：兩種各要多久 */
function choice() { const s = trim ? trim.b - trim.a : 0; for (const b of $("#anim").children) { const own = !!b.dataset.v === !!pace.anim; b.setAttribute("aria-checked", own); b.tabIndex = own ? 0 : -1; if (s) b.lastElementChild.textContent = `約 ${about(pace.total(s, !!b.dataset.v))}`; } }
$("#anim").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; pace.anim = !!b.dataset.v; store.set("anim", pace.anim); choice(); if (trim) picker.paint(); };
$("#anim").onkeydown = (e) => { if (!/^Arrow/.test(e.key)) return; e.preventDefault(); const b = $("#anim [aria-checked=false]"); b.click(); b.focus(); };
/** 知道影片多長、多寬了（瀏覽器的播放器和分析程式誰先說都可以） */
function known(n, k) {
  if (trim) return; if (!(n >= 1.5)) return oops("這支影片太短了，至少要有一個來回。");
  shape = k; trim = picker; $("#begin").disabled = false; try { clip.currentTime = 0.05; } catch { /* 還沒準備好 */ } size(); if (picker.open(n)) book = record(n), crew.scout(file); if (!$("#peek").hidden) glance(0); early();
}
/** 回到選回合的畫面 */
function next() { close(); view("clip"); if (!crew || crew.broken) ready(); if (picker.share < 1) crew.scout(file); mark(); picker.again(); }

// ---- 長影片：一支影片一筆紀錄（book），分析好的回合都收在 parts 裡，合起來就是一場比賽
let book = null, sweep = null; // sweep：正在一個接一個分析全部的回合
/** 同一支影片以前分析過就接著用：一樣長，而且檔名或大小一樣 */
const record = (n) => store.list().find((r) => r.book && Math.abs(r.book.n - n) < 0.3 && (r.book.name === file.name || r.book.size === file.size)) ?? { id: `${Date.now()}`, made: 0, name: $("#name").textContent, shape, sum: null, thumb: null, parts: [], book: { name: file.name, size: file.size, n, found: 0, home: null } };
const near = (a, b) => Math.abs(a - Math.max(0, b)) < 0.6, had = () => { const r = picker.list[picker.now]; return r && book?.parts.find((p) => near(p.start, r.start)); };
let bad = new Map(); // 這一次沒有分析成功的：起點 → 為什麼
/** 每個回合的記號、完成了幾個 */
function mark() { if (!book) return; picker.marks([...book.parts.map((p) => ({ start: p.start, hits: p.sum.rallies === 1 ? p.sum.shots : 0 })), ...[...bad].map(([start, why]) => ({ start, bad: why }))]); picker.whole({ watch: book.parts.length > 1 }); }
/** 分析好一段：存起來，更新清單上的數字 */
async function keep(run, text, big, home, late) {
  const { thumb, ...part } = run, old = book.parts.filter((p) => near(p.start, trim.a) && Math.abs(p.end - trim.b) < 0.6); Object.assign(part, { start: trim.a, end: trim.b, nth: picker.now >= 0 ? picker.now : null });
  book.parts = [...book.parts.filter((p) => !old.includes(p)), part].sort((a, b) => a.start - b.start); const sums = book.parts.map((p) => p.sum), total = (k) => sums.reduce((t, q) => t + q[k], 0), most = Math.max(...sums.map((q) => q.shots));
  if (!book.thumb || run.sum.shots >= most) book.thumb = thumb; book.made = run.made; book.shape = shape; book.sum = { rallies: total("rallies"), shots: total("shots"), top: Math.max(...sums.map((q) => q.top)), winners: [] }; book.book.found = picker.list.length; book.book.home = home ?? book.book.home; if (late.length > 1) book.book.late = [late, ...(book.book.late ?? [])].slice(0, 3); bad.delete(trim.a); // late：機位之間的時間差，後面的回合可以沿用
  store.runs.set(book.id, book); await store.save(`${book.id}/${part.id}`, [text, big]); await store.put(book); for (const p of old) store.drop(`${book.id}/${p.id}`, `${book.id}/${p.id}/clip`); return part;
}
/** 把分析好的回合合併成一份。沒有新的回合，就用上次合併好的 */
async function join(b, me) {
  const key = b.parts.map((p) => p.id).join(), [old, , was] = await store.read(b.id); if (old && was === key) return old;
  const all = (await Promise.all(b.parts.map(async (p) => [p, (await store.read(`${b.id}/${p.id}`))[0]]))).filter((q) => q[1]), c = me ?? new Crew(0);
  try { const text = await c.merge(all.map((q) => q[1]), { order: all.map(([p]) => p.nth), found: b.book.found || null, ids: all.map(([p]) => p.id) }); await store.save(b.id, [text, null, key]); return text; } finally { if (!me) c.stop(); }
}
/** 看整場（只有一個回合的話，就看那個回合） */
async function watch(b, more = {}, me = null) {
  if (b.parts.length < 2) return look(b, b.parts[0]); const said = $("#sum .watch").textContent; $("#sum .watch").textContent = "整理中…"; $("#whole").disabled = true;
  try {
    const text = await join(b, me ?? (b === book ? crew : null)), best = b.parts.reduce((x, y) => (y.sum.shots > x.sum.shots ? y : x)), [, big] = await store.read(`${b.id}/${best.id}`); if (!more.fresh && !["home", "clip", "done"].includes(body.dataset.view)) return;
    crew?.stop(); crew = null; await present({ run: b, text, big, book: b, whole: true, own: b === book, ...more }, more.fresh ? { intro: true } : {});
  } catch (e) { console.warn("合併：", e); if (body.dataset.view === "clip") oops("合併成整場的時候發生錯誤，請再試一次。"); } finally { $("#sum .watch").textContent = said; $("#whole").disabled = false; }
}
/** 看其中一個回合 */
async function look(b, p) { const [text, big] = await store.read(`${b.id}/${p.id}`); if (!text) return; crew?.stop(); crew = null; await present({ run: p, text, big, book: b, own: b === book }); }
$("#sum .watch").onclick = () => watch(book); $("#whole").onclick = () => watch(result.book);

/** 整場分析：一個接一個，把還沒分析的回合都做完。做好的馬上存起來，中斷了也不會不見 */
function all() { bad = new Map(); sweep = { miss: 0, did: 0, t0: performance.now() }; step(); }
function step() {
  const i = picker.list.findIndex((r) => !book.parts.some((p) => near(p.start, r.start)) && ![...bad.keys()].some((t) => near(t, r.start))); if (i < 0) return wrap();
  picker.aim(i); crew ??= new Crew(light ? 1 : undefined); start();
}
/** 全部都做過了：合併成一場 */
async function wrap() {
  const took = (performance.now() - sweep.t0) / 1000, me = crew; if (!book.parts.length) return fail({ past: true, why: [...bad.values()][0] }); $("#step").textContent = "合成一場"; $("#left").textContent = "快好了"; $("#pct").textContent = "99";
  await watch(book, { fresh: true, took }, me); sweep = null; if (body.dataset.view !== "run") return release(); next(); oops("合併成整場的時候發生錯誤。做好的回合都還在，可以按「看整場」再試一次。");
}
/** 上面那一排：每個回合一格，做好的、正在做的、沒有成功的 */
function lane() {
  $("#round").hidden = !sweep; if (!sweep) return; const { list } = picker, ok = (r) => book.parts.find((p) => near(p.start, r.start)), no = (r) => [...bad.keys()].some((t) => near(t, r.start)), done = list.filter(ok).length, { shots = 0, top = 0 } = (book.parts.length && book.sum) || {};
  $("#round p").innerHTML = `<span>完成 <b>${done}</b> / <b>${list.length}</b> 個回合</span><span>${shots ? `<b>${shots}</b> 拍${top ? `，最快 <b>${kmh(top)}</b> km/h` : ""}` : ""}</span>`; $("#lane").classList.toggle("many", list.length > 40);
  $("#lane").replaceChildren(...list.map((r, i) => { const e = document.createElement("i"); e.style.flexGrow = Math.max(3, r.last - r.first); e.className = ok(r) ? "ok" : no(r) ? "no" : i === picker.now ? "on" : ""; if (i === picker.now) e.append(document.createElement("b")); return e; }));
}
let peeking = 0;
function glance(t) { clearTimeout(peeking); peeking = setTimeout(() => { if (crew && file && trim) crew.peek({ file, times: [clamp(t, 0, trim.n - 0.1)], tag: 0, width: 960, height: Math.round(960 * shape) }); }, 120); }
/** 上面的畫面跳到第 t 秒；play：從那裡開始播，看看是不是要的那一段 */
function jump(t, play) { clip.pause(); if (!$("#peek").hidden) return glance(t); clip.currentTime = clamp(t, 0, trim.n - 0.05); if (play && !still) clip.play().catch(() => {}); }
function oops(text) { $("#err").textContent = text; $("#err").hidden = false; $("#len").textContent = ""; }
clip.onclick = () => (clip.paused ? (trim && (clip.currentTime < trim.a || clip.currentTime > trim.b - 0.1) && (clip.currentTime = trim.a), clip.play().catch(() => {})) : clip.pause());
clip.ontimeupdate = () => { if (!trim) return; picker.tick(clip.currentTime); if (!clip.paused && clip.currentTime > trim.b) clip.pause(); };

// ---- 每個階段要多久：先用測試機量到的 a ＋ b × 影片秒數，做過一次之後改用這台裝置自己的速度
const pace = {
  plan: { boot: [3, 0], probe: [2, 0], court: [8, 0], ball: [6, 0], frame: [0, 0.72], link: [0.6, 0.16], pose: [0, 1.25], decode: [2, 0.33] }, speed: await store.get("speed2", {}),
  of(k, s, anim = this.anim) { const [a, b] = this.plan[k]; return k === "pose" && !anim ? 0 : (a + b * s) * (this.speed[k] ?? this.speed.all ?? 1); }, total(s, anim) { return Object.keys(this.plan).reduce((t, k) => t + this.of(k, s, anim), 0); },
  anim: await store.get("anim", false), // 要不要做 3D 動畫：每個人的動作要另外量，只有動畫用得到
  learn(k, s, took) { const now = took / ((this.plan[k][0] + this.plan[k][1] * s) || 1); if (Number.isFinite(now)) this.speed[k] = clamp(this.speed[k] ? 0.4 * this.speed[k] + 0.6 * now : now, 0.05, 20); },
  save() { const v = Object.entries(this.speed).filter(([k]) => k !== "all").map(([, x]) => x); this.speed.all = v.reduce((a, b) => a + b, 0) / v.length; store.set("speed2", this.speed); },
};
const ORDER = Object.keys(pace.plan), SAY = { boot: "準備中", probe: "讀影片", court: "找球場", ball: "認球", frame: "追球與球員", link: "連成球路", pose: "看動作", decode: "還原 3D" };

// ---- 分析
let result = null, lock = null, state = null, light = await store.get("light", false); // light：這台裝置記憶體不夠，用比較省的方式
{
  const was = await store.marked(), keepOn = "這次會用比較省記憶體的方式；分析時請讓這一頁保持開著，不要切到別的 App。";
  if (was) { light = true; store.set("light", true); store.mark(null); $("#cut").textContent = was.all ? `上次整場分析做到第 ${was.nth} 個回合時中斷了。${was.nth > 1 ? "做好的都在下面的紀錄裡，再選一次同一支影片，就會接著做。" : ""}${keepOn}` : `上次分析到 ${was.pct}% 時中斷了。${keepOn}`; $("#cut").hidden = false; }
  addEventListener("pagehide", () => state && store.mark(null)); // 自己關掉的不算
  document.addEventListener("visibilitychange", () => { if (!document.hidden && state) awake(); });
}
async function awake() { try { lock = await navigator.wakeLock?.request("screen"); } catch { lock = null; } } // 分析時螢幕不要自己關掉
$("#begin").onclick = () => { const p = had(); if (p) look(book, p); else start(); }; $("#retry").onclick = () => again();
$("#cancel").onclick = () => { if (!book || !picker.list.length) return dismiss(), home(); sweep = null; release(); live.stop(); place.close(); next(); }; // 長影片：回到回合清單，做好的都還在
/** 同一段再分析一次；ask：這次由使用者指出球場 */
function again(ask = false) { if (!file || !trim) return home(); if (state) release(); close(); crew?.stop(); crew = new Crew(light ? 1 : undefined); start(ask); }
$("#redo").onclick = $("#redo2").onclick = () => again(true); $("#found").onclick = (e) => { if (e.target.closest(".fix")) again(true); };
/** 分析的設定 */
const wish = (ask) => ({ start: trim.a, end: trim.b < trim.n - 0.05 ? trim.b : null, max_width: light ? 960 : 1280, bones: pace.anim, dress: !!book, ask, home: book?.book.home ?? null, late: book?.book.late ?? null, quiet: !!sweep && book.parts.length > 0 });
/** 短影片一選好就先在背景開始算，按下「開始分析」的時候已經做好一部分。之後改了範圍或選項就重來 */
function early() {
  if (head || !crew || !trim || light || book || trim.a > 0 || trim.b < trim.n - 0.05) return;
  const h = (head = { me: crew, log: [], t0: performance.now(), say: null, wish: JSON.stringify(wish(false)) }), own = crew.hear;
  crew.run(file, wish(false), (d) => {
    d.at = performance.now(); if (h.say) return h.say(d); if (["thumb", "opened", "rallies"].includes(d.kind) || d.stage === "open") return own(d);
    d.shot?.close(); delete d.shot; h.log.push(d); // 預覽圖先不要：沒有人回答「畫完了」，分析程式就不會再拍
  });
}
async function start(ask = false) {
  if (!file || !trim) return; let go = head; head = null; if (go && (ask || go.me !== crew || go.wish !== JSON.stringify(wish(false)))) go = null, crew.stop(), (crew = new Crew(light ? 1 : undefined));
  const s = trim.b - trim.a, me = crew; clip.pause(); $("#found").replaceChildren(); $("#pct").textContent = "0"; live.start(); view("run"); lane(); $("#cancel").textContent = sweep ? "停下來" : "取消";
  $("#cut").hidden = true; state = { s, ask, t0: go?.t0 ?? performance.now(), from: performance.now(), k: "boot", at: go?.t0 ?? performance.now(), v: 0, shown: 0, took: {}, ready: false, seen: 0, load: sweep ? load(s) : null }; tick();
  noted(); if (!lock || lock.released) awake(); const run = state;
  const say = (d) => (me === crew && run === state ? hear(d) : d.shot?.close()); if (go) { go.log.forEach(say); go.say = say; me.drawn(); } else me.run(file, wish(ask), say); // 整場分析時，第一個回合認不出球場會停下來問；之後的用同一個位置，真的看不到就跳過
}
/** 做到哪裡了：網頁萬一被系統關掉，下次打開才知道 */
const noted = () => store.mark({ pct: Math.floor(100 * state.shown), ...(sweep ? { all: picker.list.length, nth: picker.now + 1 } : {}) });
function stage(k) { // 換到下一個階段，順便記下上一個花了多久
  if (state.k === k || ORDER.indexOf(k) < ORDER.indexOf(state.k)) return; const now = state.now ?? performance.now(); state.took[state.k] = (now - state.at) / 1000; state.k = k; state.at = now; state.v = 0;
}
function tick() {
  if (!state) return; requestAnimationFrame(tick); if (state.wait) return; const { s, k } = state, i = ORDER.indexOf(k), used = (performance.now() - state.at) / 1000;
  const before = ORDER.slice(0, i), was = before.reduce((t, q) => t + pace.of(q, s), 0), real = before.slice(1).reduce((t, q) => t + (state.took[q] || 0), 0), plan = before.slice(1).reduce((t, q) => t + pace.of(q, s), 0), rate = plan > 4 ? clamp(real / plan, 0.2, 6) : 1; // 這次比預期慢多少
  const need = pace.of(k, s), v = clamp(state.v || Math.min(0.92, used / (need * rate + 0.1)), 0, 1), p = (was + v * need) / pace.total(s); state.shown = Math.max(state.shown, Math.min(0.99, p)); const [all, did, more] = state.load ?? [1, 0, 0], cell = state.load && $("#lane .on b"); $("#pct").textContent = Math.floor(100 * (state.load ? Math.min(0.99, (did + state.shown * pace.total(s)) / all) : state.shown)); if (cell) cell.style.width = `${100 * state.shown}%`;
  const left = state.v > 0.08 && used > 3 ? (used / state.v) * (1 - state.v) : need * rate * (1 - v), end = performance.now() / 1000 + left + ORDER.slice(i + 1).reduce((t, q) => t + pace.of(q, s), 0) * rate;
  state.end = state.end == null ? end : state.end + (end - state.end) * 0.012; if (used < 0.05 || performance.now() - (state.said || 0) > 1500) state.said = performance.now(), (state.rest = Math.max(2, state.end - performance.now() / 1000) + more), noted(); // 慢慢修正，不要一直跳
  $("#step").textContent = SAY[k]; $("#left").textContent = k === "boot" && !sweep?.did && !sweep?.miss && !bad.size ? "第一次使用要下載約 50 MB 的分析程式" : `${sweep ? "整場" : ""}大約還要 ${about(state.rest)}，請讓這一頁保持開著`;
}
/** 整場的工作量（秒）：[全部, 做完的, 後面還沒開始的] */
function load(s) { let all = 0, did = 0; picker.list.forEach((r, i) => { const c = pace.total(Math.min(picker.n, r.end) - Math.max(0, r.start)); all += c; if (i !== picker.now && (book.parts.some((p) => near(p.start, r.start)) || [...bad.keys()].some((t) => near(t, r.start)))) did += c; }); return [all, did, Math.max(0, all - did - pace.total(s))]; }
function found(html) { const e = document.createElement("li"), t = ((state.now ?? performance.now()) - state.t0) / 1000; e.innerHTML = `<span>${mmss(t)}</span><p>${html}</p>`; $("#found").prepend(e); }
const N = (v) => `<b>${v}</b>`;
/** OpenCV 的 8 位元 Lab → CSS 顏色 */
const lab = ([l, a, b]) => `lab(${(l / 2.55).toFixed(0)} ${a - 128} ${b - 128})`;

function hear(d) {
  const S = state; if (!S) return void d.shot?.close(); S.now = d.at ?? performance.now(); live.take(d); if (d.shot && d.kind !== "thumb") crew.drawn();
  if (d.kind === "thumb") d.shot.close();
  else if (d.kind === "ready") { S.ready = true; if (S.k === "boot") stage("probe"); }
  else if (d.kind === "opened") found(`影片 ${N(d.width)} × ${N(d.height)}，每秒 ${N(Math.round(d.fps))} 格`);
  else if (d.kind === "progress") { if (!S.ready) return; stage(d.stage); S.v = d.value; }
  else if (d.kind === "info") { if (d.file_fps - d.real_fps > 3) found(`扣掉重複的格子，實際每秒 ${N(Math.round(d.real_fps))} 格`); stage("court"); }
  else if (d.kind === "ask") { S.wait = performance.now(); $("#why2").textContent = `${S.ask ? "" : "這段影片的球場線認不出來。"}把四個點拖到最外圍的邊線和底線交會的地方；角在畫面外也可以，拖到線對上為止。`; say(""); $("#skip").hidden = !sweep; place.open(d); view("place"); place.show(); }
  else if (d.kind === "placed") place.placed(d);
  else if (d.kind === "court") { if (!d.view) { S.home = { corners: d.corners, support: d.support, size: d.size, hand: d.hand }; if (d.hand && book) book.book.home = S.home; } /* 自己指過的位置馬上留著：這個回合就算沒成功，下一個也不必再問 */ const [, y, z] = d.eye || [], far = y > 22 ? y - 44 : -y; if (!d.support) { found("照你指的位置放好球場了"); return stage("ball"); } if (d.hand && !d.view && !S.ask) found("球場沿用你指過的位置"); found(d.view ? `第 ${N(d.view + 1)} 個機位也對上了，球場線吻合 ${N(Math.round(d.support * 100))}%` : `球場線吻合 ${N(Math.round(d.support * 100))}%${z ? `，鏡頭離地 ${N((z * 0.3048).toFixed(1))} 公尺${far > 3 ? `、在底線後方 ${N((far * 0.3048).toFixed(0))} 公尺` : ""}` : ""} <button class="fix">線不對？</button>`); stage("ball"); }
  else if (d.kind === "ball") { found(`記住球的顏色<i style="background:${lab(d.lab[0])};color:${lab(d.lab[0])}"></i>`); stage("frame"); }
  else if (d.kind === "frame") { stage("frame"); S.v = d.value; }
  else if (d.kind === "tracked") { found(`看完 ${N(d.frames.toLocaleString("en"))} 格`); stage("link"); }
  else if (d.kind === "linked") { found(`場上 ${N(d.players)} 位球員，球在 ${N(Math.round(d.seen * 100))}% 的畫面裡看得到`); stage("pose"); }
  else if (d.kind === "pose") { stage("pose"); S.v = d.value; }
  else if (d.kind === "posed") { if (d.looks) found(`量了 ${N(d.looks.toLocaleString("en"))} 次身體動作`); stage("decode"); }
  else if (d.kind === "glanced") found(`回去看 ${N(d.asked)} 格，${d.why === "wear" ? "記住每個人的穿著" : "確認是誰打的"}`);
  else if (d.kind === "failed") fail(d);
  else if (d.kind === "result") done(d.result).catch((e) => fail({ stage: "save", past: true, why: "整理結果的時候發生錯誤，請再試一次。", detail: e }));
}

// ---- 指出球場
const say = (text, good) => { $("#match").textContent = text; $("#match").classList.toggle("good", !!good); $("#use").disabled = !text || good === null; };
const place = new Corners($("#court"), (m) => { say(""); crew?.reply({ ...m, snap: $("#snap").checked }); }, (d) => (!d.good ? say("這四個點圍不成球場，再調整一下。", null) : d.support ? say(`白線吻合 ${Math.round(d.support * 100)}%`, true) : say($("#snap").checked ? "附近沒有對得上的白線，會照你放的位置分析。" : "會照你放的位置分析。", false)));
$("#snap").onchange = () => place.pic && place.ask(); $("#skip").onclick = () => { place.close(); fail({ stage: "court", why: "這個回合跳過了。" }); };
$("#use").onclick = () => { if (!state?.wait) return; const gone = performance.now() - state.wait; state.wait = 0; state.at += gone; state.t0 += gone; state.end = null; crew.reply({ done: true }); place.close(); view("run"); };

function release() { lock?.release?.().catch?.(() => {}); lock = null; crew?.stop(); crew = null; state = null; store.mark(null); }
function fail(d) {
  console.warn(d.stage, d.detail || d.why); $("#list2").hidden = !(book && picker.list.length);
  if (sweep && state && d.stage !== "boot") { // 整場分析：跳過這個回合，繼續下一個。連續好幾個都不行，才停下來問人
    bad.set(trim.a, d.why || "分析時發生錯誤。"); crew?.stop(); crew = null; state = null; if (++sweep.miss < 4) return step(); d = { past: d.past, why: `連續 ${sweep.miss} 個回合都沒有成功，先停下來。${d.why || ""}` };
  }
  if (book && state && d.stage !== "boot") bad.set(trim.a, d.why || "分析時發生錯誤。"); sweep = null; $("#redo2").hidden = !(d.past || ORDER.indexOf(state?.k) > ORDER.indexOf("court")); release(); live.stop(); $("#why").textContent = d.why || "分析時發生錯誤。"; view("fail");
}
$("#list2").onclick = () => { live.stop(); next(); };

async function done(text) {
  const S = state, r = JSON.parse(text), shots = r.rallies.reduce((n, q) => n + q.shots.length, 0), top = Math.max(0, ...r.rallies.flatMap((q) => q.shots.map((s) => s.speed_mph || 0)));
  S.took[S.k] = (S.now - S.at) / 1000; for (const [k, t] of Object.entries(S.took)) if (k !== "boot" && (k !== "pose" || pace.anim)) pace.learn(k, S.s, t); pace.save();
  if (!shots) return fail({ past: true, why: "這一段裡沒有找到完整的來回。請確認畫面看得到整個球場，而且這一段有在打球。" });
  if (!sweep) release(); const thumb = await exposure(640, 0.8), big = await exposure(1600, 0.9);
  const run = { id: `${Date.now()}`, v: V, made: Date.now(), name: $("#name").textContent, seconds: S.s, took: (performance.now() - S.from) / 1000, shape, thumb, sum: { rallies: r.rallies.length, shots, top, winners: r.rallies.map((q) => q.winner || null), types: r.rallies.length === 1 ? r.rallies[0].reason : null } };
  if (!book) return await store.add(run, text, big), snip(run, run, run.id, r), present({ run, text, big, own: true, fresh: true }, { intro: true });
  const part = await keep(run, text, big, S.home, r.meta.cameras.filter((c) => c.synced).map((c) => [c.center_ft, c.delay_s])); snip(part, book, `${book.id}/${part.id}`, r); if (!sweep) return present({ run: part, text, big, book, own: true, fresh: true }, { intro: true });
  if (state !== S) return; sweep.miss = 0; sweep.did++; state = null; step(); // 停下來了：這個回合做完了，已經存好
}
/** 光繪照片：整段球路與每個人的動作疊在乾淨的球場上 */
function exposure(w, quality) { const c = document.createElement("canvas"); c.width = w; c.height = Math.round((w * live.size[1]) / live.size[0]); live.expose(c, live.best()); return new Promise((ok) => c.toBlob(ok, "image/jpeg", quality)); }
const fresh = ({ run, took }) => `花了 ${exact(took ?? run.took)}，已存進分析紀錄。${run.clip ? "影片也留了一段，之後打開還看得到。" : ""}`;
function finish() {
  const { run, book: b, whole, own } = result, { sum } = run, one = sum.rallies === 1, w = sum.winners[0], more = own && picker.n > 45, rest = b ? Math.max(0, b.book.found - b.parts.length) : 0; view("done"); $("#poster").disabled = !result.big;
  $("#told").textContent = result.fresh ? fresh(result) : whole && !own && rest ? `還有 ${rest} 個回合沒分析。想接著做，再選一次這支影片就好。` : ""; $("#redo").hidden = !own || whole; $("#film").textContent = whole ? "精華影片" : "存成影片";
  $("#stale").hidden = own || (b ? b.parts : [run]).every((p) => p.v >= V); $("#whole").hidden = !b || whole || b.parts.length < 2; $("#whole").textContent = b ? `看整場（${b.parts.length} 個回合）` : ""; $("#again").hidden = !more; $("#again").textContent = picker.list.length > 1 ? "回合清單" : "分析另一段"; $("#fresh").textContent = more ? "換一支影片" : "分析另一支影片";
  $("#score").textContent = one ? `${sum.shots} 拍來回` : `${sum.rallies} 個回合，共 ${sum.shots} 拍`;
  const cell = (v, u, n) => `<div><b>${v}${u ? `<small>${u}</small>` : ""}</b><span>${n}</span></div>`, r = JSON.parse(result.text), list = r.rallies.map(tactics), dinks = list.reduce((n, t) => n + t.dinks, 0), long = Math.max(0, ...list.flatMap((t) => t.exchanges.map((x) => x.count))), won = (k) => r.rallies.filter((x) => x.winner === k).length, none = r.rallies.length - won("near") - won("far"), e = list[0].end;
  const how = e && `${e.player ?? "?"} 號${TYPE[e.type] || e.type}${e.kind === "winner" ? (e.how === "ace" ? "直接得分" : "致勝") : `${ending(e.how, r.rallies[0])}（${e.forced ? "受迫" : "非受迫"}失誤）`}`, chip = (k) => `<i style="background:var(--${k})"></i>`;
  $("#verdict").innerHTML = !one ? `拿下的回合　${chip("near")}${TEAM.near} ${won("near")}，${chip("far")}${TEAM.far} ${won("far")}${none ? `，${none} 個沒拍到結果` : ""}` : w ? `${chip(w)}${TEAM[w]}拿下${how ? `：${how}` : ""}` : "沒拍到怎麼結束的";
  const ear = r.meta.sound; $("#heard").hidden = !ear; if (ear) $("#heard span").textContent = (ear.heard === ear.of ? `用錄音核對過，${ear.of} 拍都聽得到擊球聲。` : `用錄音核對過，${ear.of} 拍裡聽得到 ${ear.heard} 拍的擊球聲。`) + (ear.rest ? `另外 ${ear.rest} 拍所在的回合太短或太吵，沒辦法核對。` : "");
  const skips = r.meta.jumps?.length || 0; $("#edited").hidden = !skips; if (skips) $("#edited span").textContent = `這支影片剪輯過，有 ${skips} 處直接跳到別的時間。前後是分開分析的。`;
  const net = Math.min(...r.rallies.flatMap((x) => x.shots.map((s) => s.net_clearance_in)).filter((x) => x != null && x >= 0)), fast = cell(sum.top ? kmh(sum.top) : "—", "km/h", "最快球速");
  board(); $("#stats").innerHTML = dinks ? cell(dinks, "拍", "丁克") + cell(long || "—", long ? "拍" : "", "最長丁克對打") + fast : fast + cell(Number.isFinite(net) ? Math.round(net * 2.54) : "—", "cm", "最低過網") + (one ? cell(Math.round(r.rallies[0].end_t - r.rallies[0].start_t), "秒", "這一回合") : cell(Math.max(...r.rallies.map((x) => x.shots.length)), "拍", "最長來回")); coach(r);
}
/** 每一局的比分，點一下看那一局的每個回合 */
function board() {
  const r = JSON.parse(result.text), box = $("#games"); $("#open").textContent = r.rallies.length > 1 ? "看影片和每個回合" : "看影片和戰術紀錄"; if ((box.hidden = r.rallies.length < 2)) return; const d = games(r.rallies, r.meta.match, hinted(r.rallies, scored(result).score));
  box.innerHTML = d.games.map((g) => `<button data-g="${g.n}"><b>第 ${g.n} 局</b><span><i style="color:var(--near)">${g.after[0]}</i>–<i style="color:var(--far)">${g.after[1]}</i></span><small>${g.winner ? `${TEAM[g.winner]}贏` : "還沒打完"}，${g.count} 個回合</small></button>`).join("");
}
$("#games").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; body.classList.add("full"); tell({ hero: false, play: false, list: +b.dataset.g }); frame?.focus(); };
$("#anew").onclick = () => $("#file").click(); $("#open").onclick = enlarge; $("#again").onclick = next;

// ---- AI 教練：在 Claude 裡打開這一頁才有；按了才問，只送出數字
let sample = null, game = null, who = 0, busy = null;
window.claude?.use?.("sample")?.then((f) => { sample = f; if (game && body.dataset.view === "done") coach(game); }, () => {});
const said = () => ((result.run.coach ??= {})[who] ??= { text: "", more: [] }); // 每個對象各有一份講評和追問，跟著紀錄一起留著
function hush() { busy?.abort(); busy = null; body.classList.remove("talk"); }
function coach(r) {
  hush(); game = r; who = +(result.run.coach?.last ?? 0); $("#coach").hidden = !sample; if (!sample) return size();
  const all = [{ id: 0, n: "全部" }, ...r.players.map((p) => ({ id: +p.id, t: p.team, n: `球員 ${p.id}` }))];
  $("#who").replaceChildren(...all.map(({ id, t, n }) => { const b = document.createElement("button"); b.type = "button"; b.role = "radio"; b.dataset.who = id; if (t) b.dataset.t = t, b.append(document.createElement("i")); b.append(n); b.onclick = () => pick(id); return b; }));
  $("#who").onkeydown = (e) => { const d = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -1, ArrowDown: 1 }[e.key]; if (!d) return; e.preventDefault(); const k = (all.findIndex((q) => q.id === who) + d + all.length) % all.length; pick(all[k].id); $(`[data-who="${all[k].id}"]`).focus(); };
  pick(who);
}
/** 存講評：長影片的回合收在那支影片的紀錄裡 */
const jot = (r) => store.put(r.book ?? r.run);
/** 換一個對象：講過的直接拿出來，沒講過的等使用者按 */
function pick(id) {
  busy?.abort(); busy = null; who = id; for (const b of $("#who").children) { const on = +b.dataset.who === id; b.setAttribute("aria-checked", on); b.tabIndex = on ? 0 : -1; }
  const s = said(), box = $("#advice"); box.replaceChildren(); if (s.text) { box.append(...write(s.text, game.rallies, spot)); for (const [q, a] of s.more) box.append(line(q, "q"), ...write(a, game.rallies, spot)); } settle();
}
function settle() { const s = said(), on = !!s.text; $("#advice").hidden = !$("#advice").childNodes.length; $("#advice").setAttribute("aria-busy", !!busy); $("#more").hidden = !on || !!busy; $("#consult").hidden = on && !busy && !s.cut; $("#consult").textContent = busy ? "停下來" : on ? "重新講一次" : "聽聽教練怎麼說"; body.classList.toggle("talk", on || !!busy); size(); }
const line = (s, c) => { const e = document.createElement("p"); e.className = c; e.textContent = s; return e; };
/** 倒回某一拍：上面的影片會慢動作打到那一拍定格 */
function spot(i, n, b) { for (const e of document.querySelectorAll(".shot.on")) e.classList.remove("on"); b.classList.add("on"); tell({ spot: [i, n] }); }
async function consult(q) {
  const s = said(), me = result, me2 = who, stop = (busy = new AbortController()), box = $("#advice"), part = document.createElement("div"), shots = game.rallies.reduce((n, x) => n + x.shots.length, 0);
  if (q) box.append(line(q, "q")); else box.replaceChildren(); part.append(line(q ? "教練想一下…" : `教練正在看這 ${shots} 拍…`, "think")); box.append(part); settle(); (q ? part : box).scrollIntoView({ block: q ? "center" : "start", behavior: still ? "auto" : "smooth" });
  const talk = [{ role: "user", content: brief({ ...game, fixed: scored(result).score }, who) }]; if (q) { talk.push({ role: "assistant", content: s.text }); for (const [x, y] of s.more.slice(-4)) talk.push({ role: "user", content: follow(x) }, { role: "assistant", content: y }); talk.push({ role: "user", content: follow(q) }); }
  const here = () => busy === stop && result === me && who === me2, show = (text) => { if (here() && text.trim()) part.replaceChildren(...write(text, game.rallies, spot)); }; let text = "", why = "";
  try { const out = await sample(talk, { signal: stop.signal, modelTier: "default", onText: (d) => show((text = d.text)) }); text = out.text; if (out.truncated) why = "（講到一半，字數到上限了。）"; }
  catch (e) { text = e?.text || text; why = { not_granted: "沒有同意使用 Claude，所以什麼都沒有送出去。", rate_limited: "現在問太多次了，過幾分鐘再試。" }[e?.code] || (stop.signal.aborted ? "" : "教練沒有回應，請再試一次。"); if (e?.code === "not_granted" && here()) $("#consult").disabled = true; }
  if (text.trim()) { if (q) s.more.push([q, text.trim()]); else s.text = text.trim(), (s.more = []), (s.cut = stop.signal.aborted || !!why); me.run.coach.last = me2; jot(me); } // 停下來的也留著已經寫好的部分，還可以請他重講
  if (!here()) return; show(text); if (!text.trim()) { part.replaceChildren(); if (!q && s.text) box.prepend(...write(s.text, game.rallies, spot)); } if (why) part.append(line(why, "soft")); busy = null; settle();
}
$("#consult").onclick = () => { if (busy) return busy.abort(); consult(); };
$("#more").onsubmit = (e) => { e.preventDefault(); const q = $("#q").value.trim(); if (!q || busy) return; $("#q").value = ""; $("#q").blur(); consult(q); };

// ---- 存檔
async function save(name, data, type) {
  const told = $("#told"); let d = null; try { d = await window.claude?.use?.("downloads"); } catch { /* 沒有這個功能 */ }
  try {
    if (d) await d.save({ filename: name, data });
    else { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([data], { type })); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
    told.textContent = `已存成 ${name}`; return "ok";
  } catch (e) { if (/declin|cancel|abort/i.test(`${e?.code} ${e?.name} ${e?.message}`)) return "no"; told.textContent = "存檔沒有成功，請再試一次。"; return "fail"; }
}
const stamp = () => { const d = new Date(result.run.made); return `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, "0")}${String(d.getDate()).padStart(2, "0")}-${String(d.getHours()).padStart(2, "0")}${String(d.getMinutes()).padStart(2, "0")}`; };
$("#save").onclick = async () => {
  const me = result, b = $("#save"), told = $("#told"); b.disabled = true; told.textContent = "整理中…";
  try { const text = await web(me); if (me === result) told.textContent = "", await save(`pickle-replay-${stamp()}.html`, text, "text/html"); } finally { b.disabled = false; }
};
/** 一個網頁檔，裡面也放進實際影片（還在剪的先等它剪好）。整場太大的話，就只放得下 3D 動畫 */
async function web(what) {
  await Promise.all([...cuts.values()].filter((q) => q.run === what.run || q.owner === what.run).map((q) => q.done)); const list = reels(what), size = list.reduce((n, q) => n + (q ? q[1].size : 0), 0); if (!size || size > 120e6) return viewer(what.text, { auto: true, score: scored(what).score });
  const video = []; for (const q of list) { const [blob] = q ? await store.read(q[0]) : []; video.push(blob ? await new Promise((ok) => { const f = new FileReader(); f.onload = () => ok(f.result); f.readAsDataURL(blob); }) : null); }
  const player = (await (await fetch(PLAYER)).text()).replace(/<\/script/gi, "<\\/script"); // 逐格放映的解碼端也放進去，別人打開來看一樣對得上
  return viewer(what.text, { auto: true, score: scored(what).score, video, clips: list.map((q, k) => (video[k] ? { at: q[1].at, crop: q[1].crop } : null)) }, "", `<script type="text/plain" id="player">${player}</script>\n`);
}
$("#poster").onclick = async () => save(`pickle-replay-${stamp()}.png`, await poster(), "image/png");
/** 直式海報：光繪照片＋這一回合的數字 */
async function poster() {
  const W = 1080, H = 1350, c = document.createElement("canvas"), g = c.getContext("2d"), p = await createImageBitmap(result.big), k = p.height / p.width; c.width = W; c.height = H;
  await Promise.all(['700 200px "Barlow Condensed"', '60px "Dela Gothic One"'].map((f) => document.fonts.load(f, "球0"))).catch(() => {});
  g.fillStyle = "#060e1a"; g.fillRect(0, 0, W, H); const h = Math.min(H * 0.62, W * k * 1.32), sw = Math.min(p.width, (p.height * W) / h); g.drawImage(p, (p.width - sw) / 2, 0, sw, p.height, 0, 0, W, h);
  const l = g.createLinearGradient(0, h - 220, 0, h); l.addColorStop(0, "rgba(6,14,26,0)"); l.addColorStop(1, "#060e1a"); g.fillStyle = l; g.fillRect(0, h - 220, W, 221);
  g.fillStyle = "#eaf1f9"; g.font = '700 40px "Barlow Condensed"'; g.fillText("pickle.replay", 64, 88); g.font = '66px "Dela Gothic One","PingFang TC",sans-serif'; const y = h + 66, title = $("#score").textContent.split("，"); title.forEach((s, i) => g.fillText(s, 60, y + i * 84));
  const cells = [...document.querySelectorAll("#stats div")].map((e) => [$("b", e).firstChild.textContent, $("small", e)?.textContent || "", $("span", e).textContent]), top = y + title.length * 84 + 110;
  cells.forEach(([v, u, n], i) => { const x = 64 + (i * (W - 128)) / 3; g.fillStyle = i ? "#eaf1f9" : "#e8ff3c"; g.font = '700 132px "Barlow Condensed"'; g.fillText(v, x, top + 60); const w = g.measureText(v).width; g.fillStyle = "#9db0c6"; g.font = '600 44px "Barlow Condensed","PingFang TC",sans-serif'; g.fillText(u, x + w + 12, top + 60); g.font = '32px "PingFang TC","Noto Sans TC",sans-serif'; g.fillText(n, x, top + 116); });
  return new Promise((ok) => c.toBlob(ok, "image/png"));
}

// ---- 這個瀏覽器行不行
const simd = () => { try { return WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11])); } catch { return false; } };
if (/iPhone/.test(navigator.userAgent)) $("#here").textContent = "這支手機", $("#safe").textContent = "影片只在這支手機裡計算，不會上傳。";
if (typeof VideoDecoder === "undefined" || typeof OffscreenCanvas === "undefined" || !simd()) { $("#cannot").textContent = "這個瀏覽器太舊，沒辦法在這裡分析影片。iPhone 請更新到 iOS 16.4 以上，電腦請用新版的 Chrome、Edge 或 Safari。"; $("#cannot").hidden = false; $("#pick").setAttribute("aria-disabled", "true"); $("#file").disabled = true; }
home();
