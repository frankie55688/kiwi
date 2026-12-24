// 手機版介面：選影片 → 選範圍 → 即時看著它分析 → 3D 回放。分析在 engine.js（Python）和 net.js（神經網路）兩種 worker 裡進行。
import { Live } from "./live.js";
import { Store } from "./store.js";

const $ = (s, e = document) => e.querySelector(s), body = document.body, still = matchMedia("(prefers-reduced-motion:reduce)").matches;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const kmh = (mph) => Math.round(mph * 1.609), esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const about = (s) => { if (s < 55) return `${Math.max(5, Math.ceil(s / 5) * 5)} 秒`; const h = Math.round(s / 30); return h > 9 || h % 2 === 0 ? `${Math.round(h / 2)} 分鐘` : `${(h - 1) / 2} 分半`; };
const exact = (s) => (s < 60 ? `${Math.round(s)} 秒` : `${Math.floor(s / 60)} 分 ${Math.round(s % 60)} 秒`);
const store = await new Store().open(), live = new Live($("#live")), clip = $("#clip");

function view(name) {
  body.dataset.view = name; for (const p of document.querySelectorAll("[data-for]")) p.hidden = p.dataset.for !== name;
  clip.hidden = name !== "clip"; $("#live").hidden = name !== "run"; $("#replay").hidden = !["home", "done"].includes(name); $("#cap").hidden = name !== "home" || !demo; size(); if (name !== "home") scrollTo({ top: 0, behavior: "instant" });
}

// 上半部的高度：影片要完整看得到；分析時下面再加上球路與俯視圖
function size() {
  const v = body.dataset.view, W = innerWidth, s = $("#stage"), k = shape || 9 / 16; if (v === "home" || v === "fail") return void (s.style.height = "");
  s.style.height = `${Math.round(v === "clip" ? Math.min(W * k, innerHeight * 0.5) : Math.min(W * k + 76 + W * 0.44, innerHeight * 0.62))}px`;
}
addEventListener("resize", size);

// ---- 3D 回放：整個檢視器放在一個 blob 網頁裡，關掉就能把記憶體還給手機
let shape = 0, page = null, frame = null, demo = false;
const safe = (o) => JSON.stringify(o).replace(/</g, "\\u003c");
async function viewer(text, options, note) {
  page ??= await (await fetch("./viewer.txt")).text();
  return page.replace("__TITLE__", "匹克球 3D 回放").replace("__DESC__", "匹克球比賽的 3D 重建回放，可以自由換視角，查看每一拍的球速、過網高度與落點。")
    .replace('<script id="replay"', () => `<script>window.__OPTS__=${safe(options)};window.__NOTE__=${safe(note || "")}</script>\n<script id="replay"`).replace("__DATA__", () => text.replace(/</g, "\\u003c"));
}
async function show(text, options = {}, note = "") {
  close(); const box = $("#replay"), f = (frame = document.createElement("iframe")), url = URL.createObjectURL(new Blob([await viewer(text, { embed: true, hero: true, ...options }, note)], { type: "text/html" }));
  if (frame !== f) return; box.classList.add("wait"); f.title = "3D 回放"; f.src = url; f.onload = () => URL.revokeObjectURL(url); box.replaceChildren(f);
}
function close() { body.classList.remove("full"); frame?.remove(); frame = null; }
const ask = (m) => frame?.contentWindow?.postMessage(m, "*");
addEventListener("message", ({ source, data }) => {
  if (!frame || source !== frame.contentWindow || !data) return;
  if (data.ready) $("#replay").classList.remove("wait");
  if (data.close) { body.classList.remove("full"); ask({ hero: true }); $("#open").focus({ preventScroll: true }); }
});
const enlarge = () => { body.classList.add("full"); ask({ hero: false, play: true }); frame?.focus(); };

// ---- 首頁
async function home() {
  view("home"); list(); if (frame && demo) return;
  try { const r = await fetch("./demo.json"); if (!r.ok) throw 0; const text = await r.text(); if (body.dataset.view !== "home") return; demo = true; $("#cap").textContent = "示範：由一段真實影片還原"; $("#cap").hidden = false; await show(text, { auto: !still, bare: true }); } catch { /* 沒有示範檔就只留背景 */ }
}
const when = (ms) => { const d = new Date(ms), n = new Date(), hm = `${d.getHours()}:${String(d.getMinutes()).padStart(2, "0")}`; return d.toDateString() === n.toDateString() ? `今天 ${hm}` : `${d.getMonth() + 1} 月 ${d.getDate()} 日`; };
let thumbs = [];
function list() {
  const runs = store.list(); $("#past").hidden = !runs.length; thumbs.forEach((u) => URL.revokeObjectURL(u)); thumbs = [];
  $("#list").replaceChildren(...runs.map((r) => {
    const e = document.createElement("div"), src = r.thumb ? URL.createObjectURL(r.thumb) : ""; if (src) thumbs.push(src); e.className = "item";
    e.innerHTML = `<img alt="" ${src ? `src="${src}"` : ""}><button class="m"><strong>${esc(r.name)}</strong><small><b>${r.sum.shots}</b> 拍${r.sum.rallies > 1 ? `，<b>${r.sum.rallies}</b> 回合` : ""}${r.sum.top ? `，最快 <b>${kmh(r.sum.top)}</b> km/h` : ""}</small><small>${when(r.made)}</small></button><button class="x" aria-label="刪除這筆紀錄"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 6h12M8 6V4h4v2M5.500 6l.7 10h7.600l.7-10M8.500 9v4.500M11.500 9v4.500"/></svg></button>`;
    $(".m", e).onclick = () => reopen(r); const x = $(".x", e), icon = x.innerHTML;
    x.onclick = async () => { if (!x.dataset.sure) { x.dataset.sure = 1; x.textContent = "刪除？"; x.style.color = "#ffb3a6"; setTimeout(() => { if (x.isConnected) delete x.dataset.sure, (x.innerHTML = icon), (x.style.color = ""); }, 3000); return; } await store.remove(r.id); list(); };
    return e;
  }));
}
async function reopen(r) { const [text, big] = await store.read(r.id); if (!text) return; demo = false; close(); result = { run: r, text, big }; shape = r.shape; finish(); await show(text, { auto: !still }); }

// ---- 選影片、選範圍
let file = null, trim = null, src = "", crew = null;
$("#file").onchange = (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) choose(f); };
$("#other").onclick = $("#back").onclick = $("#again").onclick = () => { dismiss(); home(); $("#file").click(); };
for (const k of ["dragenter", "dragover"]) addEventListener(k, (e) => { e.preventDefault(); body.classList.add("over"); });
for (const k of ["dragleave", "drop"]) addEventListener(k, (e) => { e.preventDefault(); body.classList.remove("over"); });
addEventListener("drop", (e) => { const f = [...(e.dataTransfer?.files || [])].find((q) => q.type.startsWith("video/") || /\.(mov|mp4|mkv|webm|m4v)$/i.test(q.name)); if (f && ["home", "clip", "done", "fail"].includes(body.dataset.view)) choose(f); });

function dismiss() { crew?.stop(); crew = null; live.stop(); clip.pause(); clip.removeAttribute("src"); clip.load(); if (src) URL.revokeObjectURL(src); src = ""; file = trim = null; shape = 0; if (!demo) close(); }
function choose(f) {
  close(); demo = false; dismiss(); file = f; src = URL.createObjectURL(f); clip.src = src; $("#name").textContent = f.name.replace(/\.\w+$/, ""); $("#trim").hidden = true; $("#len").textContent = "讀取影片中…"; $("#eta").textContent = ""; $("#err").hidden = true; $("#begin").disabled = true; view("clip");
  crew = new Crew(); // 趁使用者選範圍的時候先把分析程式載入好
  clip.onloadedmetadata = () => {
    if (!Number.isFinite(clip.duration) || clip.duration < 1.5) return oops("這支影片太短，或讀不到長度。");
    shape = clip.videoHeight / clip.videoWidth; const n = clip.duration; trim = { n, a: 0, b: Math.min(n, 40) }; $("#trim").hidden = false; $("#begin").disabled = false; clip.currentTime = 0.05; size(); paint(); strip(src, n, 1 / shape);
  };
  clip.onerror = () => oops("這個瀏覽器打不開這支影片。請換成 MP4 或 MOV。");
}
function oops(text) { $("#err").textContent = text; $("#err").hidden = false; $("#len").textContent = ""; }
clip.onclick = () => (clip.paused ? (trim && (clip.currentTime < trim.a || clip.currentTime > trim.b - 0.1) && (clip.currentTime = trim.a), clip.play().catch(() => {})) : clip.pause());
clip.ontimeupdate = () => { if (!trim) return; $(".trim .at").style.left = `${(100 * clip.currentTime) / trim.n}%`; if (!clip.paused && clip.currentTime > trim.b) clip.pause(); };

function paint() {
  const P = (x) => `${(100 * x) / trim.n}%`, q = (s) => $(s, $("#trim")), s = trim.b - trim.a;
  q("[data-h=a]").style.left = P(trim.a); q("[data-h=b]").style.left = P(trim.b); q("[data-o=a]").style.cssText = `left:0;width:${P(trim.a)}`; q("[data-o=b]").style.cssText = `right:0;width:${P(trim.n - trim.b)}`; q(".sel").style.cssText = `left:${P(trim.a)};width:${P(s)}`;
  for (const k of ["a", "b"]) { const h = q(`[data-h=${k}]`); h.setAttribute("aria-valuemin", 0); h.setAttribute("aria-valuemax", Math.round(trim.n)); h.setAttribute("aria-valuenow", Math.round(trim[k])); h.setAttribute("aria-valuetext", mmss(trim[k])); }
  $("#len").innerHTML = `${mmss(trim.a)} 到 ${mmss(trim.b)}，<b>${s < 60 ? `${s.toFixed(0)} 秒` : mmss(s)}</b>`; $("#eta").textContent = `約需 ${about(pace.total(s))}`;
  $("#hint").textContent = s > 100 ? "這段比較長。先從一兩個回合開始，會快很多。" : "拖動兩端，留下要分析的回合。";
}
function move(k, t) { const gap = Math.min(2, trim.n / 2); trim[k] = k === "a" ? clamp(t, 0, trim.b - gap) : clamp(t, trim.a + gap, trim.n); clip.pause(); clip.currentTime = clamp(trim[k], 0, trim.n - 0.05); paint(); }
for (const h of document.querySelectorAll(".trim .h")) {
  const k = h.dataset.h; h.onpointerdown = (e) => { e.preventDefault(); h.setPointerCapture(e.pointerId); h.focus({ preventScroll: true }); };
  h.onpointermove = (e) => { if (!h.hasPointerCapture(e.pointerId) || !trim) return; const r = $("#trim").getBoundingClientRect(); move(k, (trim.n * (e.clientX - r.left)) / r.width); };
  h.onkeydown = (e) => { const d = { ArrowLeft: -1, ArrowRight: 1, PageDown: -10, PageUp: 10 }[e.key]; if (d && trim) { e.preventDefault(); move(k, trim[k] + d); } };
}
{ // 按住中間：整段一起移動
  const s = $(".trim .sel"); let from = null; s.style.cursor = "grab"; s.style.touchAction = "none";
  s.onpointerdown = (e) => { from = [e.clientX, trim.a, trim.b]; s.setPointerCapture(e.pointerId); };
  s.onpointermove = (e) => { if (!from) return; const d = clamp((trim.n * (e.clientX - from[0])) / $("#trim").clientWidth, -from[1], trim.n - from[2]); trim.a = from[1] + d; trim.b = from[2] + d; clip.pause(); clip.currentTime = trim.a; paint(); }; s.onpointerup = s.onpointercancel = () => (from = null);
}
/** 時間軸上的縮圖 */
async function strip(url, dur, ratio) {
  const c = $(".trim canvas"), w = (c.width = c.clientWidth * 2), h = (c.height = c.clientHeight * 2), g = c.getContext("2d"), v = document.createElement("video"), n = clamp(Math.ceil(w / Math.max(60, h * ratio)), 4, 12); v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = url;
  for (let i = 0; i < n && src === url; i++) {
    const ok = await new Promise((r) => { const t = setTimeout(() => r(false), 4000); v.onseeked = () => { clearTimeout(t); r(true); }; v.onerror = () => { clearTimeout(t); r(false); }; v.currentTime = Math.min(dur - 0.05, ((i + 0.5) * dur) / n); });
    if (!ok) break; const sw = Math.min(v.videoWidth, (v.videoHeight * (w / n)) / h); g.drawImage(v, (v.videoWidth - sw) / 2, 0, sw, v.videoHeight, (i * w) / n, 0, w / n + 1, h);
  }
  v.removeAttribute("src"); v.load();
}

// ---- 每個階段要多久：先用測試機量到的 a ＋ b × 影片秒數，做過一次之後改用這台裝置自己的速度
const pace = {
  plan: { boot: [3, 0], probe: [2, 0], court: [2.4, 0.02], ball: [10.5, 0], frame: [0, 0.62], link: [0.6, 0.18], pose: [0, 1.25], decode: [2, 0.55] }, speed: await store.get("speed", {}),
  of(k, s) { const [a, b] = this.plan[k]; return (a + b * s) * (this.speed[k] ?? this.speed.all ?? 1); }, total(s) { return Object.keys(this.plan).reduce((t, k) => t + this.of(k, s), 0); },
  learn(k, s, took) { const now = took / ((this.plan[k][0] + this.plan[k][1] * s) || 1); if (Number.isFinite(now)) this.speed[k] = clamp(this.speed[k] ? 0.4 * this.speed[k] + 0.6 * now : now, 0.05, 20); },
  save() { const v = Object.entries(this.speed).filter(([k]) => k !== "all").map(([, x]) => x); this.speed.all = v.reduce((a, b) => a + b, 0) / v.length; store.set("speed", this.speed); },
};
const ORDER = Object.keys(pace.plan), SAY = { boot: "準備中", probe: "讀影片", court: "找球場", ball: "認球", frame: "追球與球員", link: "連成球路", pose: "看動作", decode: "還原 3D" };

/** 一組 worker：一個跑分析、幾個跑神經網路 */
class Crew {
  constructor() {
    const cores = navigator.hardwareConcurrency || 4, n = cores >= 8 ? 3 : cores >= 4 ? 2 : 1, ports = []; this.all = []; this.hear = null; this.early = [];
    const bad = (e) => this.say({ kind: "failed", stage: "boot", why: e.message || "分析程式載入失敗。請確認網路連線，再試一次。" });
    const eng = (this.eng = new Worker("./engine.js", { type: "module" })); eng.onerror = bad; eng.onmessage = ({ data }) => this.say(data); this.all.push(eng);
    for (let i = 0; i < n; i++) { const w = new Worker("./net.js"), ch = new MessageChannel(); w.onerror = bad; w.postMessage({ port: ch.port1 }, [ch.port1]); ports.push(ch.port2); this.all.push(w); }
    eng.postMessage({ ports }, ports);
  }
  say(d) { this.hear ? this.hear(d) : this.early.push(d); }
  run(file, options, hear) { this.hear = hear; this.early.splice(0).forEach(hear); this.eng.postMessage({ file, options }); }
  stop() { this.hear = () => {}; this.all.forEach((w) => w.terminate()); }
}

// ---- 分析
let result = null, lock = null, state = null;
$("#begin").onclick = () => start(); $("#retry").onclick = () => { if (!file) return home(); crew = new Crew(); start(); }; $("#cancel").onclick = () => { dismiss(); home(); };
async function start() {
  if (!file || !trim) return; const s = trim.b - trim.a, me = crew; clip.pause(); $("#found").replaceChildren(); $("#pct").textContent = "0"; live.start(); view("run");
  state = { s, t0: performance.now(), k: "boot", at: performance.now(), v: 0, shown: 0, took: {}, ready: false, seen: 0 }; tick();
  try { lock = await navigator.wakeLock?.request("screen"); } catch { lock = null; }
  me.run(file, { start: trim.a, end: trim.b < trim.n - 0.05 ? trim.b : null, max_width: 1280 }, (d) => me === crew && hear(d));
}
function stage(k) { // 換到下一個階段，順便記下上一個花了多久
  if (state.k === k || ORDER.indexOf(k) < ORDER.indexOf(state.k)) return; const now = performance.now(); state.took[state.k] = (now - state.at) / 1000; state.k = k; state.at = now; state.v = 0;
}
function tick() {
  if (!state) return; requestAnimationFrame(tick); const { s, k } = state, i = ORDER.indexOf(k), used = (performance.now() - state.at) / 1000;
  const before = ORDER.slice(0, i), was = before.reduce((t, q) => t + pace.of(q, s), 0), real = before.slice(1).reduce((t, q) => t + (state.took[q] || 0), 0), plan = before.slice(1).reduce((t, q) => t + pace.of(q, s), 0), rate = plan > 4 ? clamp(real / plan, 0.2, 6) : 1; // 這次比預期慢多少
  const need = pace.of(k, s), v = clamp(state.v || Math.min(0.92, used / (need * rate + 0.1)), 0, 1), p = (was + v * need) / pace.total(s); state.shown = Math.max(state.shown, Math.min(0.99, p)); $("#pct").textContent = Math.floor(100 * state.shown);
  const left = state.v > 0.08 && used > 3 ? (used / state.v) * (1 - state.v) : need * rate * (1 - v), end = performance.now() / 1000 + left + ORDER.slice(i + 1).reduce((t, q) => t + pace.of(q, s), 0) * rate;
  state.end = state.end == null ? end : state.end + (end - state.end) * 0.012; if (used < 0.05 || performance.now() - (state.said || 0) > 1500) state.said = performance.now(), (state.rest = state.end - performance.now() / 1000); // 慢慢修正，不要一直跳
  $("#step").textContent = SAY[k]; $("#left").textContent = k === "boot" ? "第一次使用要下載約 50 MB 的分析程式" : `大約還要 ${about(state.rest)}，請讓這一頁保持開著`;
}
function found(html) { const e = document.createElement("li"), t = (performance.now() - state.t0) / 1000; e.innerHTML = `<span>${mmss(t)}</span><p>${html}</p>`; $("#found").prepend(e); }
const N = (v) => `<b>${v}</b>`;
/** OpenCV 的 8 位元 Lab → CSS 顏色 */
const lab = ([l, a, b]) => `lab(${(l / 2.55).toFixed(0)} ${a - 128} ${b - 128})`;

function hear(d) {
  live.take(d); const S = state; if (!S) return void d.shot?.close(); if (d.shot) crew.eng.postMessage({ drawn: 1 });
  if (d.kind === "ready") { S.ready = true; if (S.k === "boot") stage("probe"); }
  else if (d.kind === "opened") found(`影片 ${N(d.width)} × ${N(d.height)}，每秒 ${N(Math.round(d.fps))} 格`);
  else if (d.kind === "progress") { if (!S.ready) return; stage(d.stage); S.v = d.value; }
  else if (d.kind === "info") { if (d.file_fps - d.fps > 3) found(`扣掉重複的格子，實際每秒 ${N(Math.round(d.fps))} 格`); stage("court"); }
  else if (d.kind === "court") { const [x, y, z] = d.eye || [], far = y > 22 ? y - 44 : -y; found(d.view ? `第 ${N(d.view + 1)} 個機位也對上了，球場線吻合 ${N(Math.round(d.support * 100))}%` : `球場線吻合 ${N(Math.round(d.support * 100))}%${z ? `，鏡頭離地 ${N((z * 0.3048).toFixed(1))} 公尺${far > 3 ? `、在底線後方 ${N((far * 0.3048).toFixed(0))} 公尺` : ""}` : ""}`); stage("ball"); }
  else if (d.kind === "ball") { found(`記住球的顏色<i style="background:${lab(d.lab[0])};color:${lab(d.lab[0])}"></i>`); stage("frame"); }
  else if (d.kind === "frame") { stage("frame"); S.v = d.value; }
  else if (d.kind === "tracked") { found(`看完 ${N(d.frames.toLocaleString("en"))} 格`); stage("link"); }
  else if (d.kind === "linked") { found(`場上 ${N(d.players)} 位球員，球在 ${N(Math.round(d.seen * 100))}% 的畫面裡看得到`); stage("pose"); }
  else if (d.kind === "pose") { stage("pose"); S.v = d.value; }
  else if (d.kind === "posed") { found(`量了 ${N(d.looks.toLocaleString("en"))} 次身體動作`); stage("decode"); }
  else if (d.kind === "failed") fail(d);
  else if (d.kind === "result") done(d.result);
}
function release() { lock?.release?.().catch?.(() => {}); lock = null; crew?.stop(); crew = null; state = null; }
function fail(d) { console.warn(d.stage, d.detail || d.why); release(); live.stop(); $("#why").textContent = d.why || "分析時發生錯誤。"; view("fail"); }

async function done(text) {
  const S = state, r = JSON.parse(text), shots = r.rallies.reduce((n, q) => n + q.shots.length, 0), top = Math.max(0, ...r.rallies.flatMap((q) => q.shots.map((s) => s.speed_mph || 0)));
  S.took[S.k] = (performance.now() - S.at) / 1000; for (const [k, t] of Object.entries(S.took)) if (k !== "boot") pace.learn(k, S.s, t); pace.save(); release();
  if (!shots) return fail({ why: "這一段裡沒有找到完整的來回。請確認畫面看得到整個球場，而且這一段有在打球。" });
  const thumb = await light(640, 0.8), big = await light(1600, 0.9);
  const run = { id: `${Date.now()}`, made: Date.now(), name: $("#name").textContent, seconds: S.s, took: (performance.now() - S.t0) / 1000, shape, thumb, sum: { rallies: r.rallies.length, shots, top, winners: r.rallies.map((q) => q.winner || null), types: r.rallies.length === 1 ? r.rallies[0].reason : null } };
  result = { run, text, big, fresh: true }; await store.add(run, text, big); live.stop(); finish(); await show(text, { video: src, intro: !still, auto: !still });
}
/** 光繪照片：整段球路與每個人的動作疊在乾淨的球場上 */
function light(w, quality) { const c = document.createElement("canvas"); c.width = w; c.height = Math.round((w * live.size[1]) / live.size[0]); live.expose(c, live.best()); return new Promise((ok) => c.toBlob(ok, "image/jpeg", quality)); }
function finish() {
  const { run } = result, { sum } = run, one = sum.rallies === 1, w = sum.winners[0]; view("done"); $("#told").textContent = result.fresh ? `花了 ${exact(run.took)}，已存進分析紀錄。` : ""; $("#poster").disabled = !result.big;
  $("#score").textContent = one ? (w ? `${sum.shots} 拍來回，${w === "near" ? "近端" : "遠端"}拿下這一分` : `${sum.shots} 拍來回`) : `${sum.rallies} 個回合，共 ${sum.shots} 拍`;
  const cell = (v, u, n) => `<div><b>${v}${u ? `<small>${u}</small>` : ""}</b><span>${n}</span></div>`, r = JSON.parse(result.text), q = r.rallies.flatMap((x) => x.shots), net = q.map((s) => s.net_clearance_in).filter((x) => x != null && x >= 0);
  $("#stats").innerHTML = cell(sum.top ? kmh(sum.top) : "—", "km/h", "最快球速") + cell(net.length ? Math.round(Math.min(...net) * 2.54) : "—", "cm", "最低過網") + cell(one ? r.rallies[0].duration_s?.toFixed(0) ?? Math.round(r.rallies[0].end_t - r.rallies[0].start_t) : Math.max(...r.rallies.map((x) => x.shots.length)), one ? "秒" : "拍", one ? "這一回合" : "最長來回");
}
$("#open").onclick = enlarge;

// ---- 存檔
async function save(name, data, type) {
  const told = $("#told"); let d = null; try { d = await window.claude?.use?.("downloads"); } catch { /* 沒有這個功能 */ }
  try {
    if (d) await d.save({ filename: name, data });
    else { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([data], { type })); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
    told.textContent = `已存成 ${name}`;
  } catch (e) { if (!/declin|cancel|abort/i.test(`${e?.code} ${e?.name} ${e?.message}`)) told.textContent = "存檔沒有成功，請再試一次。"; }
}
const stamp = () => { const d = new Date(result.run.made); return `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, "0")}${String(d.getDate()).padStart(2, "0")}-${String(d.getHours()).padStart(2, "0")}${String(d.getMinutes()).padStart(2, "0")}`; };
$("#save").onclick = async () => save(`pickle-replay-${stamp()}.html`, await viewer(result.text, { auto: true }), "text/html");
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
