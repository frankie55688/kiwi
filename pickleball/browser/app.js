// 手機版介面：選影片 → 選範圍 → 即時看著它分析 → 3D 回放。分析在 engine.js（Python）和 net.js（神經網路）兩種 worker 裡進行。
import { Crew } from "./crew.js";
import { Live } from "./live.js";
import { Corners } from "./corners.js";
import { Store } from "./store.js";
import { brief, follow, write } from "./coach.js";

const $ = (s, e = document) => e.querySelector(s), body = document.body, still = matchMedia("(prefers-reduced-motion:reduce)").matches;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const kmh = (mph) => Math.round(mph * 1.609), esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const about = (s) => { if (s < 55) return `${Math.max(5, Math.ceil(s / 5) * 5)} 秒`; const h = Math.round(s / 30); return h > 9 || h % 2 === 0 ? `${Math.round(h / 2)} 分鐘` : `${(h - 1) / 2} 分半`; };
const exact = (s) => (s < 60 ? `${Math.round(s)} 秒` : `${Math.floor(s / 60)} 分 ${Math.round(s % 60)} 秒`);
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
function close() { body.classList.remove("full"); frame?.remove(); frame = later = null; }
const ask = (m) => frame?.contentWindow?.postMessage(m, "*"), tell = (m) => { if ($("#replay").classList.contains("wait")) later = m; else ask(m); }; // 還沒載入好就先記著
let later = null;
addEventListener("message", ({ source, data }) => {
  if (!frame || source !== frame.contentWindow || !data) return;
  if (data.ready) { $("#replay").classList.remove("wait"); if (later) ask(later), (later = null); setTimeout(() => { if (body.dataset.view === "done") $("#live").hidden = true, live.stop(); }, 900); }
  if (data.close) { body.classList.remove("full"); ask(filming ? { hero: true, play: true } : { hero: true }); (filming ? $("#film") : $("#open")).focus({ preventScroll: true }); filming = false; }
  if (data.need === "file" && file && result?.fresh) ask({ file }); // 存成影片時要用到原本的聲音
  if (data.save) save(data.save.name, data.save.blob, "video/mp4").then((saved) => ask({ saved }));
});
const enlarge = () => { body.classList.add("full"); tell({ hero: false, play: true }); frame?.focus(); };
let filming = false; // 從結果頁直接打開「存成影片」，關掉時要回到結果頁
$("#film").onclick = () => { filming = true; body.classList.add("full"); tell({ film: 1 }); frame?.focus(); };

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
$("#other").onclick = $("#other2").onclick = $("#back").onclick = $("#again").onclick = () => { dismiss(); home(); $("#file").click(); };
for (const k of ["dragenter", "dragover"]) addEventListener(k, (e) => { e.preventDefault(); body.classList.add("over"); });
for (const k of ["dragleave", "drop"]) addEventListener(k, (e) => { e.preventDefault(); body.classList.remove("over"); });
addEventListener("drop", (e) => { const f = [...(e.dataTransfer?.files || [])].find((q) => q.type.startsWith("video/") || /\.(mov|mp4|mkv|webm|m4v)$/i.test(q.name)); if (f && ["home", "clip", "done", "fail"].includes(body.dataset.view)) choose(f); });

function dismiss() { if (state) release(); crew?.stop(); crew = null; live.stop(); place.close(); clip.onerror = null; clip.pause(); clip.removeAttribute("src"); clip.load(); if (src) URL.revokeObjectURL(src); src = ""; file = trim = null; shape = 0; if (!demo) close(); }
const THUMBS = 8;
function choose(f) {
  close(); demo = false; dismiss(); file = f; src = URL.createObjectURL(f); clip.src = src; $("#name").textContent = f.name.replace(/\.\w+$/, ""); $("#trim").hidden = true; $("#len").textContent = "讀取影片中…"; $("#eta").textContent = ""; $("#err").hidden = true; $("#begin").disabled = true; $("#peek").hidden = true; view("clip");
  clip.onloadedmetadata = () => Number.isFinite(clip.duration) && known(clip.duration, clip.videoHeight / clip.videoWidth); clip.onerror = () => { $("#peek").hidden = false; if (trim) glance(trim.a); }; // 播不出來也沒關係：分析程式自己會解碼
  const me = (crew = new Crew(light ? 1 : undefined)); // 趁使用者選範圍的時候先把分析程式載入好
  me.hear = (d) => {
    if (d.kind === "opened") known(d.count / d.fps, d.height / d.width);
    else if (d.kind === "thumb") { if (d.tag) { const c = $(".trim canvas"), w = c.width / d.n; c.getContext("2d").drawImage(d.shot, d.i * w, 0, w + 1, c.height); } else { const c = $("#peek"); c.width = d.shot.width; c.height = d.shot.height; c.getContext("2d").drawImage(d.shot, 0, 0); } d.shot.close(); }
    else if (d.kind === "failed") oops(d.why);
  };
  me.peek({ file: f, times: [], tag: THUMBS, width: 90, height: 116 });
}
/** 知道影片多長、多寬了（瀏覽器的播放器和分析程式誰先說都可以） */
function known(n, k) {
  if (trim) return; if (!(n >= 1.5)) return oops("這支影片太短了，至少要有一個來回。");
  shape = k; trim = { n, a: 0, b: Math.min(n, 40) }; $("#trim").hidden = false; const c = $(".trim canvas"); c.width = c.clientWidth * 2; c.height = c.clientHeight * 2; $("#begin").disabled = false; try { clip.currentTime = 0.05; } catch { /* 還沒準備好 */ } size(); paint(); if (!$("#peek").hidden) glance(0);
}
let peeking = 0;
function glance(t) { clearTimeout(peeking); peeking = setTimeout(() => { if (crew && file && trim) crew.peek({ file, times: [clamp(t, 0, trim.n - 0.1)], tag: 0, width: 960, height: Math.round(960 * shape) }); }, 120); }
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
function move(k, t) { const gap = Math.min(2, trim.n / 2); trim[k] = k === "a" ? clamp(t, 0, trim.b - gap) : clamp(t, trim.a + gap, trim.n); jump(trim[k]); paint(); }
function jump(t) { clip.pause(); if ($("#peek").hidden) clip.currentTime = clamp(t, 0, trim.n - 0.05); else glance(t); }
for (const h of document.querySelectorAll(".trim .h")) {
  const k = h.dataset.h; h.onpointerdown = (e) => { e.preventDefault(); h.setPointerCapture(e.pointerId); h.focus({ preventScroll: true }); };
  h.onpointermove = (e) => { if (!h.hasPointerCapture(e.pointerId) || !trim) return; const r = $("#trim").getBoundingClientRect(); move(k, (trim.n * (e.clientX - r.left)) / r.width); };
  h.onkeydown = (e) => { const d = { ArrowLeft: -1, ArrowRight: 1, PageDown: -10, PageUp: 10 }[e.key]; if (d && trim) { e.preventDefault(); move(k, trim[k] + d); } };
}
{ // 按住中間：整段一起移動
  const s = $(".trim .sel"); let from = null; s.style.cursor = "grab"; s.style.touchAction = "none";
  s.onpointerdown = (e) => { from = [e.clientX, trim.a, trim.b]; s.setPointerCapture(e.pointerId); };
  s.onpointermove = (e) => { if (!from) return; const d = clamp((trim.n * (e.clientX - from[0])) / $("#trim").clientWidth, -from[1], trim.n - from[2]); trim.a = from[1] + d; trim.b = from[2] + d; jump(trim.a); paint(); }; s.onpointerup = s.onpointercancel = () => (from = null);
}
// ---- 每個階段要多久：先用測試機量到的 a ＋ b × 影片秒數，做過一次之後改用這台裝置自己的速度
const pace = {
  plan: { boot: [3, 0], probe: [2, 0], court: [2.4, 0.02], ball: [10.5, 0], frame: [0, 0.62], link: [0.6, 0.18], pose: [0, 1.25], decode: [2, 0.55] }, speed: await store.get("speed", {}),
  of(k, s) { const [a, b] = this.plan[k]; return (a + b * s) * (this.speed[k] ?? this.speed.all ?? 1); }, total(s) { return Object.keys(this.plan).reduce((t, k) => t + this.of(k, s), 0); },
  learn(k, s, took) { const now = took / ((this.plan[k][0] + this.plan[k][1] * s) || 1); if (Number.isFinite(now)) this.speed[k] = clamp(this.speed[k] ? 0.4 * this.speed[k] + 0.6 * now : now, 0.05, 20); },
  save() { const v = Object.entries(this.speed).filter(([k]) => k !== "all").map(([, x]) => x); this.speed.all = v.reduce((a, b) => a + b, 0) / v.length; store.set("speed", this.speed); },
};
const ORDER = Object.keys(pace.plan), SAY = { boot: "準備中", probe: "讀影片", court: "找球場", ball: "認球", frame: "追球與球員", link: "連成球路", pose: "看動作", decode: "還原 3D" };

// ---- 分析
let result = null, lock = null, state = null, light = await store.get("light", false); // light：這台裝置記憶體不夠，用比較省的方式
{
  const was = await store.marked();
  if (was) { light = true; store.set("light", true); store.mark(null); $("#cut").textContent = `上次分析到 ${was.pct}% 時中斷了。這次會用比較省記憶體的方式；分析時請讓這一頁保持開著，不要切到別的 App。`; $("#cut").hidden = false; }
  addEventListener("pagehide", () => state && store.mark(null)); // 自己關掉的不算
}
$("#begin").onclick = () => start(); $("#retry").onclick = () => again(); $("#cancel").onclick = () => { dismiss(); home(); };
/** 同一段再分析一次；ask：這次由使用者指出球場 */
function again(ask = false) { if (!file || !trim) return home(); if (state) release(); close(); crew?.stop(); crew = new Crew(light ? 1 : undefined); start(ask); }
$("#redo").onclick = $("#redo2").onclick = () => again(true); $("#found").onclick = (e) => { if (e.target.closest(".fix")) again(true); };
async function start(ask = false) {
  if (!file || !trim) return; const s = trim.b - trim.a, me = crew; clip.pause(); $("#found").replaceChildren(); $("#pct").textContent = "0"; live.start(); view("run");
  $("#cut").hidden = true; store.mark({ pct: 0 }); state = { s, ask, t0: performance.now(), k: "boot", at: performance.now(), v: 0, shown: 0, took: {}, ready: false, seen: 0 }; tick();
  try { lock = await navigator.wakeLock?.request("screen"); } catch { lock = null; }
  me.run(file, { start: trim.a, end: trim.b < trim.n - 0.05 ? trim.b : null, max_width: light ? 960 : 1280, ask }, (d) => (me === crew ? hear(d) : d.shot?.close()));
}
function stage(k) { // 換到下一個階段，順便記下上一個花了多久
  if (state.k === k || ORDER.indexOf(k) < ORDER.indexOf(state.k)) return; const now = performance.now(); state.took[state.k] = (now - state.at) / 1000; state.k = k; state.at = now; state.v = 0;
}
function tick() {
  if (!state) return; requestAnimationFrame(tick); if (state.wait) return; const { s, k } = state, i = ORDER.indexOf(k), used = (performance.now() - state.at) / 1000;
  const before = ORDER.slice(0, i), was = before.reduce((t, q) => t + pace.of(q, s), 0), real = before.slice(1).reduce((t, q) => t + (state.took[q] || 0), 0), plan = before.slice(1).reduce((t, q) => t + pace.of(q, s), 0), rate = plan > 4 ? clamp(real / plan, 0.2, 6) : 1; // 這次比預期慢多少
  const need = pace.of(k, s), v = clamp(state.v || Math.min(0.92, used / (need * rate + 0.1)), 0, 1), p = (was + v * need) / pace.total(s); state.shown = Math.max(state.shown, Math.min(0.99, p)); $("#pct").textContent = Math.floor(100 * state.shown);
  const left = state.v > 0.08 && used > 3 ? (used / state.v) * (1 - state.v) : need * rate * (1 - v), end = performance.now() / 1000 + left + ORDER.slice(i + 1).reduce((t, q) => t + pace.of(q, s), 0) * rate;
  state.end = state.end == null ? end : state.end + (end - state.end) * 0.012; if (used < 0.05 || performance.now() - (state.said || 0) > 1500) state.said = performance.now(), (state.rest = state.end - performance.now() / 1000), store.mark({ pct: Math.floor(100 * state.shown) }); // 慢慢修正，不要一直跳
  $("#step").textContent = SAY[k]; $("#left").textContent = k === "boot" ? "第一次使用要下載約 50 MB 的分析程式" : `大約還要 ${about(state.rest)}，請讓這一頁保持開著`;
}
function found(html) { const e = document.createElement("li"), t = (performance.now() - state.t0) / 1000; e.innerHTML = `<span>${mmss(t)}</span><p>${html}</p>`; $("#found").prepend(e); }
const N = (v) => `<b>${v}</b>`;
/** OpenCV 的 8 位元 Lab → CSS 顏色 */
const lab = ([l, a, b]) => `lab(${(l / 2.55).toFixed(0)} ${a - 128} ${b - 128})`;

function hear(d) {
  const S = state; if (!S) return void d.shot?.close(); live.take(d); if (d.shot && d.kind !== "thumb") crew.drawn();
  if (d.kind === "thumb") d.shot.close();
  else if (d.kind === "ready") { S.ready = true; if (S.k === "boot") stage("probe"); }
  else if (d.kind === "opened") found(`影片 ${N(d.width)} × ${N(d.height)}，每秒 ${N(Math.round(d.fps))} 格`);
  else if (d.kind === "progress") { if (!S.ready) return; stage(d.stage); S.v = d.value; }
  else if (d.kind === "info") { if (d.file_fps - d.fps > 3) found(`扣掉重複的格子，實際每秒 ${N(Math.round(d.fps))} 格`); stage("court"); }
  else if (d.kind === "ask") { S.wait = performance.now(); $("#why2").textContent = `${S.ask ? "" : "這段影片的球場線認不出來。"}把四個點拖到最外圍的邊線和底線交會的地方；角在畫面外也可以，拖到線對上為止。`; say(""); place.open(d); view("place"); place.show(); }
  else if (d.kind === "placed") place.placed(d);
  else if (d.kind === "court") { const [x, y, z] = d.eye || [], far = y > 22 ? y - 44 : -y; if (!d.support) { found("照你指的位置放好球場了"); return stage("ball"); } found(d.view ? `第 ${N(d.view + 1)} 個機位也對上了，球場線吻合 ${N(Math.round(d.support * 100))}%` : `球場線吻合 ${N(Math.round(d.support * 100))}%${z ? `，鏡頭離地 ${N((z * 0.3048).toFixed(1))} 公尺${far > 3 ? `、在底線後方 ${N((far * 0.3048).toFixed(0))} 公尺` : ""}` : ""} <button class="fix">線不對？</button>`); stage("ball"); }
  else if (d.kind === "ball") { found(`記住球的顏色<i style="background:${lab(d.lab[0])};color:${lab(d.lab[0])}"></i>`); stage("frame"); }
  else if (d.kind === "frame") { stage("frame"); S.v = d.value; }
  else if (d.kind === "tracked") { found(`看完 ${N(d.frames.toLocaleString("en"))} 格`); stage("link"); }
  else if (d.kind === "linked") { found(`場上 ${N(d.players)} 位球員，球在 ${N(Math.round(d.seen * 100))}% 的畫面裡看得到`); stage("pose"); }
  else if (d.kind === "pose") { stage("pose"); S.v = d.value; }
  else if (d.kind === "posed") { found(`量了 ${N(d.looks.toLocaleString("en"))} 次身體動作`); stage("decode"); }
  else if (d.kind === "failed") fail(d);
  else if (d.kind === "result") done(d.result);
}

// ---- 指出球場
const say = (text, good) => { $("#match").textContent = text; $("#match").classList.toggle("good", !!good); $("#use").disabled = !text || good === null; };
const place = new Corners($("#court"), (m) => { say(""); crew?.reply({ ...m, snap: $("#snap").checked }); }, (d) => (!d.good ? say("這四個點圍不成球場，再調整一下。", null) : d.support ? say(`白線吻合 ${Math.round(d.support * 100)}%`, true) : say($("#snap").checked ? "附近沒有對得上的白線，會照你放的位置分析。" : "會照你放的位置分析。", false)));
$("#snap").onchange = () => place.pic && place.ask();
$("#use").onclick = () => { if (!state?.wait) return; const gone = performance.now() - state.wait; state.wait = 0; state.at += gone; state.t0 += gone; state.end = null; crew.reply({ done: true }); place.close(); view("run"); };

function release() { lock?.release?.().catch?.(() => {}); lock = null; crew?.stop(); crew = null; state = null; store.mark(null); }
function fail(d) { console.warn(d.stage, d.detail || d.why); $("#redo2").hidden = !(d.past || ORDER.indexOf(state?.k) > ORDER.indexOf("court")); release(); live.stop(); $("#why").textContent = d.why || "分析時發生錯誤。"; view("fail"); }

async function done(text) {
  const S = state, r = JSON.parse(text), shots = r.rallies.reduce((n, q) => n + q.shots.length, 0), top = Math.max(0, ...r.rallies.flatMap((q) => q.shots.map((s) => s.speed_mph || 0)));
  S.took[S.k] = (performance.now() - S.at) / 1000; for (const [k, t] of Object.entries(S.took)) if (k !== "boot") pace.learn(k, S.s, t); pace.save(); release();
  if (!shots) return fail({ past: true, why: "這一段裡沒有找到完整的來回。請確認畫面看得到整個球場，而且這一段有在打球。" });
  const thumb = await exposure(640, 0.8), big = await exposure(1600, 0.9);
  const run = { id: `${Date.now()}`, made: Date.now(), name: $("#name").textContent, seconds: S.s, took: (performance.now() - S.t0) / 1000, shape, thumb, sum: { rallies: r.rallies.length, shots, top, winners: r.rallies.map((q) => q.winner || null), types: r.rallies.length === 1 ? r.rallies[0].reason : null } };
  result = { run, text, big, fresh: true }; await store.add(run, text, big); finish(); await show(text, { video: src, intro: true, auto: !still });
}
/** 光繪照片：整段球路與每個人的動作疊在乾淨的球場上 */
function exposure(w, quality) { const c = document.createElement("canvas"); c.width = w; c.height = Math.round((w * live.size[1]) / live.size[0]); live.expose(c, live.best()); return new Promise((ok) => c.toBlob(ok, "image/jpeg", quality)); }
function finish() {
  const { run } = result, { sum } = run, one = sum.rallies === 1, w = sum.winners[0]; view("done"); $("#told").textContent = result.fresh ? `花了 ${exact(run.took)}，已存進分析紀錄。` : ""; $("#poster").disabled = !result.big; $("#redo").hidden = !(result.fresh && file);
  $("#score").textContent = one ? (w ? `${sum.shots} 拍來回，${w === "near" ? "近端" : "遠端"}拿下這一分` : `${sum.shots} 拍來回`) : `${sum.rallies} 個回合，共 ${sum.shots} 拍`;
  const cell = (v, u, n) => `<div><b>${v}${u ? `<small>${u}</small>` : ""}</b><span>${n}</span></div>`, r = JSON.parse(result.text), q = r.rallies.flatMap((x) => x.shots), net = q.map((s) => s.net_clearance_in).filter((x) => x != null && x >= 0);
  const ear = r.meta.sound; $("#heard").hidden = !ear; if (ear) $("#heard span").textContent = ear.heard === ear.of ? `用錄音核對過，${ear.of} 拍都聽得到擊球聲。` : `用錄音核對過，${ear.of} 拍裡聽得到 ${ear.heard} 拍的擊球聲。`;
  $("#stats").innerHTML = cell(sum.top ? kmh(sum.top) : "—", "km/h", "最快球速") + cell(net.length ? Math.round(Math.min(...net) * 2.54) : "—", "cm", "最低過網") + cell(one ? r.rallies[0].duration_s?.toFixed(0) ?? Math.round(r.rallies[0].end_t - r.rallies[0].start_t) : Math.max(...r.rallies.map((x) => x.shots.length)), one ? "秒" : "拍", one ? "這一回合" : "最長來回"); coach(r);
}
$("#open").onclick = enlarge;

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
/** 換一個對象：講過的直接拿出來，沒講過的等使用者按 */
function pick(id) {
  busy?.abort(); busy = null; who = id; for (const b of $("#who").children) { const on = +b.dataset.who === id; b.setAttribute("aria-checked", on); b.tabIndex = on ? 0 : -1; }
  const s = said(), box = $("#advice"); box.replaceChildren(); if (s.text) { box.append(...write(s.text, game.rallies, spot)); for (const [q, a] of s.more) box.append(line(q, "q"), ...write(a, game.rallies, spot)); } settle();
}
function settle() { const s = said(), on = !!s.text; $("#advice").hidden = !$("#advice").childNodes.length; $("#advice").setAttribute("aria-busy", !!busy); $("#more").hidden = !on || !!busy; $("#consult").hidden = on && !busy && !s.cut; $("#consult").textContent = busy ? "停下來" : on ? "重新講一次" : "聽聽教練怎麼說"; body.classList.toggle("talk", on || !!busy); size(); }
const line = (s, c) => { const e = document.createElement("p"); e.className = c; e.textContent = s; return e; };
/** 倒回某一拍：上面的 3D 會慢動作打到那一拍定格 */
function spot(i, n, b) { for (const e of document.querySelectorAll(".shot.on")) e.classList.remove("on"); b.classList.add("on"); tell({ spot: [i, n] }); }
async function consult(q) {
  const s = said(), me = result, me2 = who, stop = (busy = new AbortController()), box = $("#advice"), part = document.createElement("div"), shots = game.rallies.reduce((n, x) => n + x.shots.length, 0);
  if (q) box.append(line(q, "q")); else box.replaceChildren(); part.append(line(q ? "教練想一下…" : `教練正在看這 ${shots} 拍…`, "think")); box.append(part); settle(); (q ? part : box).scrollIntoView({ block: q ? "center" : "start", behavior: still ? "auto" : "smooth" });
  const talk = [{ role: "user", content: brief(game, who) }]; if (q) { talk.push({ role: "assistant", content: s.text }); for (const [x, y] of s.more.slice(-4)) talk.push({ role: "user", content: follow(x) }, { role: "assistant", content: y }); talk.push({ role: "user", content: follow(q) }); }
  const here = () => busy === stop && result === me && who === me2, show = (text) => { if (here() && text.trim()) part.replaceChildren(...write(text, game.rallies, spot)); }; let text = "", why = "";
  try { const out = await sample(talk, { signal: stop.signal, modelTier: "default", onText: (d) => show((text = d.text)) }); text = out.text; if (out.truncated) why = "（講到一半，字數到上限了。）"; }
  catch (e) { text = e?.text || text; why = { not_granted: "沒有同意使用 Claude，所以什麼都沒有送出去。", rate_limited: "現在問太多次了，過幾分鐘再試。" }[e?.code] || (stop.signal.aborted ? "" : "教練沒有回應，請再試一次。"); if (e?.code === "not_granted" && here()) $("#consult").disabled = true; }
  if (text.trim()) { if (q) s.more.push([q, text.trim()]); else s.text = text.trim(), (s.more = []), (s.cut = stop.signal.aborted || !!why); me.run.coach.last = me2; store.put(me.run); } // 停下來的也留著已經寫好的部分，還可以請他重講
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
