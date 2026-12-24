// 分析 worker：在 WebAssembly 裡執行和桌面版同一份 Python 分析程式。
import { loadPyodide } from "./pyodide.mjs";
import cvlite from "./cvlite.mjs";
import { bindCv } from "./cvbind.mjs";
import { Film } from "./film.js";
import { zip } from "./zip.js";

const nets = [], waiting = new Map();
let seq = 0, py, cv, film;
const tell = (kind, data = {}) => postMessage({ kind, ...data }), held = new Map();

// Python 送來的進度；有預覽圖的話一起交給主執行緒
function report(text) {
  const m = JSON.parse(text), shot = m.kind === "frame" || m.kind === "look" ? film.take() : m.kind === "pose" ? held.get(m.t) : null;
  if (stills.length) { const pics = stills.splice(0); postMessage({ ...m, pics }, pics); }
  else if (shot) held.delete(m.t), postMessage({ ...m, shot }, [shot]);
  else postMessage(m);
}

// Python 裡的 BGR 影像 → 可以交給主執行緒畫的圖
const stills = [];
function still(ptr, w, h) {
  const from = py._module.HEAPU8, img = new ImageData(w, h), to = img.data, c = new OffscreenCanvas(w, h);
  for (let i = 0, p = ptr; i < to.length; i += 4, p += 3) { to[i] = from[p + 2]; to[i + 1] = from[p + 1]; to[i + 2] = from[p]; to[i + 3] = 255; }
  c.getContext("2d").putImageData(img, 0, 0); stills.push(c.transferToImageBitmap());
}

async function get(name, as) {
  const r = await fetch(`./${name}`);
  if (!r.ok) throw new Error(`下載 ${name} 失敗（${r.status}）`);
  return as === "json" ? r.json() : new Uint8Array(await r.arrayBuffer());
}

async function boot() {
  const [pack, shared] = await Promise.all([get("python.json", "json"), get("files.json", "json")]);
  const std = URL.createObjectURL(new Blob([zip(pack.stdlib)]));
  const [p, c, ...libs] = await Promise.all([
    loadPyodide({ stdLibURL: std, lockFileContents: pack.lock, packageBaseUrl: new URL("./", import.meta.url).href, packages: [] }), cvlite(), ...shared.numpy.map(([file]) => get(file))]);
  py = p; cv = c;
  const put = (path, data) => { py.FS.mkdirTree(path.slice(0, path.lastIndexOf("/"))); py.FS.writeFile(path, data); };
  for (const [path, text] of Object.entries(pack.files)) put("/app/" + path, text);
  shared.numpy.forEach(([, path], i) => put("/app/" + path, libs[i]));
  bindCv(py, cv);
  py.registerJsModule("_host", {
    prepare: (...a) => film.prepare(...a),
    seek: (a, b, only) => film.seek(a, b, only ? new Set(JSON.parse(only)) : null),
    at: (times) => film.at(JSON.parse(times)),
    next: (...at) => film.next(cv, py._module, ...at), full: (ptr) => film.full(cv, py._module, ptr),
    watch: (on) => { film.live = on; },
    hear: (a, b) => film.hear(a, b, decode), sound: (ptr, n) => film.sound(py._module, ptr, n),
    keep: () => { const s = film.take(); if (s) held.set(film.t, s); },
    infer, still, tell: report, answer: () => (said.length ? Promise.resolve(said.shift()) : new Promise((ok) => { listen = ok; })),
  });
  await py.runPythonAsync("import sys; sys.path.insert(0, '/app'); import browser");
}

// 請主執行緒解碼一小段聲音（一次一段，後來的排隊）
let decoded = null, queue = Promise.resolve();
const decode = (mp4) => { const job = () => new Promise((ok, no) => { decoded = (d) => (d.x ? ok(d) : no(new Error(d.error))); postMessage({ kind: "decode", mp4 }, [mp4]); }); return (queue = queue.then(job, job)); };

// 交給最閒的神經網路 worker
function infer(name, ptr, size, count) {
  const buf = py._module.HEAPU8.slice(ptr, ptr + size).buffer, net = nets.reduce((a, b) => (b.load < a.load ? b : a)), id = ++seq;
  net.load += count;
  return new Promise((ok, no) => { waiting.set(id, { ok, no, done: () => (net.load -= count) }); net.port.postMessage({ id, name, buf, count }, [buf]); });
}

function join(port) {
  nets.push({ port, load: 0 });
  port.onmessage = ({ data: { id, out, error } }) => { const w = waiting.get(id); waiting.delete(id); w.done(); error ? w.no(new Error(error)) : w.ok(out); };
}

const why = (e) => { const s = String(e?.message || e).trim().split("\n"); return s.at(-1).replace(/^(?:\w+\.)*\w*(?:Error|Exception): /, ""); }; // Python 的錯誤只留最後一行
let started, asked = {}, listen = null; const said = []; // 使用者的回答
let opening = null; // 同一個檔案只打開一次
function load(file) {
  if (film?.file === file) return film; if (opening?.file === file) return opening.go;
  return (opening = { file, go: Film.open(file).then((f) => { film = f; tell("opened", f.meta); return f; }) }).go;
}
// 還在選範圍：先打開影片、給幾張小圖。新的要求會取代舊的
async function peek({ file, times, width, height, tag, from = 0, to }) {
  const kind = times.length ? "one" : "strip", me = (asked[kind] = {}), stale = () => asked[kind] !== me;
  try {
    const film = await load(file), { count, fps } = film.meta; if (stale()) return; const at = times.length ? times : Array.from({ length: tag }, (_, i) => from + ((i + 0.5) * ((to ?? count / fps) - from)) / tag);
    let i = 0; for await (const shot of film.glance(at, width, height)) { if (stale()) return shot.close(); postMessage({ kind: "thumb", i: i++, n: at.length, tag, shot }, [shot]); }
  } catch (e) { if (!stale()) tell("failed", { stage: "open", why: why(e), detail: String(e?.stack || e) }); }
}
// 長影片：一段一段聽擊球聲、看關鍵幀，找出每個回合。使用者隨時可以開始分析，那時就停下來
async function scout(file) {
  const me = (asked.scout = {}), stale = () => asked.scout !== me, STEP = 180;
  try {
    const film = await load(file), { count, fps, start } = film.meta, n = count / fps; let ear = null;
    for (let a = 0, b = 0; b < n; a = b) {
      b = a + 1.2 * STEP > n ? n : a + STEP; const e = await film.pulse(start + a, start + b, decode); if (stale()) return;
      if (!e) return tell("rallies", { deaf: true, at: 1, list: [] });
      tell("rallies", { at: (a + 0.5 * (b - a)) / n }); const { t, x } = await film.keys(start + a, start + b); if (stale()) return;
      await started; if (stale()) return; ear ??= py.pyimport("browser").Ear();
      tell("rallies", { at: b / n, list: JSON.parse(ear.hear(e, t.map((v) => v - start), x, b >= n)) });
    }
  } catch (e) { if (!stale()) tell("rallies", { deaf: true, at: 1, list: [], detail: String(e?.stack || e) }); }
}
// 每個回合各自的結果 → 一場比賽
async function merge({ texts, options }) {
  try { await started; tell("merged", { text: py.pyimport("browser").merge(texts, JSON.stringify(options)) }); } catch (e) { tell("merged", { why: why(e) }); }
}
self.onmessage = async ({ data }) => {
  if (data.drawn) { if (film) film.busy = false; return; } // 主執行緒畫完了，可以拍下一張
  if (data.decoded) return decoded?.(data.decoded);
  if (data.reply) { const text = JSON.stringify(data.reply); if (listen) { const go = listen; listen = null; go(text); } else said.push(text); return; }
  if (data.open) return void load(data.open).catch?.((e) => tell("failed", { stage: "open", why: why(e), detail: String(e?.stack || e) }));
  if (data.peek) return peek(data.peek);
  if (data.scout) return scout(data.scout);
  if (data.merge) return merge(data.merge);
  if (data.ports) { data.ports.forEach(join); started = boot(); started.then(() => tell("ready"), (e) => tell("failed", { stage: "boot", why: why(e), detail: String(e?.stack || e) })); return; }
  try {
    asked = {}; const old = film; await load(data.file); if (film === old) tell("opened", film.meta);
    await started;
    const main = py.globals.get("browser") ?? py.pyimport("browser");
    const result = await main.main(JSON.stringify(film.meta), JSON.stringify(data.options || {}));
    tell("result", { result });
  } catch (e) { tell("failed", { stage: "run", why: why(e), detail: String(e?.message || e) }); } finally { await film?.stop(); }
};
