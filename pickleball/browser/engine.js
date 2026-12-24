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
    next: (...at) => film.next(cv, py._module, ...at),
    watch: (on) => { film.live = on; },
    hear: (a, b) => film.hear(a, b, decode), sound: (ptr, n) => film.sound(py._module, ptr, n),
    keep: () => { const s = film.take(); if (s) held.set(film.t, s); },
    infer, still, tell: report, answer: () => (said.length ? Promise.resolve(said.shift()) : new Promise((ok) => { listen = ok; })),
  });
  await py.runPythonAsync("import sys; sys.path.insert(0, '/app'); import browser");
}

// 請主執行緒解碼一小段聲音（一次一段）
let decoded = null;
const decode = (mp4) => new Promise((ok, no) => { decoded = (d) => (d.x ? ok(d) : no(new Error(d.error))); postMessage({ kind: "decode", mp4 }, [mp4]); });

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
// 還在選範圍：先打開影片、給幾張小圖。新的要求會取代舊的
async function peek({ file, times, width, height, tag }) {
  const kind = times.length ? "one" : "strip", me = (asked[kind] = {}), stale = () => asked[kind] !== me;
  try {
    if (film?.file !== file) film = await Film.open(file), tell("opened", film.meta);
    const { count, fps } = film.meta, at = times.length ? times : Array.from({ length: tag }, (_, i) => ((i + 0.5) * count) / fps / tag);
    let i = 0; for await (const shot of film.glance(at, width, height)) { if (stale()) return shot.close(); postMessage({ kind: "thumb", i: i++, n: at.length, tag, shot }, [shot]); }
  } catch (e) { if (!stale()) tell("failed", { stage: "open", why: why(e), detail: String(e?.stack || e) }); }
}
self.onmessage = async ({ data }) => {
  if (data.drawn) { if (film) film.busy = false; return; } // 主執行緒畫完了，可以拍下一張
  if (data.decoded) return decoded?.(data.decoded);
  if (data.reply) { const text = JSON.stringify(data.reply); if (listen) { const go = listen; listen = null; go(text); } else said.push(text); return; }
  if (data.peek) return peek(data.peek);
  if (data.ports) { data.ports.forEach(join); started = boot(); started.then(() => tell("ready"), (e) => tell("failed", { stage: "boot", why: why(e), detail: String(e?.stack || e) })); return; }
  try {
    asked = {}; if (film?.file !== data.file) film = await Film.open(data.file); tell("opened", film.meta);
    await started;
    const main = py.globals.get("browser") ?? py.pyimport("browser");
    const result = await main.main(JSON.stringify(film.meta), JSON.stringify(data.options || {}));
    tell("result", { result });
  } catch (e) { tell("failed", { stage: "run", why: why(e), detail: String(e?.message || e) }); } finally { await film?.stop(); }
};
