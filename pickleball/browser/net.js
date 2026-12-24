// 神經網路 worker：EfficientDet-Lite2（找人）與 BlazePose（骨架），用 LiteRT 在 CPU 上執行。
import { loadAndCompile, loadLiteRt, Tensor } from "@litertjs/core";

const SIDE = { person: 448, pose: 256 }, MIN_SCORE = 0.2, MOST = 16;
let ready, port;
const models = {}, asked = new Map();

// 執行核心（11 MB 的 WebAssembly）由主執行緒編譯一次，每個 worker 共用
const get = self.fetch.bind(self), start = WebAssembly.instantiateStreaming, borrowed = new WeakMap();
self.fetch = async (url, o) => { const name = String(url?.url || url).split("/").pop(); if (!/^litert.*\.wasm$/.test(name)) return get(url, o); const r = new Response(); borrowed.set(r, () => get(url, o)); r.need = name; return r; };
WebAssembly.instantiateStreaming = async (source, imports) => {
  const r = await source, real = borrowed.get(r);
  if (!real) return start(r, imports);
  const module = await new Promise((ok) => { asked.set(r.need, ok); postMessage({ need: r.need }); });
  return module ? { module, instance: await WebAssembly.instantiate(module, imports) } : start(real(), imports);
};

// 模型權重放在 WebAssembly 檔的自訂區段裡：讀出名為 "model" 的那一段
export function section(bytes) {
  const leb = (at) => { let v = 0, s = 0, b; do { b = bytes[at++]; v |= (b & 127) << s; s += 7; } while (b & 128); return [v >>> 0, at]; };
  for (let at = 8; at < bytes.length;) {
    const id = bytes[at]; let size, body, len; [size, body] = leb(at + 1);
    if (id === 0) { let name; [len, name] = leb(body); if (String.fromCharCode(...bytes.subarray(name, name + len)) === "model") return bytes.slice(name + len, body + size); }
    at = body + size;
  }
  throw new Error("模型檔不完整");
}

const weights = {}; // 整場分析時兩個模型會輪流用很多次，不要每次都重新下載
async function load(name) {
  await (ready ??= loadLiteRt("./"));
  if (!weights[name]) { const r = await fetch(`./${name}.wasm`); if (!r.ok) throw new Error(`下載模型失敗（${r.status}）`); weights[name] = section(new Uint8Array(await r.arrayBuffer())); }
  const net = await loadAndCompile(weights[name], { accelerator: "wasm" });
  return { net, shape: [1, SIDE[name], SIDE[name], 3] };
}

// EfficientDet 的錨框：五層特徵、每格三種大小 × 三種長寬比
const anchors = (() => {
  const n = SIDE.person, out = [];
  for (let lv = 3; lv < 8; lv++) {
    const st = 2 ** lv, g = Math.ceil(n / st);
    for (let y = 0; y < g; y++) for (let x = 0; x < g; x++) for (let o = 0; o < 3; o++) for (const a of [1, 2, 0.5]) {
      const b = 3 * st * 2 ** (o / 3), q = Math.sqrt(a);
      out.push((y + 0.5) * st, (x + 0.5) * st, b / q, b * q);
    }
  }
  return Float32Array.from(out);
})();

// 一塊畫面的原始輸出 → 不重複的人 [編號, x0, y0, x1, y1（0–1）, 信心]
function people(k, box, score, classes) {
  const n = SIDE.person, found = [];
  for (let i = 0; i < score.length / classes; i++) {
    const p = score[i * classes];
    if (p <= MIN_SCORE) continue;
    const [ay, ax, ah, aw] = anchors.subarray(4 * i, 4 * i + 4), cy = box[4 * i] * ah + ay, cx = box[4 * i + 1] * aw + ax, h = Math.exp(box[4 * i + 2]) * ah, w = Math.exp(box[4 * i + 3]) * aw;
    found.push([k, Math.max(0, cx - w / 2) / n, Math.max(0, cy - h / 2) / n, Math.min(n, cx + w / 2) / n, Math.min(n, cy + h / 2) / n, p]);
  }
  found.sort((a, b) => b[5] - a[5]);
  const keep = [];
  for (const q of found) {
    if (keep.length >= MOST) break;
    const area = (o) => (o[3] - o[1]) * (o[4] - o[2]);
    if (keep.every((o) => { const i = Math.max(0, Math.min(q[3], o[3]) - Math.max(q[1], o[1])) * Math.max(0, Math.min(q[4], o[4]) - Math.max(q[2], o[2])); return i <= 0.5 * (area(q) + area(o) - i); })) keep.push(q);
  }
  return keep;
}

async function infer(name, bytes, count) {
  const other = name === "pose" ? "person" : "pose"; if (models[other]) (await models[other]).net.delete(), (models[other] = null); // 兩個模型不會同時用到：另一個先讓出記憶體
  const { net, shape } = await (models[name] ??= load(name)), size = shape[1] ** 2 * 3, rows = [];
  const x = name === "pose" ? new Float32Array(size) : new Uint8Array(size), k = name === "pose" ? 1 / 255 : 1;
  for (let i = 0; i < count; i++) {
    const src = bytes.subarray(i * size, (i + 1) * size);
    for (let j = 0; j < size; j += 3) x[j] = src[j + 2] * k, x[j + 1] = src[j + 1] * k, x[j + 2] = src[j] * k; // BGR → RGB
    const input = new Tensor(x, shape), outs = await net.run(input), data = {};
    input.delete();
    for (const o of outs) { data[name === "pose" ? o.type.layout.dimensions.reduce((a, b) => a * b, 1) : o.type.layout.dimensions.at(-1)] = o.toTypedArray().slice(); o.delete(); }
    if (name === "pose") rows.push(...data[195], ...data[117], data[1][0]);
    else { const c = Math.max(...Object.keys(data).map(Number)); for (const r of people(i, data[4], data[c], c)) rows.push(...r); }
  }
  return Float32Array.from(rows);
}

let queue = Promise.resolve(); // 一次跑一件
self.onmessage = ({ data }) => {
  if (data.need) return asked.get(data.need)(data.module);
  port = data.port; (models.person = load("person")).catch(() => { models.person = null; }); // 先載入好，不必等到要用的時候
  port.onmessage = ({ data: { id, name, buf, count } }) => {
    queue = queue.then(async () => {
      try { const out = await infer(name, new Uint8Array(buf), count); port.postMessage({ id, out }, [out.buffer]); } catch (e) { port.postMessage({ id, error: String(e?.message || e) }); }
    });
  };
};
