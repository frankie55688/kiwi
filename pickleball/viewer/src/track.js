// 從使用者的影片檔（mp4／mov）裡讀出一段聲音。只讀需要的幾塊，幾 GB 的影片也不必整個載入。
const U32 = (d, o) => d.getUint32(o), name4 = (d, o) => String.fromCharCode(d.getUint8(o), d.getUint8(o + 1), d.getUint8(o + 2), d.getUint8(o + 3)), big = (d, o) => U32(d, o) * 4294967296 + U32(d, o + 4);

/** 影片檔 → 讀取 [a, b) 的函式。src：Blob，或支援 Range 的網址 */
function reader(src) {
  let whole = src instanceof Blob ? src : null; return async (a, b) => {
    if (!whole) { const r = await fetch(src, { headers: { Range: `bytes=${a}-${b - 1}` } }); if (r.status === 206) return r.arrayBuffer(); if (!r.ok) throw new Error(`讀不到影片（${r.status}）`); whole = await r.blob(); }
    return whole.slice(a, b).arrayBuffer();
  };
}

/** 一層盒子：[[名稱, 內容開頭, 內容結尾]…] */
function boxes(d, a, b) { const out = []; while (a + 8 <= b) { let n = U32(d, a), h = 8; if (n === 1) n = big(d, a + 8), h = 16; if (n === 0) n = b - a; if (n < h || a + n > b) break; out.push([name4(d, a + 4), a + h, a + n]); a += n; } return out; }
const find = (d, a, b, ...path) => { for (const p of path) { const q = boxes(d, a, b).find((x) => x[0] === p); if (!q) return null; [, a, b] = q; } return [a, b]; };

/** AAC 的設定（AudioSpecificConfig）：[物件類型, 取樣率編號, 聲道編號]；不是一般的 AAC 就 null */
function config(d, a, b) {
  for (let i = a; i < b - 2; i++) if (d.getUint8(i) === 5) { // esds 裡標籤 5 就是它
    let p = i + 1, n = 0; for (let k = 0; k < 4 && p < b; k++) { const v = d.getUint8(p++); n = (n << 7) | (v & 127); if (!(v & 128)) break; } if (n < 2 || n > 64 || p + 2 > b) continue;
    const v = d.getUint16(p), type = v >> 11, rate = (v >> 7) & 15, ch = (v >> 3) & 15; if ([2, 5, 29].includes(type) && rate < 13 && ch > 0 && ch < 8) return [2, rate, ch];
  }
  return null;
}
const RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

/** 找出影片裡的 AAC 音軌 → {read, cfg, at（每一包的時間）, pos, size}；沒有就 null */
export async function open(src) {
  const read = reader(src); let at = 0, moov = null;
  for (let i = 0; i < 64 && !moov; i++) { const h = await read(at, at + 16); if (h.byteLength < 8) return null; const d = new DataView(h); let n = U32(d, 0); if (n === 1 && h.byteLength >= 16) n = big(d, 8); const k = name4(d, 4); if (!i && !/^[a-zA-Z0-9 ]{4}$/.test(k)) return null; if (k === "moov") moov = await read(at, at + n); if (n < 8) return null; at += n; }
  if (!moov) return null; const d = new DataView(moov), scale = (() => { const q = find(d, 8, d.byteLength, "mvhd"); return q ? U32(d, q[0] + (d.getUint8(q[0]) ? 20 : 12)) : 1000; })();
  for (const [k, a, b] of boxes(d, 8, d.byteLength)) {
    if (k !== "trak") continue; const h = find(d, a, b, "mdia", "hdlr"); if (!h || name4(d, h[0] + 8) !== "soun") continue;
    const md = find(d, a, b, "mdia", "mdhd"), st = find(d, a, b, "mdia", "minf", "stbl"), sd = st && find(d, ...st, "stsd"); if (!md || !sd || name4(d, sd[0] + 12) !== "mp4a") continue;
    const cfg = config(d, sd[0] + 16, sd[1]), ts = U32(d, md[0] + (d.getUint8(md[0]) ? 20 : 12)), T = (n) => find(d, ...st, n), sz = T("stsz"), tt = T("stts"), sc = T("stsc"), co = T("stco"), c64 = T("co64"); if (!cfg || !sz || !tt || !sc || !(co || c64)) continue;
    const n = U32(d, sz[0] + 8), one = U32(d, sz[0] + 4), size = new Uint32Array(n), pos = new Float64Array(n), time = new Float64Array(n); if (!n) continue; for (let i = 0; i < n; i++) size[i] = one || U32(d, sz[0] + 12 + 4 * i);
    let skip = 0, lead = 0; const el = find(d, a, b, "edts", "elst"); if (el) { const v = d.getUint8(el[0]), m = U32(d, el[0] + 4); let p = el[0] + 8; for (let i = 0; i < m; i++, p += v ? 20 : 12) { const dur = v ? big(d, p) : U32(d, p), mt = v ? (d.getInt32(p + 8) === -1 ? -1 : big(d, p + 8)) : d.getInt32(p + 4); if (mt < 0) lead += dur / scale; else { skip = mt / ts; break; } } } // 編輯清單：開頭要略過多少、晚多久才開始
    for (let i = 0, g = 0, t = 0; g < U32(d, tt[0] + 4); g++) { const c = U32(d, tt[0] + 8 + 8 * g), w = U32(d, tt[0] + 12 + 8 * g); for (let j = 0; j < c && i < n; j++) time[i++] = t / ts - skip + lead, (t += w); }
    const m = U32(d, sc[0] + 4), nc = U32(d, (co || c64)[0] + 4); for (let c = 0, g = 0, i = 0; c < nc && i < n; c++) { while (g + 1 < m && U32(d, sc[0] + 8 + 12 * (g + 1)) <= c + 1) g++; let p = co ? U32(d, co[0] + 8 + 4 * c) : big(d, c64[0] + 8 + 8 * c); for (let j = U32(d, sc[0] + 12 + 12 * g); j > 0 && i < n; j--) pos[i] = p, (p += size[i++]); }
    return { read, cfg, time, pos, size };
  }
  return null;
}

/** 解出影片第 a 到 b 秒的聲音 → {buffer, t0}（buffer 的開頭是影片的第 t0 秒）；不行就 null */
export async function clip(track, a, b, rate = 48000) {
  const { read, cfg, time, pos, size } = track, n = time.length, tick = 1024 / RATES[cfg[1]]; let i0 = 0, i1 = n; while (i0 < n - 1 && time[i0 + 1] < a - 4 * tick) i0++; while (i1 > i0 + 1 && time[i1 - 1] > b + 2 * tick) i1--; if (i1 - i0 < 2) return null;
  const parts = []; for (let i = i0; i < i1;) { let j = i + 1; while (j < i1 && pos[j] === pos[j - 1] + size[j - 1] && pos[j] - pos[i] < 1 << 20) j++; parts.push([i, j]); i = j; } // 連在一起的一次讀
  let total = 0; for (let i = i0; i < i1; i++) total += size[i] + 7; const out = new Uint8Array(total), where = new Float64Array(i1 - i0); for (let i = i0, p = 0; i < i1; i++) where[i - i0] = p, (p += size[i] + 7);
  const work = async () => { for (let q; (q = parts.shift());) { const [i, j] = q, d = new Uint8Array(await read(pos[i], pos[j - 1] + size[j - 1])); for (let k = i; k < j; k++) { const p = where[k - i0], len = size[k] + 7, [type, r, ch] = cfg; out.set([255, 241, ((type - 1) << 6) | (r << 2) | (ch >> 2), ((ch & 3) << 6) | (len >> 11), (len >> 3) & 255, ((len & 7) << 5) | 31, 252], p); out.set(d.subarray(pos[k] - pos[i], pos[k] - pos[i] + size[k]), p + 7); } } }; // 每一包前面加上 ADTS 標頭，瀏覽器就認得
  await Promise.all([work(), work(), work(), work()]); const buffer = await new OfflineAudioContext(2, 1, rate).decodeAudioData(out.buffer), cut = (i1 - i0) * tick - buffer.duration; // 有的瀏覽器會把開頭的暖機切掉，短了多少就晚多少
  return { buffer, t0: time[i0] + (cut > 0.004 && cut < 0.12 ? cut : 0) };
}
