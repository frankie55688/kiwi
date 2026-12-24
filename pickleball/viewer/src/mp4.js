// 最小的 MP4 封裝：一條 H.264 視訊，加上可有可無的 AAC（或 Opus）音訊。索引放在前面，手機和社群 App 都能直接播。
const text = (s) => Uint8Array.from(s, (c) => c.charCodeAt(0));
const u8 = (...v) => Uint8Array.from(v), num = (n, v) => { const a = new Uint8Array(n); for (let i = n - 1; i >= 0; i--) a[i] = v & 255, v = Math.floor(v / 256); return a; };
const u16 = (v) => num(2, v < 0 ? v + 65536 : v), u32 = (v) => num(4, v < 0 ? v + 4294967296 : v), zero = (n) => new Uint8Array(n);
const join = (list) => { const out = new Uint8Array(list.reduce((n, a) => n + a.length, 0)); let i = 0; for (const a of list) out.set(a, i), i += a.length; return out; };
const box = (name, ...body) => { const b = join(body.flat(Infinity)); return join([u32(b.length + 8), text(name), b]); };
const full = (name, version, flags, ...body) => box(name, u8(version), num(3, flags), ...body);
const runs = (list) => list.reduce((r, v) => { const l = r.at(-1); l && l[1] === v ? l[0]++ : r.push([1, v]); return r; }, []); // [個數, 值]
const MATRIX = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000].map(u32), PRIM = { bt709: 1, bt470bg: 5, smpte170m: 6 }, TRC = { bt709: 1, smpte170m: 6, "iec61966-2-1": 13 }, MAT = { rgb: 0, bt709: 1, bt470bg: 5, smpte170m: 6 };

function videoEntry(v) {
  const c = v.color; return box("avc1", zero(6), u16(1), zero(16), u16(v.width), u16(v.height), u32(0x480000), u32(0x480000), u32(0), u16(1), zero(32), u16(24), u16(-1), box("avcC", v.config),
    c && c.primaries ? box("colr", text("nclx"), u16(PRIM[c.primaries] ?? 2), u16(TRC[c.transfer] ?? 2), u16(MAT[c.matrix] ?? 2), u8(c.fullRange ? 128 : 0)) : []);
}
function audioEntry(a) {
  const head = [zero(6), u16(1), zero(8), u16(a.channels), u16(16), zero(4), u32(a.rate * 65536)], c = a.config;
  if (a.codec === "opus") return box("Opus", head, box("dOps", u8(0, a.channels), u16(c ? c[10] + 256 * c[11] : 312), u32(a.rate), u16(0), u8(0)));
  const tag = (t, ...b) => { const d = join(b.flat()); return join([u8(t, 0x80, 0x80, 0x80, d.length), d]); };
  return box("mp4a", head, full("esds", 0, 0, tag(3, u16(1), u8(0), tag(4, u8(0x40, 0x15), zero(3), u32(a.bitrate), u32(a.bitrate), tag(5, c)), tag(6, u8(2)))));
}

/**
 * video：{width, height, fps, config（avcC）, color, samples: [{data, key, time（秒）}]}，依編碼順序
 * audio：{codec: "aac" | "opus", rate, channels, bitrate, config, samples: [{data, size（取樣數）}]} 或 null
 * → Blob（video/mp4）
 */
export function mp4({ video, audio }) {
  const VT = video.fps * 512, step = VT / video.fps, n = video.samples.length, order = video.samples.map((s) => Math.round(s.time * VT)), dts = [...order].sort((a, b) => a - b), late = order.map((t, i) => t - dts[i]);
  const tracks = [{ id: 1, samples: video.samples, scale: VT, len: n * step, take: () => step, at: (i) => i / video.fps, entry: videoEntry(video), kind: ["vide", full("vmhd", 0, 1, zero(8))], size: [video.width, video.height] }];
  if (audio?.samples.length) { let t = 0; const at = audio.samples.map((s) => { const q = t; t += s.size; return q; }); tracks.push({ id: 2, samples: audio.samples, scale: audio.rate, len: t, take: (i) => audio.samples[i].size, at: (i) => at[i] / audio.rate, entry: audioEntry(audio), kind: ["soun", full("smhd", 0, 0, zero(4))], size: [0, 0] }); }
  // 每半秒的影像和聲音交錯存放，邊下載邊播也不會卡
  const body = [], end = Math.max(...tracks.map((k) => k.len / k.scale)); let pos = 0; for (const k of tracks) k.chunks = [], k.next = 0;
  for (let t = 0.5; t < end + 0.5; t += 0.5) for (const k of tracks) { const from = k.next, at = pos; while (k.next < k.samples.length && k.at(k.next) < t) { const d = k.samples[k.next++].data; body.push(d); pos += d.length; } if (k.next > from) k.chunks.push([at, k.next - from]); }
  const MT = 1000, long = Math.round(end * MT);
  const trak = (k, base) => box("trak", full("tkhd", 0, 3, zero(8), u32(k.id), zero(4), u32(Math.round((k.len / k.scale) * MT)), zero(8), zero(4), u16(k.id === 2 ? 256 : 0), zero(2), MATRIX, u32(k.size[0] * 65536), u32(k.size[1] * 65536)),
    box("mdia", full("mdhd", 0, 0, zero(8), u32(k.scale), u32(k.len), u16(0x55c4), zero(2)), full("hdlr", 0, 0, zero(4), text(k.kind[0]), zero(12), text("pickle.replay\0")),
      box("minf", k.kind[1], box("dinf", full("dref", 0, 0, u32(1), full("url ", 0, 1))), box("stbl", full("stsd", 0, 0, u32(1), k.entry),
        ((r) => full("stts", 0, 0, u32(r.length), r.map(([c, v]) => [u32(c), u32(v)])))(runs(k.samples.map((_, i) => k.take(i)))),
        k.id === 1 && late.some((v) => v) ? ((r) => full("ctts", 1, 0, u32(r.length), r.map(([c, v]) => [u32(c), u32(v)])))(runs(late)) : [],
        k.id === 1 ? ((r) => full("stss", 0, 0, u32(r.length), r.map(u32)))(k.samples.flatMap((s, i) => (s.key ? [i + 1] : []))) : [],
        ((r) => full("stsc", 0, 0, u32(r.length), r))(k.chunks.reduce((r, [, c], i) => (r.last === c ? r : ((r.last = c), r.push([u32(i + 1), u32(c), u32(1)]), r)), [])),
        full("stsz", 0, 0, u32(0), u32(k.samples.length), k.samples.map((s) => u32(s.data.length))), full("stco", 0, 0, u32(k.chunks.length), k.chunks.map(([p]) => u32(p + base))))))) ;
  const head = box("ftyp", text("isom"), u32(512), text("isomiso2avc1mp41")), moov = (base) => box("moov", full("mvhd", 0, 0, zero(8), u32(MT), u32(long), u32(0x10000), u16(256), zero(10), MATRIX, zero(24), u32(tracks.length + 1)), tracks.map((k) => trak(k, base)));
  const start = head.length + moov(0).length + 8; return new Blob([head, moov(start), u32(pos + 8), text("mdat"), ...body], { type: "video/mp4" });
}
