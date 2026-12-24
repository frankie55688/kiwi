// 影片 → 一幀一幀的 BGR 影像。用瀏覽器內建的（通常是硬體）解碼器，影片只在本機讀取。
import { ALL_FORMATS, AudioSampleSink, BlobSource, BufferTarget, EncodedAudioPacketSource, EncodedPacketSink, Input, Mp4OutputFormat, Output, VideoSampleSink } from "./mediabunny.mjs";

const HDR = { hlg: 1, "arib-std-b67": 1, pq: 2, smpte2084: 2, "smpte-st-2084": 2 };
const CODE = { I420: 101, I420A: 101, NV12: 91, RGBA: 3, RGBX: 3, BGRA: 1, BGRX: 1 }; // OpenCV 的色彩轉換編號
const U8 = 0, U8x4 = 24, FILM = 38, FULL = 43;

export class Film {
  static async open(file) {
    const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
    if (!(await input.canRead())) throw new Error("讀不懂這個檔案。請用 MP4、MOV 或 WebM 影片。");
    const track = await input.getPrimaryVideoTrack();
    if (!track) throw new Error("這個檔案裡沒有影像。");
    if (!(await track.canDecode())) throw new Error(`這個瀏覽器不能解碼這支影片（${(await track.getCodecParameterString()) || (await track.getCodec()) || "未知格式"}）。`);
    const film = new Film(); film.file = file;
    const [stats, start, width, height, rotation] = await Promise.all([track.computePacketStats(), track.getFirstTimestamp(), track.getDisplayWidth(), track.getDisplayHeight(), track.getRotation()]);
    film.track = track; film.input = input; film.sink = new VideoSampleSink(track); film.rotation = rotation;
    film.meta = { width, height, count: stats.packetCount, fps: stats.averagePacketRate, start };
    film.prepare(0, 0, width, height, width, height, 1, 1);
    return film;
  }

  // 之後的畫面先裁切成 (x0, y0)–(x1, y1)，再縮放成 w × h，亮度乘 gain 倍；縮圖是它的 1/k
  prepare(x0, y0, x1, y1, w, h, k, gain) { const { width: W, height: H } = this.meta; this.view = [x0 / W, y0 / H, x1 / W, y1 / H, w, h, k]; this.gain = gain; }

  // 某幾個瞬間的小圖（選範圍時用），填滿 w × h，多的裁掉
  async *glance(times, w, h) {
    const { width: W, height: H, start } = this.meta, k = Math.max(w / W, h / H), c = new OffscreenCanvas(w, h), g = c.getContext("2d");
    for await (const s of new VideoSampleSink(this.track).samplesAtTimestamps(times.map((t) => start + t))) { if (s) s.draw(g, (w - W * k) / 2, (h - H * k) / 2, W * k, H * k), s.close(); yield c.transferToImageBitmap(); }
  }

  live = false; busy = false; shotAt = 0; gap = 90; shot = null; // 預覽

  drop(shot) { if (shot) shot.close(), (this.busy = false); } // 沒用到的預覽圖要馬上釋放

  async stop() {
    const it = this.it, p = this.ahead;
    this.it = this.ahead = null;
    this.drop(this.take());
    try { this.drop((await p)?.shot); await it?.return(); } catch { /* 已經停了 */ }
  }

  // 從第 a 秒到第 b 秒的連續畫面。only：只要這幾個時間戳的（其他的解碼後直接丟掉）
  async seek(a, b, only) { await this.stop(); this.from = a; this.only = only; this.fresh = true; this.it = this.sink.samples(a, b); this.ahead = this.pull(); }

  // 幾個分散的瞬間
  async at(times) { await this.stop(); this.from = -Infinity; this.only = null; this.fresh = true; this.it = this.sink.samplesAtTimestamps(times); this.ahead = this.pull(); }

  // 先解好下一幀放著：Python 在算這一幀的時候，解碼器不會閒著
  async pull() {
    const it = this.it;
    for (;;) {
      const { value: s, done } = await it.next();
      if (done) return null;
      if (!s) continue;
      if (s.timestamp < this.from || (this.only && !this.only.has(s.timestamp))) { s.close(); continue; }
      try { return { t: s.timestamp, shot: this.shoot(s), ...(await this.raw(s)) }; } finally { s.close(); }
    }
  }

  // 把要分析的範圍畫滿 w × h 的畫布。Safari 畫影格時會忽略「來源範圍」，所以是整張放大、移到對的位置
  paint(s, pen, w, h) { const [x0, y0, x1, y1] = this.view, W = w / (x1 - x0), H = h / (y1 - y0); s.draw(pen, -x0 * W, -y0 * H, W, H); }

  // 給預覽畫面用的小圖：主執行緒畫完上一張才拍下一張，不會拖慢分析
  shoot(s) {
    if (!this.live || this.busy || performance.now() - this.shotAt < this.gap) return null;
    const [, , , , w, h] = this.view, k = Math.min(1, 1120 / w), c = [Math.round(w * k), Math.round(h * k)];
    if (this.small?.width !== c[0] || this.small?.height !== c[1]) this.small = new OffscreenCanvas(...c), (this.pen = this.small.getContext("2d"));
    this.paint(s, this.pen, ...c);
    this.busy = true; this.shotAt = performance.now();
    return this.small.transferToImageBitmap();
  }

  take() { const s = this.shot; this.shot = null; return s; }

  // 有的瀏覽器複製影格時會弄錯每一列的間距。第一張和「畫到畫布上」的結果比對，差太多就不能用
  honest(s, buf, w, h, full) {
    const f = s.toVideoFrame(), g = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
    g.drawImage(f, 0, 0, w, h); f.close();
    const c = g.getImageData(0, 0, w, h).data, y = new Uint8Array(buf);
    let off = 0, n = 0;
    for (let i = w + 1; i < w * h; i += 101, n++) off += Math.abs((full ? y[i] : ((y[i] - 16) * 255) / 219) - 0.2126 * c[4 * i] - 0.7152 * c[4 * i + 1] - 0.0722 * c[4 * i + 2]);
    return off / n < 14;
  }

  // 這個瀏覽器把 HDR 影格畫到畫布上時，會不會自己轉成一般的顏色：畫一格已知的綠色試試看（轉過的話，紅色會變成 0）
  static converts(transfer) {
    try {
      const n = 16, d = new Uint8Array(n * n * 1.5).fill(125); d.fill(93, n * n, n * n * 1.25); d.fill(98, n * n * 1.25);
      const f = new VideoFrame(d, { format: "I420", codedWidth: n, codedHeight: n, timestamp: 0, colorSpace: { primaries: "bt2020", transfer, matrix: "bt2020-ncl", fullRange: false } });
      const g = new OffscreenCanvas(n, n).getContext("2d", { willReadFrequently: true }); g.drawImage(f, 0, 0); f.close(); return g.getImageData(8, 8, 1, 1).data[0] < 40;
    } catch { return true; } // 試不出來就維持原樣
  }

  async raw(s) {
    const cs = s.colorSpace, hdr = (cs?.primaries === "bt2020" && HDR[cs.transfer]) || 0;
    const r = s.visibleRect, w = r.width & ~1, h = r.height & ~1, code = CODE[s.format];
    if (code && s.format !== "I420A" && this.copies !== false) {
      const yuv = code > 90, size = yuv ? (w * h * 3) / 2 : w * h * 4, buf = this.spare?.byteLength === size ? this.spare : new ArrayBuffer(size);
      this.spare = null;
      const layout = code === 101 ? [{ offset: 0, stride: w }, { offset: w * h, stride: w / 2 }, { offset: (w * h * 5) / 4, stride: w / 2 }] : code === 91 ? [{ offset: 0, stride: w }, { offset: w * h, stride: w }] : [{ offset: 0, stride: w * 4 }];
      try {
        await s.copyTo(buf, { rect: { x: r.x & ~1, y: r.y & ~1, width: w, height: h }, layout });
        const full = yuv && s.colorSpace?.fullRange ? 1 : 0;
        this.copies ??= !yuv || this.honest(s, buf, w, h, full);
        if (this.copies) return { buf, w, h, code, turn: s.rotation, yuv, full, view: this.view, hdr };
        throw new Error("複製出來的影格和畫面不符");
      } catch (e) { this.copies = false; console.warn("改用畫布讀取影格：", e); }
    }
    // HDR 等特殊格式：請瀏覽器畫到畫布上再讀回來（同時裁切、縮放、轉正）
    const [, , , , tw, th, k] = this.view;
    if (this.canvas?.width !== tw || this.canvas?.height !== th) this.canvas = new OffscreenCanvas(tw, th), (this.ctx = this.canvas.getContext("2d", { willReadFrequently: true })), (this.ctx.imageSmoothingQuality = "high");
    this.paint(s, this.ctx, tw, th); if (hdr) this.managed ??= Film.converts(cs.transfer);
    return { buf: this.ctx.getImageData(0, 0, tw, th).data.buffer, w: tw, h: th, code: CODE.RGBA, turn: 0, yuv: false, full: 0, view: [0, 0, 1, 1, tw, th, k], hdr: this.managed ? 0 : hdr };
  }

  // 錄音：從第 a 秒開始的單聲道聲音，之後用 sound() 一段一段拿。回傳取樣率，0 = 沒有聲音或不能解碼。
  // decode(一小段 MP4)：請主執行緒解碼（舊的 Safari 在 worker 裡只能解影像）
  async hear(a, b, decode) {
    const track = await this.input.getPrimaryAudioTrack(); this.tape = null;
    if (!track) return 0;
    for (const read of (await track.canDecode()) ? [tones, borrow] : [borrow]) {
      try { const it = flow(read(track, a, b, decode), a), first = (await it.next()).value; if (first) return (this.tape = { it, x: first.x }), first.rate; } catch (e) { console.warn("讀不到聲音：", e); }
    }
    return 0;
  }

  // 第 a 到 b 秒的錄音 → 每一毫秒的能量（只算 700 Hz 以上），用來找回合。null = 沒有聲音或不能解碼
  async pulse(a, b, decode) {
    const track = await this.input.getPrimaryAudioTrack(); if (!track) return null;
    for (const read of (await track.canDecode()) ? [borrow, tones] : [borrow]) {
      const out = new Float32Array(Math.round((b - a) * 1000)), hear = pulses(out);
      try { for await (const { t, rate, x } of read(track, a, b, decode)) hear(t - a, rate, x); return out; } catch (e) { console.warn("讀不到聲音：", e); }
    }
    return null;
  }

  // 第 a 到 b 秒之間的關鍵幀 → { t: 秒數, x: 灰階小圖，每張 32 × 18 }。只解關鍵幀，很快；壓縮時遇到切鏡頭，也會剛好放一張
  async keys(a, b) {
    const sink = (this.heads ??= new EncodedPacketSink(this.track)), all = [], only = { metadataOnly: true }, W = 128, H = 72, K = 4;
    for (let p = (await sink.getKeyPacket(a, only)) ?? (await sink.getFirstPacket(only)); p && p.timestamp < b; p = await sink.getNextKeyPacket(p, only)) if (p.timestamp >= a) all.push(p.timestamp);
    const gaps = all.slice(1).map((v, i) => v - all[i]).sort((p, q) => p - q), t = [], least = (gaps[gaps.length >> 1] ?? 9) < 1.5 ? 1.45 : 0; // 每秒都有的話挑著看就好
    for (const v of all) if (!t.length || v - t.at(-1) > least) t.push(v);
    const g = new OffscreenCanvas(W, H).getContext("2d", { willReadFrequently: true }), w = W / K, h = H / K, x = new Uint8Array(t.length * w * h); let i = 0;
    for await (const s of new VideoSampleSink(this.track).samplesAtTimestamps(t)) {
      if (s) {
        s.draw(g, 0, 0, W, H); s.close(); const c = g.getImageData(0, 0, W, H).data, sum = new Float32Array(w * h);
        for (let y = 0, j = 0; y < H; y++) for (let q = 0; q < W; q++, j += 4) sum[((y / K) | 0) * w + ((q / K) | 0)] += 0.299 * c[j] + 0.587 * c[j + 1] + 0.114 * c[j + 2];
        x.set(sum.map((v) => v / K / K), i * w * h);
      }
      i++;
    }
    return { t, x };
  }

  // 接下來最多 n 個取樣寫進 mem.HEAPF32 的 ptr。回傳寫了幾個，−1 = 沒有了
  async sound(mem, ptr, n) {
    const q = this.tape; let k = 0;
    while (k < n) {
      if (!q.x?.length) { const { value, done } = await q.it.next(); if (done) break; q.x = value.x; continue; }
      const part = q.x.subarray(0, n - k); mem.HEAPF32.set(part, (ptr >> 2) + k); k += part.length; q.x = q.x.subarray(part.length);
    }
    return k || -1;
  }

  // 下一幀的縮圖寫進 mem.HEAPU8 的 small，info（兩個 float64）= 和上一張差多少（−1 = 沒有上一張）、有沒有預覽圖。
  // cv：cvlite 模組。回傳時間戳（秒），−1 = 沒有了
  async next(cv, mem, small, info) {
    const f = await this.ahead;
    this.drop(this.shot);
    this.shot = f?.shot || null; this.t = f?.t;
    if (!f) return -1;
    if (this.now) this.spare = this.now.buf; // 這一張的原始資料要留到讀下一張，整張畫面用到才轉換
    this.now = f;
    this.ahead = this.pull();
    this.ahead.catch(() => {}); // 錯誤留到下一次 next() 再丟出來
    const [, , , , w, h, k] = f.view;
    this.turn(cv, mem, FILM, [Math.floor(w / k), Math.floor(h / k)], small);
    this.fresh = false;
    mem.HEAPF64.set([cv.HEAPF64[cv._results() >> 3], this.shot ? 1 : 0], info >> 3);
    return f.t;
  }

  // 現在這一張，整張轉成分析用的大小
  full(cv, mem, ptr) { this.turn(cv, mem, FULL, this.now.view.slice(4, 6), ptr); }

  turn(cv, mem, op, [w, h], ptr) {
    const f = this.now, at = (cv._space(f.buf.byteLength + 16) + 15) & ~15;
    cv.HEAPU8.set(new Uint8Array(f.buf), at);
    cv.HEAP32.set([at, f.yuv ? (f.h * 3) / 2 : f.h, f.w, f.yuv ? U8 : U8x4], cv._in_desc() >> 2);
    cv.HEAPF64.set([f.code, f.turn, ...f.view.slice(0, 4), w, h, 1, this.fresh ? 1 : 0, f.full, this.gain, f.hdr], cv._params() >> 3);
    if (cv._call(op, 1) !== 1) throw new Error(cv.UTF8ToString(cv._error_text()));
    const [from, rows, cols] = cv.HEAP32.subarray(cv._out_desc() >> 2);
    mem.HEAPU8.set(cv.HEAPU8.subarray(from, from + rows * cols * 3), ptr);
  }
}

// ---- 聲音：每一小段是 { t: 第幾秒開始, rate, x: 單聲道 }
async function* tones(track, a, b) {
  for await (const s of new AudioSampleSink(track).samples(a, b)) {
    try {
      const n = s.numberOfFrames, c = Math.min(2, s.numberOfChannels), x = new Float32Array(n), one = new Float32Array(n);
      for (let k = 0; k < c; k++) { s.copyTo(one, { planeIndex: k, format: "f32-planar" }); for (let i = 0; i < n; i++) x[i] += one[i] / c; }
      yield { t: s.timestamp, rate: s.sampleRate, x };
    } finally { s.close(); }
  }
}

// 每 30 秒包成一個小 MP4，請主執行緒解碼。開頭多給 0.3 秒，讓解碼器暖身
async function* borrow(track, a, b, decode) {
  const sink = new EncodedPacketSink(track), codec = await track.getCodec(), decoderConfig = await track.getDecoderConfig(), WARM = 0.3;
  for (let from = a, p = await sink.getPacket(Math.max(a - WARM, await track.getFirstTimestamp())); p && from < b; from += 30) {
    const out = new Output({ format: new Mp4OutputFormat({ fastStart: "in-memory" }), target: new BufferTarget() }), src = new EncodedAudioPacketSource(codec), t0 = p.timestamp, to = Math.min(b, from + 30);
    out.addAudioTrack(src); await out.start(); let next = null;
    for (; p && p.timestamp < to; p = await sink.getNextPacket(p)) { if (!next && p.timestamp >= to - WARM) next = p; await src.add(p.clone({ timestamp: p.timestamp - t0 }), { decoderConfig }); }
    await out.finalize(); const { rate, x } = await decode(out.target.buffer), skip = Math.max(0, Math.round((from - t0) * rate));
    yield { t: t0 + skip / rate, rate, x: x.subarray(skip, Math.round((to - t0) * rate)) }; p = next ?? p;
  }
}

// 高通濾波（二階，700 Hz），再把每一毫秒的平均能量加進 out。濾波器的狀態跨段保留，接縫才不會多出一聲
function pulses(out) {
  let rate = 0, b0, b1, a1, a2, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  return (t, hz, x) => {
    if (hz !== rate) { rate = hz; const w = (2 * Math.PI * 700) / hz, c = Math.cos(w), q = Math.sin(w) / Math.SQRT2, k = 1 + q; b0 = (1 + c) / 2 / k; b1 = -(1 + c) / k; a1 = (-2 * c) / k; a2 = (1 - q) / k; }
    const step = 1000 / hz, one = step;
    for (let i = 0, at = t * 1000; i < x.length; i++, at += step) {
      const v = x[i], y = b0 * v + b1 * x1 + b0 * x2 - a1 * y1 - a2 * y2; x2 = x1; x1 = v; y2 = y1; y1 = y;
      if (at >= 0 && at < out.length) out[at | 0] += y * y * one;
    }
  };
}

// 接成連續的聲音：從第 a 秒開始，缺的補零，重疊的丟掉
async function* flow(parts, a) {
  let pos = 0;
  for await (const { t, rate, x } of parts) {
    let at = Math.round((t - a) * rate); if (Math.abs(at - pos) < rate / 250) at = pos; // 時間戳的誤差
    if (at > pos) yield { rate, x: new Float32Array(Math.min(at - pos, 600 * rate)) }, (pos = at);
    if (at + x.length > pos) yield { rate, x: x.subarray(pos - at) }, (pos = at + x.length);
  }
}
