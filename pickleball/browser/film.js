// 影片 → 一幀一幀的 BGR 影像。用瀏覽器內建的（通常是硬體）解碼器，影片只在本機讀取。
import { ALL_FORMATS, BlobSource, Input, VideoSampleSink } from "./mediabunny.mjs";

const CODE = { I420: 101, I420A: 101, NV12: 91, RGBA: 3, RGBX: 3, BGRA: 1, BGRX: 1 }; // OpenCV 的色彩轉換編號
const U8 = 0, U8x4 = 24, FILM = 38;

export class Film {
  static async open(file) {
    const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
    if (!(await input.canRead())) throw new Error("讀不懂這個檔案。請用 MP4、MOV 或 WebM 影片。");
    const track = await input.getPrimaryVideoTrack();
    if (!track) throw new Error("這個檔案裡沒有影像。");
    if (!(await track.canDecode())) throw new Error(`這個瀏覽器不能解碼這支影片（${(await track.getCodecParameterString()) || (await track.getCodec()) || "未知格式"}）。`);
    const film = new Film();
    const [stats, start, width, height, rotation] = await Promise.all([track.computePacketStats(), track.getFirstTimestamp(), track.getDisplayWidth(), track.getDisplayHeight(), track.getRotation()]);
    film.track = track; film.input = input; film.sink = new VideoSampleSink(track); film.rotation = rotation;
    film.meta = { width, height, count: stats.packetCount, fps: stats.averagePacketRate, start };
    film.prepare(0, 0, width, height, width, height, 1);
    return film;
  }

  // 之後的畫面先裁切成 (x0, y0)–(x1, y1)，再縮放成 w × h；縮圖是它的 1/k
  prepare(x0, y0, x1, y1, w, h, k) { const { width: W, height: H } = this.meta; this.view = [x0 / W, y0 / H, x1 / W, y1 / H, w, h, k]; }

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

  // 給預覽畫面用的小圖：主執行緒畫完上一張才拍下一張，不會拖慢分析
  shoot(s) {
    if (!this.live || this.busy || performance.now() - this.shotAt < this.gap) return null;
    const [x0, y0, x1, y1, w, h] = this.view, W = s.displayWidth, H = s.displayHeight, k = Math.min(1, 1120 / w), c = [Math.round(w * k), Math.round(h * k)];
    if (this.small?.width !== c[0] || this.small?.height !== c[1]) this.small = new OffscreenCanvas(...c), (this.pen = this.small.getContext("2d"));
    s.draw(this.pen, x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H, 0, 0, ...c);
    this.busy = true; this.shotAt = performance.now();
    return this.small.transferToImageBitmap();
  }

  take() { const s = this.shot; this.shot = null; return s; }

  async raw(s) {
    const r = s.visibleRect, w = r.width & ~1, h = r.height & ~1, code = CODE[s.format];
    if (code && s.format !== "I420A") {
      const yuv = code > 90, size = yuv ? (w * h * 3) / 2 : w * h * 4, buf = this.spare?.byteLength === size ? this.spare : new ArrayBuffer(size);
      this.spare = null;
      const layout = code === 101 ? [{ offset: 0, stride: w }, { offset: w * h, stride: w / 2 }, { offset: (w * h * 5) / 4, stride: w / 2 }] : code === 91 ? [{ offset: 0, stride: w }, { offset: w * h, stride: w }] : [{ offset: 0, stride: w * 4 }];
      try {
        await s.copyTo(buf, { rect: { x: r.x & ~1, y: r.y & ~1, width: w, height: h }, layout });
        return { buf, w, h, code, turn: s.rotation, yuv };
      } catch (e) { if (!this.told) console.warn("改用畫布讀取影格：", e), (this.told = true); }
    }
    // HDR 等特殊格式：請瀏覽器畫到畫布上再讀回來（同時會轉正）
    const W = s.displayWidth, H = s.displayHeight;
    if (this.canvas?.width !== W || this.canvas?.height !== H) this.canvas = new OffscreenCanvas(W, H), (this.ctx = this.canvas.getContext("2d", { willReadFrequently: true }));
    s.draw(this.ctx, 0, 0, W, H);
    return { buf: this.ctx.getImageData(0, 0, W, H).data.buffer, w: W, h: H, code: CODE.RGBA, turn: 0, yuv: false };
  }

  // 下一幀寫進 mem.HEAPU8 的 ptr，縮圖寫進 small，info（兩個 float64）= 和上一張差多少（−1 = 沒有上一張）、有沒有預覽圖。
  // cv：cvlite 模組。回傳時間戳（秒），−1 = 沒有了
  async next(cv, mem, ptr, small, info) {
    const f = await this.ahead;
    this.drop(this.shot);
    this.shot = f?.shot || null; this.t = f?.t;
    if (!f) return -1;
    this.ahead = this.pull();
    this.ahead.catch(() => {}); // 錯誤留到下一次 next() 再丟出來
    const size = f.buf.byteLength, at = (cv._space(size + 16) + 15) & ~15;
    cv.HEAPU8.set(new Uint8Array(f.buf), at);
    this.spare = f.buf;
    cv.HEAP32.set([at, f.yuv ? (f.h * 3) / 2 : f.h, f.w, f.yuv ? U8 : U8x4], cv._in_desc() >> 2);
    cv.HEAPF64.set([f.code, f.turn, ...this.view, this.fresh ? 1 : 0], cv._params() >> 3);
    this.fresh = false;
    if (cv._call(FILM, 1) !== 2) throw new Error(cv.UTF8ToString(cv._error_text()));
    const d = cv.HEAP32.subarray(cv._out_desc() >> 2, (cv._out_desc() >> 2) + 8), heap = mem.HEAPU8;
    heap.set(cv.HEAPU8.subarray(d[0], d[0] + d[1] * d[2] * 3), ptr);
    heap.set(cv.HEAPU8.subarray(d[4], d[4] + d[5] * d[6] * 3), small);
    mem.HEAPF64.set([cv.HEAPF64[cv._results() >> 3], this.shot ? 1 : 0], info >> 3);
    return f.t;
  }
}
