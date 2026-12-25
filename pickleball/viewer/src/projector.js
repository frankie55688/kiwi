// 逐格放映：影片的每一格由我們自己解碼、自己畫。畫面上是哪一格，數據和球路就算到哪一刻，兩個在同一次更新裡一起換，所以不會錯開。
// 只跟著播放器（<video>）貼數據是不夠的：手機上播放器報的時間，和眼睛看到的那一格不一定一樣，一忙就會差更多。
// 時間由畫面自己走（main.js）；<video> 只在開聲音的時候放聲音。不能逐格解碼的瀏覽器才照舊看 <video>。
const AHEAD = 8, SOON = 0.008, NEAR = 0.05, E = 0.0009, MOST = 1920;

/** 這個瀏覽器把 HDR 影格畫到畫布上時，會不會自己轉成一般的顏色（不會的話畫面會灰灰的）。做法和 browser/film.js 一樣：畫一格已知的綠色試試看 */
function converts(transfer) {
  try {
    const n = 16, d = new Uint8Array(n * n * 1.5).fill(125); d.fill(93, n * n, n * n * 1.25); d.fill(98, n * n * 1.25);
    const f = new VideoFrame(d, { format: "I420", codedWidth: n, codedHeight: n, timestamp: 0, colorSpace: { primaries: "bt2020", transfer, matrix: "bt2020-ncl", fullRange: false } });
    const c = document.createElement("canvas"); c.width = c.height = n; const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(f, 0, 0); f.close(); return g.getImageData(8, 8, 1, 1).data[0] < 40;
  } catch { return true; }
}

export class Projector {
  t = null; d = 0; on = false; dead = false; file = null; goal = null; sent = 0; // t、d：畫面上這一格的時間和長度（秒）；on：有畫面了；goal：要從哪裡開始
  line = []; run = 0; id = 0; ready = false; first = true; over = false; wait = []; // line：解好了還沒輪到的；first：還在等 goal 的那一格；over：後面沒有了

  /** canvas：蓋在 <video> 上面的畫布；url：打包好的 player.js；changed()：有新的一格可以畫了，或是放棄了 */
  constructor(canvas, url, changed) {
    this.c = canvas; this.g = canvas.getContext("2d", { alpha: false }); this.changed = changed;
    try { this.w = new Worker(url); this.w.onerror = () => this.quit(); this.w.onmessage = ({ data }) => this.hear(data); } catch { this.dead = true; }
  }

  /** 換一支影片：檔案，或是可以分段讀的網址 */
  load(file) { if (this.dead || file === this.file) return; this.file = file; this.ready = false; this.drop(); this.on = false; this.first = true; this.t = null; this.w.postMessage({ file, id: ++this.id }); }
  drop() { for (const q of this.line) q.f.close(); this.line = []; }
  /** 不行了：之後都看 <video> */
  quit() { if (this.dead) return; this.dead = true; this.drop(); this.on = false; this.w?.terminate(); this.tell(); }
  tell() { this.wait.splice(0).forEach((ok) => ok()); this.changed(); }

  hear(m) {
    if (m.f) {
      if (this.dead || m.run !== this.run) return m.f.close(); if (m.hdr && !(this.fine ??= converts(m.hdr))) return m.f.close(), this.quit();
      this.line.push(m); if (!this.first && !this.wait.length) return; // 播放中：輪到它的時候自然會畫
    } else if (m.bad) return this.quit(); else if (m.ready === this.id) { this.ready = true; if (this.goal != null) this.from(this.goal); return; } else if (m.end && m.run === this.run) this.over = true; else return;
    this.tell();
  }

  /** 從第 t 秒那一格開始準備 */
  from(t) { this.goal = t; this.first = true; this.over = false; this.sent = performance.now(); this.drop(); if (this.ready) this.w.postMessage({ run: ++this.run, from: t, room: AHEAD }); }
  used(n, clock) { if (n) this.w.postMessage({ more: n, clock }); }
  /** 解到第幾秒了：自己走的時鐘不能走得比這個快 */
  get reach() { const q = this.line.at(-1); return this.over ? Infinity : q ? q.t + q.d : this.t + this.d; }

  /** 播放中，走到第 c 秒：換成那時候該看到的一格，來不及的跳過。回傳畫面上這一格的時間；還在等就是 null */
  play(c) {
    const end = this.line.at(-1)?.t ?? this.t; let n = 0; if (this.goal == null || (!this.first && (c < this.t - 0.15 || (c > end + 1.2 && !this.over)))) this.from(c); // 跳到別的地方了
    const q = this.line; c += SOON; while (q.length > 1 && q[1].t <= c) q.shift().f.close(), n++; if (q.length && (this.first || q[0].t <= c)) this.paint(q.shift()), n++; this.used(n, c); return this.first ? null : this.t;
  }

  /** 停在第 t 秒該看到的，就是現在這一格嗎：第一個不早於 t 的（那一格還很遠的話，就是包含 t 的那一格；後面沒有了就是最後一格） */
  covers(t) { return this.on && !this.first && (this.t >= t - E ? this.t - t < NEAR : this.line.length ? this.line[0].t - t > NEAR : this.over); }
  settle(t) { let n = 0; while (this.line.length && (this.first || (this.t < t - E && this.line[0].t - t <= NEAR))) this.paint(this.line.shift()), n++; this.used(n); }
  /** 停著：換成第 t 秒的那一格 */
  rest(t) {
    this.settle(t); if (this.covers(t)) return; const busy = this.first && this.goal != null && (Math.abs(this.goal - t) < E || performance.now() - this.sent < 600), soon = !this.first && t > this.t && t - this.t < 0.3 && !this.over; // busy：拖時間軸的時候，前一次要的先看到再要下一次；soon：就在後面一點點，等它解出來
    if (!busy && !soon) this.from(t);
  }
  /** 輸出影片用：等到畫面上真的是第 t 秒的那一格 */
  async exact(t, ms = 5000) { for (const stop = performance.now() + ms; !this.dead; await new Promise((ok) => { this.wait.push(ok); setTimeout(ok, 200); })) { this.rest(t); if (this.covers(t)) return true; if (performance.now() > stop) break; } return false; }

  paint({ f, t, d, turn }) {
    const side = turn % 180 !== 0, W = side ? f.displayHeight : f.displayWidth, H = side ? f.displayWidth : f.displayHeight, k = Math.min(1, MOST / Math.max(W, H)), w = Math.round(W * k), h = Math.round(H * k), g = this.g;
    if (this.c.width !== w || this.c.height !== h) (this.c.width = w), (this.c.height = h);
    g.setTransform(1, 0, 0, 1, w / 2, h / 2); g.rotate((turn * Math.PI) / 180); const [a, b] = side ? [h, w] : [w, h]; g.drawImage(f, -a / 2, -b / 2, a, b); f.close();
    this.t = t; this.d = d; this.first = false; this.on = true;
  }
}
