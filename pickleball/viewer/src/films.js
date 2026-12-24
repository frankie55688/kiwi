// 每個回合的實際影片從哪裡來：一支完整的影片、一段一個檔、存在網頁裡的片段，或留在手機裡的片段（輪到了才跟外面的網頁拿，記憶體才夠）。
const unpack = (s) => { const b = atob(s.slice(s.indexOf(",") + 1)), a = new Uint8Array(b.length); for (let i = 0; i < a.length; i++) a[i] = b.charCodeAt(i); return new Blob([a], { type: "video/mp4" }); };

export class Films {
  urls = []; files = []; asked = new Set(); waits = []; mine = null; // mine：使用者自己選的完整影片

  /** video：一個網址，或每一段一個（data: 開頭的是存在網頁裡的片段）。clips：每一段的 {at：從原影片的第幾秒剪起, crop：只留了哪一塊畫面}，沒有留下來的是 null。ask(k)：跟外面要第 k 段，拿到了會呼叫 give */
  constructor(R, { video, clips }, ask) {
    Object.assign(this, { R, ask, clips: clips || null, whole: Array.isArray(video) ? null : video || null, known: !!R.meta.cameras?.[0]?.P });
    if (Array.isArray(video)) video.forEach((v, k) => { if (v?.startsWith("data:")) this.put(k, unpack(v)); else this.urls[k] = v; });
  }

  /** 這一回合的影片網址；還沒拿到就是 undefined */
  url(r) { return this.mine?.url ?? this.whole ?? this.urls[r.part ?? 0]; }
  /** 看得到這一回合的實際影片嗎（要有影片，也要知道攝影機在哪裡） */
  can(r) { return this.known && !!(this.url(r) || this.clips?.[r.part ?? 0]); }
  /** 讀聲音用的：檔案或網址 */
  file(r) { return this.mine?.file ?? this.files[r.part ?? 0] ?? this.url(r); }
  /** 比賽時間 ＋ start ＝ 影片的第幾秒；crop：影片只有原來的哪一塊畫面 */
  source(r) { const s = this.R.source(r), c = this.mine || this.whole ? null : this.clips?.[s.k]; if (this.mine && this.R.match) s.start = 0; if (c) s.start -= c.at; return { ...s, crop: c?.crop || null }; } // 自己選的影片是完整的一支，時間不用再換算

  put(k, file) { this.files[k] = file; this.urls[k] = URL.createObjectURL(file); }
  want(r) { const k = r?.part ?? 0; if (!r || this.url(r) || !this.clips?.[k] || this.asked.has(k) || !this.ask) return; this.asked.add(k); this.ask(k); }
  /** 等這一回合的影片拿到手 */
  have(r) { if (this.url(r)) return Promise.resolve(true); if (!this.can(r)) return Promise.resolve(false); this.want(r); return new Promise((ok) => { this.waits.push([r.part ?? 0, ok]); setTimeout(() => ok(false), 8000); }); }
  /** 外面送來第 k 段（file = null：找不到了）。只留前後各一段，其他的先放掉 */
  give(k, file) {
    this.asked.delete(k); if (!file) this.clips[k] = null; else if (!this.urls[k]) { this.put(k, file); this.urls.forEach((u, i) => { if (u && Math.abs(i - k) > 1) URL.revokeObjectURL(u), delete this.urls[i], delete this.files[i]; }); }
    this.waits = this.waits.filter(([i, ok]) => i !== k || void ok(!!file));
  }
  choose(file) { if (this.mine) URL.revokeObjectURL(this.mine.url); this.mine = { file, url: URL.createObjectURL(file) }; }
}
