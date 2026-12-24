// 「存成影片」的畫面：先看成品的樣子、選要不要原影片和聲音，做的時候看得到進度，做完先播一次再存。
import { film, format, still } from "./reel.js";
import { open as listen } from "./track.js";

const $ = (h) => { const t = document.createElement("template"); t.innerHTML = h.trim(); return t.content.firstElementChild; };
const about = (s) => (s < 55 ? `${Math.max(5, Math.ceil(s / 5) * 5)} 秒` : `${Math.max(1, Math.round(s / 60))} 分鐘`);

export class Studio {
  constructor(app, ui, opts) { this.app = app; this.ui = ui; this.opts = opts; this.tracks = new Map(); }

  build() {
    const { R } = this.app, e = (this.el = $(`<section id="film" role="dialog" aria-modal="true" aria-label="存成影片" hidden><div class="fr"><canvas width="1080" height="1920" role="img" aria-label="影片預覽"></canvas><video playsinline loop controls hidden></video></div>
      <div class="fb"><h2>存成直式影片</h2><p data-k="say" role="status"></p>
        ${R.rallies.length > 1 ? `<div class="row" role="group" aria-label="要存哪一回合"><button class="chip" data-r="best">精華</button>${R.rallies.map((r) => `<button class="chip" data-r="${r.i}"><span class="n">${r.i + 1}</span><i>${r.shots.length} 拍</i></button>`).join("")}</div>` : ""}
        <div class="row" data-k="style" role="group" aria-label="影片的樣子"><button class="chip" data-s="ar">實際影片＋數據</button><button class="chip" data-s="3d">3D 動畫</button></div>
        <label class="sw" data-k="hold"><input type="checkbox"><span>精彩球停下來量給你看</span></label><label class="sw" data-k="deep"><input type="checkbox"><span>停下來時打開成 3D</span></label><label class="sw" data-k="intro"><input type="checkbox" checked><span>開頭先放一小段原影片</span></label><label class="sw" data-k="sound"><input type="checkbox" checked><span>加上擊球聲</span></label>
        <div class="pb" hidden><i></i></div><button class="go" data-k="go">開始製作</button><button class="lk" data-k="back">關閉</button></div></section>`));
    this.k = Object.fromEntries([...e.querySelectorAll("[data-k]")].map((q) => [q.dataset.k, q])); this.canvas = e.querySelector("canvas"); this.video = e.querySelector("video"); this.bar = e.querySelector(".pb"); this.rows = e.querySelector(".row"); this.ui.root.append(e);
    this.k.go.onclick = () => (this.state === "done" ? this.save() : this.make()); this.k.back.onclick = () => this.back(); if (this.rows) this.rows.onclick = (q) => { const b = q.target.closest("[data-r]"); if (b && this.state !== "busy") this.pick(b.dataset.r === "best" ? null : R.rallies[+b.dataset.r]); };
    this.k.style.onclick = (q) => { const b = q.target.closest("[data-s]"); if (b && this.state !== "busy" && b.dataset.s !== this.style) this.style = b.dataset.s, this.pick(this.r); };
    this.k.intro.onchange = this.k.hold.onchange = this.k.deep.onchange = () => this.state !== "busy" && this.pick(this.r); this.k.sound.onchange = () => this.state === "done" && this.pick(this.r);
    e.addEventListener("keydown", (q) => { q.stopPropagation(); if (q.key === "Escape" && this.state !== "busy") this.back(); }); addEventListener("pagehide", () => (this.halt = true));
  }

  /** page：從外面的網頁直接打開，關掉時要回到那裡。best：先選「精華」 */
  async open(page = false, best = false) {
    if (!this.el) this.build(); this.page = page; this.el.hidden = false; const own = this.app.original; this.k.style.hidden = !own; if (!own) this.style = "3d"; else this.style ??= "ar"; this.format ??= await format();
    if (!this.format) { this.turn("none"); this.k.say.textContent = "這個瀏覽器不能輸出影片。iPhone 請更新到 iOS 16.4 以上，電腦請用新版的 Chrome、Edge 或 Safari。"; return; }
    await this.pick(best ? null : this.app.rally); this.k.go.focus({ preventScroll: true });
  }

  /** 這一回合的原影片有沒有可以用的聲音 → 音軌（見 track.js）或 null：有就保留原聲，沒有就用合成的擊球聲 */
  async hear(r) {
    const { app } = this, S = app.S; if (!(await app.have(r))) return null; if (this.opts.embed && !S.file && typeof this.opts.video === "string") await (this.asked ??= Promise.race([new Promise((ok) => { S.given = ok; parent.postMessage({ need: "file" }, "*"); }), new Promise((ok) => setTimeout(ok, 1500))])); // 嵌在網頁裡時，檔案跟外面拿
    const src = app.source(r); if (!this.tracks.has(src)) this.tracks.set(src, listen(src).catch((e) => (console.warn(e), null))); return this.tracks.get(src);
  }

  /** 這個選項有出現而且打勾了嗎 */
  on(k) { return !this.k[k].hidden && this.k[k].firstElementChild.checked; }
  wants() { return { over: this.style === "ar", stop: this.on("hold"), deep: this.on("deep"), intro: this.on("intro") }; }

  /** r：哪一回合；null：精華 */
  async pick(r) {
    this.r = r; const best = r ? null : this.app.best(); this.clips = r ? [{ r }] : best.map((c, i) => ({ ...c, tail: i === best.length - 1 ? 5.6 : 1.7 })); this.turn("ready"); if (this.rows) for (const b of this.rows.children) { const on = b.dataset.r === (r ? String(r.i) : "best"); b.setAttribute("aria-pressed", on); if (on) this.rows.scrollTo({ left: b.offsetLeft - this.rows.offsetLeft - this.rows.clientWidth / 2 + b.offsetWidth / 2 }); }
    for (const b of this.k.style.children) b.setAttribute("aria-pressed", b.dataset.s === this.style); this.k.intro.hidden = this.style === "ar" || !this.app.original; this.k.hold.hidden = this.style !== "ar"; this.k.deep.hidden = !this.on("hold"); const id = (this.job = {}); while (this.app.S.film) await new Promise((ok) => setTimeout(ok, 30)); if (id !== this.job) return; // 前一張預覽還在畫
    this.hear(this.clips[0].r).then((q) => { if (id === this.job) this.k.sound.lastElementChild.textContent = q ? "保留影片原本的聲音" : "加上擊球聲"; });
    this.length = await still(this.app, this.clips, { ...this.format, width: 540, height: 960 }, this.canvas, this.wants()); if (id !== this.job || this.state !== "ready") return; this.k.say.textContent = `${r ? "" : `自動挑出 ${this.clips.length} 段：${this.clips.map((c) => c.name).join("、")}。`}${this.format.width} × ${this.format.height}，約 ${about(this.length)}。${r ? "適合限時動態、Reels 和 Shorts。" : ""}`;
  }

  turn(state) {
    this.state = state; const busy = state === "busy", done = state === "done"; this.k.go.hidden = busy || state === "none"; this.k.go.textContent = done ? `儲存影片（${(this.out.blob.size / 1048576).toFixed(0) || 1} MB）` : "開始製作"; this.k.go.disabled = false; this.k.back.textContent = busy ? "取消" : "關閉"; this.bar.hidden = !busy;
    for (const k of ["style", "hold", "deep", "intro", "sound"]) this.k[k].classList.toggle("no", busy || state === "none"); this.rows?.classList.toggle("no", busy); this.canvas.hidden = done; this.video.hidden = !done; if (!done && this.url) { this.video.pause(); this.video.removeAttribute("src"); this.video.load(); URL.revokeObjectURL(this.url); this.url = this.out = null; }
  }

  async make() {
    this.job = {}; this.turn("busy"); this.halt = false; while (this.app.S.film) await new Promise((ok) => setTimeout(ok, 30)); const fill = this.bar.firstElementChild; let lock = null, said = 0; fill.style.width = "0"; this.k.say.textContent = "正在一格一格畫…"; try { lock = await navigator.wakeLock?.request("screen"); } catch { /* 沒有這個功能 */ }
    try {
      this.out = await film(this.app, { clips: this.clips, ...this.wants(), sound: this.on("sound"), track: (r) => this.hear(r), format: this.format, canvas: this.canvas, halt: () => this.halt, ...this.opts.film, step: (u, left) => { fill.style.width = `${(100 * u).toFixed(1)}%`; const now = performance.now(); if (now - said > 900 && u > 0.02) said = now, (this.k.say.textContent = `完成 ${Math.floor(100 * u)}%，大約還要 ${about(left)}。請讓畫面保持開著。`); } });
      if (!this.out) return void this.pick(this.r); this.turn("done"); this.url = URL.createObjectURL(this.out.blob); this.video.src = this.url; this.video.muted = true; this.video.play().catch(() => 0); this.k.say.textContent = `做好了，長 ${Math.round(this.out.seconds)} 秒${this.out.sound === "own" ? "，有原本的聲音" : this.out.sound ? "，有擊球聲" : this.on("sound") ? "。這個瀏覽器不能編聲音，所以沒有聲音" : ""}。`; this.k.go.focus({ preventScroll: true });
    } catch (e) { console.warn(e); this.turn("ready"); this.k.say.textContent = document.hidden ? "切到別的 App 時中斷了，請再試一次。" : "這次沒有做成，請再試一次。"; }
    finally { lock?.release?.().catch?.(() => {}); }
  }

  async save() {
    const d = new Date(), p = (n) => String(n).padStart(2, "0"), name = `pickle-replay-${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}.mp4`, { blob } = this.out;
    if (this.opts.embed) { this.k.go.disabled = true; return void parent.postMessage({ save: { name, blob } }, "*"); } // 由外面的網頁存
    const file = new File([blob], name, { type: "video/mp4" });
    if (matchMedia("(pointer:coarse)").matches && navigator.canShare?.({ files: [file] })) { try { await navigator.share({ files: [file] }); this.saved("ok"); } catch (e) { if (e.name !== "AbortError") this.saved("fail"); } return; }
    const a = document.createElement("a"); a.href = this.url; a.download = name; a.click(); this.saved("ok", name);
  }
  /** how：ok、no（使用者取消）、fail */
  saved(how, name) { this.k.go.disabled = false; if (how !== "no") this.k.say.textContent = how === "ok" ? `存好了${name ? `：${name}` : ""}。` : "存檔沒有成功，請再試一次。"; }

  back() { if (this.state === "busy") { this.halt = true; return; } this.turn("ready"); this.el.hidden = true; if (this.page) parent.postMessage({ close: 1 }, "*"); else this.ui.root.querySelector("[data-a=film]")?.focus({ preventScroll: true }); }
}
