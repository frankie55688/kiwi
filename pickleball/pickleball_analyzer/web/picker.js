// 選要分析的範圍：縮圖條和兩端的把手。長影片多一條全片時間軸，和「聽擊球聲找到的回合」，點一個就選好。
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const SHORT = 100, HUNT = 45; // 比 SHORT 秒短：縮圖條就是整支影片；比 HUNT 秒長：值得先找回合

export class Picker {
  /**
   * root：這一頁的容器。hooks：jump(秒, 要不要播)；strip(起, 迄) = 要這一段的小圖；cost(影片幾秒) → 要算幾秒；about(幾秒) → 說法；
   * verb(選到的回合或 null) → 按鈕上的字（可以不給）；all(要不要) = 開始分析全部的回合，或停下來
   */
  constructor(root, hooks) {
    this.$ = (s, e = root) => e.querySelector(s); Object.assign(this, hooks); this.close();
    const { $ } = this, trim = $("#trim"), map = $("#map"), sel = $(".trim .sel"), at = (e) => { const r = trim.getBoundingClientRect(); return this.lo + ((this.hi - this.lo) * (e.clientX - r.left)) / r.width; };
    for (const h of trim.querySelectorAll(".h")) {
      const k = h.dataset.h; h.onpointerdown = (e) => { e.preventDefault(); h.setPointerCapture(e.pointerId); h.focus({ preventScroll: true }); this.touched = true; };
      h.onpointermove = (e) => { if (h.hasPointerCapture(e.pointerId) && this.n) this.drag(k, clamp(at(e), this.lo, this.hi)); };
      h.onlostpointercapture = () => { const m = 0.05 * (this.hi - this.lo); if (this.a - this.lo < m || this.hi - this.b < m) this.frame(); };
      h.onkeydown = (e) => { const d = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10 }[e.key]; if (!d || !this.n) return; e.preventDefault(); this.touched = true; this.drag(k, this[k] + d); if (this.a < this.lo || this.b > this.hi) this.frame(); };
    }
    let from = null; // 按住中間：整段一起移動
    sel.onpointerdown = (e) => { from = [at(e), this.a, this.b]; this.touched = true; sel.setPointerCapture(e.pointerId); };
    sel.onpointermove = (e) => { if (!from) return; const d = clamp(at(e) - from[0], this.lo - from[1], this.hi - from[2]); this.set(from[1] + d, from[2] + d); this.jump(this.a); };
    sel.onpointerup = sel.onpointercancel = () => { if (from) from = null, this.frame(); };
    map.onpointerdown = (e) => { map.setPointerCapture(e.pointerId); this.touched = true; this.scrub(e); }; map.onpointermove = (e) => map.hasPointerCapture(e.pointerId) && this.scrub(e);
    map.onkeydown = (e) => { const d = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -5, PageUp: 5 }[e.key]; if (!d) return; e.preventDefault(); this.touched = true; this.step(d); };
    $("#order").onclick = () => { this.touched = true; this.long = !this.long; this.chips(true); };
    $("#picks").onclick = (e) => { const b = e.target.closest("button"); if (b) this.touched = true, this.choose(+b.dataset.i, true); };
    $("#picks").onkeydown = (e) => { const d = { ArrowLeft: -1, ArrowRight: 1, Home: -1e9, End: 1e9 }[e.key], all = [...$("#picks").children]; if (!d || !all.length) return; e.preventDefault(); const b = all[clamp(all.indexOf(document.activeElement) + d, 0, all.length - 1)]; this.touched = true; this.choose(+b.dataset.i); b.focus({ preventScroll: true }); };
    $("#all").onclick = () => { this.touched = true; this.all(!this.on); };
    addEventListener("resize", () => this.n && (this.chart(), this.paint()));
  }

  close() { Object.assign(this, { n: 0, a: 0, b: 0, lo: 0, hi: 0, list: [], share: 0, deaf: false, now: -1, long: false, touched: false, past: new Set(), busy: new Set(), bad: new Map(), on: false, kept: new Map(), many: 0 }); clearTimeout(this.timer); this.whole(); }

  /** 知道影片多長了。回傳要不要先找回合 */
  open(n) {
    this.close(); this.n = n; this.a = 0; this.b = n <= HUNT ? n : 40; const { $ } = this; $("#trim").hidden = false; $("#hunt").hidden = $("#map").hidden = $("#ends").hidden = true; $("#picks").replaceChildren();
    if (n > SHORT) $("#hunt").hidden = $("#map").hidden = $("#ends").hidden = false, ($("#ends").lastElementChild.textContent = mmss(n)); this.frame(); this.report(); this.chart(); this.whole(); return n > HUNT;
  }
  /** 分析完了：選到的那個回合做個記號，拍數換成實際的 */
  passed(rallies) { const r = this.list[this.now]; this.touched = true; if (r) this.past.add(r.start), rallies.length === 1 && (r.hits = rallies[0].shots.length); }
  /** 每個回合的狀態。all：[{start, hits（實際幾拍）, busy（還在算）, bad（沒有成功的原因）}] */
  marks(all) {
    const key = () => JSON.stringify([[...this.past], [...this.busy], [...this.bad]]), was = key(); this.past = new Set(); this.busy = new Set(); this.bad = new Map();
    for (const d of all) { const r = this.list.find((q) => Math.abs(q.start - d.start) < 0.6); if (!r) continue; if (d.bad) this.bad.set(r.start, d.bad); else (d.busy ? this.busy : this.past).add(r.start), d.hits && (r.hits = d.hits); }
    if (was !== key()) this.chips(), this.chart();
  }
  /** 整場：on 正在一個接一個做；part 正在做的這個做到哪裡（0–1）；watch 做好的可以合起來看了 */
  whole({ on = false, part = 0, watch = false } = {}) {
    const { $, list, past, bad, busy } = this, n = list.length, span = (r) => Math.min(this.n, r.end) - Math.max(0, r.start), left = list.filter((r) => !past.has(r.start) && !bad.has(r.start)), did = n - left.length, ok = did - bad.size, sorry = bad.size ? `${bad.size} 個沒有成功` : "";
    const todo = on || !left.length ? left : list.filter((r) => !past.has(r.start)), rest = todo.reduce((t, r) => t + this.cost(span(r)) * (busy.has(r.start) ? 1 - part : 1), 0), put = (e, html) => { if (e.dataset.was !== html) e.innerHTML = e.dataset.was = html; }, box = $("#sum"), b = $("#all"); this.on = on;
    box.hidden = n < 2 || !(on || did); $(".watch", box).hidden = !watch; $("i", box).style.width = `${(100 * (did + (on ? part : 0))) / (n || 1)}%`;
    put($("p", box), on ? `整場分析中，完成 <b>${ok}</b> / <b>${n}</b>` : left.length ? `已分析 <b>${ok}</b> / <b>${n}</b> 個回合` : bad.size ? `分析好 <b>${ok}</b> / <b>${n}</b> 個回合` : `<b>${n}</b> 個回合都分析好了`);
    put($("small", box), [on && rest ? `大約還要 ${this.about(rest)}` : "", sorry].filter(Boolean).join("，")); $("small", box).hidden = !$("small", box).innerHTML;
    const wait = !on && this.n > HUNT && this.share < 1 && !this.deaf; // 還在找回合：先等一下，不要只分析到一個就結束了
    b.hidden = !wait && (n < 2 || !(on || left.length || bad.size)); b.disabled = wait; put(b, on ? "停下來" : wait ? "分析整場<small>正在找每個回合…</small>" : left.length ? `分析${did ? "其餘" : "整場"} ${todo.length} 個回合<small>約 ${this.about(rest)}</small>` : `${sorry}，再試一次`);
    b.className = b.hidden || on ? "alt wide" : "go"; $("#begin").className = b.hidden || on ? "go" : "alt wide"; this.label();
  }
  /** 只分析選到的那一個。有好幾個回合的時候，主要的按鈕是分析整場 */
  label() { if (!this.n) return; const { $ } = this, r = this.list[this.now], only = $("#all").hidden || this.on ? "" : "只"; $("#begin").textContent = this.verb?.(r ?? null) ?? (r && this.bad.has(r.start) ? "再試一次這個回合" : r ? `${only}分析這個回合` : only ? "只分析選的這一段" : "開始分析"); }
  /** 從分析結果回來：同一支影片，先幫忙選下一個還沒分析的回合 */
  again() { if (!this.n) return; this.chips(); const all = [...this.$("#picks").children].map((e) => +e.dataset.i), k = all.indexOf(this.now), left = [...all.slice(k + 1), ...all.slice(0, Math.max(k, 0))].filter((i) => ![this.past, this.busy, this.bad].some((q) => q.has(this.list[i].start))); if (this.now >= 0 && left.length) this.choose(left[0]); else this.frame(), this.jump(this.a); this.chart(); }

  /** 找回合的進度：at 0–1、list、deaf（沒有聲音） */
  heard({ at, list, deaf }) {
    if (!this.n) return; this.share = at; this.deaf = deaf || false;
    if (list) {
      const was = this.now >= 0 ? this.list[this.now].start : null; this.list = list; this.now = was == null ? -1 : list.findIndex((r) => Math.abs(r.start - was) < 4);
      if (list.length && (list.length > 1 || this.n > SHORT || this.n > list[0].end - list[0].start + 15)) this.$("#hunt").hidden = false;
      const end = at >= 1 && !this.touched; if (end && list.length > 5) this.long = true; this.chips(end); if (!this.touched && list.length && (this.now < 0 || end)) this.choose(list.reduce((b, r, i) => (r.hits > list[b].hits ? i : b), 0));
    }
    this.report(); this.chart();
  }
  /** 一張小圖（縮圖條的第 i 張，共 n 張） */
  thumb(i, n, shot) {
    const k = document.createElement("canvas"); k.width = shot.width; k.height = shot.height; k.getContext("2d").drawImage(shot, 0, 0); this.cell(i, n, k);
    this.kept.set(+(this.lo + ((i + 0.5) / n) * (this.hi - this.lo)).toFixed(2), k); this.many = n; if (this.kept.size > 300) this.kept.delete(this.kept.keys().next().value);
  }
  cell(i, n, shot) { const c = this.$(".trim canvas"), w = c.width / n; c.getContext("2d").drawImage(shot, i * w, 0, w + 1, c.height); }
  /** 換到新的範圍：先用看過的小圖墊著，等新的來 */
  fill() {
    const n = this.many, w = (this.hi - this.lo) / n; if (!n) return;
    for (let i = 0; i < n; i++) { const t = this.lo + (i + 0.5) * w; let best = null; for (const q of this.kept.keys()) if (Math.abs(q - t) < Math.abs((best ?? 1e9) - t)) best = q; if (Math.abs((best ?? 1e9) - t) < w) this.cell(i, n, this.kept.get(best)); }
  }

  set(a, b) { this.a = a; this.b = b; this.now = -1; this.paint(); }
  drag(k, t) { const gap = Math.min(2, this.n / 2); k === "a" ? this.set(clamp(t, 0, this.b - gap), this.b) : this.set(this.a, clamp(t, this.a + gap, this.n)); this.jump(this[k]); }
  /** 選第 i 個回合；aim：只改範圍，不動畫面（整場分析時用） */
  aim(i) { const r = this.list[i]; this.a = Math.max(0, r.start); this.b = Math.min(this.n, r.end); this.now = i; }
  choose(i, play) { if (!this.list[i]) return; this.aim(i); this.frame(); this.jump(this.a, play); this.show(); }
  step(d) { if (!this.list.length) { const s = Math.min(this.b - this.a, 40), a = clamp(this.a + d * 10, 0, this.n - s); this.set(a, a + s); this.frame(); return this.jump(a); } const k = this.now >= 0 ? this.now + d : this.list.findIndex((r) => r.start > this.a) + Math.min(d, 0); this.choose(clamp(k, 0, this.list.length - 1)); }
  /** 在全片時間軸上移動：附近有回合就選它 */
  scrub(e) {
    const r = this.$("#map").getBoundingClientRect(), t = clamp((e.clientX - r.left) / r.width, 0, 1) * this.n, far = (q) => Math.max(q.first - t, t - q.last, 0); let best = -1;
    this.list.forEach((q, i) => { if (far(q) < (12 / r.width) * this.n && (best < 0 || far(q) < far(this.list[best]))) best = i; }); if (best >= 0) return best !== this.now && this.choose(best);
    const s = Math.min(this.b - this.a, 40), a = clamp(t - s / 2, 0, this.n - s); this.set(a, a + s); this.frame(); this.jump(a);
  }

  /** 縮圖條顯示哪一段：選到的範圍加上前後 */
  frame() {
    const { n, a, b } = this, w = n <= SHORT ? n : clamp((b - a) * 1.7, 45, Math.max(150, (b - a) * 1.2)), lo = clamp((a + b - w) / 2, 0, Math.max(0, n - w)), hi = Math.min(n, lo + w);
    if (lo !== this.lo || hi !== this.hi) { this.lo = lo; this.hi = hi; const c = this.$(".trim canvas"); c.width = c.clientWidth * 2; c.height = c.clientHeight * 2; this.fill(); clearTimeout(this.timer); this.timer = setTimeout(() => this.strip(this.lo, this.hi), n <= SHORT ? 0 : 160); }
    this.paint();
  }

  paint() {
    const { $, n, a, b, lo, hi } = this, P = (x) => `${(100 * (x - lo)) / (hi - lo)}%`, L = (x) => `${(100 * x) / n}%`, s = b - a;
    $("[data-h=a]").style.left = P(a); $("[data-h=b]").style.left = P(b); $("[data-o=a]").style.cssText = `left:0;width:${P(a)}`; $("[data-o=b]").style.cssText = `right:0;width:${P(lo + hi - b)}`; $(".trim .sel").style.cssText = `left:${P(a)};width:${P(lo + s)}`; $(".win").style.cssText = `left:${L(lo)};width:${L(hi - lo)}`;
    for (const k of ["a", "b"]) { const h = $(`[data-h=${k}]`); h.setAttribute("aria-valuemin", 0); h.setAttribute("aria-valuemax", Math.round(n)); h.setAttribute("aria-valuenow", Math.round(this[k])); h.setAttribute("aria-valuetext", mmss(this[k])); }
    const m = $("#map"); m.setAttribute("aria-valuemax", Math.round(n)); m.setAttribute("aria-valuenow", Math.round(a)); m.setAttribute("aria-valuetext", this.now >= 0 ? `${mmss(this.list[this.now].first)} 的回合，約 ${this.list[this.now].hits} 拍` : mmss(a));
    $("#len").innerHTML = `${mmss(a)} 到 ${mmss(b)}，<b>${s < 60 ? `${s.toFixed(0)} 秒` : mmss(s)}</b>`; const r = this.list[this.now], sad = r && this.bad.get(r.start), had = r && this.past.has(r.start); $("#eta").textContent = had ? "已經分析好了" : `約需 ${this.about(this.cost(s))}`; this.label();
    for (const e of $("#picks").children) { const on = +e.dataset.i === this.now; e.setAttribute("aria-selected", on); e.tabIndex = on || (this.now < 0 && !e.previousSibling) ? 0 : -1; }
    $("#hint").textContent = sad ? `上次沒有成功：${sad}` : s > SHORT ? "這段比較長。先從一兩個回合開始，會快很多。" : this.past.size && this.list.length ? "綠色是分析過的實際拍數，其他是聽聲音估的。" : this.list.length ? "拍數是聽聲音估的。點一個回合，或拖動兩端自己選。" : this.deaf && n > SHORT ? "聽不到擊球聲，請自己拖到要分析的地方。" : "拖動兩端，留下要分析的回合。"; if (this.drawn !== this.now) this.chart();
  }
  tick(t) { if (this.n) this.$(".trim .at").style.left = `${clamp((100 * (t - this.lo)) / (this.hi - this.lo), -1, 101)}%`; }

  report() {
    const k = this.list.length, on = this.share < 1; this.$("#tally").innerHTML = this.deaf ? (this.deaf === "ffmpeg" ? "這台電腦沒有 ffmpeg，聽不到擊球聲" : "這支影片聽不到擊球聲") : on ? (k ? `已找到 <b>${k}</b> 個回合，聽到 ${Math.floor(100 * this.share)}%` : "正在聽擊球聲，找出每個回合…") : k ? `找到 <b>${k}</b> 個回合` : "沒有聽出回合，請自己選範圍"; this.$("#order").hidden = k < 3;
  }
  chips(top) {
    const { $, list, long, past, busy, bad } = this, order = list.map((_, i) => i); if (long) order.sort((p, q) => list[q].hits - list[p].hits || p - q); $("#order").textContent = long ? "長的在前" : "照時間"; $("#order").setAttribute("aria-label", long ? "排列方式：長的在前。按一下改成照時間" : "排列方式：照時間。按一下改成長的在前");
    const box = $("#picks"), x = box.scrollLeft; box.replaceChildren(...order.map((i) => { const r = list[i], b = document.createElement("button"); b.type = "button"; b.role = "option"; b.dataset.i = i; b.classList.toggle("past", past.has(r.start)); b.classList.toggle("busy", busy.has(r.start)); b.classList.toggle("bad", bad.has(r.start)); b.innerHTML = `<b>${r.hits}</b><i>拍</i><span>${mmss(r.first)}</span>`; b.setAttribute("aria-label", `${mmss(r.first)}，約 ${r.hits} 拍${past.has(r.start) ? "，分析過" : busy.has(r.start) ? "，分析中" : bad.has(r.start) ? "，沒有分析成功" : ""}`); return b; }));
    box.scrollLeft = top ? 0 : x; this.paint(); if (top) this.show();
  }
  /** 把選到的那一個捲進來 */
  show() { const box = this.$("#picks"), e = box.querySelector('[aria-selected="true"]'); if (!e) return; const x = e.offsetLeft, y = e.offsetTop, w = e.offsetWidth, h = e.offsetHeight; if (x < box.scrollLeft + 24 || x + w > box.scrollLeft + box.clientWidth - 24 || y < box.scrollTop || y + h > box.scrollTop + box.clientHeight) box.scrollTo({ left: x - (box.clientWidth - w) / 2, top: y - (box.clientHeight - h) / 2, behavior: matchMedia("(prefers-reduced-motion:reduce)").matches ? "auto" : "smooth" }); }
  /** 全片時間軸：每個回合一條，越多拍越高 */
  chart() {
    this.drawn = this.now; if (this.n <= SHORT) return; const c = this.$("#map canvas"), k = devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight; if (!W) return; c.width = W * k; c.height = H * k; const g = c.getContext("2d"); g.scale(k, k);
    g.fillStyle = "rgba(160,200,255,.09)"; g.fillRect(0, 0, W * this.share, H); if (this.share < 1) g.fillStyle = "rgba(232,255,60,.5)", g.fillRect(W * this.share, 0, 1.5, H);
    this.list.forEach((r, i) => { const x = (W * r.first) / this.n, w = Math.max(1.5, (W * (r.last - r.first)) / this.n), h = (H - 8) * clamp(0.22 + 0.78 * (Math.log(r.hits / 3) / Math.log(12)), 0.22, 1); g.fillStyle = i === this.now ? "#fff" : this.past.has(r.start) ? "rgba(53,211,194,.8)" : this.busy.has(r.start) ? "rgba(53,211,194,.4)" : this.bad.has(r.start) ? "rgba(255,179,166,.6)" : "rgba(232,255,60,.78)"; g.fillRect(x, H - 4 - h, w, h); });
  }
}
