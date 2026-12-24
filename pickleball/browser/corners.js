// 指出球場的四個角：在乾淨的畫面上拖動。手指放開後，分析程式用白線對齊一次，再把它理解的整個球場畫回來。
import { homography, apply } from "./live.js";

const COURT = [[0, 0], [20, 0], [20, 44], [0, 44]]; // 遠左、遠右、近右、近左
const LINES = [[[0, 0], [20, 0]], [[20, 0], [20, 44]], [[20, 44], [0, 44]], [[0, 44], [0, 0]], [[0, 15], [20, 15]], [[0, 29], [20, 29]], [[10, 0], [10, 15]], [[10, 29], [10, 44]]];
const BALL = "#e8ff3c", R = 60, EDGE = 26; // 放大鏡的半徑；角的外側要留的空間
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), lerp = (a, b, u) => a + (b - a) * u, ease = (u) => 1 - (1 - clamp(u, 0, 1)) ** 3;
const still = matchMedia("(prefers-reduced-motion:reduce)").matches;

export class Corners {
  /** box：放畫面的元素；send({corners, id})：請分析程式對齊；heard(結果)：對齊好了 */
  constructor(box, send, heard) {
    this.box = box; this.send = send; this.heard = heard; this.c = box.querySelector("canvas"); this.g = this.c.getContext("2d"); this.id = 0; this.hold = -1; this.pic = null;
    this.pins = COURT.map((_, i) => {
      const b = document.createElement("button"); b.className = "pin"; b.setAttribute("aria-label", `球場的第 ${i + 1} 個角，用方向鍵移動`); box.append(b);
      b.onkeydown = (e) => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key], k = this.pins.indexOf(b), s = e.shiftKey ? 12 : 2; if (!d) return; e.preventDefault(); this.put(k, this.at[k][0] + d[0] * s, this.at[k][1] + d[1] * s); clearTimeout(this.later); this.later = setTimeout(() => this.ask(), 350); };
      return b;
    });
    box.onpointerdown = (e) => { // 抓離手指最近的角；從旁邊拖也可以，手指才不會擋住它
      if (!this.pic || this.hold >= 0) return; e.preventDefault(); const [x, y] = this.finger(e), q = this.at.map((p) => this.S(p)), k = q.reduce((a, p, i) => (Math.hypot(p[0] - x, p[1] - y) < Math.hypot(q[a][0] - x, q[a][1] - y) ? i : a), 0);
      this.hold = k; this.grab = [q[k][0] - x, q[k][1] - y]; box.setPointerCapture(e.pointerId); this.pins[k].focus({ preventScroll: true }); this.go = null; this.draw();
    };
    box.onpointermove = (e) => { if (this.hold < 0) return; const [x, y] = this.finger(e), { v } = this; this.put(this.hold, (x + this.grab[0] - v.x) / v.k, (y + this.grab[1] - v.y) / v.k); };
    box.onpointerup = box.onpointercancel = () => { if (this.hold < 0) return; this.hold = -1; this.ask(); };
    new ResizeObserver(() => { if (this.pic) this.v = this.fit(), this.draw(); }).observe(box);
  }

  open({ pics, corners, size }) {
    this.close(); [this.pic] = pics; this.size = size; const [w, h] = size; this.fine = null; this.go = null; this.v = null;
    this.at = corners ?? [[0.32, 0.36], [0.68, 0.36], [0.9, 0.88], [0.1, 0.88]].map(([x, y]) => [x * w, y * h]); this.first = !corners; this.dirty = this.first;
  }
  /** 元素顯示出來、有大小之後 */
  show() { this.v = this.fit(); this.draw(); this.ask(); }
  close() { this.pic?.close?.(); this.pic = null; this.hold = -1; clearTimeout(this.later); }

  finger(e) { const r = this.box.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  S([x, y], v = this.v) { return [v.x + x * v.k, v.y + y * v.k]; }
  put(k, x, y) { const [w, h] = this.size; this.at = this.at.map((p, i) => (i === k ? [clamp(x, -0.8 * w, 1.8 * w), clamp(y, -0.8 * h, 1.9 * h)] : p)); this.fine = null; this.dirty = true; this.draw(); }

  /** 整張畫面和四個角都要看得到，而且盡量大：越大越好對準 */
  fit(at = this.at) {
    const box = [this.box.clientWidth, this.box.clientHeight], ends = [0, 1].map((a) => [Math.min(...at.map((p) => p[a])), Math.max(...at.map((p) => p[a]))]);
    const k = Math.min(...[0, 1].flatMap((a) => { const [lo, hi] = ends[a], n = this.size[a], B = box[a]; return [B / n, (B - EDGE) / Math.max(hi, 1), (B - EDGE) / Math.max(n - lo, 1), (B - 2 * EDGE) / Math.max(hi - lo, 1)]; }));
    const [x, y] = [0, 1].map((a) => (box[a] - (Math.min(0, ends[a][0] * k - EDGE) + Math.max(this.size[a] * k, ends[a][1] * k + EDGE))) / 2); return { k, x, y };
  }

  ask() { this.id++; this.move(this.at); this.send({ corners: this.at.map((p) => p.map((v) => +v.toFixed(1))), id: this.id }); }
  /** 分析程式對齊好了；使用者又動過的話，舊的結果就不要了 */
  placed(d) {
    if (d.id !== this.id || !this.pic || this.hold >= 0) return; this.fine = null; this.heard(d); if (!d.good) return this.draw();
    // 分析程式的順序是從遠左開始，可能和現在的不一樣：讓每個按鈕留在離它最近的角
    const n = [0, 1, 2, 3], gap = (r) => n.reduce((s, i) => s + Math.hypot(d.corners[(i + r) % 4][0] - this.at[i][0], d.corners[(i + r) % 4][1] - this.at[i][1]), 0), back = (r) => n.reduce((s, i) => s + Math.hypot(d.corners[(r - i + 4) % 4][0] - this.at[i][0], d.corners[(r - i + 4) % 4][1] - this.at[i][1]), 0);
    const best = n.flatMap((r) => [[gap(r), (i) => (i + r) % 4], [back(r), (i) => (r - i + 4) % 4]]).reduce((a, b) => (b[0] < a[0] ? b : a))[1], pins = [], from = [];
    n.forEach((i) => { pins[best(i)] = this.pins[i]; from[best(i)] = this.at[i]; }); this.pins = pins; this.at = from; this.dirty = false; this.first = false;
    this.move(d.corners, () => { this.fine = d; });
  }

  /** 滑到新的位置 */
  move(at, then) {
    if (still) { this.at = at; this.v = this.fit(); then?.(); return this.draw(); }
    const a0 = this.at, v0 = this.v, t0 = performance.now(), me = (this.go = {}), step = (t) => {
      if (this.go !== me || !this.pic) return; const u = ease((t - t0) / 220), v = this.fit(at); this.at = a0.map((p, i) => [lerp(p[0], at[i][0], u), lerp(p[1], at[i][1], u)]); this.v = { k: lerp(v0.k, v.k, u), x: lerp(v0.x, v.x, u), y: lerp(v0.y, v.y, u) };
      if (u >= 1) then?.(), (this.lit = t), this.shine(me); this.draw(t); if (u < 1) requestAnimationFrame(step);
    }; requestAnimationFrame(step);
  }
  shine(me) { const f = (t) => { if (this.go !== me || !this.pic) return; this.draw(t); if (t - this.lit < 700) requestAnimationFrame(f); }; requestAnimationFrame(f); }

  // ---- 畫
  lines(at, width, hot) { // at：影像座標 → 畫布
    const g = this.g, m = this.fine ? null : homography(COURT, this.at), all = this.fine ? this.fine.lines : m ? LINES.map(([a, b]) => Array.from({ length: 13 }, (_, i) => apply(m, lerp(a[0], b[0], i / 12), lerp(a[1], b[1], i / 12)))) : [], sure = this.fine && this.fine.support > 0.5;
    g.lineCap = g.lineJoin = "round"; const path = (l) => { g.beginPath(); l.forEach((p, i) => (i ? g.lineTo(...at(p)) : g.moveTo(...at(p)))); g.stroke(); };
    all.forEach((l, i) => { g.strokeStyle = "rgba(4,10,20,.5)"; g.lineWidth = width + 2.5; path(l); });
    all.forEach((l, i) => { g.strokeStyle = sure ? BALL : i < 4 ? "#fff" : "rgba(255,255,255,.75)"; g.lineWidth = (i < 4 ? width : width * 0.75) + 2 * hot; path(l); });
    if (this.fine?.net) { g.strokeStyle = "rgba(255,255,255,.85)"; g.lineWidth = width * 0.75; for (const l of this.fine.net) path(l); }
  }

  draw(t = performance.now()) {
    const { c, g, v, pic } = this; if (!pic || !v) return; const d = Math.min(2, devicePixelRatio || 1), W = this.box.clientWidth, H = this.box.clientHeight, [w, h] = this.size; if (!W || !H) return;
    if (c.width !== Math.round(W * d) || c.height !== Math.round(H * d)) c.width = Math.round(W * d), c.height = Math.round(H * d); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, W, H);
    g.drawImage(pic, v.x, v.y, w * v.k, h * v.k); g.fillStyle = "rgba(6,14,26,.22)"; g.fillRect(v.x, v.y, w * v.k, h * v.k); g.strokeStyle = "rgba(160,200,255,.28)"; g.lineWidth = 1; g.strokeRect(v.x + 0.5, v.y + 0.5, w * v.k - 1, h * v.k - 1);
    this.lines((p) => this.S(p), 1.8, this.fine && !still ? 1 - clamp((t - this.lit) / 700, 0, 1) : 0);
    this.at.forEach((p, i) => { const [x, y] = this.S(p), b = this.pins[i]; b.style.transform = `translate(${x - 22}px,${y - 22}px)`; b.classList.toggle("on", i === this.hold); });
    if (this.hold < 0) return; // 放大鏡：手指會擋住要對準的地方，所以在旁邊放大給人看
    const p = this.at[this.hold], [x, y] = this.S(p), z = Math.max(3.4 * v.k, 0.9), up = y - R - 52 > R * -0.1, ly = up ? Math.max(y - R - 52, R + 4) : clamp(y, R + 4, H - R - 4), lx = clamp(up ? x : x + (x < W / 2 ? 1 : -1) * (R + 58), R + 4, W - R - 4), Z = (q) => [lx + (q[0] - p[0]) * z, ly + (q[1] - p[1]) * z];
    g.save(); g.beginPath(); g.arc(lx, ly, R, 0, 7); g.clip(); g.fillStyle = "#081425"; g.fillRect(lx - R, ly - R, 2 * R, 2 * R); g.drawImage(pic, ...Z([0, 0]), w * z, h * z); this.lines(Z, 1.2, 0); g.restore();
    g.strokeStyle = BALL; g.lineWidth = 2.5; g.beginPath(); g.arc(lx, ly, R, 0, 7); g.stroke(); g.lineWidth = 1.5; g.beginPath(); g.arc(lx, ly, 5, 0, 7); g.stroke();
  }
}
