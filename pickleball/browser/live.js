// 分析時的即時畫面：把程式「看到的東西」畫在影片上。
// 上面是影片（球場線、球、球員、骨架），下面是球路時間軸（同時也是進度條）和俯視圖。所有東西都來自分析程式送來的資料。

const TEAM = { near: "#ff7a66", far: "#35d3c2" }, BALL = "#e8ff3c", INK = "#eaf1f9", NUM = '"Barlow Condensed","Arial Narrow",sans-serif';
const BONES = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6], [1, 7], [2, 8], [7, 8], [7, 9], [9, 11], [8, 10], [10, 12]]; // 對應 pose.PREVIEW
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), lerp = (a, b, u) => a + (b - a) * u, ease = (u) => 1 - (1 - clamp(u, 0, 1)) ** 3;
const side = (id) => (+id <= 2 ? "near" : "far");

/** 四組對應點 → 3×3 轉換矩陣 */
export function homography(from, to) {
  const A = from.flatMap(([x, y], i) => { const [u, v] = to[i]; return [[x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]]; });
  for (let i = 0; i < 8; i++) {
    let p = i; for (let r = i + 1; r < 8; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
    [A[i], A[p]] = [A[p], A[i]]; if (Math.abs(A[i][i]) < 1e-12) return null;
    for (let r = 0; r < 8; r++) if (r !== i) { const k = A[r][i] / A[i][i]; for (let c = i; c < 9; c++) A[r][c] -= k * A[i][c]; }
  }
  return [...A.map((r, i) => r[8] / r[i]), 1];
}
export const apply = (m, x, y) => { const w = m[6] * x + m[7] * y + m[8]; return [(m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w]; };
function invert(m) {
  const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, D = a * A + b * B + c * C;
  return [A, c * h - b * i, b * f - c * e, B, a * i - c * g, c * d - a * f, C, b * g - a * h, a * e - b * d].map((v) => v / D);
}

export class Live {
  constructor(canvas) {
    this.c = canvas; this.g = canvas.getContext("2d"); this.still = matchMedia("(prefers-reduced-motion:reduce)").matches;
    this.reset(); this.tick = this.tick.bind(this);
  }

  reset() {
    this.size = [1280, 720]; this.n = 0; this.fps = 50; this.courts = []; this.shot?.close?.(); this.shot = null; this.now = null; this.mode = "wait"; this.next = null; this.path = null; this.spot = new Map(); this.spots = []; this.bodies = {}; this.walk = {}; this.ghosts = []; this.paint = null; this.g0 = 0; this.since = 0; this.lift = 0;
  }

  turn(mode, now) { if (this.mode !== mode) this.mode = mode, (this.since = now); }

  start() { this.reset(); this.on = true; this.last = performance.now(); requestAnimationFrame(this.tick); }
  stop() { this.on = false; }

  // ---- 分析程式送來的事件
  take(d) {
    const now = performance.now();
    if (d.kind === "info") { this.size = d.size; this.fps = d.fps; this.n = Math.round(d.seconds * d.fps); }
    else if (d.kind === "look") { if (d.shot) this.shot?.close?.(), (this.shot = d.shot); this.turn("look", now); }
    else if (d.kind === "court") {
      const [far, right, near] = d.lines, img = [far[0], far.at(-1), right.at(-1), near.at(-1)];
      this.courts[d.view] = { ...d, map: homography(img, [[0, 0], [20, 0], [20, 44], [0, 44]]) }; this.turn("court", now);
    } else if (d.kind === "frame") {
      if (this.mode !== "frame") { this.turn("frame", now); for (const c of this.courts) c.pics?.[0]?.close?.(), c.pics && (c.pics[0] = null); }
      this.see(d, now); this.g0 = d.g; d.trail.forEach((p, i, a) => { if (p) this.spot.set(d.g - a.length + 1 + i, [d.view, ...p]); });
      this.spots = d.people.map((b) => this.foot(d.view, (b[0] + b[2]) / 2, b[3])).filter(Boolean).map((p) => ({ p, s: p[1] > 22 ? "near" : "far" })); // 追蹤時還不知道誰是誰，只分得出在哪一邊
    } else if (d.kind === "tracked") this.turn("gap", now);
    else if (d.kind === "linked") { this.path = this.tidy(d.path); this.n = d.frames; this.next = this.still ? 0 : now + 1500; this.turn("link", now); }
    else if (d.kind === "pose") { if (now > this.next) this.turn("pose", now); this.see(d, now); this.g0 = d.g; this.pose(d); }
    else if (d.kind === "posed") { this.turn("decode", now); this.paint = null; }
  }

  see(d, now) { // 影像和標記要是同一瞬間的
    if (d.shot) this.shot?.close?.(), (this.shot = d.shot);
    if (d.shot || !this.now || this.now.kind !== d.kind) this.now = { ...d, inv: d.H ? invert(d.H) : null, at: now };
  }

  tidy(path) { // 回合以外零星的幾點不要畫
    const seg = []; for (const q of path) { const l = seg.at(-1)?.at(-1); l && q[0] - l[0] < 6 && q[1] === l[1] ? seg.at(-1).push(q) : seg.push([q]); }
    const gap = 0.6 * this.fps; return seg.filter((q, i) => q.length > 0.6 * this.fps || q[0][0] - (seg[i - 1]?.at(-1)[0] ?? -1e9) < gap || (seg[i + 1]?.[0][0] ?? 1e9) - q.at(-1)[0] < gap).flat();
  }

  foot(view, x, y) { const m = this.courts[view]?.map; if (!m) return null; const p = apply(m, x, y); return Number.isFinite(p[0]) && p[0] > -14 && p[0] < 34 && p[1] > -18 && p[1] < 62 ? p : null; }

  pose(d) {
    for (const [id, q] of Object.entries(d.bodies)) {
      this.bodies[id] = { q, g: d.g, view: d.view };
      const l = q[11], r = q[12], f = l && r && this.foot(d.view, (l[0] + r[0]) / 2, Math.max(l[1], r[1])); if (f) (this.walk[id] ??= []).push([d.g, ...f]);
    }
    const old = this.ghosts.findLast?.((o) => o.view === d.view) ?? this.ghosts.at(-1);
    if (Object.keys(d.bodies).length >= 2 && (!old || d.g - old.g > 0.5 * this.fps)) this.ghosts.push({ g: d.g, view: d.view, bodies: d.bodies });
  }

  // ---- 版面：窄的螢幕上下排，寬的螢幕把俯視圖疊在影片右下角
  layout() {
    const c = this.c, d = Math.min(2, devicePixelRatio || 1), W = c.clientWidth, H = c.clientHeight; if (!W || !H) return false;
    if (c.width !== Math.round(W * d) || c.height !== Math.round(H * d)) c.width = Math.round(W * d), c.height = Math.round(H * d), (this.paint = null);
    this.g.setTransform(d, 0, 0, d, 0, 0); this.W = W; this.H = H;
    const [w, h] = this.size, tall = H > W * (h / w) + 110; this.tall = tall;
    const strip = tall ? clamp(H * 0.13, 40, 60) : 58, room = tall ? H : H - strip - 14, k = Math.min(W / w, room / h), x = (W - w * k) / 2;
    const mid = (H - h * k) / 2, y = lerp(tall ? 0 : (room - h * k) / 2, mid, ease(this.lift)); // 最後把影片移到正中央，和 3D 畫面對齊
    this.v = { x, y, w: w * k, h: h * k, k };
    const top = tall ? h * k + 8 : H - strip - 8; this.s = { x: 12, y: top, w: W - 24, h: strip };
    if (tall) { const free = H - top - strip - 18, rw = Math.min(W - 24, free * 2.05); this.r = { x: (W - rw) / 2, y: top + strip + 10, w: rw, h: rw / 2.05 }; }
    else { const rw = clamp(W * 0.27, 150, 300); this.r = { x: W - rw - 14, y: H - strip - 22 - rw / 2.05, w: rw, h: rw / 2.05, box: true }; }
    return true;
  }

  P(p, inv) { const q = inv ? apply(inv, p[0], p[1]) : p; return [this.v.x + q[0] * this.v.k, this.v.y + q[1] * this.v.k]; }

  tick(t) {
    if (!this.on) return; requestAnimationFrame(this.tick);
    const dt = Math.min(0.1, (t - this.last) / 1000); this.last = t;
    if (document.hidden || !this.layout()) return;
    this.lift = clamp(this.lift + (this.mode === "decode" ? dt / 0.9 : -dt), 0, 1); this.draw(t, dt);
  }

  draw(t, dt) {
    const g = this.g, { v } = this; g.clearRect(0, 0, this.W, this.H);
    g.save(); g.beginPath(); g.rect(v.x, v.y, v.w, v.h); g.clip();
    if (this.mode === "decode") this.painting(t);
    else {
      const n = this.now, m = this.mode;
      if (m === "court") this.reveal(t);
      else if (m === "gap" || m === "link") this.linking(t);
      else if (this.shot) {
        g.drawImage(this.shot, v.x, v.y, v.w, v.h); if (m === "look") this.sweep(t); else { this.shade(m === "frame" ? 0.34 : 0.46); if (n?.view >= 0) this.court(this.courts[n.view], n.inv, 9); }
        if (n && m === "frame") this.tracking(n, t); else if (n && m === "pose") this.skeletons(n);
      } else { g.fillStyle = "#081425"; g.fillRect(v.x, v.y, v.w, v.h); this.sweep(t); }
    }
    g.restore();
    g.globalAlpha = 1 - ease(this.lift); if (g.globalAlpha > 0.01) this.radar(); g.globalAlpha = 1 - (this.tall ? ease(this.lift) : 0); this.strip(t); g.globalAlpha = 1;
  }

  shade(a) { const { v } = this; this.g.fillStyle = `rgba(6,14,26,${a})`; this.g.fillRect(v.x, v.y, v.w, v.h); }

  // 一條線慢慢掃過去：正在看
  sweep(t) {
    const g = this.g, { v } = this; this.shade(0.3); if (this.still) return;
    const x = v.x + v.w * ((t / 2600) % 1), l = g.createLinearGradient(x - 120, 0, x, 0); l.addColorStop(0, "rgba(232,255,60,0)"); l.addColorStop(1, "rgba(232,255,60,.2)"); g.fillStyle = l; g.fillRect(x - 120, v.y, 120, v.h); g.fillStyle = "rgba(232,255,60,.8)"; g.fillRect(x, v.y, 1.5, v.h);
  }

  // 找到球場了：人從畫面上消失，只剩乾淨的球場，再把線一筆一筆描出來。有幾個機位就輪流
  reveal(t) {
    const g = this.g, { v } = this, all = this.courts.filter(Boolean), age = (t - this.since) / 1000, each = 3.4, c = all[Math.floor(age / each) % all.length], u = this.still ? each : age % each;
    const [who, plate] = c.pics || []; if (plate) g.drawImage(plate, v.x, v.y, v.w, v.h); if (who && u < 1.1) { g.globalAlpha = 1 - ease((u - 0.35) / 0.7); g.drawImage(who, v.x, v.y, v.w, v.h); g.globalAlpha = 1; } this.shade(0.5 * ease((u - 0.6) / 0.6)); this.court(c, null, u - 0.7);
  }

  line(pts, inv, u = 1) { // 畫出折線的前 u 成
    const g = this.g, q = pts.map((p) => this.P(p, inv)), n = (q.length - 1) * u; if (n <= 0) return; g.beginPath(); g.moveTo(...q[0]);
    for (let i = 1; i <= Math.ceil(n); i++) { const f = Math.min(1, n - i + 1); g.lineTo(lerp(q[i - 1][0], q[i][0], f), lerp(q[i - 1][1], q[i][1], f)); } g.stroke();
  }

  // 球場線：剛找到時一筆一筆描出來（age＝開始描之後幾秒）
  court(c, inv, age) {
    if (!c) return; const g = this.g; if (this.still) age = 9; g.lineCap = g.lineJoin = "round";
    c.lines.forEach((l, i) => { const u = ease((age - i * 0.13) / 0.75); if (u <= 0) return; const hot = clamp(1.7 - (age - i * 0.13), 0, 1); g.strokeStyle = `rgba(${Math.round(lerp(140, 232, hot))},${Math.round(lerp(205, 255, hot))},${Math.round(lerp(255, 60, hot))},${lerp(0.62, 1, hot)})`; g.lineWidth = lerp(1.4, 3, hot); this.line(l, inv, u); });
    const u = ease((age - 1) / 0.8); if (u > 0) { g.strokeStyle = "rgba(255,255,255,.85)"; g.lineWidth = 1.8; for (const l of c.net) this.line(l, inv, u); const [a] = c.net, q = a.map((p) => this.P(p, inv)); if (u > 0.95 && c.net[1] && c.net[2]) { g.fillStyle = "rgba(160,205,255,.09)"; g.beginPath(); q.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.lineTo(...this.P(c.net[2][0], inv)); g.lineTo(...this.P(c.net[1][0], inv)); g.fill(); } }
  }

  glow(x, y, r) { const g = this.g, q = g.createRadialGradient(x, y, 0, x, y, r * 4); q.addColorStop(0, "rgba(246,255,170,.95)"); q.addColorStop(0.24, "rgba(232,255,60,.6)"); q.addColorStop(1, "rgba(232,255,60,0)"); g.fillStyle = q; g.beginPath(); g.arc(x, y, r * 4, 0, 7); g.fill(); }

  tail(pts, inv, width = 3) { // 球的尾巴：越舊越細、越淡；跳太遠的不連
    const g = this.g, n = pts.length; g.lineCap = "round"; let last = null, i0 = 0;
    pts.forEach((p, i) => { if (!p) return; const q = this.P(p, inv); if (last && i - i0 < 6 && Math.hypot(q[0] - last[0], q[1] - last[1]) < 34 * (i - i0) * Math.max(0.6, this.v.k * 1.6)) { const u = (i + 1) / n; g.strokeStyle = `rgba(232,255,60,${0.85 * u * u})`; g.lineWidth = 0.6 + width * u; g.beginPath(); g.moveTo(...last); g.lineTo(...q); g.stroke(); } last = q; i0 = i; });
    return last && i0 >= n - 3 ? last : null;
  }

  tracking(n, t) {
    const g = this.g; g.lineWidth = 2;
    for (const b of n.people) { // 球員：四個角的框
      const f = this.foot(n.view, (b[0] + b[2]) / 2, b[3]), [x0, y0] = this.P([b[0], b[1]], n.inv), [x1, y1] = this.P([b[2], b[3]], n.inv), k = Math.min(x1 - x0, y1 - y0) * 0.28; g.strokeStyle = TEAM[f && f[1] < 22 ? "far" : "near"];
      g.beginPath(); for (const [x, y, sx, sy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x1, y1, -1, -1], [x0, y1, 1, -1]]) g.moveTo(x + sx * k, y), g.lineTo(x, y), g.lineTo(x, y + sy * k); g.stroke();
    }
    n.balls.slice(1).forEach((b) => { const [x, y] = this.P(b, n.inv); g.strokeStyle = "rgba(232,255,60,.4)"; g.lineWidth = 1.2; g.beginPath(); g.arc(x, y, 6, 0, 7); g.stroke(); }); // 其他可能是球的東西
    this.tail(n.trail || [], n.inv); const b = n.balls[0]; if (!b) return; const [x, y] = this.P(b, n.inv); this.glow(x, y, 3.4); g.strokeStyle = BALL; g.lineWidth = 1.5; g.beginPath(); g.arc(x, y, 10 + (this.still ? 0 : 2 * Math.sin(t / 130)), 0, 7); g.stroke();
  }

  // 把散落的點連成球路：掃過的地方亮起來，連成線
  linking(t) {
    const g = this.g, { v } = this, k = this.best(), pic = this.courts[k]?.pics?.[1], age = (t - this.since) / 1000; if (pic) g.drawImage(pic, v.x, v.y, v.w, v.h); this.shade(0.62); this.court(this.courts[k], null, 9);
    const p = this.path ? this.path.filter((q) => q[1] === k) : [...this.spot].filter(([, q]) => q[0] === k).map(([f, q]) => [f, ...q]); if (!p.length) return;
    const a = p[0][0], span = p.at(-1)[0] - a + 1, u = this.still ? 1 : this.path ? ease(age / 1.3) : (age / 2.8) % 1.2, head = a + span * u;
    g.fillStyle = BALL; for (const q of p) { const [x, y] = this.P([q[2], q[3]], null), d = head - q[0], near = d > 0 && d < 1.4 * this.fps; g.globalAlpha = this.path ? 0.3 : near ? 1 : 0.42; const r = near ? 1.9 : 1.2; g.fillRect(x - r, y - r, 2 * r, 2 * r); } g.globalAlpha = 1;
    this.trace(g, p.filter((q) => q[0] <= head && (this.path || q[0] > head - 1.4 * this.fps)), (q) => this.P(q, null), this.path ? 2 : 1.4, this.path ? 0.95 : 0.6);
    const l = p.findLast?.((q) => q[0] <= head); if (l && u < 1) this.glow(...this.P([l[2], l[3]], null), 3.6);
  }

  trace(g, p, at, width, alpha) { g.lineCap = "round"; g.strokeStyle = `rgba(232,255,60,${alpha})`; g.lineWidth = width; g.beginPath(); let l = null; const far = 0.045 * this.size[0]; for (const c of p) { const q = at([c[2], c[3]]), n = l ? c[0] - l[0] : 9; n < 4 && Math.hypot(c[2] - l[2], c[3] - l[3]) < far * n ? g.lineTo(...q) : g.moveTo(...q); l = c; } g.stroke(); }

  figure(g, q, at, color, w, alpha = 1) { // 一副骨架
    g.lineCap = "round"; g.globalAlpha = alpha; g.strokeStyle = color; g.lineWidth = w; g.beginPath(); for (const [a, b] of BONES) if (q[a] && q[b]) g.moveTo(...at(q[a])), g.lineTo(...at(q[b])); g.stroke();
    const n = q[0] && at(q[0]), s = q[1] && q[2] && at([(q[1][0] + q[2][0]) / 2, (q[1][1] + q[2][1]) / 2]); if (n && s) { const r = Math.hypot(n[0] - s[0], n[1] - s[1]) * 0.42; g.beginPath(); g.arc(n[0], n[1] - r * 0.25, Math.max(2, r), 0, 7); g.stroke(); } g.globalAlpha = 1;
  }

  skeletons(n) {
    const g = this.g, at = (p) => this.P(p, n.inv);
    for (const [id, b] of Object.entries(this.bodies)) {
      if (b.view !== n.view || Math.abs(n.g - b.g) > 0.14 * this.fps) continue; const c = TEAM[side(id)], tall = Math.abs(at(b.q[11] || b.q[7])[1] - at(b.q[0])[1]), w = clamp(tall / 26, 1.6, 5);
      this.figure(g, b.q, at, "rgba(4,10,20,.55)", w + 2.4); this.figure(g, b.q, at, c, w); g.fillStyle = "#fff"; for (const i of [3, 4, 5, 6, 9, 10, 11, 12]) { const [x, y] = at(b.q[i]); g.beginPath(); g.arc(x, y, w * 0.62, 0, 7); g.fill(); }
      const [x, y] = at(b.q[0]), s = clamp(tall * 0.2, 13, 20); g.fillStyle = c; g.beginPath(); g.roundRect(x - s / 2, y - tall * 0.2 - s - 3, s, s, 4); g.fill(); g.fillStyle = "#06101c"; g.font = `700 ${s * 0.82}px ${NUM}`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(id, x, y - tall * 0.2 - s / 2 - 2.5);
    }
    const e = this.tail(n.ball || [], n.inv, 4.2); if (e) this.glow(...e, 3.8);
  }

  // 解 3D 的時候：整段球路與每個人的動作疊在同一張照片上，像長時間曝光
  painting(t) {
    const { v } = this, views = this.courts.map((_, k) => k).filter((k) => this.path?.some((p) => p[1] === k)), k = views.length ? views[Math.floor((t - this.since) / 5200) % views.length] : 0;
    if (!this.paint || this.paint.k !== k) { const d = Math.min(2, devicePixelRatio || 1), c = document.createElement("canvas"); c.width = Math.round(v.w * d); c.height = Math.round(v.h * d); this.expose(c, k); this.paint = { k, c }; }
    const g = this.g; g.drawImage(this.paint.c, v.x, v.y, v.w, v.h); if (this.still) return;
    const p = this.path.filter((q) => q[1] === k); if (p.length < 2) return; const span = p.at(-1)[0] - p[0][0], f = p[0][0] + (((t - this.since) / 1000) * this.fps * 3.2) % (span + this.fps), near = p.filter((q) => q[0] <= f && q[0] > f - 0.5 * this.fps); if (!near.length) return;
    const e = this.tail(near.map((q) => [q[2], q[3]]), null, 5); if (e) this.glow(...e, 4.4);
  }

  /** 光繪：畫在任何大小的畫布上（也用來做縮圖和海報） */
  expose(c, k) {
    const g = c.getContext("2d"), s = c.width / this.size[0], at = (p) => [p[0] * s, p[1] * s], plate = this.courts[k]?.pics?.[1], h = this.size[1] * s;
    g.fillStyle = "#081425"; g.fillRect(0, 0, c.width, h); if (plate) g.drawImage(plate, 0, 0, c.width, h); g.fillStyle = "rgba(5,11,22,.56)"; g.fillRect(0, 0, c.width, h);
    const lines = this.courts[k]; if (lines) { g.strokeStyle = "rgba(160,210,255,.5)"; g.lineWidth = 1.3 * Math.max(1, s); for (const l of [...lines.lines, ...lines.net]) { g.beginPath(); l.forEach((p, i) => (i ? g.lineTo(...at(p)) : g.moveTo(...at(p)))); g.stroke(); } }
    const all = this.ghosts.filter((o) => o.view === k), step = Math.max(1, Math.ceil(all.length / 22)); g.globalCompositeOperation = "lighter"; all.filter((_, i) => i % step === 0).forEach((o, i, a) => { for (const [id, q] of Object.entries(o.bodies)) this.figure(g, q, at, TEAM[side(id)], 1.5 * Math.max(1, s), 0.16 + 0.3 * (i / a.length)); });
    const p = (this.path || []).filter((q) => q[1] === k); for (const [w, a] of [[11, 0.05], [5, 0.12], [1.9, 0.75]]) this.trace(g, p, at, w * Math.max(0.8, s), a); g.globalCompositeOperation = "source-over";
  }

  /** 畫面最完整的那個機位 */
  best() { const n = {}; if (this.path) for (const q of this.path) n[q[1]] = (n[q[1]] || 0) + 1; else for (const q of this.spot.values()) n[q[0]] = (n[q[0]] || 0) + 1; return +(Object.entries(n).sort((a, b) => b[1] - a[1])[0]?.[0] ?? 0); }

  // ---- 時間軸：橫軸是時間，縱軸是球在畫面裡的高度。看到哪裡，就畫到哪裡
  strip(t) {
    const g = this.g, { s } = this, n = this.n || 1, X = (f) => s.x + (s.w * f) / n, hi = this.size[1], [lo, up] = this.range(), Y = (y) => s.y + 5 + (s.h - 12) * clamp((y - lo) / (up - lo), 0, 1), m = this.mode, head = X(m === "frame" || m === "pose" ? this.g0 : m === "gap" || m === "link" || m === "decode" ? n : 0);
    g.fillStyle = "rgba(160,200,255,.13)"; g.fillRect(s.x, s.y + s.h - 1, s.w, 1); g.fillStyle = "rgba(160,200,255,.05)"; g.fillRect(s.x, s.y, Math.max(0, head - s.x), s.h);
    if (!this.path) { g.fillStyle = BALL; for (const [f, [, , y]] of this.spot) { g.globalAlpha *= 0.75; g.fillRect(X(f) - 0.9, Y(y) - 0.9, 1.8, 1.8); g.globalAlpha /= 0.75; } }
    else { const draw = (p, a, w) => { g.strokeStyle = `rgba(232,255,60,${a})`; g.lineWidth = w; g.lineJoin = "round"; g.beginPath(); let last = -99, cam = -1; for (const [f, c, , y] of p) { f - last < 5 && c === cam ? g.lineTo(X(f), Y(y)) : g.moveTo(X(f), Y(y)); last = f; cam = c; } g.stroke(); }; draw(this.path, 0.32, 1.1); const to = m === "link" ? s.x + s.w * ease((t - this.since) / 1300) : head; draw(this.path.filter((p) => X(p[0]) <= to), 1, 1.5); }
    if (this.mode === "frame" || this.mode === "pose") { g.fillStyle = "#fff"; g.fillRect(head - 0.75, s.y, 1.5, s.h); const sec = (this.g0 / this.fps).toFixed(1), right = head > s.x + s.w - 46; g.font = `600 13px ${NUM}`; g.textAlign = right ? "right" : "left"; g.textBaseline = "top"; g.fillText(sec, head + (right ? -5 : 5), s.y + 1); }
  }

  range() { // 球出現的上下範圍
    const y = (this.path ? this.path.map((p) => p[3]) : [...this.spot.values()].map((p) => p[2])).slice().sort((a, b) => a - b); if (y.length < 8) return [0, this.size[1]];
    const a = y[Math.floor(y.length * 0.03)], b = y[Math.floor(y.length * 0.97)], m = Math.max(20, (b - a) * 0.12); return [a - m, b + m];
  }

  // ---- 俯視圖：左邊是遠端
  radar() {
    const g = this.g, { r } = this, k = r.w / 50, X = (y) => r.x + (y + 3) * k, Y = (x) => r.y + (r.h - 20 * k) / 2 + x * k;
    if (r.box) { g.fillStyle = "rgba(5,13,25,.78)"; g.beginPath(); g.roundRect(r.x - 6, r.y - 6, r.w + 12, r.h + 12, 8); g.fill(); }
    const ready = this.courts.length > 0; g.fillStyle = ready ? "#0e2a55" : "rgba(160,200,255,.05)"; g.fillRect(X(0), Y(0), 44 * k, 20 * k); if (ready) { g.fillStyle = "#17538a"; g.fillRect(X(15), Y(0), 14 * k, 20 * k); }
    g.strokeStyle = ready ? "rgba(226,238,252,.72)" : "rgba(160,200,255,.22)"; g.lineWidth = 1.2; g.strokeRect(X(0), Y(0), 44 * k, 20 * k); g.beginPath(); for (const [a, b, c, d] of [[15, 0, 15, 20], [29, 0, 29, 20], [0, 10, 15, 10], [29, 10, 44, 10]]) g.moveTo(X(a), Y(b)), g.lineTo(X(c), Y(d)); g.stroke(); g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.moveTo(X(22), Y(-1)); g.lineTo(X(22), Y(21)); g.stroke();
    const dot = (p, c, id) => { const x = X(p[1]), y = Y(p[0]); g.fillStyle = c; g.beginPath(); g.arc(x, y, id ? 7.5 : 5, 0, 7); g.fill(); if (id) { g.fillStyle = "#06101c"; g.font = `700 12px ${NUM}`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(id, x, y + 0.5); } };
    if (this.mode === "frame") for (const q of this.spots) dot(q.p, TEAM[q.s]);
    for (const [id, w] of Object.entries(this.walk)) { const c = TEAM[side(id)], p = w.filter((q) => q[0] > this.g0 - 3 * this.fps); if (!p.length) continue; g.strokeStyle = c; g.lineCap = "round"; for (let i = 1; i < p.length; i++) { if (p[i][0] - p[i - 1][0] > 0.6 * this.fps) continue; g.globalAlpha = 0.65 * (i / p.length) ** 1.5; g.lineWidth = 2.4; g.beginPath(); g.moveTo(X(p[i - 1][2]), Y(p[i - 1][1])); g.lineTo(X(p[i][2]), Y(p[i][1])); g.stroke(); } g.globalAlpha = 1 - ease(this.lift); dot([p.at(-1)[1], p.at(-1)[2]], c, id); }
  }
}
