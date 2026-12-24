// 實際影片上的平面疊圖：這一拍飛過的路、落點、球速，就這三樣，不擋球員。
// 只用 2D 畫布：手機播放時不必動用整個 3D 場景，才跟得上影片。
import { Vector3 } from "three";
import { clamp, smooth, toScene } from "./replay.js";
import { speed } from "./labels.js";

const TINT = { near: "#ff8a73", far: "#5ff0dc" }, BALL = "#e9ff57", INK = "rgba(3,9,18,", STEP = 1 / 80, SHOW = 1.1, NUM = "'Barlow Condensed','Arial Narrow',sans-serif";

export class Flat {
  /** project：場景裡的一點 → 畫面上的 {x, y}（CSS 像素），在鏡頭後面就是 null */
  constructor(el, replay, project) { this.el = el; this.g = el.getContext("2d"); this.R = replay; this.project = project; this.ways = new Map(); this.w = this.h = 0; }

  resize(w, h) { const k = Math.min(2, window.devicePixelRatio || 1); this.w = w; this.h = h; this.k = k; this.el.width = Math.round(w * k); this.el.height = Math.round(h * k); }

  /** 一拍的球路：[時間, 位置]，從擊球點到下一拍（或這一分結束） */
  way(r, s) {
    const key = `${r.i}.${s.n}`; let a = this.ways.get(key); if (a) return a; const end = r.shots[s.n]?.t ?? r.end_t, b = { p: [0, 0, 0], v: [0, 0, 0] }; a = [];
    for (let t = s.t + 0.002; t < end; t += STEP) if (this.R.ball(t, b)) a.push([t, toScene(b.p, new Vector3())]);
    this.ways.set(key, a); return a;
  }

  /** 把一段路畫出來。tail：最舊的地方多淡；w：最粗多寬；k：濃度 */
  line(way, to, tint, k, w, tail) {
    const g = this.g, p = []; for (const [t, q] of way) { if (t > to) break; const c = this.project(q); if (c) p.push(c); } if (p.length < 2) return p.at(-1);
    g.beginPath(); p.forEach((c, i) => (i ? g.lineTo(c.x, c.y) : g.moveTo(c.x, c.y))); g.lineCap = "butt"; g.globalAlpha = 0.16 * k; g.strokeStyle = `${INK}1)`; g.lineWidth = w + 2; g.stroke(); g.strokeStyle = tint; // 每一小段各有濃淡，端點不能是圓的，不然接縫會疊出一顆一顆的
    for (let i = 0; i < p.length - 1; i += 3) { const u = (i + 1) / p.length, end = Math.min(p.length - 1, i + 3); g.beginPath(); g.moveTo(p[i].x, p[i].y); for (let j = i + 1; j <= end; j++) g.lineTo(p[j].x, p[j].y); g.globalAlpha = k * (tail + (1 - tail) * u); g.lineWidth = w * (0.45 + 0.55 * u); g.stroke(); }
    return p.at(-1);
  }

  /** 地上的一圈 */
  spot([x, y], tint, k, size) {
    const g = this.g, v = new Vector3(); g.beginPath(); for (let i = 0; i <= 18; i++) { const a = (i / 18) * 2 * Math.PI, c = this.project(toScene([x + size * Math.cos(a), y + size * Math.sin(a), 0], v)); if (!c) return; if (i) g.lineTo(c.x, c.y); else g.moveTo(c.x, c.y); }
    g.globalAlpha = 0.28 * k; g.fillStyle = tint; g.fill(); g.globalAlpha = k; g.lineWidth = 1.8; g.strokeStyle = tint; g.stroke();
  }

  /** 誰打的、多快：那個人頭上一行小字，不加底色 */
  tag(s, k, age) {
    const f = this.R.feet(s.player, s.t), at = s.contact && s.speed_mph != null && this.project(toScene(f ? [...f, 7] : [s.contact[0], s.contact[1], s.contact[2] + 2], new Vector3())); if (!at) return; const g = this.g;
    const [v, u] = speed(s.speed_mph), pop = 1 + 0.25 * Math.exp(-age * 12), z = this.w < 560 ? 0.76 : 1, big = `700 ${(19 * z * pop).toFixed(1)}px ${NUM}`, tiny = `600 ${11 * z}px ${NUM}`, R = 7.5 * z; g.font = big; const a = g.measureText(v).width; g.font = tiny; const W = 2 * R + 4 + a + 3 + g.measureText(u).width;
    let x = clamp(at.x - W / 2, 5, this.w - W - 5); const y = clamp(at.y - 4 - 5 * (1 - Math.exp(-age * 6)), 13, this.h - 12); g.globalAlpha = k; g.textBaseline = "middle"; g.lineJoin = "round";
    g.beginPath(); g.arc(x + R, y, R, 0, 7); g.fillStyle = TINT[s.side]; g.fill(); g.font = `700 ${12 * z}px ${NUM}`; g.textAlign = "center"; g.fillStyle = "#08131f"; g.fillText(s.player, x + R, y + 0.8); g.textAlign = "left"; x += 2 * R + 4;
    for (const [font, text, dx, dy] of [[big, v, 0, 0.5], [tiny, u, a + 3, 2.5]]) { g.font = font; g.lineWidth = 3.5 * z; g.strokeStyle = `${INK}.8)`; g.strokeText(text, x + dx, y + dy); g.fillStyle = "#fff"; g.fillText(text, x + dx, y + dy); }
  }

  /** t：影片這一格的比賽時間；r：回合；k：濃度。all：整回合的球路都留著；past：這一分打完了，球路補回來多少（0–1）；rule：定格時要量的線 [[起點, 終點], 濃度] */
  draw(t, r, k, { all = false, past = 0, rule = [] } = {}) {
    const g = this.g, L = r.shots; g.setTransform(this.k, 0, 0, this.k, 0, 0); g.clearRect(0, 0, this.w, this.h); if (!(k > 0.01)) return; g.lineCap = g.lineJoin = "round";
    let i = L.length - 1; while (i >= 0 && L[i].t > t) i--; const s = L[i];
    if (s) {
      const from = all ? 0 : past ? Math.max(0, Math.ceil(i - past * L.length)) : Math.max(0, i - 1);
      for (let j = from; j < i; j++) { const fade = all || past ? 0.5 : 0.55 * (1 - smooth(0.1, 0.5, t - s.t)); if (fade > 0.01) this.line(this.way(r, L[j]), t, TINT[L[j].side], k * fade, 2, 0.6); }
      const end = this.line(this.way(r, s), t, BALL, k, 4.2, 0.18), b = this.R.ball(t); if (b && end) { const c = this.project(toScene(b.p, new Vector3())); if (c) { g.globalAlpha = k; g.beginPath(); g.arc(c.x, c.y, 6.5, 0, 7); g.lineWidth = 1.8; g.strokeStyle = "#fff"; g.stroke(); } }
    }
    for (const b of r.bounces) { const a = t - b.t; if (a < 0 || (a > SHOW && !all && !past)) continue; this.spot(b.pos, BALL, k * (all || past ? 0.7 : 1 - smooth(0.5, SHOW, a)), 0.42 + 0.7 * Math.exp(-a * 9)); }
    if (s && !past) { const a = t - s.t, gone = clamp((L[i + 1]?.t ?? 1e9) - s.t, 0.5, SHOW), w = smooth(0, 0.07, a) * (1 - smooth(gone - 0.25, gone, a)); if (w > 0) this.tag(s, k * w, a); }
    for (const [a, b, w] of rule) { const p = this.project(a), q = this.project(b); if (!p || !q) continue; g.globalAlpha = w * k; g.beginPath(); g.moveTo(p.x, p.y); g.lineTo(q.x, q.y); g.lineWidth = 4; g.strokeStyle = `${INK}.5)`; g.stroke(); g.lineWidth = 1.6; g.strokeStyle = "#fff"; g.stroke(); }
    g.globalAlpha = 1;
  }

  clear() { if (this.k) this.g.setTransform(1, 0, 0, 1, 0, 0), this.g.clearRect(0, 0, this.el.width, this.el.height); }
}
