// 導播：依比賽內容自動切鏡，精彩球用環繞定格；任何時候都可以用手指接管。
import * as THREE from "three";
import { FT, clamp, lerp, smooth, toScene } from "./replay.js";

const V3 = THREE.Vector3, RAD = Math.PI / 180;
const ease = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);

export const MODES = [["auto", "導播"], ["wide", "轉播"], ["side", "側邊"], ["net", "網前"], ["chase", "跟球"], ["pov", "球員視角"], ["top", "俯視"]];

export class Director {
  constructor(camera, replay, players) {
    this.cam = camera; this.R = replay; this.players = players; this.mode = "auto"; this.free = null; this.pov = players[0] ? players[0].id : 1;
    this.pos = new V3(0, 8, 22); this.look = new V3(); this.up = new V3(0, 1, 0); this.fov = 35; this.first = true; this.lastKey = ""; this.focus = null; this.aspect = 1; this.eye = null; // eye：疊在原影片上時，影片現在是哪一台攝影機
    this.plan = replay.rallies.map((r) => this.edit(r)); this.tmp = { p: [0, 0, 0], v: [0, 0, 0] };
  }

  /** 事先排好這一回合的剪接：在擊球前一刻切鏡，每個鏡頭至少 3 秒 */
  edit(r) {
    const order = ["wide", "side", "net", "behind", "wide", "side2", "net2", "behind2"], cuts = [{ t: -1e9, k: "wide" }];
    let last = r.start_t, i = 1;
    for (const s of r.shots) {
      if (s.t - last < 3.1 || s.t - r.start_t < 3.4) continue;
      let k = order[i % order.length];
      if ((s.speed_mph || 0) > 38 && k.startsWith("net")) k = "wide";
      cuts.push({ t: s.t - 0.22, k, s }); last = s.t; i++;
    }
    return cuts;
  }

  /** 前後各 w 秒的平均球位：事先知道未來，所以鏡頭平順又不會落後 */
  ballAt(t, w, out) {
    out.set(0, 0, 0); let n = 0;
    const r = this.R.rallyAt(t), a = r ? r.start_t : t, b = r ? r.end_t : t;
    for (let i = -4; i <= 4; i++) { const q = this.R.ball(clamp(t + (i / 4) * w, a, b), this.tmp); if (q) { out.x += (q.p[0] - 10) * FT; out.y += q.p[2] * FT; out.z += (q.p[1] - 22) * FT; n++; } }
    if (n) out.multiplyScalar(1 / n); else out.set(0, 0.8, 0);
    return out;
  }

  lens(h, v) { return clamp(Math.max(v, (2 * Math.atan(Math.tan((h * RAD) / 2) / this.aspect)) / RAD), 10, 82); }

  /** 各種機位：寫入 pos / look，回傳垂直視角 */
  view(k, t, pos, look) {
    const b = this.ballAt(t, 0.55, new V3()), A = this.aspect, tall = A < 1;
    if (k === "wide") {
      const z = tall ? 19.5 : 18.5; pos.set(b.x * 0.22, tall ? 9.6 : 6.9, z); look.set(b.x * 0.38, 0.25, tall ? 0.2 : -0.2); return this.lens(tall ? 30 : 30, tall ? 38 : 25);
    }
    if (k === "side" || k === "side2") { const s = k === "side" ? 1 : -1; pos.set(s * 7.4, 2.3, 5.6 + b.z * 0.25); look.set(-s * 0.5 + b.x * 0.45, 0.85, -0.7 + b.z * 0.42); return this.lens(48, 34); }
    if (k === "net" || k === "net2") { const s = k === "net" ? -1 : 1; pos.set(s * 5.3, 1.55, 1.5); look.set(s * 0.2 + b.x * 0.5, 0.92, -0.35 + b.z * 0.4); return this.lens(56, 36); }
    if (k === "behind" || k === "behind2") {
      const near = this.players.filter((p) => p.near && p.visible), p = near.length ? near[(k === "behind" ? 0 : 1) % near.length] : null, r = p ? this.R.feet(p.id, t) : null;
      const x = r ? (this.smoothFeet(p.id, t)[0] - 10) * FT : b.x, z = r ? (this.smoothFeet(p.id, t)[1] - 22) * FT : 5;
      pos.set(x + (x > 0 ? 0.75 : -0.75), 2.25, z + 3.6); look.set(lerp(x * 0.35, b.x, 0.45), 0.95, -2.4); return this.lens(50, 40);
    }
    if (k === "chase") {
      const q = this.ballAt(t, 0.2, new V3()); // 永遠從近端往遠端看，跟著球前後左右移動
      pos.set(q.x * 0.86, 1.55 + q.y * 0.45, q.z + 3.7); look.set(q.x * 0.94, lerp(q.y, 0.75, 0.45), q.z - 2.2); return this.lens(58, 46);
    }
    if (k === "top") { pos.set(0, 21, 0.02); look.set(0, 0, 0); return this.lens(26, 42); }
    if (k === "pov") {
      const p = this.players.find((q) => q.id === this.pov) || this.players[0];
      pos.copy(p.eye); look.copy(p.eye).addScaledVector(p.look, 3).lerp(new V3(b.x, Math.max(b.y, 0.6), b.z), 0.5); return this.lens(74, 62);
    }
    if (k === "origin") {
      const c = this.R.meta.cameras && this.R.meta.cameras[Math.max(0, this.eye ?? this.R.cameraAt(t))]; if (!c) return this.view("wide", t, pos, look);
      const [W, H] = this.R.meta.image_size || [1280, 720], f = c.focal_px, P = c.P, r1 = [0, 1, 2].map((i) => (P[0][i] - (W / 2) * P[2][i]) / f), r2 = [0, 1, 2].map((i) => (P[1][i] - (H / 2) * P[2][i]) / f), r3 = P[2];
      this.basis = [new V3(r1[0], r1[2], r1[1]), new V3(-r2[0], -r2[2], -r2[1]), new V3(-r3[0], -r3[2], -r3[1])];
      toScene(c.center_ft, pos); look.copy(pos).addScaledVector(this.basis[2], -10); return (2 * Math.atan(Math.max(W / 2 / f / this.aspect, H / 2 / f))) / RAD; // 要和影片完全對齊，所以不限制範圍
    }
    return 40;
  }

  smoothFeet(id, t) { let x = 0, y = 0, n = 0; for (let i = -3; i <= 3; i++) { const p = this.R.feet(id, t + i * 0.18); if (p) { x += p[0]; y += p[1]; n++; } } return n ? [x / n, y / n] : [10, 40]; }

  /** 從 pos 看 look 時，其他球員擋住畫面的程度（0 = 沒人擋；越靠近鏡頭、越靠中間越嚴重） */
  blocked(pos, look, skip) {
    const dx = look.x - pos.x, dz = look.z - pos.z, d = Math.hypot(dx, dz) || 1; let bad = 0;
    for (const p of this.players) {
      if (p.id === skip || !p.visible) continue; const x = p.root.x - pos.x, z = p.root.z - pos.z, along = (x * dx + z * dz) / d, off = Math.abs(x * dz - z * dx) / d;
      if (along > d + 0.3) continue; if (Math.hypot(x, z) < 0.8) { bad += 6; continue; } if (along < 0.1) continue;
      const reach = along * 0.42 * Math.min(1, this.aspect) + 0.42; if (off < reach) bad += (1 - off / reach) * (1 + 3 / along);
    }
    return bad;
  }

  /** 環繞定格要往哪一邊轉：挑沒有人擋住的那一邊 */
  openSide(f, skip) { const a = this.hidden(f, f.side, skip), b = this.hidden(f, -f.side, skip) + 0.25; return a <= b ? f.side : -f.side; }
  /** 往 side 那一邊環繞時被擋住的程度 */
  hidden(f, side, skip, at = [0.35, 0.5, 0.65, 0.85, 1]) { const pos = new V3(), look = new V3(), root = (f.kind === "hit" && this.players.find((p) => p.id === skip) || { root: f.at }).root; let c = 0; for (const u of at) { this.orbit({ ...f, side, u, root }, pos, look); c += this.blocked(pos, look, f.kind === "hit" ? skip : null); } return c; }
  /** 直接從上一個特寫飛過來時，從哪個方向看最清楚（離現在的方向越近越好） */
  approach(f) { const now = this.azimuthTo(f.at); let best = [Infinity, now]; for (const d of [0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4, 1.8, -1.8, 2.2, -2.2]) { const g = { ...f, az0: now + d }, c = Math.min(...[1, -1].map((s) => this.hidden(g, s, f.s.player, [0, 0.25, 0.5, 0.75, 1]))) + 0.35 * Math.abs(d); if (c < best[0] - 1e-6) best = [c, now + d]; } return best[1]; }

  /** 定格特寫：f = {at, kind, u（0–1 進度）, inn（淡入）} */
  orbit(f, pos, look) {
    const c = f.at, u = ease(clamp(f.u, 0, 1)), side = f.side || 1;
    if (f.kind === "land") { // 判線：低角度貼近落點
      const a = f.az0 + side * lerp(0, 34, u) * RAD, r = lerp(3.2, 2.05, u) * (this.aspect < 1 ? 1.12 : 1);
      look.set(c.x, 0.1, c.z); pos.set(c.x + Math.sin(a) * r, lerp(1.25, 0.78, u), c.z + Math.cos(a) * r); return this.lens(44, 36);
    }
    const a = f.az0 + side * lerp(0, 105, u) * RAD, r = (f.r || 3.3) * lerp(1.06, 0.94, Math.sin(u * Math.PI)) * (this.aspect < 1 ? 1.16 : 1);
    look.set(c.x * 0.55 + f.root.x * 0.45, clamp(c.y * 0.5 + 0.5, 0.6, 1.25), c.z * 0.55 + f.root.z * 0.45);
    pos.set(look.x + Math.sin(a) * r, lerp(1.35, 2.0, u), look.z + Math.cos(a) * r); return this.lens(46, 40);
  }

  /** 每幀呼叫。focus：定格資料或 null */
  update(t, dt, focus) {
    const pos = new V3(), look = new V3(); let fov, key, snap = false; this.up.set(0, 1, 0); this.basis = null;
    if (this.free) { const f = this.free; look.copy(f.target); pos.set(f.target.x + Math.sin(f.az) * Math.cos(f.el) * f.r, f.target.y + Math.sin(f.el) * f.r, f.target.z + Math.cos(f.az) * Math.cos(f.el) * f.r); fov = this.lens(44, 36); key = "free"; }
    else {
      let k = this.mode;
      if (this.outro && (k === "auto" || this.outro.force)) return this.hero(this.outro, dt);
      if (k === "auto") { const r = this.R.rallyAt(t); k = "wide"; if (r) for (const c of this.plan[r.i]) if (c.t <= t) k = c.k; key = "auto:" + (r ? r.i : 0) + k; } else key = k + (k === "pov" ? this.pov : "") + (k === "origin" ? this.eye ?? this.R.cameraAt(t) : "");
      fov = this.view(k, t, pos, look);
      if (k === "top") this.up.set(0, 0, -1);
      if (focus && focus.w > 0) { const p2 = new V3(), l2 = new V3(), f2 = this.orbit(focus, p2, l2), w = ease(focus.w); if (this.basis) this.up.lerpVectors(this.basis[1], this.up.set(0, 1, 0), w).normalize(); this.arc(pos, look, p2, l2, w); fov = lerp(fov, f2, w); if (!this.basis) this.up.set(0, 1, 0); this.basis = null; }
    }
    if (this.flight && !this.free) { // 從原來的位置飛到新的鏡位
      const f = this.flight; f.u += dt / f.dur; const w = ease(clamp(f.u, 0, 1)), p = f.pos.clone(), l = f.look.clone(); this.arc(p, l, pos, look, w); pos.copy(p); look.copy(l); fov = lerp(f.fov, fov, w); this.basis = null; this.first = true; if (f.u >= 1) this.flight = null;
    }
    if (key !== this.lastKey || this.first) { snap = true; this.lastKey = key; }
    const k = snap || focus || key === "free" || key.startsWith("pov") ? 1 : 1 - Math.exp(-dt * 7);
    if (!Number.isFinite(pos.x + pos.y + pos.z + look.x + look.y + look.z + fov)) return; // 算不出來就停在原地，畫面不會變黑
    this.pos.lerp(pos, k); this.look.lerp(look, k); this.fov = lerp(this.fov, fov, k); this.first = false;
    this.pos.y = Math.max(this.pos.y, 0.12);
    const c = this.cam; c.position.copy(this.pos); c.up.copy(this.up);
    if (this.basis) { const m = new THREE.Matrix4().makeBasis(...this.basis); c.quaternion.setFromRotationMatrix(m); } else c.lookAt(this.look);
    if (Math.abs(c.fov - this.fov) > 1e-3) { c.fov = this.fov; c.updateProjectionMatrix(); }
  }

  /** 回合結束：繞著打出決勝球的人（或整個球場）慢慢轉 */
  hero(o, dt) {
    const s = o.r.shots.find((q) => q.n === o.r.decided_by), p = s && this.players.find((q) => q.id === s.player && q.visible), key = "hero" + o.r.i, c = this.cam, tall = this.aspect < 1;
    if (this.lastKey !== key) { this.lastKey = key; const g = p ? Math.atan2(p.look.x, p.look.z) : 0, at = p ? p.root : null, R = 3.9 * (tall ? 1.1 : 1);
      const cost = (o) => { let c = Math.abs(Math.abs(o) - 0.75) * 0.9; for (const k of [0, 0.35, 0.7]) { const a = g + o - Math.sign(o) * k; c += this.blocked({ x: at.x + Math.sin(a) * R, z: at.z + Math.cos(a) * R }, at, p.id); } return c; }; // 看得到臉、又沒有人擋住的角度
      this.turn = p ? [0.75, -0.75, 1.1, -1.1, 0.4, -0.4, 1.5, -1.5, 2, -2, 2.6, -2.6].reduce((a, b) => (cost(b) < cost(a) - 1e-6 ? b : a)) : 0.75; this.az = g + this.turn; this.fov = this.lens(p ? 34 : 40, p ? 34 : 38); }
    const a = this.az - Math.sign(this.turn) * 0.16 * o.u, r = (p ? 3.9 : 15) * (tall ? 1.1 : 1); if (p) this.look.set(p.root.x, 0.98, p.root.z); else this.look.set(0, 0.6, 0);
    this.pos.set(this.look.x + Math.sin(a) * r, p ? 1.15 : 6.5, this.look.z + Math.cos(a) * r); c.position.copy(this.pos); c.up.set(0, 1, 0); c.lookAt(this.look); c.fov = this.fov; c.updateProjectionMatrix(); this.first = false;
  }

  /** 兩個機位之間沿著圓弧移動，不會穿過球員 */
  arc(p, l, p2, l2, w) {
    l.lerp(l2, w); const a = p.clone().sub(l), b = p2.clone().sub(l2), ra = a.length(), rb = b.length(); let a0 = Math.atan2(a.x, a.z), a1 = Math.atan2(b.x, b.z);
    if (a1 - a0 > Math.PI) a1 -= 2 * Math.PI; if (a0 - a1 > Math.PI) a1 += 2 * Math.PI;
    const e0 = Math.asin(clamp(a.y / ra, -1, 1)), e1 = Math.asin(clamp(b.y / rb, -1, 1)), az = lerp(a0, a1, w), el = lerp(e0, e1, w), r = lerp(ra, rb, w);
    p.set(l.x + Math.sin(az) * Math.cos(el) * r, l.y + Math.sin(el) * r, l.z + Math.cos(az) * Math.cos(el) * r);
  }

  azimuthTo(c) { return Math.atan2(this.cam.position.x - c.x, this.cam.position.z - c.z); }

  // ---- 手動操作
  grab() {
    if (this.free) return;
    const d = new V3(); this.cam.getWorldDirection(d); const p = this.cam.position, s = d.y < -0.02 ? clamp((0.7 - p.y) / d.y, 2, 30) : 7, g = p.clone().addScaledVector(d, s);
    g.x = clamp(g.x, -4, 4); g.z = clamp(g.z, -8, 8); g.y = clamp(g.y, 0.3, 1.4);
    const o = p.clone().sub(g), r = o.length(), k = Math.tan((this.fov * RAD) / 2) / (this.cam.view && this.cam.view.enabled ? this.cam.view.fullWidth / this.cam.view.width : 1) / Math.tan((this.lens(44, 36) * RAD) / 2); // 視角變寬多少就靠近多少，球場看起來一樣大
    this.free = { target: g, az: Math.atan2(o.x, o.z), el: Math.asin(clamp(o.y / r, -1, 1)), r: clamp(r * k, 1.4, 34) };
  }

  drag(dx, dy) { const f = this.free; if (!f) return; f.az -= dx * 0.0058; f.el = clamp(f.el + dy * 0.0046, 0.03, 1.5); }
  zoom(k) { const f = this.free; if (f) f.r = clamp(f.r * k, 1.4, 34); }
  pan(dx, dy) {
    const f = this.free; if (!f) return; const k = f.r * 0.0014, c = Math.cos(f.az), s = Math.sin(f.az);
    f.target.x = clamp(f.target.x - (c * dx + s * dy) * k, -6, 6); f.target.z = clamp(f.target.z + (s * dx - c * dy) * k, -10, 10);
  }

  set(mode) { this.mode = mode; this.free = null; this.flight = null; this.first = true; }
  /** 接下來的 dur 秒，從現在的位置平順地飛到下一個鏡位 */
  depart(dur) { this.flight = { u: 0, dur, pos: this.pos.clone(), look: this.look.clone(), fov: this.fov }; }
}
export { smooth };
