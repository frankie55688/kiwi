// 回放資料的存取：任何時刻 t 的球、球員骨架、鏡頭。
// replay.json 用英尺（x 0–20、y 0–44、z 朝上）；3D 場景用公尺（x 右、y 上、z 朝近端）。

export const FT = 0.3048;
export const MPH = 3600 / 5280;
export const COURT = { w: 20, l: 44, net: 22, nvz: 7 };
export const JOINT = Object.fromEntries(
  ["nose", "lEar", "rEar", "lSho", "rSho", "lElb", "rElb", "lWri", "rWri", "lHand", "rHand", "lHip", "rHip", "lKne", "rKne", "lAnk", "rAnk",
    "lHeel", "rHeel", "lToe", "rToe"].map((n, i) => [n, i]));
export const NJ = 21;

export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export const lerp = (a, b, u) => a + (b - a) * u;
export const smooth = (a, b, v) => { const u = clamp((v - a) / (b - a), 0, 1); return u * u * (3 - 2 * u); };
export const netHeight = (x) => (34 + 2 * Math.min(1, Math.abs(x - 10) / 11) ** 2) / 12; // 英尺；中央 34 吋、網柱 36 吋

/** 球場座標（英尺）→ 場景座標（公尺），寫進 out（THREE.Vector3 或任何有 x/y/z 的物件） */
export function toScene(p, out) {
  out.x = (p[0] - 10) * FT; out.y = (p[2] || 0) * FT; out.z = (p[1] - 22) * FT;
  return out;
}

function decodePose(q) {
  const raw = Uint8Array.from(atob(q.data), (c) => c.charCodeAt(0));
  const v = new Int16Array(raw.buffer), n = v.length / 3, out = new Float32Array(v.length);
  for (let i = 0; i < n; i++) {
    if (v[3 * i] === -32768) { out[3 * i] = NaN; continue; }
    out[3 * i] = (v[3 * i] * 0.01 - 10) * FT;
    out[3 * i + 1] = v[3 * i + 2] * 0.01 * FT;
    out[3 * i + 2] = (v[3 * i + 1] * 0.01 - 22) * FT;
  }
  return { data: out, n: q.n, hand: q.hand, scale: q.scale };
}

function search(list, t, key) { // 最後一個 key ≤ t 的索引；沒有就是 −1
  let a = 0, b = list.length;
  while (a < b) { const m = (a + b) >> 1; if (list[m][key] <= t) a = m + 1; else b = m; }
  return a - 1;
}

export class Replay {
  constructor(d) {
    this.d = d;
    this.meta = d.meta || {};
    this.segs = [...d.ball].sort((a, b) => a.t0 - b.t0);
    this.players = d.players.map((p) => ({ ...p, id: +p.id }));
    this.byId = Object.fromEntries(this.players.map((p) => [p.id, p]));
    this.rallies = d.rallies.map((r, i) => {
      const last = r.shots[r.shots.length - 1];
      const after = [...r.bounces, ...r.nets].filter((e) => e.t > last.t).map((e) => e.t), decided = after.length ? Math.min(...after) : r.end_t;
      return { ...r, i, segs: this.segs.filter((b) => b.rally === i), decided_t: Math.min(decided, r.end_t - 0.02) };
    });
    this.shots = this.rallies.flatMap((r) => r.shots.map((s) => { s.rally = r.i; return s; }));
    this.hz = d.poses ? d.poses.hz : 25;
    this.pose = {};
    if (d.poses) for (const [p, q] of Object.entries(d.poses.players)) this.pose[p] = decodePose(q);
    this.tracks = {};
    for (const [p, list] of Object.entries(d.player_tracks || {})) this.tracks[p] = list;
    this.fps = this.meta.fps || 60;
    this.t0 = this.rallies.length ? this.rallies[0].start_t : 0;
    this.t1 = this.rallies.length ? this.rallies[this.rallies.length - 1].end_t : 1;
  }

  rallyAt(t) {
    const i = search(this.rallies, t, "start_t");
    return this.rallies[Math.max(0, i)] || null;
  }

  shotAt(t) { const i = search(this.shots, t, "t"); return i < 0 ? null : this.shots[i]; }

  segAt(t) {
    const i = search(this.segs, t, "t0");
    if (i < 0) return null;
    const s = this.segs[i], next = this.segs[i + 1];
    if (t <= s.t1 + 1e-6) return s;
    return next && next.rally === s.rally ? s : null; // 同一回合的小空隙：沿用前一段
  }

  /** 球在時刻 t：{p, v}（英尺、英尺/秒），不在比賽中回傳 null */
  ball(t, out = { p: [0, 0, 0], v: [0, 0, 0] }) {
    const g = this.segAt(t);
    if (!g) return null;
    const s = Math.min(t, g.t1) - g.t0, c = g.c;
    for (let k = 0; k < 3; k++) {
      out.p[k] = c[0][k] + s * (c[1][k] + s * (c[2][k] + s * c[3][k]));
      out.v[k] = c[1][k] + s * (2 * c[2][k] + s * 3 * c[3][k]);
    }
    out.p[2] = Math.max(out.p[2], 0.12);
    out.mph = Math.hypot(...out.v) * MPH;
    out.seg = g;
    return out;
  }

  /** 球員骨架（場景座標），寫進 out（NJ×3）。回傳 false 表示這個時刻沒有資料 */
  joints(id, t, out) {
    const q = this.pose[id];
    if (!q) return false;
    const x = clamp(t * this.hz, 0, q.n - 1.001), i = Math.floor(x), u = x - i, d = q.data, W = NJ * 3;
    const b = i * W, c = b + W;
    if (Number.isNaN(d[b]) || Number.isNaN(d[c])) return false;
    const a = i > 0 && !Number.isNaN(d[b - W]) ? b - W : b, e = i + 2 < q.n && !Number.isNaN(d[c + W]) ? c + W : c;
    const u2 = u * u, u3 = u2 * u; // Catmull–Rom：慢動作也滑順
    const wa = -0.5 * u3 + u2 - 0.5 * u, wb = 1.5 * u3 - 2.5 * u2 + 1, wc = -1.5 * u3 + 2 * u2 + 0.5 * u, we = 0.5 * u3 - 0.5 * u2;
    for (let k = 0; k < W; k++) out[k] = wa * d[a + k] + wb * d[b + k] + wc * d[c + k] + we * d[e + k];
    return true;
  }

  /** 兩腳中點的球場座標（英尺）；沒資料回傳 null */
  feet(id, t) {
    const list = this.tracks[id];
    if (!list || !list.length) return null;
    const f = t * this.fps;
    let a = 0, b = list.length;
    while (a < b) { const m = (a + b) >> 1; if (list[m][0] <= f) a = m + 1; else b = m; }
    const p = list[Math.max(0, a - 1)], q = list[Math.min(list.length - 1, a)];
    if (Math.min(Math.abs(p[0] - f), Math.abs(q[0] - f)) > 0.6 * this.fps) return null;
    const u = q[0] === p[0] ? 0 : clamp((f - p[0]) / (q[0] - p[0]), 0, 1);
    return q[0] - p[0] > 0.6 * this.fps ? [p[1], p[2]] : [lerp(p[1], q[1], u), lerp(p[2], q[2], u)];
  }

  /** 這位球員在 t 附近的擊球：{shot, dt}（dt = t − 擊球時刻） */
  contactNear(id, t, before = 0.45, after = 0.5) {
    let best = null;
    for (let i = Math.max(0, search(this.shots, t - after, "t")); i < this.shots.length; i++) {
      const s = this.shots[i];
      if (s.t > t + before) break;
      if (s.player === id && t - s.t <= after && (!best || Math.abs(t - s.t) < Math.abs(best.dt))) best = { shot: s, dt: t - s.t };
    }
    return best;
  }

  /** 擊球前後的球速向量（英尺/秒） */
  velocities(s) {
    const a = this.ball(s.t - 0.004, { p: [0, 0, 0], v: [0, 0, 0] }), b = this.ball(s.t + 0.004, { p: [0, 0, 0], v: [0, 0, 0] });
    const same = a && b && a.seg.rally === b.seg.rally;
    return { in: same ? a.v : null, out: b ? b.v : null };
  }

  /** 影片播到第 v 秒（從分析範圍的開頭算起）時：k＝哪一台攝影機在拍（−1 = 重播、特寫），t＝比賽時間 */
  atVideo(v) {
    const m = this.meta, late = (k) => (k >= 0 && m.cameras && m.cameras[k] && m.cameras[k].delay_s) || 0;
    this.cutsV ??= m.shown || (m.cuts || [[0, 0]]).map(([s, k], i, a) => [s + late(k < 0 && i ? a[i - 1][1] : k), k]);
    let k = this.cutsV[0][1], last = Math.max(0, k); for (const [s, c] of this.cutsV) { if (s > v + 1e-4) break; k = c; if (c >= 0) last = c; }
    return { t: v - late(last), k };
  }

  /** 影片第 v 秒的那一格，四個角要各搬多少（分析用的像素）才會對齊參考畫面：[dx, dy] × 左上、右上、右下、左下。相機沒動就是 null */
  shake(v) {
    const m = this.meta.moves, f = v * this.fps; if (!m || !m.length) return null; let a = 0, b = m.length; while (a < b) { const c = (a + b) >> 1; if (m[c][0] <= f) a = c + 1; else b = c; }
    const p = m[Math.max(0, a - 1)], q = m[Math.min(m.length - 1, a)], u = q[0] > p[0] ? clamp((f - p[0]) / (q[0] - p[0]), 0, 1) : 0; return p.slice(1).map((x, i) => lerp(x, q[i + 1], u) / 10);
  }

  /** 影片 → 回放：這個時刻是哪一台攝影機在拍（沒有就 0） */
  cameraAt(t) {
    const cuts = this.meta.cuts;
    if (!cuts || !cuts.length) return 0;
    let k = cuts[0][1];
    for (const [s, c] of cuts) { if (s > t) break; k = c; }
    return k;
  }

  /** 這一拍的球在什麼時刻、哪裡越過網子；沒有就 null */
  crossing(s) {
    const r = this.rallies[s.rally], next = r.shots[r.shots.indexOf(s) + 1], end = next ? next.t : r.end_t, b = { p: [0, 0, 0], v: [0, 0, 0] };
    let t0 = s.t + 0.004, y0 = (this.ball(t0, b) || s).p?.[1] - 22;
    for (let t = t0; t < end; t += 0.01) {
      if (!this.ball(t, b)) return null; const y = b.p[1] - 22;
      if (y * y0 < 0) { const u = y0 / (y0 - y), q = t0 + u * (t - t0); this.ball(q, b); return { t: q, pos: [...b.p] }; }
      t0 = t; y0 = y;
    }
    return null;
  }

  /** 每回合值得慢動作特寫的幾拍 */
  highlights(r, max = 3) {
    const live = r.shots, last = live[live.length - 1], pick = [];
    const add = (s, why, w) => { if (s && !pick.some((p) => p.s === s)) pick.push({ s, why, w }); };
    if (r.reason !== "unknown") add(live.find((s) => s.n === r.decided_by) || last, r.reason, 10);
    const fast = live.filter((s) => s.speed_mph != null && s.role !== "serve").sort((a, b) => b.speed_mph - a.speed_mph)[0];
    const top = (list) => list.reduce((a, s) => Math.max(a, s.speed_mph || 0), 0); if (fast) add(fast, fast.speed_mph >= top(this.shots) ? "fastest" : fast.speed_mph >= top(live) ? "rally" : "rest", 4);
    const low = live.filter((s) => s.net_clearance_in != null && s.net_clearance_in >= 0 && s.net_clearance_in < 4).sort((a, b) => a.net_clearance_in - b.net_clearance_in)[0];
    add(low, "tight", 5);
    const quick = live.filter((s) => s.volley && s.reaction_s != null && s.reaction_s < 0.55).sort((a, b) => a.reaction_s - b.reaction_s)[0];
    add(quick, "hands", 3);
    const out = [];
    for (const p of pick.sort((a, b) => b.w - a.w)) if (out.length < max && out.every((q) => Math.abs(q.s.t - p.s.t) > 2.2)) out.push(p);
    return out.sort((a, b) => a.s.t - b.s.t);
  }
}
