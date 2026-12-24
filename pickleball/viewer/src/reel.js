// 把實際影片＋數據（或 3D 動畫）做成直式短影片：逐格重畫（不是側錄，所以再慢的手機也不會掉格），疊上字卡，編成 H.264 的 mp4。
import { clamp, lerp, smooth } from "./replay.js";
import { mp4 } from "./mp4.js";
import { render } from "./sound.js";
import { clip } from "./track.js";
import { Warp } from "./warp.js";
import { TEAM, TYPE, small, speed } from "./labels.js";
import { words } from "./record.js";
import { paint } from "./board.js";
import { tactics } from "../../pickleball_analyzer/web/tactics.js";

const FPS = 30, W = 1080, H = 1920, L = 60; // 版面以 1080 × 1920 設計
const TOP = 236, CARD_Y = 1316, RAIL_Y = 1552, BOARD_Y = 1096, WIDE = 880; // 上面讓開限時動態的帳號列，下面讓開 Reels 的說明文字，右邊讓開按鈕。BOARD_Y、WIDE：實際影片下面那塊即時數據板
const NUM = '"Barlow Condensed","Arial Narrow",sans-serif', HAN = '"PingFang TC","Noto Sans TC","Noto Sans CJK TC","Microsoft JhengHei",sans-serif';
const INK = "#eef4fb", MUTE = "#a9bbcf", BALL = "#e8ff3c", CARD = "rgba(5,13,25,.86)", TINT = { near: "#ff7a66", far: "#35d3c2" };
const SIZES = [["avc1.640028", 1080, 1920, 9e6], ["avc1.4d0028", 1080, 1920, 9e6], ["avc1.420028", 1080, 1920, 9e6], ["avc1.64001f", 720, 1280, 5e6], ["avc1.42001f", 720, 1280, 5e6]];
const out3 = (u) => 1 - (1 - clamp(u, 0, 1)) ** 3, line = new MessageChannel(), breathe = () => new Promise((ok) => { line.port1.onmessage = ok; line.port2.postMessage(0); }); // 讓畫面有機會更新；setTimeout 每次至少要等 4 毫秒
const once = (e, name, ms) => new Promise((ok) => { const f = () => { clearTimeout(t); e.removeEventListener(name, f); ok(true); }, t = setTimeout(() => { e.removeEventListener(name, f); ok(false); }, ms); e.addEventListener(name, f); });

/** 這台裝置能輸出的格式；不能就 null */
export async function format() {
  if (!window.VideoEncoder) return null;
  for (const [codec, width, height, bitrate] of SIZES) { const c = { codec, width, height, bitrate, framerate: FPS, avc: { format: "avc" } }; try { if ((await VideoEncoder.isConfigSupported(c)).supported) return c; } catch { /* 試下一種 */ } }
  return null;
}

/** 畫在每一格上面的字卡。part：精華影片的其中一段（見 match.js 的 montage），加上 {k（第幾段）, n（共幾段）}；單一回合就不用給 */
export class Painter {
  constructor(app, r, part) { this.app = app; this.r = r; this.part = part; this.now = 0; this.seen = undefined; this.age = 9; this.mark = null; this.markAge = 0; this.over = 0; this.loud = 0; }

  font(px, weight = 700, num = false) { this.g.font = `${weight} ${px}px ${num ? NUM : HAN}`; }
  write(s, x, y, color, align = "left") { const g = this.g; g.textAlign = align; g.fillStyle = color; g.fillText(s, x, y); return g.measureText(s).width; }
  box(x, y, w, h, r, color) { const g = this.g; g.fillStyle = color; g.beginPath(); g.roundRect(x, y, w, h, r); g.fill(); }
  /** 數字用窄體、中文用黑體，排成一行；[[文字, 大小, 顏色, 是不是數字]…]，回傳寬度 */
  run(list, x, y, measure) { let at = x; for (const [s, px, color, n, weight] of list) { this.font(px, weight ?? 700, n); if (!measure) this.write(s, at, y, color); at += this.g.measureText(s).width + px * (n ? 0.1 : 0.06); } return at - x; }

  /** dt：這一格的長度；k：畫布比例；left：這一段還剩幾秒 */
  draw(g, dt, k, intro, left = 9) {
    this.g = g; this.now += dt; const { S, R } = this.app, r = this.r; g.save(); g.scale(k, k); g.textBaseline = "alphabetic"; g.shadowColor = "transparent";
    if (S.over) this.over += dt; const u = S.over ? out3(this.over / 0.5) : 0, shade = (y0, y1, ...a) => { const q = g.createLinearGradient(0, y0, 0, y1); a.forEach((v, i) => q.addColorStop(i / (a.length - 1), `rgba(4,8,15,${v})`)); g.fillStyle = q; g.fillRect(0, Math.min(y0, y1), W, Math.abs(y1 - y0)); };
    shade(0, 700, 0.8, 0.34, 0); if (S.ar) shade(BOARD_Y - 150, BOARD_Y - 24, 0, 0.6, 0.97), (g.fillStyle = "rgba(6,13,25,.97)"), g.fillRect(0, BOARD_Y - 24, W, H - BOARD_Y + 24); else shade(1100, H, 0, 0.5, 0.86, 0.95), u && shade(940, H, 0, 0.72 * u, 0.8 * u, 0.8 * u);
    this.font(50, 700, true); this.write("pickle.replay", L, TOP, INK);
    const n = R.rallies.length > 1 ? [["第", 32, MUTE, 0, 600], [String(r.i + 1), 46, INK, 1], ["回合", 32, MUTE, 0, 600]] : [[String(r.shots.length), 46, INK, 1], ["拍來回", 32, MUTE, 0, 600]]; this.run(n, W - L - this.run(n, 0, 0, true), TOP);
    const p = this.part, first = p && !p.k ? 1 - smooth(2.1, 2.5, this.now) : 0, last = p && p.k === p.n - 1 && S.over ? out3((this.over - 1.7) / 0.5) : 0; if (p && last < 1) g.globalAlpha = (1 - first) * (1 - last) * (1 - this.loud), this.run([[`${p.k + 1}`, 38, BALL, 1], [`/${p.n}`, 38, MUTE, 1, 600], [p.name, 34, INK, 0, 600]], L, TOP + 58), (g.globalAlpha = 1);
    if (intro == null) { if (!first && !last) this.hold(); if (S.ar) this.live(dt, last); else if (S.over) this.end(last); else { this.rail(); if (!S.back) this.card(dt), this.note(dt); } if (!first && !last) this.tags(); }
    else { const y = Math.max(TOP + 130, (this.app.rect().inner[1] * W) / this.app.stage.w - 34); g.globalAlpha = Math.min(1, intro / 0.4) * (1 - first); if (S.wipe > 0.22) this.pill("原影片", L, y); if (S.wipe < 0.72) this.pill("3D 重建", W - L, y, true); g.globalAlpha = 1; }
    if (S.back) this.rewind(S.back.u); if (first) this.title(first); if (last) this.finale(this.over - 1.7);
    if (p) this.sweep(p.k ? this.now : 9, p.k < p.n - 1 ? left : 9);
    g.restore();
  }

  /** 精華的片頭 */
  title(a) {
    const g = this.g, { R } = this.app, u = out3(this.now / 0.5), y = 760; g.save(); g.globalAlpha = a * u; const q = g.createLinearGradient(0, y - 420, 0, y + 420); [0, 0.72, 0.72, 0].forEach((v, i) => q.addColorStop([0, 0.3, 0.7, 1][i], `rgba(4,8,15,${v})`)); g.fillStyle = q; g.fillRect(0, y - 420, W, 840); g.translate(-60 * (1 - u), 0);
    g.fillStyle = BALL; g.fillRect(L, y - 146, 14, 226 * out3((this.now - 0.1) / 0.5)); this.font(150, 800); this.write("比賽精華", L + 46, y, INK); this.run([[String(R.rallies.length), 64, INK, 1], ["個回合裡最精彩的", 44, MUTE, 0, 600], [String(this.part.n), 64, BALL, 1], ["段", 44, MUTE, 0, 600]], L + 50, y + 78); g.restore();
  }

  /** 兩段之間的轉場：一道斜斜的黃色掃過去。a：這一段開始多久了；b：還剩多久 */
  sweep(a, b) {
    const T = 0.24, u = b < T ? 0.5 * (1 - b / T) : a < T ? 0.5 + 0.5 * (a / T) : null; if (u == null) return; const g = this.g, w = W * 1.5, x = lerp(-w - 700, W + 300, u);
    for (const [d, n, c] of [[-90, w + 180, "#0b1728"], [0, w, BALL]]) { g.fillStyle = c; g.beginPath(); g.moveTo(x + d + 420, 0); g.lineTo(x + d + 420 + n, 0); g.lineTo(x + d + n, H); g.lineTo(x + d, H); g.fill(); }
  }

  /** 精華的片尾：兩隊各拿下幾個回合 */
  finale(t) {
    const g = this.g, { R } = this.app, u = out3(t / 0.5), won = R.rallies.at(-1).won[1], fast = Math.max(0, ...R.shots.map((s) => s.speed_mph || 0)); g.save(); g.globalAlpha = u; g.fillStyle = "rgba(4,8,15,.82)"; g.fillRect(0, 0, W, H); this.font(50, 700, true); this.write("pickle.replay", L, TOP, INK);
    let y = 640; this.font(46, 600); this.write("拿下的回合", W / 2, y - 60, MUTE, "center");
    for (const [k, d] of [["near", -1], ["far", 1]]) { const x = W / 2 + d * 235, b = out3((t - 0.15) / 0.5); g.globalAlpha = u * b; this.font(380, 700, true); this.write(String(Math.round(won[k] * out3((t - 0.15) / 0.9))), x, y + 300, INK, "center"); g.fillStyle = TINT[k]; g.beginPath(); g.roundRect(x - 120, y + 340, 240 * b, 14, 7); g.fill(); this.font(62, 700); this.write(TEAM[k], x, y + 434, INK, "center"); } g.globalAlpha = u; g.fillStyle = "rgba(238,244,251,.5)"; g.fillRect(W / 2 - 22, y + 160, 44, 10);
    y = 1290; const cells = [[...speed(fast), "最快一球"], [String(Math.max(...R.rallies.map((r) => r.shots.length))), "拍", "最長回合"], [String(R.shots.length), "拍", "整場"]]; cells.forEach(([v, n, name], i) => { const x = L + i * 330, b = out3((t - 0.5 - 0.12 * i) / 0.4); g.globalAlpha = u * b; this.font(112, 700, true); const w = this.write(v, x, y, INK); this.font(36, 600); this.write(n, x + w + 10, y, MUTE); this.font(36, 500); this.write(name, x + 2, y + 54, MUTE); }); g.restore();
  }
  pill(s, x, y, right) { this.font(38, 700); const w = this.g.measureText(s).width + 48; if (right) x -= w; this.box(x, y - 52, w, 74, 10, CARD); this.write(s, x + 24, y, right ? BALL : INK); }

  /** 倒帶的記號 */
  rewind(u) {
    const g = this.g, a = Math.min(1, u / 0.12, (1 - u) / 0.12), x = L, y = TOP + 116; g.globalAlpha = a; this.font(58, 700); this.write("倒帶", x + 108, y, BALL); g.fillStyle = BALL;
    for (const i of [0, 1]) { const q = x + 44 * i + 4; g.beginPath(); g.moveTo(q, y - 21); g.lineTo(q + 40, y - 44); g.lineTo(q + 40, y + 2); g.fill(); } g.globalAlpha = 1;
  }

  /** 這一拍的字卡 */
  card(dt) {
    const { S } = this.app, s = S.shot, g = this.g; if (s !== this.seen) this.seen = s, (this.age = 0); else this.age += dt; if (!s) return;
    const x = L, y = CARD_Y, w = 850, h = 146, pop = 1 + 0.16 * (1 - out3(this.age / 0.22)), c = TINT[s.side], [v, u] = speed(s.speed_mph), sub = [];
    if (s.net_clearance_in != null) sub.push(s.net_cord ? [["擦網而過", 32, MUTE, 0, 500]] : [["過網", 32, MUTE, 0, 500], [small(s.net_clearance_in)[0], 40, INK, 1, 600], [small(s.net_clearance_in)[1], 32, MUTE, 0, 500]]);
    if (s.volley && s.reaction_s != null) sub.push([["反應", 32, MUTE, 0, 500], [s.reaction_s.toFixed(2), 40, INK, 1, 600], ["秒", 32, MUTE, 0, 500]]);
    g.save(); g.beginPath(); g.roundRect(x, y, w, h, 14); g.clip(); g.fillStyle = CARD; g.fillRect(x, y, w, h); g.fillStyle = c; g.fillRect(x, y, 116, h); g.fillStyle = `rgba(255,255,255,${0.75 * (1 - out3(this.age / 0.3))})`; g.fillRect(x, y, 116, h); g.restore();
    this.font(92, 700, true); this.write(String(s.player || "?"), x + 58, y + 106, "#06101c", "center"); this.font(54, 700); const t = this.write(TYPE[s.type] || s.type, x + 148, y + 66, INK); this.font(32, 500); this.write(`第 ${s.n} 拍`, x + 148 + t + 20, y + 64, MUTE);
    let at = x + 148; for (const q of sub) at += this.run(q, at, y + 121) + 30;
    g.save(); g.translate(x + w - 34, y + 98); g.scale(pop, pop); this.font(36, 600); const k = g.measureText(u).width; this.write(u, 0, 0, MUTE, "right"); this.font(112, 700, true); this.write(v, -k - 12, 0, S.hold ? BALL : INK, "right"); g.restore();
  }

  /** 戰術字幕，疊在字卡上面：發球、第三拍掉球還是抽球、丁克打到第幾拍、誰先打破。定格時上面已經有大字，就不重複 */
  note(dt, top = CARD_Y - 110) {
    const { S } = this.app, p = this.part, star = p?.hold && !S.stop && S.t >= p.hold.t && S.t < p.hold.t + 2.4, q = S.hold ? null : star ? { kind: "star", s: p.hold } : S.note, key = q ? `${q.kind}${q.s?.n}${q.count ?? ""}` : "", was = this.noteKey || ""; if (key !== was) this.noteKey = key, (this.noteAge = 0), (this.count = q?.kind === "dinks" && was.startsWith("dinks")), (this.told = star ? { name: p.name, value: p.value, unit: p.unit, side: p.hold.side, player: p.hold.player } : q && words(q, this.r)), !S.ar && this.told && q.kind !== "dinks" && q.s === S.shot && (this.told.value = null); else this.noteAge += dt; // 下面的字卡正寫著這一拍的球速，就不寫兩次
    if (!q) return; const w = this.told, g = this.g, h = 88, y = top, u = this.count ? 1 : out3(this.noteAge / 0.3), pop = this.count ? 1 + 0.5 * (1 - out3(this.noteAge / 0.3)) : 1, c = w.side ? TINT[w.side] : BALL, id = w.player ? 88 : 0;
    const text = [[w.short || w.name, 42, INK, 0, 700], ...(w.what ? [[w.what, 48, BALL, 0, 700]] : [])], a = this.run(text, 0, 0, true), n = w.value ? this.run([[w.value, 62, INK, 1], [w.unit, 32, MUTE, 0, 600]], 0, 0, true) : 0, wide = id + 30 + a + (n ? 14 + n : 0) + 26;
    g.save(); g.globalAlpha = u; g.translate(-40 * (1 - u), 0); this.box(L, y, wide, h, 14, CARD); if (id) g.save(), g.beginPath(), g.roundRect(L, y, wide, h, 14), g.clip(), (g.fillStyle = c), g.fillRect(L, y, id, h), g.restore(), this.font(64, 700, true), this.write(String(w.player), L + id / 2, y + 66, "#06101c", "center"); else (g.fillStyle = c), g.fillRect(L, y + 16, 8, h - 32);
    this.run(text, L + id + 26, y + 60); if (n) { const x = L + id + 26 + a + 14; g.translate(x + n / 2, y + 62); g.scale(pop, pop); this.run([[w.value, 62, INK, 1], [w.unit, 32, MUTE, 0, 600]], -n / 2, 3); } g.restore();
  }

  /** 實際影片下面的即時數據板，和影片上面的戰術字幕。last：精華的片尾蓋過來了多少 */
  live(dt, last) {
    const { S, R } = this.app, r = this.r, n = R.rallies.length > 1 ? R.rallies.slice(0, r.i).reduce((q, v) => q + v.shots.length, 0) : null; this.top ??= Math.max(36, ...R.shots.map((s) => s.speed_mph || 0));
    paint(this, r, S.now ?? S.t, !!S.over, { before: n, top: this.top, x: L, y: BOARD_Y, w: WIDE }); if (!last) this.note(dt, TOP + (this.part ? 84 : 44));
  }

  /** 整回合的進度：每一拍一個點，近端在下、遠端在上 */
  rail() {
    const g = this.g, { S } = this.app, r = this.r, x0 = L + 10, x1 = L + 840, y = RAIL_Y, X = (t) => lerp(x0, x1, clamp((t - r.start_t) / (r.decided_t - r.start_t), 0, 1)), now = X(S.t);
    g.lineCap = "round"; g.lineWidth = 5; g.strokeStyle = "rgba(200,220,245,.22)"; g.beginPath(); g.moveTo(x0, y); g.lineTo(x1, y); g.stroke(); g.strokeStyle = BALL; g.beginPath(); g.moveTo(x0, y); g.lineTo(now, y); g.stroke();
    for (const s of r.shots) { const on = s.t <= S.t + 1e-3, x = X(s.t), d = s.side === "near" ? 1 : -1, big = s === S.shot ? 1 : 0; g.globalAlpha = on ? 1 : 0.38; g.strokeStyle = g.fillStyle = TINT[s.side]; g.lineWidth = 4; g.beginPath(); g.moveTo(x, y + 5 * d); g.lineTo(x, y + 26 * d); g.stroke(); g.beginPath(); g.arc(x, y + 34 * d, 9 + 6 * big, 0, 7); g.fill(); } g.globalAlpha = 1;
    g.fillStyle = BALL; g.beginPath(); g.arc(now, y, 13, 0, 7); g.fill();
  }

  /** 定格時的大數字 */
  hold() {
    const { S, headline } = this.app, h = S.hold; this.loud = 0; if (!h) return void (this.mark = null); if (this.mark !== h.h) this.mark = h.h, (this.say = headline(h.h));
    const q = this.say, now = h.u * h.dur, deep = S.ar && !h.flat, t = Math.max(0, now - (deep && !h.inn ? 0.7 : 0)), a = out3(t / 0.35) * (deep && !h.out ? 1 - smooth(h.dur - 1.35, h.dur - 0.95, now) : 1 - smooth(h.flat ? 0.86 : 0.93, 1, h.u)), g = this.g; if (!q) return; this.loud = a; const d = g.createRadialGradient(220, TOP + 260, 0, 220, TOP + 260, 720); d.addColorStop(0, `rgba(4,8,15,${0.66 * a})`); d.addColorStop(0.5, `rgba(4,8,15,${0.42 * a})`); d.addColorStop(1, "rgba(4,8,15,0)"); g.fillStyle = d; g.fillRect(0, 0, 940, TOP + 980); g.save(); g.globalAlpha = a; g.translate(-50 * (1 - out3(t / 0.4)), 0);
    this.font(58, 700); this.write(q.label, L, TOP + 116, BALL); let y = TOP + (q.value != null ? 326 : 188);
    if (q.value != null) { const v = q.value * (0.55 + 0.45 * out3(t / 0.6)), s = v.toFixed(q.digits || 0); this.font(250, 700, true); const w = this.write(s, L - 6, y, INK); this.font(62, 700); const x = L + w + 16, z = this.write(q.unit, x, y, INK); if (q.pm && t > 0.6) { this.font(44, 600, true); this.write(q.pm, x + z + 16, y, MUTE); } y += 62; }
    if (q.sub) { this.font(38, 500); this.write(q.sub, L, y, "#d5e0ec"); } g.restore();
  }

  /** 量測標籤 */
  tags() {
    const g = this.g, { S, stage } = this.app, k = W / stage.w, used = [], lo = TOP + 450, hi = (S.ar ? BOARD_Y : CARD_Y) - 34;
    for (const c of S.marks || []) {
      if (c.big || c.same || c.w < 0.02) continue;
      if (c.hit) { // 疊圖：從擊球點冒出來的球速
        this.font(66, 700, true); const n = g.measureText(c.v).width; this.font(28, 700); const w = n + g.measureText(c.u).width + 50, h = 76, pop = 1 + 0.5 * Math.exp(-c.age * 14), x = clamp(c.x * k + (c.side < 0 ? -34 - w : 34), 24, W - w - 24), y = clamp(c.y * k - h / 2 - 16 - 30 * (1 - Math.exp(-c.age * 5)), TOP + 60, hi - h);
        g.save(); g.globalAlpha = c.w; g.translate(x + w / 2, y + h / 2); g.scale(pop, pop); g.translate(-x - w / 2, -y - h / 2); this.box(x, y, w, h, 14, "rgba(5,13,25,.74)"); this.font(66, 700, true); this.write(c.v, x + 20, y + 60, c.tint); this.font(28, 700); this.write(c.u, x + 28 + n, y + 58, MUTE); g.restore(); used.push([x, y, w, h]); continue;
      } const X = c.x * k, Y = c.y * k, rows = c.html.split("<br>").map((s) => [...s.matchAll(/<span class="n">([^<]*)<\/span>|<i>([^<]*)<\/i>|([^<]+)/g)].map(([, n, i, t]) => (n != null ? [n, 54, "#fff", 1] : i != null ? [i, 32, MUTE, 0, 500] : [t, 36, "#dbe7f4", 0, 500])));
      const w = Math.max(...rows.map((q) => this.run(q, 0, 0, true))) + 44, h = rows.length * 60 + 20, left = c.side < 0, x = clamp(X + (left ? -80 - w : 80), 30, W - w - 30), want = clamp(Y + (c.dy || 0) * k * 0.8 - h / 2, lo, hi - h);
      const near = used.filter((q) => x < q[0] + q[2] + 14 && x + w + 14 > q[0]), y = [want, ...near.flatMap((q) => [q[1] - h - 14, q[1] + q[3] + 14])].filter((v) => v >= lo && v <= hi - h && near.every((q) => v >= q[1] + q[3] + 12 || v + h + 12 <= q[1])).sort((a, b) => Math.abs(a - want) - Math.abs(b - want))[0] ?? want; used.push([x, y, w, h]);
      g.globalAlpha = c.w; g.strokeStyle = "rgba(255,255,255,.7)"; g.lineWidth = 3; g.beginPath(); g.moveTo(X, Y); g.lineTo(X < x ? x : X > x + w ? x + w : X, y + h / 2); g.stroke(); this.box(x, y, w, h, 12, "rgba(5,13,25,.88)"); rows.forEach((q, i) => this.run(q, x + 22, y + 56 + 60 * i));
    } g.globalAlpha = 1;
  }

  /** 結束字卡。gone：精華的最後一段，字卡要讓給片尾 */
  end(gone = 0) {
    if (gone >= 1) return; const g = this.g, r = this.r, t = tactics(r), w = words({ kind: "end", e: t.end }, r), a = this.over, c = r.winner ? TINT[r.winner] : MUTE, y = 1250; g.save(); g.globalAlpha = out3(a / 0.4); g.translate(0, 40 * (1 - out3(a / 0.5)));
    g.fillStyle = c; g.fillRect(L, y - 88, 12, 196); this.font(104, 700); this.write(w.name, L + 44, y, INK); this.font(42, 600);
    const who = w.player && w.what ? `，球員 ${w.player} ${w.what}` : ""; if (r.winner) { const x = this.write(`${TEAM[r.winner]}拿下`, L + 46, y + 78, c); this.write(who, L + 46 + x, y + 78, MUTE); }
    const fast = Math.max(0, ...r.shots.map((q) => q.speed_mph || 0)), clear = r.shots.filter((q) => q.net_clearance_in != null && q.net_clearance_in >= 0).map((q) => q.net_clearance_in), cells = [[String(r.shots.length), "拍", "來回"], ...(t.dinks ? [[String(t.dinks), "拍", "丁克"]] : []), [...speed(fast), "最快一球"], ...(!t.dinks && clear.length ? [[...small(Math.min(...clear)), "最低過網"]] : [])];
    cells.forEach(([v, u, name], i) => { const x = L + i * 300, b = out3((a - 0.25 - 0.12 * i) / 0.4); g.globalAlpha = b; this.font(112, 700, true); const z = this.write(v, x, y + 236, INK); this.font(36, 600); this.write(u, x + z + 10, y + 236, MUTE); this.font(34, 500); this.write(name, x + 2, y + 284, MUTE); }); g.restore();
  }
}

/**
 * 算出整支影片。app：main.js 給的操作介面；o：{clips（要哪幾段，見 app.begin；單一回合就是 [{r}]）, over（實際影片，球路和數據疊在上面）, stop（精彩球要不要定格；不定格就一路照播）, deep（定格時打開成 3D）, intro（3D 回放時先放一段原影片）, sound, track(r) → 原影片的音軌（見 track.js）, format, canvas, step(進度 0–1, 還要幾秒), halt() → 要不要取消}
 * → {blob, seconds, width, height, sound（own＝原聲、made＝合成、null）}；取消時回傳 null
 */
export async function film(app, o) {
  const { S, stage, ui } = app, f = o.format, c = o.canvas, g = c.getContext("2d", { alpha: false }), k = f.width / W, fps = o.fps || FPS, dt = 1 / fps, vid = ui.vid, samples = [], events = [], heard = [], n = o.clips.length;
  let config = null, color = null, broken = null, enc = null, lost = 0; c.width = f.width; c.height = f.height; app.enter(f); app.deep = !!o.deep; app.stop = !o.over || !!o.stop;
  try {
    const real = (o.over || o.intro) && (await app.probe(o.clips[0].r)), ar = real && o.over, how = (j) => (ar ? (app.can(o.clips[j].r) ? "ar" : null) : real && !j ? "intro" : null), total = o.clips.reduce((q, c, j) => q + app.begin(c, dt, how(j), []), 0), blur = document.createElement("canvas"), t0 = performance.now(); let i = 0; blur.width = 27; blur.height = 48;
    enc = new VideoEncoder({ error: (e) => { broken = e; }, output: (q, m) => {
      const d = new Uint8Array(q.byteLength), s = m?.decoderConfig?.description; q.copyTo(d); samples.push({ data: d, key: q.type === "key", time: q.timestamp / 1e6 });
      if (s) config = s instanceof ArrayBuffer ? new Uint8Array(s.slice(0)) : new Uint8Array(s.buffer.slice(s.byteOffset, s.byteOffset + s.byteLength)), (color = m.decoderConfig.colorSpace);
    } });
    enc.configure({ codec: f.codec, width: f.width, height: f.height, bitrate: f.bitrate, framerate: fps, avc: { format: "avc" } });
    for (const [j, part] of o.clips.entries()) { // 一段一段做，時間接在一起
    const live = how(j) === "ar"; if (live && j) await app.probe(part.r); const from = i, all = i + app.begin(part, dt, how(j), events), paint = new Painter(app, part.r, n > 1 ? { ...part, k: j, n } : null), map = [];
    for (let done = false; !done && i < all + 30; i++) {
      if (o.halt()) return null;
      if (live) { // 疊圖：時間先走，等原影片跳到那一格，再把 3D 畫的東西疊上去
        done = app.move(dt, i * dt); if (S.ar.hole < 1 && lost < 9) lost = (await app.sync()) ? 0 : lost + 1; app.draw(dt); layer(app, g, f);
      } else if (done = app.tick(dt, i * dt), S.video) { // 開場：原影片在底下，3D 從右邊蓋過來
        if (lost < 3) lost = (await app.sync()) ? 0 : lost + 1; const q = app.rect(), [x0, y0, w0, h0] = q.inner, r = Math.max(stage.w / w0, stage.h / h0) * 1.05; g.fillStyle = "#04080f"; g.fillRect(0, 0, f.width, f.height);
        if (vid.readyState > 1) { // 上下空的地方用放大模糊的同一格墊著
          const b = blur.getContext("2d"), n = 27 / stage.w, X = (v) => (stage.w / 2 + (v - x0 - w0 / 2) * r) * n, Y = (v) => (stage.h / 2 + (v - y0 - h0 / 2) * r) * n; b.drawImage(vid, X(q.x), Y(q.y), q.w * r * n, q.h * r * n);
          g.globalAlpha = 0.45; g.drawImage(blur, 0, 0, f.width, f.height); g.globalAlpha = 1; picture(app, g, f);
        }
        app.tick(0, i * dt); const x = Math.round(((S.wipe - 0.02) / 0.96) * f.width * 1.05 - 0.025 * f.width), s = g.createLinearGradient(x - 46 * k, 0, x + 46 * k, 0); if (x < f.width) g.drawImage(ui.gl, Math.max(0, x), 0, f.width - Math.max(0, x), f.height, Math.max(0, x), 0, f.width - Math.max(0, x), f.height); // 等過影片，3D 要重畫才拿得到
        s.addColorStop(0, "rgba(232,255,60,0)"); s.addColorStop(0.5, "rgba(232,255,60,.6)"); s.addColorStop(1, "rgba(232,255,60,0)"); g.fillStyle = s; g.fillRect(x - 46 * k, 0, 92 * k, f.height); g.fillStyle = BALL; g.fillRect(x - 3 * k, 0, 6 * k, f.height);
      } else g.drawImage(ui.gl, 0, 0, f.width, f.height);
      map.push(app.time()); paint.draw(g, dt, k, S.intro, (all - 1 - i) * dt); const fade = j < n - 1 ? 1 : clamp(((all - i) * dt) / 0.35, 0, 1); if (fade < 1) g.fillStyle = `rgba(4,8,15,${1 - fade})`, g.fillRect(0, 0, f.width, f.height);
      const frame = new VideoFrame(c, { timestamp: Math.round((i * 1e6) / fps), duration: Math.round(1e6 / fps) }); enc.encode(frame, { keyFrame: i % (2 * fps) === 0 }); frame.close();
      while (enc.encodeQueueSize > 3 && !broken) await once(enc, "dequeue", 50); if (broken) throw broken; o.step(Math.min(1, (i + 1) / total), ((performance.now() - t0) / (i + 1) / 1000) * Math.max(0, total - i)); await breathe();
    }
    heard.push({ r: part.r, map, hits: app.hits(part.r), start: from * dt }); }
    await enc.flush(); if (broken) throw broken; const own = []; if (o.sound) for (const { r, map, hits, start } of heard) try { const track = await o.track(r), q = track && (await clip(track, Math.max(0, Math.min(...map) - 0.2), Math.max(...map) + 0.2)); if (q) own.push({ ...q, map, dt, hits, start }); } catch (e) { console.warn(e); } // 讀不到原聲就用合成的
    const audio = o.sound ? await render(events, i / fps, own).catch((e) => (console.warn(e), null)) : null;
    return { blob: mp4({ video: { width: f.width, height: f.height, fps, config, color, samples }, audio }), seconds: i / fps, width: f.width, height: f.height, sound: audio ? (own.length ? "own" : "made") : null };
  } finally { if (enc && enc.state !== "closed") enc.close(); app.leave(); }
}

/** 疊圖的一格：原影片在底下，3D 畫的東西在上面 */
function layer(app, g, f) { const { S, ui } = app; g.fillStyle = "#04080f"; g.fillRect(0, 0, f.width, f.height); if (S.ar.hole < 1 && ui.vid.readyState > 1) picture(app, g, f); g.drawImage(ui.gl, 0, 0, f.width, f.height); }
let warp = null;
/** 把原影片的這一格畫在該在的位置（相機會動就先搬正） */
function picture({ stage, ui, rect, steady }, g, f) {
  const q = rect(), z = f.width / stage.w, [x, y, w, h] = q.inner, at = steady(), c = at && (warp ??= new Warp()).draw(ui.vid, f.width, f.height, at.at.map((p) => p.map((v) => v * z))); if (c) return void g.drawImage(c, 0, 0);
  g.save(); g.beginPath(); g.rect(x * z, y * z, w * z, h * z); g.clip(); g.drawImage(ui.vid, q.x * z, q.y * z, q.w * z, q.h * z); g.restore();
}

/** 一張靜止畫面（開始之前先給人看成品的樣子）：停在第一個定格；o：{over, stop, deep, intro}，意思和 film 一樣。回傳整支影片大約幾秒 */
export async function still(app, clips, f, canvas, { over, stop, deep, intro }) {
  const { r } = clips[0], many = clips.length > 1;
  const g = canvas.getContext("2d", { alpha: false }), dt = 1 / 15; canvas.width = f.width; canvas.height = f.height; app.enter(f); app.deep = !!deep; app.stop = !over || !!stop;
  try {
    const S = app.S, real = (over || intro) && (await app.probe(r)), ar = real && over, lead = real && !over ? app.begin(clips[0], dt, "intro", []) : 0, rest = clips.slice(1).reduce((q, c) => q + app.begin(c, dt, ar && app.can(c.r) ? "ar" : null, []), 0), n = app.begin(clips[0], dt, ar ? "ar" : null, []), paint = new Painter(app, r, many ? { ...clips[0], k: 0, n: clips.length } : null), any = app.holds(r);
    for (let i = 0; i < n; i++) {
      if (many ? i * dt > 1.2 : S.hold ? (ar && deep ? S.hold.u * S.hold.dur > 0.36 : S.hold.u > 0.4) : !any && i > n * 0.45) { if (ar) app.move(0, i * dt), await app.sync(4000), app.draw(dt), layer(app, g, f); else app.tick(dt, i * dt), g.drawImage(app.ui.gl, 0, 0, f.width, f.height); paint.seen = S.shot; paint.now = many ? 1.2 : 0; paint.draw(g, dt, f.width / W, null); break; }
      app.skip(dt);
    }
    return ((lead || n) + rest) * dt;
  }
  finally { app.leave(); }
}
