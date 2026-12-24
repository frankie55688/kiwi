// 即時數據板：影片裡打一拍，這裡就跳一次，每個數字都只算到畫面上的這一刻。
// 上排：這一球、球數、丁克、最快。中排：發球、第三拍、誰打破丁克、結果，打到了才填上。下排：每一拍的球速。
import { clamp, lerp, smooth } from "./replay.js";
import { TEAM, TYPE, dist, small, speed, unit } from "./labels.js";
import { live, tactics } from "../../pickleball_analyzer/web/tactics.js";

const NICK = { return: "接發", lob: "高吊", groundstroke: "落地" };
/** 球種的兩字寫法，窄的地方用 */
export const nick = (k) => NICK[k] || TYPE[k] || k;
const THIRD = { drop: "掉球", drive: "抽球", lob: "高吊" }, tint = (side) => `var(--${side})`;

/** 這一拍最值得說的一件事：[說明, 數字, 單位] */
export function fact(s) {
  if (s.net_cord) return ["擦網而過"];
  if (s.net_clearance_in != null && s.net_clearance_in >= 0) return ["過網", ...small(s.net_clearance_in)];
  return s.contact ? ["擊球高", ...dist(s.contact[2])] : [""];
}

/** 中排的四格：{k, side, id, top（小字）, main（大字）, mph, on（已經發生了）, busy（正在進行）, win（結果）} */
export function steps(r, q) {
  const x = tactics(r), lost = r.partial ? "沒拍到" : null, none = (k, top, main, busy = false) => ({ k, top, main: main ?? "–", on: false, busy }), who = (e) => ({ side: e.side, id: e.player || "?", shot: e.shot, on: true }), e = q.end;
  return [
    q.serve ? { k: "serve", top: "發球", mph: q.serve.speed_mph, ...who(q.serve) } : none("serve", "發球", lost),
    q.third ? { k: "third", top: "第三拍", main: THIRD[q.third.kind], mph: q.third.speed_mph, ...who(q.third) } : none("third", "第三拍", lost ?? (q.over ? "沒打到" : null)),
    q.broke ? { k: "broke", top: q.breaks > 1 ? `打破 ${q.breaks} 次` : "打破丁克", main: nick(q.broke.type), mph: q.broke.speed_mph, ...who(q.broke) } : q.run ? none("broke", "打破丁克", "對打中", true) : none("broke", "打破丁克", q.over ? (x.exchanges.length ? "沒人打破" : "沒對打") : null),
    e ? { k: "end", top: r.winner ? `${TEAM[r.winner]}拿下` : "結果", main: `${e.player || "?"} 號${e.kind === "winner" ? "致勝" : "失誤"}`, side: r.winner || e.side, shot: e.shot, on: true, win: true } : none("end", "結果", q.over ? "沒拍到" : q.n ? "進行中" : null),
  ];
}

/** 閃一下的濃度和數字彈一下的大小，跟著影片的時間走，所以慢動作、暫停、倒退都對得上 */
export const flash = (age, hold = 0.15, fade = 0.2) => (age < 0 ? 0 : 1 - smooth(hold, hold + fade, age));
export const pop = (age, k = 0.24) => 1 + k * (1 - clamp(age / 0.24, 0, 1)) ** 3;

export class Board {
  constructor(ui, el, reduced) {
    this.ui = ui; this.R = ui.R; this.el = el; this.calm = reduced; const tile = (k, n) => `<div class="tile" data-k="${k}"><p>${n}</p><b class="n"></b><small></small></div>`;
    el.innerHTML = `<div class="tiles"><div class="tile me" data-k="me"><p></p><b class="n"></b><small></small></div>${tile("n", "球數")}${tile("d", "丁克")}${tile("f", "最快<small></small>")}</div><i class="dash"></i><div class="steps">${["serve", "third", "broke", "end"].map((k) => `<button class="step" data-k="${k}" disabled></button>`).join("")}</div><div class="bars" role="group" aria-label="每一拍的球速"></div>`;
    this.tile = Object.fromEntries([...el.querySelectorAll(".tile")].map((e) => [e.dataset.k, { e, p: e.children[0], b: e.children[1], s: e.children[2], f: 0, z: 1 }])); this.step = [...el.querySelectorAll(".step")]; this.dash = el.querySelector(".dash"); this.bars = el.querySelector(".bars");
    let n = 0; this.before = this.R.rallies.map((r) => { const v = n; n += r.shots.length; return v; }); this.top = Math.max(36, ...this.R.shots.map((s) => s.speed_mph || 0));
  }

  /** 換回合：排好每一拍的位置，打到了才長出來 */
  rally(r) {
    const { R } = this, blank = Math.max(0, 24 - r.shots.length), base = R.shots.indexOf(r.shots[0]);
    this.bars.innerHTML = r.shots.map((s, i) => { const [v, u] = speed(s.speed_mph); return `<button class="col no" data-shot="${base + i}" style="--c:${tint(s.side)};--h:${Math.round(6 + (94 * (s.speed_mph || 0)) / this.top)}%" aria-label="第 ${s.n} 拍，${s.player || "?"} 號${TYPE[s.type] || s.type}，${v} ${u}" disabled><b class="n">${v}</b><i><u></u></i><span>${nick(s.type)}</span><em class="n">${s.n}</em></button>`; }).join("") + '<span class="col no" aria-hidden="true"><b></b><i></i><span></span><em></em></span>'.repeat(blank);
    this.cols = [...this.bars.children].slice(0, r.shots.length); this.key = null; this.n = -9; this.bars.scrollLeft = 0;
  }

  /** 每一格。t：畫面上這一格的比賽時間；over：已經分出勝負 */
  update(t, r, over) {
    if (this.el.offsetParent === null) return; const q = live(r, t, over), key = `${r.i}|${q.n}|${over}|${unit.metric}`, { me, n, d, f } = this.tile; if (key !== this.key) this.write(q, r, key);
    if (this.R.rallies.length === 1) { const s = `${Math.max(0, t - r.start_t).toFixed(1)} 秒`; if (s !== this.sec) this.sec = n.s.textContent = s; }
    if (this.calm) return; const on = flash(q.age), z = pop(q.age), dink = q.s?.type === "dink";
    this.lit(me, 0.55 * flash(q.age, 0.02, 0.26), z); this.lit(n, on, z); this.lit(d, dink ? on : 0, dink ? z : 1); this.lit(f, q.record ? flash(q.age, 0.55, 0.5) : 0, q.record ? z : 1);
    const x = q.age < 0.9 ? 1 - (1 - clamp(q.age / 0.3, 0, 1)) ** 3 : 0, o = x ? 1 - smooth(0.4, 0.85, q.age) : 0, line = `scaleX(${x.toFixed(3)})`; if (line !== this.line || o !== this.o) (this.line = this.dash.style.transform = line), (this.dash.style.opacity = this.o = o);
  }
  lit(k, f, z) { if (k.f !== f) (k.f = f), k.e.style.setProperty("--f", f.toFixed(3)), k.e.classList.toggle("hot", f > 0.45); if (k.z !== z) (k.z = z), (k.b.style.transform = z === 1 ? "" : `scale(${z.toFixed(3)})`); }

  /** 多打了一拍，或分出勝負了：把數字換掉 */
  write(q, r, key) {
    const { me, n, d, f } = this.tile, s = q.s, V = (mph) => { const [v, u] = speed(mph); return `${v}<small>${u}</small>`; }, [name, v, u] = s ? fact(s) : ["準備發球"], many = this.R.rallies.length > 1, step = q.n - this.n; this.key = key; this.n = q.n; this.el.style.setProperty("--c", s ? tint(s.side) : "var(--raise)");
    me.e.classList.toggle("off", !s); me.p.innerHTML = s ? `<span class="bd">${s.player || "?"}</span><strong>${TYPE[s.type] || s.type}</strong>` : "這一球"; me.b.innerHTML = s ? V(s.speed_mph) : "–"; me.s.innerHTML = s ? `${name}${v != null ? ` <span class="n">${v}</span> ${u}` : ""}` : r.partial ? "來回進行中" : name;
    n.b.textContent = q.n; if (many) n.s.textContent = `整場 ${this.before[r.i] + q.n}`; d.b.textContent = q.dinks; d.s.innerHTML = q.run ? `對打 <span class="n">${q.run}</span> 拍` : q.best ? `最長 <span class="n">${q.best}</span> 拍` : "拍"; d.e.classList.toggle("run", q.run > 0);
    f.p.lastElementChild.textContent = speed(0)[1]; f.b.textContent = q.top ? speed(q.top.speed_mph)[0] : "–"; f.s.textContent = !q.top ? "" : q.record && step === 1 ? "新紀錄" : `${q.top.player || "?"} 號${nick(q.top.type)}`;
    steps(r, q).forEach((x, i) => this.fill(this.step[i], x, r, step)); this.grow(q, r, step);
  }

  fill(e, x, r, step) {
    const html = x.win ? `<span class="wd"><small>${x.top}</small><strong>${x.main}</strong></span>` : `${x.on ? `<span class="bd" style="--c:${tint(x.side)}">${x.id}</span>` : ""}<span class="wd"><small>${x.top}</small><strong>${[x.main, x.mph != null && `<span class="n">${speed(x.mph)[0]}</span>`].filter(Boolean).join(" ")}</strong></span>`; if (e.html === html && e.on === x.on) return;
    const fresh = x.on && step === 1; e.on = x.on; e.innerHTML = e.html = html; e.disabled = !x.on; e.classList.toggle("busy", !!x.busy); e.classList.toggle("win", !!x.win); e.style.setProperty("--c", x.win ? tint(x.side) : ""); if (x.on) e.dataset.spot = `${r.i},${x.shot}`; else delete e.dataset.spot;
    e.classList.remove("in"); if ((fresh || (x.win && !step)) && !this.calm) void e.offsetWidth, e.classList.add("in");
  }

  /** 長條：打到第幾拍就長到第幾拍；丁克對打的那一段底下襯一條 */
  grow(q, r, step) {
    const zones = tactics(r).exchanges.filter((x) => q.n > x.from); this.cols.forEach((e, i) => {
      const k = i + 1, on = k <= q.n, z = on && zones.find((x) => k >= x.from && k <= x.to), end = z && k === Math.min(z.to, q.n); e.className = `col${on ? "" : " no"}${z ? " dk" : ""}${z && k === z.from ? " a" : ""}${end ? " z" : ""}${q.broke && r.shots[i].n === q.broke.shot ? " br" : ""}`; e.disabled = !on; if (on && k === q.n) e.setAttribute("aria-current", "true"); else e.removeAttribute("aria-current");
    });
    const w = this.cols[0]?.offsetWidth || 40, W = this.bars.clientWidth, left = Math.max(0, (q.n + 1) * w - W + 12); if (Math.abs(this.bars.scrollLeft - left) > 1) this.bars.scrollTo({ left, behavior: step === 1 && !this.calm ? "smooth" : "instant" });
  }
}

const RAISE = "#13243d", INK = "#eef4fb", MUTE = "#9db0c6", DARK = "#06101c", BALL = "#e8ff3c", TINT = { near: "#ff7a66", far: "#35d3c2" }, out3 = (u) => 1 - (1 - clamp(u, 0, 1)) ** 3;
/** 同一塊板畫進直式短影片。P：Painter（寫字、畫色塊的工具）；before：前面幾個回合一共打了幾拍（只有一個回合就是 null）；top：長條的滿格是多快；x、y：左上角；w：寬。高 532 */
export function paint(P, r, t, over, { before, top, x, y, w }) {
  const g = P.g, q = live(r, t, over), s = q.s, G = 12, T = 200, main = Math.round(w * 0.36), each = (w - main - 3 * G) / 3, on = flash(q.age), dink = s?.type === "dink", put = (list, a, b) => P.run(list, a, b);
  const tile = (a, wide, color, light, glow, ring) => { P.box(a, y, wide, T, 20, color); if (light > 0.004) g.globalAlpha = light, P.box(a, y, wide, T, 20, glow), (g.globalAlpha = 1); if (ring) g.strokeStyle = BALL, (g.lineWidth = 4), g.beginPath(), g.roundRect(a + 2, y + 2, wide - 4, T - 4, 18), g.stroke(); };
  const big = (text, a, color, k, u) => { g.save(); g.translate(a, y + 140); g.scale(k, k); P.font(100, 700, true); const n = P.write(text, 0, 0, color); if (u) P.font(32, 600, true), P.write(u, n + 8, 0, color); g.restore(); }, note = (list, a, color) => put(list.map(([v, n]) => [v, n ? 34 : 28, color, n, n ? 700 : 500]), a, y + 182);
  const [v, u] = speed(s?.speed_mph), k = pop(q.age), c = s ? TINT[s.side] : RAISE, f = s ? fact(s) : ["準備發球"]; tile(x, main, c, s ? 0.55 * flash(q.age, 0.02, 0.26) : 0, "#fff");
  if (s) { P.box(x + 20, y + 15, 42, 42, 10, DARK); P.font(36, 700, true); P.write(String(s.player || "?"), x + 41, y + 49, "#fff", "center"); P.font(36, 700); P.write(TYPE[s.type] || s.type, x + 74, y + 49, DARK); big(v, x + 20, DARK, k, u); note(f.length > 1 ? [[f[0], 0], [` ${f[1]} `, 1], [f[2], 0]] : [[f[0], 0]], x + 20, "#0d2230"); } else P.font(32, 600), P.write("這一球", x + 20, y + 48, MUTE), big("–", x + 20, INK, 1), note([[r.partial ? "來回進行中" : f[0], 0]], x + 20, MUTE);
  const cells = [["球數", null, q.n, on, k, [[before == null ? `${Math.max(0, t - r.start_t).toFixed(1)}` : "整場", before == null], [before == null ? " 秒" : ` ${before + q.n}`, before != null]]], ["丁克", null, q.dinks, dink ? on : 0, dink ? k : 1, q.run ? [["對打", 0], [` ${q.run} `, 1], ["拍", 0]] : q.best ? [["最長", 0], [` ${q.best} `, 1], ["拍", 0]] : [["拍", 0]], q.run], ["最快", speed(0)[1], q.top ? speed(q.top.speed_mph)[0] : "–", q.record ? flash(q.age, 0.55, 0.5) : 0, q.record ? k : 1, !q.top ? [] : q.record && q.age < 1.2 ? [["新紀錄", 0]] : [[String(q.top.player || "?"), 1], [` 號${nick(q.top.type)}`, 0]]]];
  cells.forEach(([name, unit_, value, light, z, sub, ring], i) => { const a = x + main + G + i * (each + G), hot = light > 0.45, ink = hot ? "#141b00" : INK; tile(a, each, RAISE, light, BALL, ring); put([[name, 32, hot ? ink : "#b8c8da", 0, 600], ...(unit_ ? [[` ${unit_}`, 27, hot ? ink : MUTE, 1, 600]] : [])], a + 18, y + 48); big(String(value), a + 18, ink, z); note(sub, a + 18, hot ? ink : ring ? BALL : MUTE); });
  const run = q.age < 0.9 ? out3(q.age / 0.3) : 0; if (run) g.globalAlpha = 1 - smooth(0.4, 0.85, q.age), (g.fillStyle = c), g.fillRect(x, y + T + 6, w * run, 5), (g.globalAlpha = 1); // 打出去的那一下
  const Y = y + T + 18, cell = (w - 3 * G) / 4; steps(r, q).forEach((e, i) => { // 發球、第三拍、打破丁克、結果
    const a = x + i * (cell + G), at = e.on && (e.win ? r.decided_t : r.shots[e.shot - 1].t), age = e.on ? t - at : 9, z = e.on && age < 0.42 ? 1 + 0.09 * Math.sin(Math.PI * clamp(age / 0.42, 0, 1)) : 1; g.save(); g.translate(a + cell / 2, Y + 50); g.scale(z, z); g.translate(-a - cell / 2, -Y - 50); if (e.on) P.box(a, Y, cell, 100, 18, e.win ? TINT[e.side] : RAISE); else g.strokeStyle = "rgba(160,200,255,.2)", (g.lineWidth = 2), g.beginPath(), g.roundRect(a + 1, Y + 1, cell - 2, 98, 17), g.stroke();
    if (z > 1) g.strokeStyle = BALL, (g.lineWidth = 4), g.beginPath(), g.roundRect(a + 2, Y + 2, cell - 4, 96, 16), g.stroke(); const b = e.on && !e.win ? a + 72 : a + 18; if (e.on && !e.win) P.box(a + 15, Y + 27, 46, 46, 11, TINT[e.side]), P.font(38, 700, true), P.write(String(e.id), a + 38, Y + 64, DARK, "center");
    P.font(26, 500); P.write(e.top, b, Y + 39, e.win ? "#0d2230" : MUTE); put([...(e.main ? [[e.main, 33, e.win ? DARK : e.on ? INK : e.busy ? BALL : "#7288a2", 0, 700]] : []), ...(e.mph != null ? [[`${e.main ? " " : ""}${speed(e.mph)[0]}`, 42, INK, 1, 700]] : [])], b, Y + 80); g.restore();
  });
  const Z = Y + 118, W = 88, n = q.n, off = (m) => Math.max(0, (m + 1) * W - w), move = lerp(off(n - 1), off(n), n ? out3(q.age / 0.26) : 1), X = (i) => x + i * W - move; g.save(); g.beginPath(); g.rect(x - 6, Z - 10, w + 12, 220); g.clip(); // 每一拍的長條，往左推進
  for (const e of tactics(r).exchanges) if (n > e.from) { const a = X(e.from - 1) + 5, b = X(Math.min(e.to, n)) - 5; g.fillStyle = "rgba(232,255,60,.1)"; g.beginPath(); g.roundRect(a, Z + 38, b - a, 114, 14); g.fill(); g.fillStyle = "rgba(232,255,60,.65)"; g.fillRect(a + 10, Z + 38, b - a - 20, 4); }
  for (let i = Math.max(0, Math.floor(move / W) - 1); i < Math.ceil((move + w) / W); i++) {
    const a = X(i) + W / 2, e = i < n ? r.shots[i] : null, now = i === n - 1; P.box(a - 22, Z + 46, 44, 70, 9, "rgba(160,200,255,.09)"); if (!e) continue; const h = Math.max(6, (70 * (0.06 + (0.94 * (e.speed_mph || 0)) / top)) * (now ? out3(q.age / 0.2) : 1)); g.fillStyle = TINT[e.side]; g.beginPath(); g.roundRect(a - 22, Z + 116 - h, 44, h, [Math.min(8, h), Math.min(8, h), 5, 5]); g.fill();
    P.font(now ? 42 : 34, now ? 700 : 600, true); P.write(speed(e.speed_mph)[0], a, Z + 32, now ? "#fff" : "#c3d1e0", "center"); const broke = q.broke && e.n === q.broke.shot; P.font(26, broke ? 700 : 500); P.write(nick(e.type), a, Z + 145, broke ? BALL : now ? INK : MUTE, "center"); P.font(28, 600, true); if (now) P.box(a - 24, Z + 156, 48, 34, 12, "#e6eef8"); P.write(String(e.n), a, Z + 183, now ? "#0a1626" : MUTE, "center");
  } g.restore();
}
