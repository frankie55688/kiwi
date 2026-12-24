// 「戰術」分頁：這一回合真正打過的球路（跟著影片動）、照時間排的戰術紀錄、每個人的統計。
import { clamp } from "./replay.js";
import { TEAM, TYPE, dist, ending, small, speed } from "./labels.js";
import { story, tactics, tally } from "../../pickleball_analyzer/web/tactics.js";

export const THIRD = { drop: "掉球", drive: "抽球", lob: "高吊球" };
/** 失誤是被逼出來的，還是自己打壞的 */
export const fault = (forced) => (forced == null ? "失誤" : forced ? "受迫失誤" : "非受迫失誤");

/** 戰術紀錄的一筆 → {name, short（影片上的字幕用）, note, value, unit, side, player} */
export function words({ kind, e, s, x, count }, r) {
  const who = { side: e?.side, player: e?.player }, V = (mph) => (mph == null ? {} : (([value, unit]) => ({ value, unit }))(speed(mph))), won = (v) => (v == null ? "" : v ? "拿下這一回合" : "沒有拿下"), join = (...a) => a.filter(Boolean).join("，");
  if (kind === "serve") return { ...who, name: "發球", ...V(e.speed_mph), note: e.depth_ft != null ? `落點離底線 ${dist(e.depth_ft).join(" ")}` : "" };
  if (kind === "third") return { ...who, name: `第三拍${THIRD[e.kind]}`, short: "第三拍", what: THIRD[e.kind], ...V(e.speed_mph), note: join(e.net_clearance_in != null && e.net_clearance_in >= 0 ? `過網 ${small(e.net_clearance_in).join(" ")}` : "", won(e.won)) };
  if (kind === "dinks") return { name: "丁克對打", value: String(count ?? x.count), unit: "拍", note: `第 ${x.from}–${x.to} 拍${x.broken_by ? "" : "，沒有人打破"}` };
  if (kind === "broke") return { ...who, name: "先打破丁克", what: TYPE[e.type] || e.type, ...V(e.speed_mph), note: join(`第 ${e.shot} 拍${TYPE[e.type] || e.type}`, won(e.won)) };
  if (!e) return { name: r.reason && r.reason !== "unknown" ? ending(r.reason, r) : "沒拍到結果", value: String(r.shots.length), unit: "拍", note: "" };
  const how = `${TYPE[e.type] || e.type}${e.kind === "winner" ? (e.how === "ace" ? "直接得分" : "") : ending(e.how, r)}`; return { ...who, name: e.kind === "winner" ? "致勝球" : fault(e.forced), what: how, ...(e.kind === "winner" ? V(r.shots[e.shot - 1].speed_mph) : {}), note: join(`第 ${e.shot} 拍${how}`, r.winner ? `${TEAM[r.winner]}拿下` : "") };
}

const X = (x) => 20 + x * 10, Y = (y) => 26 + y * 10, c = (side) => `var(--${side})`;

export class Record {
  constructor(ui) { this.ui = ui; this.R = ui.R; }
  html() { return `<div class="tc"><div class="one">${this.one(this.ui.r || this.R.rallies[0])}</div>${this.totals()}</div>`; }

  /** 這一回合 */
  one(r) {
    const t = tactics(r), long = Math.max(0, ...t.exchanges.map((x) => x.count)), fast = Math.max(0, ...r.shots.map((s) => s.speed_mph || 0)), cell = (v, u, n) => `<div><b class="n">${v}</b><small>${u}</small><span>${n}</span></div>`;
    return `<div class="nums">${cell(t.shots, "拍", "總球數")}${cell(t.dinks, "拍", "丁克")}${cell(long || "—", long ? "拍" : "", "最長丁克對打")}${cell(...speed(fast), "最快一球")}</div>
      <div class="duo"><div class="ct">${this.court(r)}</div><div class="evs">${story(r).map((q) => this.event(q, r)).join("")}${t.serve ? "" : '<p class="nt">這一回合的開頭沒有拍到，所以沒有發球和第三拍。</p>'}${t.end ? "" : '<p class="nt">影片在分出勝負之前就停了，所以沒有致勝球或失誤。</p>'}</div></div>`;
  }

  event(q, r) {
    const w = words(q, r), i = this.R.shots.indexOf(q.s);
    return `<button class="ev" ${q.kind === "dinks" ? `data-from="${i}"` : `data-spot="${r.i},${q.s.n}"`} data-n="${q.s.n}" data-to="${q.kind === "dinks" ? q.x.to : q.s.n}" style="--c:${w.side ? c(w.side) : "#8396ad"}"><span class="bd">${w.player || (q.kind === "dinks" ? "⇅" : "?")}</span><span class="wd"><strong>${w.name}</strong><small>${w.note}</small></span>${w.value ? `<span class="sp n">${w.value}<small>${w.unit}</small></span>` : ""}</button>`;
  }

  /** 從正上方看的球場：每一拍從擊球點畫到落點（被直接截擊的畫到下一個擊球點），方向和影片一樣，近端在下面 */
  court(r) {
    const key = new Set(story(r).flatMap((q) => (q.kind === "dinks" ? [] : [q.s.n])));
    const shot = (s, i) => { const [x, y] = s.contact, p = this.goal(r, i); return `<g class="pt" data-shot="${this.R.shots.indexOf(s)}" style="--c:${c(s.side)}"><path d="M${X(x).toFixed(1)} ${Y(y).toFixed(1)}L${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}"/><circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${s.landing ? 6 : 4}"/><text class="n${key.has(s.n) ? " key" : ""}" x="${clamp(X(p[0]) + 9, 12, 224).toFixed(1)}" y="${clamp(Y(p[1]) - 7, 16, 486).toFixed(1)}">${s.n}</text></g>`; };
    return `<svg viewBox="0 -24 240 540" role="img" aria-label="這一回合的實際球路"><rect y="-24" width="240" height="540" rx="10" fill="#0b1f3a"/><rect x="20" y="26" width="200" height="440" fill="#14509e"/><rect x="20" y="176" width="200" height="140" fill="#2374a8"/><g stroke="#dfe9f4" stroke-opacity=".8" stroke-width="2" fill="none"><rect x="20" y="26" width="200" height="440"/><path d="M20 176h200M20 316h200M120 26v150M120 316v150"/></g><path d="M8 246h224" stroke="#06101c" stroke-width="6"/><path d="M8 246h224" stroke="#fff" stroke-width="2"/>
      ${r.shots.map((s, i) => (s.contact ? shot(s, i) : "")).join("")}<path class="fly" fill="none" stroke="var(--ball)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>${this.R.players.map((p) => `<g class="pp" data-p="${p.id}" style="--c:${c(p.team)}"><rect x="-13" y="-13" width="26" height="26" rx="7"/><text class="n" y="7.500">${p.id}</text></g>`).join("")}<circle class="bl" r="6.500"/></svg>`;
  }
  /** 這一拍飛到哪裡 */
  goal(r, i) { const s = r.shots[i], q = r.shots[i + 1]; if (s.landing) return s.landing; if (q?.contact) return q.contact; const e = [...r.nets, ...r.bounces].filter((v) => v.t > s.t).sort((a, b) => a.t - b.t)[0], b = this.R.ball(r.end_t); return e ? e.pos : b ? b.p : s.contact; }

  mount() { const p = this.ui.pane; this.pts = [...p.querySelectorAll(".pt")]; this.pp = [...p.querySelectorAll(".pp")].map((e) => [e, +e.dataset.p]); this.bl = p.querySelector(".bl"); this.fly = p.querySelector(".fly"); this.evs = [...p.querySelectorAll(".ev")]; this.k = null; }
  rally(r) { const e = this.ui.tab === "tactics" && this.ui.pane.querySelector(".one"); if (e) e.innerHTML = this.one(r), this.mount(); }

  /** 每一格：球、球員、現在這一拍 */
  live(t, r, b) {
    if (this.ui.tab !== "tactics" || !this.bl) return; const now = r.shots.filter((s) => s.contact && s.t <= t + 1e-3).length - 1, s = r.shots[now];
    if (this.k !== now) { this.k = now; const over = now < 0; this.pts.forEach((e, i) => { e.setAttribute("class", `pt ${over ? "dim" : i > now ? "off" : i === now ? "on" : i > now - 3 ? "near" : "old"}`); }); for (const e of this.evs) { const on = s && s.n >= +e.dataset.n && s.n <= +e.dataset.to; if (on) e.setAttribute("aria-current", "true"); else e.removeAttribute("aria-current"); } }
    const at = (e, x, y) => e.setAttribute("transform", `translate(${X(clamp(x, -2, 22)).toFixed(1)} ${Y(clamp(y, -3.4, 47.4)).toFixed(1)})`); for (const [e, id] of this.pp) { const f = this.R.feet(id, t); e.style.display = f ? "" : "none"; if (f) at(e, f[0], f[1]); }
    this.bl.style.display = b ? "" : "none"; if (b) at(this.bl, b.p[0], b.p[1]); const q = s && s.landing && s.landing_t <= t; this.fly.setAttribute("d", s && b ? `M${X(s.contact[0]).toFixed(1)} ${Y(s.contact[1]).toFixed(1)}${q ? `L${X(s.landing[0]).toFixed(1)} ${Y(s.landing[1]).toFixed(1)}` : ""}L${X(b.p[0]).toFixed(1)} ${Y(b.p[1]).toFixed(1)}` : "M0 0");
  }

  /** 每個人的合計 */
  totals() {
    const { R } = this, all = (this.sum ??= tally(R.rallies)), P = R.players, mean = (a) => (a.length ? a.reduce((p, q) => p + q, 0) / a.length : null), of = (p) => all.players[p.id], many = R.rallies.length > 1;
    const rate = (f) => (b) => { const q = f(b); return q.n ? [q.n, `拿下 ${q.won}`] : [0]; }, lob = P.some((p) => of(p)?.third.lob.n);
    const rows = [["擊球數", (b) => [b.shots]], ["發球球速", (b) => { const v = mean(b.mph); return v == null ? null : speed(v); }], ["第三拍掉球", rate((b) => b.third.drop)], ["第三拍抽球", rate((b) => b.third.drive)], ...(lob ? [["第三拍高吊", rate((b) => b.third.lob)]] : []), ["丁克", (b) => [b.dinks]], ["先打破丁克", rate((b) => b.broke)], ["致勝球", (b) => [b.winners]], ["受迫失誤", (b) => [b.errors.forced]], ["非受迫失誤", (b) => [b.errors.unforced]]];
    return `<h3>${many ? `整場合計（${R.rallies.length} 個回合）` : "每個人打了什麼"}</h3><table class="tb"><thead><tr><th scope="col"><span class="vh">項目</span></th>${P.map((p) => `<th scope="col"><span class="bd" style="--c:${c(p.team)}">${p.id}</span></th>`).join("")}</tr></thead><tbody>${rows.map(([n, f]) => `<tr><th scope="row">${n}</th>${P.map((p) => { const b = of(p), v = b && f(b); return `<td class="${v && v[0] !== 0 ? "" : "z"}"><b class="n">${v ? v[0] : "—"}</b>${v && v[1] ? `<small>${v[1]}</small>` : ""}</td>`; }).join("")}</tr>`).join("")}</tbody></table>
      <p class="nt">「拿下」是那一拍之後，這一隊贏了那個回合。受迫失誤：對手剛打出加速、抽球或扣殺，或球很快才打壞的；其他的算非受迫。${many && all.longest ? `最長的丁克對打在第 ${all.longest.rally} 回合，${all.longest.count} 拍。` : ""}</p>`;
  }
}
