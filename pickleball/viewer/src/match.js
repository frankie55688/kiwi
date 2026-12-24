// 「整場」分頁：兩隊各拿下幾個回合、走勢、最精彩的幾球、兩隊比較、每個回合。好幾個回合合併起來的比賽才有。
import { TEAM, TYPE, ending, small, speed } from "./labels.js";
import { THIRD } from "./record.js";
import { tactics, tally } from "../../pickleball_analyzer/web/tactics.js";
import { clamp } from "./replay.js";

const p2 = (v) => String(v).padStart(2, "0"), SIDES = ["near", "far"], sum = (a) => a.reduce((p, q) => p + q, 0), mean = (a) => (a.length ? sum(a) / a.length : null);
/** 影片的第幾秒 → 1:02:03 */
export const clock = (s) => { const v = Math.max(0, Math.round(s)), h = Math.floor(v / 3600); return h ? `${h}:${p2(Math.floor(v / 60) % 60)}:${p2(v % 60)}` : `${Math.floor(v / 60)}:${p2(v % 60)}`; };
const lasting = (s) => (s < 60 ? `${Math.round(s)} 秒` : `${Math.floor(s / 60)} 分 ${Math.round(s % 60)} 秒`);

/** 小人圖示：用影片裡真正的衣服顏色，一眼認得出誰是誰 */
export function figure(w) {
  const c = (i, d) => (w && w[i]) || d, skin = "#8ea2b8";
  return `<svg class="fig" viewBox="0 0 24 45" aria-hidden="true"><path d="M8.700 28v11M15.300 28v11" stroke="${skin}" stroke-width="3.300"/><path d="M6.700 15 4.700 24.500M17.300 15 19.300 24.500" stroke="${skin}" stroke-width="2.700" stroke-linecap="round"/><circle cx="12" cy="7" r="4.200" fill="${skin}"/>
    <g stroke="rgba(235,243,252,.3)" stroke-width=".7"><path d="M7.500 7.200a4.500 4.500 0 0 1 9 0z" fill="${c(0, "#5d7087")}"/><path d="M8.600 12.300h6.800l3.700 2.900-1.200 4-1.300-.7V25H7.400v-6.500l-1.300.7-1.200-4z" fill="${c(1, "#6b8099")}"/><path d="M7.300 24.300h9.400l.8 8H13l-1-4-1 4H6.500z" fill="${c(2, "#48596e")}"/><rect x="5.600" y="38.700" width="5.200" height="3.300" rx="1.500" fill="${c(3, "#5d7087")}"/><rect x="13.200" y="38.700" width="5.200" height="3.300" rx="1.500" fill="${c(3, "#5d7087")}"/></g></svg>`;
}

/** 連續截擊最長的一串：[從第幾拍, 幾拍] */
function battle(r) {
  let best = [0, 0], run = 0; r.shots.forEach((s, i) => { run = s.volley ? run + 1 : 0; if (run > best[1]) best = [i - run + 1, run]; }); return best;
}

/** 整場最精彩的幾球 → [{name, r, s（哪一拍，沒有就是整個回合）, value, unit, sub}] */
export function moments(R) {
  const out = [], pick = (list, f) => list.reduce((a, s) => (a && f(a) >= f(s) ? a : s), null), timed = R.shots.filter((s) => s.speed_mph != null), add = (name, s, [value, unit], sub) => s && out.push({ name, r: R.rallies[s.rally], s, value, unit, sub });
  const long = pick(R.rallies, (r) => r.shots.length); out.push({ name: "最長的回合", r: long, value: long.shots.length, unit: "拍", sub: `${Math.round(long.end_t - long.start_t)} 秒` });
  const x = tally(R.rallies).longest; if (x && x.count > 3) { const r = R.rallies[x.rally - 1], b = tactics(r).exchanges.find((q) => q.from === x.from)?.broken_by; out.push({ name: "最長的丁克對打", r, s: r.shots[x.from - 1], from: R.shots.indexOf(r.shots[x.from - 1]), value: x.count, unit: "拍", sub: b ? `球員 ${b.player} 先打破` : "沒有人打破" }); }
  const fast = pick(timed.filter((s) => s.role !== "serve"), (s) => s.speed_mph); if (fast) add("最快的一球", fast, speed(fast.speed_mph), TYPE[fast.type]);
  const serve = pick(timed.filter((s) => s.role === "serve"), (s) => s.speed_mph); if (serve) add("最快的發球", serve, speed(serve.speed_mph), "發球");
  const hot = pick(R.rallies, (r) => battle(r)[1]), [k, n] = battle(hot); if (n >= 4) add("網前連續對抗", hot.shots[k], [n, "拍"], "球沒落地，連續截擊"), (out.at(-1).last = hot.shots[k + n - 1]);
  const quick = pick(R.shots.filter((s) => s.volley && s.reaction_s != null && !["net", "out"].includes(s.result)), (s) => -s.reaction_s); if (quick && quick.reaction_s < 0.7) add("最快的反應", quick, [quick.reaction_s.toFixed(2), "秒"], TYPE[quick.type]);
  const low = pick(R.shots.filter((s) => s.net_clearance_in != null && s.net_clearance_in >= 0 && s.net_clearance_in < 5 && !["net", "serve_fault"].includes(s.result)), (s) => -s.net_clearance_in); if (low) add("過網最驚險", low, small(low.net_clearance_in), low.net_cord ? "擦網而過" : TYPE[low.type]);
  return out;
}

/**
 * 精華：壓軸是一整個回合（最長的那個，一路放到分出勝負），前面是其他回合裡最精彩的幾球，照比賽的順序。
 * → [{r, name, s（從哪一拍開始）, hold（要定格的那一拍）, value, unit（定格時的大數字）, from, to（比回合結束早的話，就在那裡剪掉）}]
 */
export function montage(R, most = 5) {
  const list = moments(R), kill = (r) => ["winner", "ace"].includes(r.reason), fast = (r) => Math.max(0, ...r.shots.map((s) => s.speed_mph || 0));
  const thrill = (r) => (kill(r) ? 9 : 0) + Math.min(r.shots.length, 30) * 0.5 + battle(r)[1] + fast(r) * 0.06 - (r.winner ? 0 : 8), rank = [...R.rallies].sort((a, b) => thrill(b) - thrill(a)), long = list[0].r, star = long.winner ? long : rank[0];
  const out = [], add = (name, r, q = {}) => { if (r !== star && out.length < most - 1 && !out.some((c) => c.r === r)) out.push({ name, r, s: q.s, hold: q.last || q.s, value: q.value, unit: q.unit }); };
  for (const name of ["最快的一球", "網前連續對抗", "最快的反應", "最快的發球", "過網最驚險"]) { const q = list.find((v) => v.name === name); if (q) add(name, q.r, q); }
  for (const r of rank) if (kill(r) || (out.length < Math.max(2, Math.round(R.rallies.length / 4)) && r.shots.length > 3)) add(kill(r) ? "漂亮的致勝球" : `${r.shots.length} 拍來回`, r);
  for (const c of out) { // 前面留兩三拍讓人看懂；離結束不遠就一路放到分出勝負
    const { r, s, hold: end } = c, open = r.end_t - (s ? end.t : r.end_t) < 5, key = s ? s.t : Math.max(r.start_t, r.decided_t - 4.5), first = r.shots.filter((q) => q.t < key - 1.8).at(-1);
    c.from = Math.max(r.start_t, (first && key - first.t < 4.5 ? first.t : key - 2.6) - 0.35); c.to = open ? null : end.t + 1.9;
  }
  const at = star.shots.find((s) => s.t > star.decided_t - 20); return [...out.sort((a, b) => a.r.i - b.r.i), { name: star === long ? "最長的回合" : "壓軸回合", r: star, from: Math.max(star.start_t, (at ? at.t : star.start_t) - 0.35), to: null }];
}

export class Match {
  constructor(ui) { this.ui = ui; this.R = ui.R; new ResizeObserver(() => { if (ui.tab === "match" && this.box && this.box.clientWidth !== this.W) this.draw(); }).observe(ui.pane); }

  html() {
    const { R } = this, m = R.match, all = R.rallies, w = all.at(-1).won[1], none = all.filter((r) => !r.winner).length;
    const team = (k) => `<div style="--c:var(--${k})"><b class="n">${w[k]}</b><p><strong>${TEAM[k]}</strong><span>${R.players.filter((p) => p.team === k).map((p) => `<i title="${this.ui.name(p.id)}">${figure(p.wear)}<em class="n">${p.id}</em></i>`).join("")}</span></p></div>`;
    return `<div class="mt"><div class="sc">${team("near")}${team("far")}</div>
      <div class="seg" role="img" aria-label="${TEAM.near}拿下 ${w.near} 個回合，${TEAM.far}拿下 ${w.far} 個${none ? `，${none} 個沒拍到結果` : ""}">${[["near", w.near], ["", none], ["far", w.far]].filter((q) => q[1]).map(([k, n]) => `<i style="flex:${n};background:${k ? `var(--${k})` : "#3b4d64"}"></i>`).join("")}</div>
      <p class="nt">上面是各拿下幾個回合，不是正式比分：匹克球只有發球方贏的回合才得分。${all.length} 個回合共 ${R.shots.length} 拍，真正在打的時間 ${lasting(m.played_s ?? sum(all.map((r) => r.end_t - r.start_t)))}。${none ? `有 ${none} 個回合沒拍到結果，沒有算進去。` : ""}</p>
      <div class="new" role="status">${this.news()}</div>${m.found > all.length ? `<p class="nt">影片裡聽到 ${m.found} 個回合，這裡是已經分析好的 ${all.length} 個。</p>` : ""}${this.doubt()}
      <button class="btn wide" data-a="montage"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.200v13.600c0 .7.8 1.100 1.400.7l10-6.800c.5-.3.500-1.100 0-1.400l-10-6.800c-.6-.4-1.400 0-1.400.7z"/></svg>把精華做成影片</button>
      <h3>比賽走勢</h3><p class="ro" aria-live="off"></p><div class="ch" tabindex="0" role="slider" aria-label="比賽走勢：每個回合之後誰領先" aria-valuemin="1" aria-valuemax="${all.length}"></div>
      <div class="lg"><span><i style="background:var(--near)"></i>${TEAM.near}領先（往上）</span><span><i style="background:var(--far)"></i>${TEAM.far}領先（往下）</span></div>
      <h3>最精彩的幾球</h3>${moments(R).map((q) => `<button class="shot" ${q.from != null ? `data-from="${q.from}" style="--c:#8396ad"` : q.s ? `data-spot="${q.r.i},${q.s.n}" style="--c:var(--${q.s.side})"` : `data-rally="${q.r.i}" style="--c:#8396ad"`}><span class="bd">${q.from != null ? "⇅" : q.s ? q.s.player || "?" : "▸"}</span><span><strong>${q.name}</strong><small>第 ${q.r.i + 1} 回合 · ${q.sub}</small></span><span class="sp n">${q.value}<small>${q.unit}</small></span></button>`).join("")}
      <h3>兩隊比較</h3>${this.versus()}
      <h3>每個回合</h3><div class="ls">${all.map((r) => this.row(r)).join("")}</div></div>`;
  }

  /** 打開這一頁之後又分析好幾個回合 */
  news() { return this.more ? `<button class="btn wide" data-a="more">又分析好 ${this.more} 個回合，按這裡加進來</button>` : ""; }
  grown(n) { if (n === this.more) return; this.more = n; const e = this.ui.pane.querySelector(".new"), t = this.ui.root.querySelector("[data-tab=match]"); if (e && this.ui.tab === "match") e.innerHTML = this.news(); t.innerHTML = `整場${n ? `<i class="n">+${n}</i>` : ""}`; }

  /** 沒有把握的地方要講清楚 */
  doubt() {
    const { R } = this, at = (k) => R.match.parts.flatMap((p) => ((p.unsure || []).includes(k) ? Array.from({ length: p.rallies[1] }, (_, i) => p.rallies[0] + i + 1) : [])), say = (list) => (list.length > 6 ? `有 ${list.length} 個回合` : `第 ${list.join("、")} 回合`), out = [];
    for (const k of SIDES) { const q = at(k); if (q.length) out.push(`${say(q)}分不清楚${TEAM[k]}的兩位球員（穿得太像或看不清楚），這兩人的個人數據可能對調了；隊伍的輸贏不受影響。`); }
    const q = at("ends"); if (q.length) out.push(`${say(q)}不確定兩隊有沒有換場地，輸贏可能算到另一隊。`);
    return out.map((s) => `<p class="nt warn">${s}</p>`).join("");
  }

  /** 兩隊比較：從中間往兩邊長的長條 */
  versus() {
    const { R } = this, st = R.d.team_stats || {}, ps = R.d.player_stats || {}, done = R.rallies.filter((r) => r.winner), of = (k, f) => R.players.filter((p) => p.team === k).map((p) => f(ps[p.id] || {})).filter((v) => v != null);
    const won = (k, serve) => { const q = done.filter((r) => r.serving && (r.serving === k) === serve); return q.length ? { v: (100 * q.filter((r) => r.winner === k).length) / q.length, u: "%", s: `${q.filter((r) => r.winner === k).length}/${q.length}` } : null; };
    const shots = (k) => R.shots.filter((s) => s.side === k), num = (v, u = "", d = 0) => (v == null ? null : { v, u, t: v.toFixed(d) }), pace = (k) => { const q = mean(shots(k).filter((s) => s.speed_mph != null).map((s) => s.speed_mph)); return q == null ? null : { v: q, t: speed(q)[0], u: speed(q)[1] }; };
    const over = (k) => { const q = mean(shots(k).filter((s) => s.net_clearance_in != null).map((s) => s.net_clearance_in)); return q == null ? null : { v: Math.max(0, q), t: small(q)[0], u: small(q)[1] }; };
    const tac = tally(R.rallies).teams, rate = (q) => (q.n ? { v: (100 * q.won) / q.n, u: "%", s: `${q.won}/${q.n}` } : null);
    const rows = [["發球時拿下", (k) => won(k, true), 100], ["接發球時拿下", (k) => won(k, false), 100], ["第三拍掉球後拿下", (k) => rate(tac[k].third.drop), 100], ["第三拍抽球後拿下", (k) => rate(tac[k].third.drive), 100], ["先打破丁克後拿下", (k) => rate(tac[k].broke), 100], ["丁克拍數", (k) => num(tac[k].dinks)], ["致勝球", (k) => num(tac[k].winners)], ["受迫失誤", (k) => num(tac[k].errors.forced)], ["非受迫失誤", (k) => num(tac[k].errors.unforced)], ["守在網前的時間", (k) => { const q = mean(of(k, (s) => s.kitchen_time_pct)); return q == null ? null : { v: q, u: "%" }; }, 100], ["平均球速", pace], ["平均過網高度", over],
      ...[["1-4", "4 拍以內的回合"], ["5-9", "5–9 拍的回合"], ["10+", "10 拍以上的回合"]].filter(([b]) => st.near?.by_rally_length?.[b]?.played).map(([b, n]) => [n, (k) => num(st[k].by_rally_length[b].won)])];
    return `<div class="vs">${rows.map(([name, f, top]) => {
      const [a, b] = SIDES.map(f), max = top || Math.max(a?.v || 0, b?.v || 0) || 1, val = (q) => (q ? `<b class="n">${q.t ?? Math.round(q.v)}</b>${q.u ? `<small>${q.u}</small>` : ""}${q.s ? `<small class="n">${q.s}</small>` : ""}` : "—");
      return a || b ? `<div><span>${val(a)}</span><em>${name}</em><span>${val(b)}</span><i><u style="width:${(100 * (a?.v || 0)) / max}%;background:var(--near)"></u></i><i><u style="width:${(100 * (b?.v || 0)) / max}%;background:var(--far)"></u></i></div>` : "";
    }).join("")}</div>`;
  }

  row(r) {
    const t = tactics(r), b = t.exchanges.at(-1)?.broken_by, bits = [clock(r.start_t), t.third && `第三拍${THIRD[t.third.kind]}`, t.dinks && `丁克 ${t.dinks} 拍`, b && `${b.player} 號先打破`].filter(Boolean);
    return `<button class="shot" data-rally="${r.i}" style="--c:${r.winner ? `var(--${r.winner})` : "#8396ad"}"><span class="bd">${r.i + 1}</span><span><strong>${r.winner ? `${TEAM[r.winner]}拿下` : "沒拍到結果"}${r.reason && r.reason !== "unknown" ? `，${ending(r.reason, r)}` : ""}</strong><small>${bits.join(" · ")}</small></span><span class="sp n">${r.shots.length}<small>拍</small></span></button>`;
  }

  /** 這一回合的一句話 */
  read(r) { return `<b>第 ${r.i + 1} 回合</b> ${clock(r.start_t)}　${r.winner ? `<i style="background:var(--${r.winner})"></i>${TEAM[r.winner]}拿下` : "沒拍到結果"}　${r.shots.length} 拍`; }

  /** 分頁打開之後才量得到寬度，才能畫圖 */
  mount() {
    const box = (this.box = this.ui.pane.querySelector(".ch")); this.say = this.ui.pane.querySelector(".ro"); this.at = null; this.draw(); if (!box) return;
    const near = (e) => { const x = e.clientX - box.getBoundingClientRect().left; let k = 0; this.mid.forEach((v, i) => { if (Math.abs(v - x) < Math.abs(this.mid[k] - x)) k = i; }); return k; };
    box.onpointermove = (e) => this.point(near(e)); box.onpointerdown = (e) => this.point(near(e)); box.onpointerleave = () => this.point(null); box.onclick = (e) => this.ui.act.rally(near(e)); box.onblur = () => this.point(null);
    box.onkeydown = (e) => {
      const n = this.R.rallies.length, k = this.at ?? this.ui.r?.i ?? 0, to = { ArrowLeft: k - 1, ArrowRight: k + 1, Home: 0, End: n - 1 }[e.key];
      if (to != null) this.point(clamp(to, 0, n - 1)); else if (e.key === "Enter" || e.key === " ") this.ui.act.rally(k); else return; e.preventDefault(); e.stopPropagation();
    };
  }

  /** 上面：打完每個回合之後領先幾個回合。下面：每個回合打了幾拍，顏色是拿下的那一隊 */
  draw() {
    const { R, box } = this; if (!box || !box.clientWidth) return; const all = R.rallies, W = (this.W = box.clientWidth), part = (r) => R.match.parts[r.part] || {}, skip = all.map((r, i) => i > 0 && part(r).order > part(all[i - 1]).order + 1), ends = all.map((r, i) => i > 0 && part(r).turned !== part(all[i - 1]).turned);
    const L = 8, E = 12, unit = (W - L - E) / (all.length + 0.8 * skip.filter(Boolean).length), lead = all.map((r) => r.won[1].near - r.won[1].far), hi = Math.max(2, ...lead), lo = Math.min(-2, ...lead), T = 20, D = 108, Y = (d) => T + ((hi - d) / (hi - lo)) * (D - T), y0 = Y(0), B = 178, most = Math.max(...all.map((r) => r.shots.length)), h = (n) => Math.max(3, (n / most) * 44);
    let x = L, line = `M${L} ${y0.toFixed(1)}`, dots = "", bars = "", marks = "", faint = ""; const f = (v) => v.toFixed(1), bw = clamp(unit - 2, 1.2, 22), rad = unit > 13 ? 4 : unit > 6 ? 2.6 : 0; this.mid = []; this.pts = [];
    all.forEach((r, i) => {
      const from = i ? lead[i - 1] : 0; if (skip[i]) { faint += `<path d="M${f(x)} ${f(Y(from))}h${f(0.8 * unit)}" stroke="var(--dim)" stroke-width="1.500"/>`; x += 0.8 * unit; line += `M${f(x)} ${f(Y(from))}`; }
      if (ends[i]) marks += `<path d="M${f(x)} ${T - 8}V${D + 4}" stroke="rgba(160,200,255,.3)"/><text x="${f(clamp(x, 16, W - 16))}" y="${T - 11}" text-anchor="middle">換場地</text>`;
      const c = r.winner ? `var(--${r.winner})` : "#5d7087", X = x + unit; line += `L${f(X)} ${f(Y(lead[i]))}`; if (rad) dots += `<circle cx="${f(X)}" cy="${f(Y(lead[i]))}" r="${rad}" fill="${c}" ${rad > 3 ? 'stroke="var(--bg)" stroke-width="2"' : ""}/>`;
      const m = x + unit / 2, b = h(r.shots.length), q = Math.min(4, bw / 2); bars += `<path d="M${f(m - bw / 2)} ${B}v${f(q - b)}q0 ${f(-q)} ${f(q)} ${f(-q)}h${f(bw - 2 * q)}q${f(q)} 0 ${f(q)} ${f(q)}v${f(b - q)}z" fill="${c}"/>`; this.mid.push(m); this.pts.push([X, Y(lead[i])]); x = X;
    });
    const area = `${line.replaceAll(/(?!^)M/g, "L")}L${f(x)} ${f(y0)}Z`, top = Math.max(...lead), low = Math.min(...lead), tip = (v, dy) => { const i = lead.indexOf(v); return `<text class="n" x="${f(clamp(this.pts[i][0], 14, W - 14))}" y="${f(Y(v) + dy)}" text-anchor="middle">+${Math.abs(v)}</text>`; }, long = all.findIndex((r) => r.shots.length === most);
    box.innerHTML = `<svg width="${W}" height="200" viewBox="0 0 ${W} 200" fill="none" aria-hidden="true"><defs><clipPath id="up"><rect width="${W}" height="${f(y0)}"/></clipPath><clipPath id="dn"><rect y="${f(y0)}" width="${W}" height="${f(200 - y0)}"/></clipPath></defs>
      <path d="M${L} ${f(y0)}H${W - E}M${L} ${B + 0.5}H${W - E}" stroke="rgba(160,200,255,.22)"/>${marks}<g class="cur"></g>
      <path d="${area}" fill="var(--near)" fill-opacity=".13" clip-path="url(#up)"/><path d="${area}" fill="var(--far)" fill-opacity=".13" clip-path="url(#dn)"/>${faint}
      <g stroke-width="2" stroke-linejoin="round" stroke-linecap="round"><path d="${line}" stroke="#7e93ab"/><path d="${line}" stroke="var(--near)" clip-path="url(#up)"/><path d="${line}" stroke="var(--far)" clip-path="url(#dn)"/></g>${dots}${top > 0 ? tip(top, -9) : ""}${low < 0 ? tip(low, 18) : ""}
      ${bars}<text class="n" x="${f(clamp(this.mid[long], 14, W - 14))}" y="${f(B - h(most) - 5)}" text-anchor="middle">${most}</text><text x="${L}" y="${B + 16}">${clock(all[0].start_t)}</text><text x="${W / 2}" y="${B + 16}" text-anchor="middle">長條：每個回合打幾拍</text><text x="${W - E}" y="${B + 16}" text-anchor="end">${clock(all.at(-1).start_t)}</text></svg>`;
    this.cur = box.querySelector(".cur"); this.bw = bw; this.unit = unit; this.point(this.at);
  }

  /** 指著第 k 個回合（null：正在看的那一個） */
  point(k) {
    this.at = k; if (!this.cur) return; const i = k ?? this.ui.r?.i ?? 0, r = this.R.rallies[i], m = this.mid[i];
    this.cur.innerHTML = `<rect x="${(m - this.unit / 2).toFixed(1)}" y="14" width="${Math.max(3, this.unit).toFixed(1)}" height="164" rx="3" fill="rgba(232,255,60,.13)"/><path d="M${m.toFixed(1)} 178v5" stroke="var(--ball)" stroke-width="${Math.max(3, Math.min(this.bw, 16)).toFixed(1)}"/>`;
    this.say.innerHTML = this.read(r); this.box.setAttribute("aria-valuenow", i + 1); this.box.setAttribute("aria-valuetext", this.say.textContent);
  }

  /** 換到另一個回合了 */
  rally(r) { if (this.ui.tab !== "match") return; for (const b of this.ui.pane.querySelectorAll(".ls [data-rally]")) { if (+b.dataset.rally === r.i) b.setAttribute("aria-current", "true"); else b.removeAttribute("aria-current"); } if (this.at == null) this.point(null); }
}
