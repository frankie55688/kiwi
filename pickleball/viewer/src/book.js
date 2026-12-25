// 「整場」分頁的第一頁：一場 → 每一局 → 每個回合。每一列都有比分、誰拿下、怎麼結束、幾拍、第三拍、丁克、誰先打破；點一下就放那個回合。
// 比分是照規則推的（web/score.js），看錯了可以自己改，後面的會跟著重算。
import { TEAM, TYPE, dist, num, small, speed } from "./labels.js";
import { THIRD } from "./record.js";
import { tactics } from "../../pickleball_analyzer/web/tactics.js";
import { csv, finish, games, hinted, totals } from "../../pickleball_analyzer/web/score.js";

const SIDES = ["near", "far"], p2 = (v) => String(v).padStart(2, "0"), KEEP = "pickle.replay.score:";
/** 影片的第幾秒 → 1:02:03 */
export const clock = (s) => { const v = Math.max(0, Math.round(s)), h = Math.floor(v / 3600); return h ? `${h}:${p2(Math.floor(v / 60) % 60)}:${p2(v % 60)}` : `${Math.floor(v / 60)}:${p2(v % 60)}`; };
const lasting = (s) => (s < 60 ? `${Math.round(s)} 秒` : `${Math.round(s / 60)} 分鐘`), pair = ([a, b], on, off) => `<b class="n${on === 0 ? " on" : off === 0 ? " lost" : ""}" style="color:var(--near)">${a}</b><i>–</i><b class="n${on === 1 ? " on" : off === 1 ? " lost" : ""}" style="color:var(--far)">${b}</b>`; // on：發球隊；off：輸的那隊

export class Book {
  constructor(ui) {
    this.ui = ui; this.R = ui.R; this.open = -1; this.editing = false; const { opts } = ui; let saved = opts.score; // open：點開的是哪個回合
    if (!opts.embed) try { saved = JSON.parse(localStorage.getItem(KEEP + location.pathname)) ?? saved; } catch { /* 不能存就算了 */ }
    this.saved = { start: saved?.start, fix: { ...saved?.fix } }; this.count();
  }
  count() { this.d = games(this.R.rallies, this.R.match, hinted(this.R.rallies, this.saved)); return this.d; }
  /** 使用者改了比分：記下來，全部重算 */
  keep() { const { ui, saved } = this; if (ui.opts.embed) parent.postMessage({ score: saved }, "*"); else try { localStorage.setItem(KEEP + location.pathname, JSON.stringify(saved)); } catch { /* 不能存就算了 */ } this.count(); this.show(); if (ui.r) ui.score(ui.r, ui.act.over()); }
  /** 照時間記：之後又多分析幾個回合也認得 */
  fix(i, f) { const { fix } = this.saved, t = Object.keys(fix).find((q) => Math.abs(q - this.R.rallies[i].start_t) < 0.7) ?? this.R.rallies[i].start_t.toFixed(2), v = { ...fix[t], ...f }; for (const k of Object.keys(v)) if (v[k] == null) delete v[k]; if (Object.keys(v).length) fix[t] = v; else delete fix[t]; this.keep(); }

  html() {
    const { d, R } = this, done = d.games.filter((g) => g.winner), won = SIDES.map((k) => done.filter((g) => g.winner === k).length), many = d.games.length > 1, last = d.games.at(-1), found = R.match?.found ?? 0, all = R.rallies.length;
    const head = (k, i) => `<div style="--c:var(--${k})"><b class="n">${many ? won[i] : last.after[i]}</b><p><strong>${TEAM[k]}</strong><small>${R.players.filter((p) => p.team === k).map((p) => `${p.id} 號`).join("、")}</small></p></div>`;
    return `<div class="sc">${SIDES.map(head).join("")}</div>
      <p class="nt">${many ? `上面是贏了幾局。` : last.winner ? "" : last.whole ? "影片到這裡為止的比分。" : "影片看起來不是從這一局的開頭拍起，所以從 0 比 0 算。"}${d.form.rally ? `看起來是每球得分、${d.form.to} 分一局。` : ""}${found > all ? `影片裡找到 ${found} 個回合，這裡是分析好的 ${all} 個。` : `共 ${all} 個回合、${R.shots.length} 拍。`}</p>
      <p class="nt">每一列左邊是發球前的比分，<b class="on">黃線</b>那隊發球。比分是從誰發球、站哪邊發、誰拿下推出來的，有問號的沒把握；點開那個回合就能改，後面會自動重算。</p>
      ${d.games.map((g) => this.game(g)).join("")}
      <button class="btn wide" data-m="csv">存成表格（每個回合一列）</button>`;
  }

  game(g) {
    const { R, d } = this, list = R.rallies.slice(g.first, g.first + g.count), t = totals(list), vs = (name, [a, b]) => `<div><span>${name}</span><p><b class="n" style="color:var(--near)">${a}</b><b class="n" style="color:var(--far)">${b}</b></p></div>`, vague = list.filter((_, i) => d.points[g.first + i].sure < 0.6).length > list.length / 2;
    return `<section class="gm" aria-label="第 ${g.n} 局"><header><h3>第 ${g.n} 局</h3><p class="pts${vague ? " vague" : ""}">${pair(g.after, null, g.winner ? 1 - SIDES.indexOf(g.winner) : null)}</p><small>${g.winner ? `${TEAM[g.winner]}贏` : g.first + g.count < R.rallies.length ? "沒有拍到最後" : "還沒打完"}　${clock(list[0].start_t)} 開始，${lasting(list.at(-1).end_t - list[0].start_t)}　${list.length} 個回合，${t.shots} 拍</small></header>
      <div class="gt">${vs("致勝球", t.winners)}${vs("失誤", t.errors)}${vs("丁克", t.dinks)}${vs("先打破丁克", t.broke)}${vs("第三拍掉球", t.drops)}${vs("第三拍抽球", t.drives)}</div>
      ${list.map((r, i) => this.row(r, g.first + i)).join("")}</section>`;
  }

  row(r, i) {
    const p = this.d.points[i], t = tactics(r), b = t.exchanges.at(-1)?.broken_by, vague = p.sure < 0.6, bits = [t.serve?.player != null ? `${t.serve.player} 號發球` : r.partial ? "沒拍到發球" : "", t.third && `第三拍${THIRD[t.third.kind]}`, t.dinks && `丁克 ${t.dinks} 拍`, b?.player != null && `${b.player} 號先打破`].filter(Boolean), end = finish(r, p), gone = this.skipped(i);
    return `${gone ? `<p class="gap">中間有 ${gone} 個回合沒有分析</p>` : ""}<button class="gr" data-rally="${i}" data-m="row:${i}" aria-expanded="${this.open === i}" ${this.ui.r?.i === i ? 'aria-current="true"' : ""} style="--c:${p.winner ? `var(--${p.winner})` : "#8396ad"}" aria-label="第 ${p.game} 局第 ${p.nth} 個回合，比分 ${p.before.join(" 比 ")}"><span class="pts${vague ? " vague" : ""}">${pair(p.before, SIDES.indexOf(p.serving))}</span>
      <span><strong>${p.winner ? `<u>${TEAM[p.winner]}拿下</u>` : "沒拍到結果"}${p.point && p.winner ? "<em>+1</em>" : ""}${p.winner && end ? `<span>${end}</span>` : ""}</strong><small>${bits.map((s) => `<s>${s}</s>`).join("")}</small></span><span class="sp n">${r.shots.length}<small>拍</small><i class="n">${clock(r.start_t)}</i></span></button>${this.open === i ? this.more(r, i, p, t) : ""}`;
  }
  /** 和前一個回合之間，有幾個找到了但是沒有分析的 */
  skipped(i) { const parts = this.R.match?.parts ?? [], at = (k) => parts[this.R.rallies[k]?.part]?.order, a = at(i - 1), b = at(i); return i && a != null && b > a + 1 ? b - a - 1 : 0; }

  /** 點開的那個回合：全部的資料，還有改比分的地方 */
  more(r, i, p, t) {
    const who = (e) => (e?.player == null ? "" : `<b class="bd" style="--c:var(--${e.side})">${e.player}</b>`), pace = (e) => (e?.speed_mph == null ? "" : num(speed(e.speed_mph))), cell = (name, e, v, sub = "") => `<div><span>${name}</span><p>${who(e)}<strong>${v || "—"}</strong></p>${sub ? `<small>${sub}</small>` : ""}</div>`, fast = r.shots.reduce((a, s) => ((s.speed_mph ?? -1) > (a?.speed_mph ?? -1) ? s : a), null), x = t.exchanges.reduce((a, q) => (q.count > (a?.count ?? 0) ? q : a), null), b = t.exchanges.at(-1)?.broken_by, ok = p.winner && p.winner === r.winner;
    const back = r.shots[1]?.role === "return" ? r.shots[1] : null, set = this.saved.fix, own = Object.keys(set).some((q) => Math.abs(q - r.start_t) < 0.7), step = (k, v) => `<div style="--c:var(--${SIDES[k]})"><button data-m="pts:${i}:${k}:-1" aria-label="${TEAM[SIDES[k]]}少一分" ${v ? "" : "disabled"}>−</button><b class="n">${v}</b><button data-m="pts:${i}:${k}:1" aria-label="${TEAM[SIDES[k]]}多一分">+</button></div>`;
    return `<div class="gd"><div class="gc">${cell("發球", t.serve, pace(t.serve), t.serve?.depth_ft != null ? `落點離底線 ${num(dist(t.serve.depth_ft))}` : r.partial ? "開頭沒拍到" : "")}${cell("接發球", back, pace(back))}
        ${cell("第三拍", t.third, t.third ? `${THIRD[t.third.kind]} ${pace(t.third)}` : "", t.third?.net_clearance_in != null ? `過網 ${num(small(Math.max(0, t.third.net_clearance_in)))}` : "")}${cell("丁克", null, t.dinks ? `<b class="n">${t.dinks}</b> 拍` : "沒有", x ? `最長對打 <b class="n">${x.count}</b> 拍` : "")}
        ${cell("誰先打破丁克", b, b ? `${TYPE[b.type] || ""} ${pace(b)}` : x ? "沒有人打破" : "沒有對打", b && b.won != null ? (b.won ? "拿下這一分" : "沒拿下這一分") : "")}${cell("最快的一球", fast, pace(fast), fast ? TYPE[fast.type] || "" : "")}
        ${cell(ok && t.end?.kind === "winner" ? "致勝球" : ok && t.end ? (t.end.forced ? "受迫失誤" : "非受迫失誤") : "結果", ok ? t.end : null, ok && t.end ? finish(r, p).replace(/^\d+ 號/, "") : p.winner ? `${TEAM[p.winner]}拿下` : "沒拍到", p.how === "rule" ? "從下一球的發球權看出來" : p.how === "clash" ? `看球像${TEAM[r.winner]}拿下，但和下一球的發球權不合` : p.how === "fix" ? "你改的" : "")}${cell("這個回合", null, `<b class="n">${r.shots.length}</b> 拍`, `${clock(r.start_t)} 開始，${Math.round(r.end_t - r.start_t)} 秒`)}</div>
      ${this.editing ? `<div class="ge"><p>這個回合開始前幾比幾？</p><div class="gp">${step(0, p.before[0])}${step(1, p.before[1])}</div><p>誰拿下這個回合？</p><div class="gw">${SIDES.map((k) => `<button data-m="won:${i}:${k}" aria-pressed="${p.winner === k}" style="--c:var(--${k})">${TEAM[k]}</button>`).join("")}</div><div class="gx">${own ? `<button class="lk" data-m="undo:${i}">不改了，用推算的</button>` : ""}<button class="lk" data-m="edit">改好了</button></div></div>` : `<button class="lk" data-m="edit">比分或輸贏不對？改一下</button>`}</div>`;
  }

  /** 按了這一頁裡的東西 */
  on(cmd) {
    const [what, a, b, c] = cmd.split(":"), i = +a; if (what === "row") { this.open = this.open === i ? -1 : i; this.editing = false; this.show(); }
    if (what === "edit") this.editing = !this.editing, this.show();
    if (what === "pts") { const s = [...this.d.points[i].before]; s[+b] = Math.max(0, Math.min(30, s[+b] + +c)); this.fix(i, { score: s }); }
    if (what === "won") this.fix(i, { winner: b }); if (what === "undo") this.fix(i, { winner: null, score: null });
    if (what === "csv") this.save();
  }
  save() {
    const name = "pickle-replay-match.csv", blob = new Blob([csv(this.R.rallies, this.d)], { type: "text/csv;charset=utf-8" }); if (this.ui.opts.embed) return (this.busy = true), parent.postMessage({ save: { name, blob, type: "text/csv" } }, "*");
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); this.filed("ok"); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }
  /** 存檔的結果，寫在按鈕上幾秒。how：ok、fail、no（自己取消的） */
  filed(how) {
    this.busy = false; const b = this.ui.pane.querySelector("[data-m=csv]"); if (!b || how === "no") return; const was = (this.was ??= b.textContent);
    b.textContent = how === "ok" ? "存好了" : "沒有存成功，再按一次"; clearTimeout(this.wait); this.wait = setTimeout(() => { const now = this.ui.pane.querySelector("[data-m=csv]"); if (now) now.textContent = was; }, 2500);
  }
  /** 重畫，但是停在原來看的地方 */
  show() { const { pane } = this.ui, box = pane.querySelector(".bk2"); if (!box) return; const y = pane.scrollTop; box.innerHTML = this.html(); pane.scrollTop = y; }
  /** 換到另一個回合了 */
  rally(r) { for (const b of this.ui.pane.querySelectorAll(".gr")) { if (+b.dataset.rally === r.i) b.setAttribute("aria-current", "true"); else b.removeAttribute("aria-current"); } }
}
