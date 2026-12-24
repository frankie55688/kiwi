// 介面：比分條、字卡、時間軸、逐拍紀錄、球員、落點、說明。
import { FT, clamp, netHeight } from "./replay.js";
import { heat } from "./fx.js";
import { MODES } from "./camera.js";
import { TEAM, TYPE, dist, ending, num, pmDist, pmSmall, small, speed, unit } from "./labels.js";
import { Match, figure } from "./match.js";
import { Record, words } from "./record.js";
import { story, tactics } from "../../pickleball_analyzer/web/tactics.js";

const $ = (h) => { const t = document.createElement("template"); t.innerHTML = h.trim(); return t.content.firstElementChild; };
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const ICON = {
  play: '<path d="M7 4.6v14.8c0 .8.9 1.3 1.6.8l11-7.4c.6-.4.6-1.2 0-1.6l-11-7.4c-.7-.5-1.6 0-1.6.8z"/>', pause: '<path d="M6.5 4h3.6v16H6.5zM13.9 4h3.6v16h-3.6z"/>',
  prev: '<path d="M6 5h2.4v14H6zM20 6v12c0 .7-.8 1.1-1.4.7l-8.3-6c-.5-.3-.5-1 0-1.4l8.3-6c.6-.4 1.4 0 1.4.7z"/>', next: '<path d="M15.6 5H18v14h-2.4zM4 6v12c0 .7.8 1.1 1.4.7l8.3-6c.5-.3.5-1 0-1.4l-8.3-6C4.8 4.9 4 5.3 4 6z"/>',
  sound: '<path d="M4 9.2v5.6h3.6L13 19.4V4.6L7.6 9.2zM15.6 8.1a5.4 5.4 0 0 1 0 7.8l1.4 1.5a7.5 7.5 0 0 0 0-10.8zm2.9-3-1.4 1.5a7.6 7.6 0 0 1 0 10.8l1.4 1.5a9.7 9.7 0 0 0 0-13.8z"/>',
  mute: '<path d="M4 9.2v5.6h3.6L13 19.4V4.6L7.6 9.2zM21.4 9.7 20 8.3l-2.3 2.3-2.3-2.3L14 9.7l2.3 2.3-2.3 2.3 1.4 1.4 2.3-2.3 2.3 2.3 1.4-1.4-2.3-2.3z"/>',
  film: '<path fill-rule="evenodd" d="M7.500 2.200h9a2.300 2.300 0 0 1 2.300 2.300v15a2.300 2.300 0 0 1-2.300 2.300h-9a2.300 2.300 0 0 1-2.300-2.300v-15a2.300 2.300 0 0 1 2.300-2.300zm0 1.900a.4.4 0 0 0-.4.4v15c0 .22.18.4.4.4h9a.4.4 0 0 0 .4-.4v-15a.4.4 0 0 0-.4-.4zm2.700 4.300 5.100 3.600-5.100 3.600z"/>',
  path: '<path d="M3 17.5c2.7-7.4 6-10.6 9.3-10.6 3 0 5.4 2.6 6.8 7.6l1.9-.6c-1.7-5.7-4.7-9-8.7-9-4.3 0-8.1 3.8-11.1 11.9zM5.2 18.6a2 2 0 1 1-4 0 2 2 0 0 1 4 0zm17.6 0a2 2 0 1 1-4 0 2 2 0 0 1 4 0z"/>',
};
const svg = (k) => `<svg viewBox="0 0 24 24" aria-hidden="true">${ICON[k]}</svg>`;
const colorOf = (side) => `var(--${side})`;

export class UI {
  constructor(root, replay, act, opts = {}) {
    this.R = replay; this.act = act; this.root = root; this.opts = opts; this.tab = "tactics"; this.filter = 0; this.flags = {}; this.cam = "auto"; this.can = !!replay.meta.cameras?.[0]?.P; // can：知道攝影機在哪裡，選了原影片就能疊上去
    const multi = replay.rallies.length > 1, wins = replay.match && multi;
    this.wins = !!wins; this.scored = !wins && replay.rallies.some((r) => r.serving && r.score_after && r.score_after.near + r.score_after.far > 0) && !replay.rallies.some((r) => r.partial && r.i === 0);
    root.innerHTML = `
      <section id="stage" aria-label="3D 球場"><video id="vid" playsinline muted hidden></video><canvas id="gl"></canvas>
        <div id="over"><svg id="ink" aria-hidden="true"></svg><div id="cals"></div>
          <div class="bug${this.scored || wins ? "" : " plain"}">${opts.back || opts.embed ? `<${opts.embed ? 'button data-a="back"' : `a href="${esc(opts.back)}"`} class="bk" aria-label="${opts.embed ? "關閉" : "回到分析清單"}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14.500 5.500 8 12l6.500 6.500" fill="none" stroke="currentColor" stroke-width="2.200" stroke-linecap="round" stroke-linejoin="round"/></svg></${opts.embed ? "button" : "a"}>` : ""}<div class="tm" style="--c:var(--near);padding-left:0">${this.team("near")}<b data-s="near" ${this.scored || wins ? "" : "hidden"}>0</b></div><div class="tm" style="--c:var(--far)">${this.team("far")}<b data-s="far" ${this.scored || wins ? "" : "hidden"}>0</b></div>
            <div class="rl"><span data-k="rl"></span></div></div>
          <div class="see" role="group" aria-label="看實際影片或 3D 動畫" ${this.can ? "" : "hidden"}><button data-see="film" aria-pressed="false"><i>實際</i>影片</button><button data-see="3d" aria-pressed="true">3D<i> 動畫</i></button></div>
          <div class="tag" data-k="tag"></div><div class="cap off"></div><button class="mini" data-a="play" aria-label="播放"></button><button class="begin" data-a="play" aria-label="播放" hidden>${svg("play")}</button>
          <div class="end off"><strong></strong><span></span></div>
          <div class="card off" style="--c:var(--near)"><div class="id"></div><div class="tx"><div class="t1"><strong></strong><span></span></div><div class="t2"></div></div><div class="sp"><span class="n"></span><small></small></div></div>
          <div class="tele"></div><div id="wipe" hidden role="slider" aria-label="原影片與 3D 重建的分界" tabindex="0"></div></div>
        <div id="boot">正在準備 3D 球場…</div></section>
      <input id="file" type="file" accept="video/*" class="vh" tabindex="-1" aria-hidden="true">
      <section id="deck"><div id="now"><span class="bd"></span><p><strong></strong><small></small></p><b class="n"></b></div><canvas id="tl" role="slider" aria-label="時間軸：球的高度" tabindex="0"></canvas>
        <div class="bar"><button data-a="prev" aria-label="上一拍">${svg("prev")}</button><button data-a="play" class="play" aria-label="播放">${svg("play")}</button><button data-a="next" aria-label="下一拍">${svg("next")}</button>
          <button data-a="rate" class="txt" aria-label="播放速度">1×</button><button data-a="unit" class="txt" aria-label="切換公制與英制">km/h</button><button data-a="paths" aria-label="顯示整回合軌跡" aria-pressed="false">${svg("path")}</button><button data-a="sound" aria-label="音效" aria-pressed="false">${svg("mute")}</button><button data-a="film" aria-label="存成影片">${svg("film")}</button>
          <div class="clock n"><b>0.0</b> / 0.0</div></div>
        <div class="row" data-r="cam" role="group" aria-label="看法">${this.chips()}</div>
        ${multi ? `<div class="row" data-r="rally" role="group" aria-label="回合">${replay.rallies.map((r) => `<button class="chip w" style="--c:${r.winner ? colorOf(r.winner) : "var(--dim)"}" data-rally="${r.i}" aria-pressed="false"><span class="n">${r.i + 1}</span><i>${r.shots.length} 拍</i></button>`).join("")}</div>` : ""}</section>
      <aside id="side"><div class="tabs" role="tablist">${[...(wins ? [["match", "整場"]] : []), ["tactics", "戰術"], ["log", "逐拍"], ["players", "球員"], ["map", "落點"], ["about", "說明"]].map(([k, n]) => `<button role="tab" data-tab="${k}">${n}</button>`).join("")}</div><div class="pane" role="tabpanel"></div></aside>`;
    const q = (s) => root.querySelector(s);
    Object.assign(this, { stage: q("#stage"), gl: q("#gl"), vid: q("#vid"), ink: q("#ink"), cals: q("#cals"), card: q(".card"), end: q(".end"), tele: q(".tele"), tl: q("#tl"), pane: q(".pane"), deck: q("#deck"), mini: q(".mini"), tag: q("[data-k=tag]"), rl: q("[data-k=rl]"), clock: q(".clock"), wipe: q("#wipe"), boot: q("#boot"), cap: q(".cap"), now: q("#now"), file: q("#file"), start: q(".begin"), row: q("[data-r=cam]") });
    addEventListener("scroll", () => root.classList.toggle("away", this.paged && scrollY > this.tl.offsetHeight + 22), { passive: true }); // 播放鍵捲到畫面底下去了：畫面角落補一顆
    root.addEventListener("click", (e) => {
      const b = e.target.closest("button,[data-shot]"); if (!b) return; const d = b.dataset;
      if (d.a) act[d.a](); else if (d.see) act.see(d.see); else if (d.flip) act.flip(d.flip); else if (d.cam) act.camera(d.cam === "video" && this.cam === "video" ? "ar" : d.cam); else if (d.from) act.from(+d.from); else if (d.spot) act.spot(...d.spot.split(",").map(Number)); else if (d.rally) act.rally(+d.rally); else if (d.shot) act.shot(+d.shot); else if (d.tab) this.show(d.tab); else if (d.f != null) { this.filter = +d.f; this.show("map"); }
    });
    root.addEventListener("change", (e) => { if (e.target === this.file && this.file.files[0]) act.video(this.file.files[0]), (this.file.value = ""); });
    const seek = (e) => { const r = this.tl.getBoundingClientRect(); act.seek(clamp((e.clientX - r.left - this.pad) / (r.width - 2 * this.pad), 0, 1), e.type !== "pointerup"); };
    this.tl.addEventListener("pointerdown", (e) => { this.tl.setPointerCapture(e.pointerId); this.scrub = true; seek(e); });
    this.tl.addEventListener("pointermove", (e) => { if (this.scrub) seek(e); });
    for (const k of ["pointerup", "pointercancel"]) this.tl.addEventListener(k, () => { if (this.scrub) { this.scrub = false; act.release(); } });
    this.pad = 14; this.calPool = []; this.lineKey = null; if (wins) this.match = new Match(this); this.record = new Record(this); this.show("tactics");
  }

  /** 看實際影片：定格和取景的開關；看 3D 動畫：從哪個鏡頭看 */
  chips() {
    const cam = ([k, n]) => `<button class="chip" data-cam="${k}" aria-pressed="${k === this.cam}">${n}</button>`; if (!this.filming) return [...MODES, ...(this.can ? [["origin", "原機位"]] : [])].map(cam).join("");
    return `${this.cam === "ar" ? [["stop", "精彩球定格"], ["deep", "定格時打開成 3D"], ["full", "完整畫面"]].map(([k, n]) => `<button class="chip tg" data-flip="${k}" aria-pressed="${!!this.flags[k]}">${n}</button>`).join("") : ""}${cam(["video", "和 3D 左右對照"])}`;
  }
  /** 現在在看的是實際影片（疊圖或左右對照），不是 3D 動畫 */
  get filming() { return this.cam === "ar" || this.cam === "video"; }
  flips(S) { this.flags = { stop: S.stop, deep: S.deep, full: S.full }; this.row.innerHTML = this.chips(); }
  /** 後來才拿到原影片 */
  own() { if (this.tab === "about") this.show("about"); }
  /** 沒有影片在手上：請使用者選同一支 */
  choose() { this.tag.textContent = "選同一支影片，球路和數據就會貼上去"; this.tag.style.opacity = 1; setTimeout(() => (this.tag.style.opacity = 0), 4200); this.file.click(); }

  team(k) { const n = this.R.players.filter((p) => p.team === k).map((p) => p.name).filter((s) => s && !/^Player [A-D]$/.test(s)); return `<span>${n.length ? esc(n.join(" / ")) : TEAM[k]}</span>`; }
  name(id) { const p = this.R.byId[id]; if (!p) return "未知球員"; return /^Player [A-D]$/.test(p.name || "Player A") ? `球員 ${id}` : esc(p.name); }

  // ---- 右側／下方面板
  show(tab) {
    this.tab = tab; for (const b of this.root.querySelectorAll("[data-tab]")) b.setAttribute("aria-selected", b.dataset.tab === tab);
    this.pane.innerHTML = { match: () => this.match.html(), tactics: () => this.record.html(), log: () => this.log(), players: () => this.players(), map: () => this.map(), about: () => this.about() }[tab](); this.top(); if (tab === "match") this.match.mount(), this.r && this.match.rally(this.r); if (tab === "tactics") this.record.mount();
  }

  /** 手機直立時是整頁在捲，不然只有這個面板在捲 */
  get paged() { return getComputedStyle(this.pane).overflowY === "visible"; }
  /** 回到這一頁的開頭；整頁在捲的時候，最多捲回分頁列剛好貼著畫面的地方 */
  top() { if (!this.paged) this.pane.scrollTo({ top: 0, behavior: "instant" }); else if (scrollY > this.deck.offsetHeight) scrollTo({ top: this.deck.offsetHeight, behavior: "instant" }); }
  /** 讓面板裡的這一列留在看得到的地方。整頁在捲、而且人還在看上面的按鈕時，不要把頁面捲走 */
  follow(e) {
    const r = e.getBoundingClientRect(), p = this.pane.getBoundingClientRect(); if (this.pane.matches(":hover") && matchMedia("(hover:hover)").matches) return;
    if (!this.paged) return void this.pane.scrollBy({ top: r.top - p.top - p.height / 2 + r.height / 2, behavior: "smooth" });
    const dock = this.deck.offsetHeight, lid = this.stage.offsetHeight + 45; if (scrollY >= dock - 2) scrollTo({ top: Math.max(dock, scrollY + r.top - (lid + innerHeight) / 2 + r.height / 2), behavior: "smooth" });
  }

  log() {
    const r = this.r || this.R.rallies[0], top = Math.max(40, ...r.shots.map((s) => s.speed_mph || 0)), note = Object.fromEntries(story(r).filter((q) => q.kind === "third" || q.kind === "broke").map((q) => [q.s.n, q.kind === "third" ? "第三拍" : "打破丁克"]));
    return r.shots.map((s) => {
      const sub = [];
      if (s.net_clearance_in != null) sub.push(s.net_cord ? "擦網" : `過網 ${small(s.net_clearance_in).join(" ")}`);
      if (s.volley) sub.push("截擊"); if (s.reaction_s != null && s.volley) sub.push(`反應 ${s.reaction_s.toFixed(2)} 秒`); else if (s.contact) sub.push(`擊球高 ${dist(s.contact[2]).join(" ")}`);
      const res = s.result && s.result !== "in_play" ? `（${ending(s.result, this.R.rallies[s.rally])}）` : "";
      return `<button class="shot" data-shot="${this.R.shots.indexOf(s)}" style="--c:${colorOf(s.side)}"><span class="tm n"><b>${s.n}</b>${(s.t - r.start_t).toFixed(1)}</span><span class="bd">${s.player || "?"}</span><span><strong>${TYPE[s.type] || s.type}${res}${note[s.n] ? `<em>${note[s.n]}</em>` : ""}</strong><small>${sub.join(" · ")}</small></span>
        <span class="sp n">${speed(s.speed_mph)[0]}<i style="width:${Math.round((44 * (s.speed_mph || 0)) / top)}px;--h:#${heat(s.speed_mph || 0).getHexString()}"></i></span></button>`;
    }).join("");
  }

  players() {
    const st = this.R.d.player_stats || {};
    return this.R.players.map((p) => {
      const s = st[p.id]; if (!s) return ""; const cell = (v, u, n) => `<div><span class="n">${v}${u && v !== "—" ? `<small>${u}</small>` : ""}</span><span>${n}</span></div>`;
      const tot = Object.values(s.shot_types || {}).reduce((a, b) => a + b, 0) || 1, mix = Object.entries(s.shot_types || {}).sort((a, b) => b[1] - a[1]);
      const err = s.errors == null ? "—" : s.errors, run = s.distance_ft == null ? ["—", ""] : unit.metric ? [(s.distance_ft * FT).toFixed(0), "公尺"] : [s.distance_ft.toFixed(0), "呎"];
      return `<article class="pl" style="--c:${colorOf(p.team)}"><h3><span class="bd">${p.id}</span>${p.wear ? figure(p.wear) : ""}${this.name(p.id)}<small>${TEAM[p.team]} · ${s.shots} 拍</small></h3><div class="kv">
        ${cell(...speed(s.max_speed_mph), "最快球速")}${cell(...speed(s.avg_speed_mph), "平均球速")}${cell(...small(s.avg_net_clearance_in), "平均過網高度")}
        ${cell(...run, "跑動距離")}${cell(s.kitchen_time_pct == null ? "—" : Math.round(s.kitchen_time_pct), "%", "守在網前的時間")}${cell(`${s.winners || 0}<small> / </small>${err}`, "", "致勝 / 失誤")}</div>
        <div class="mix">${mix.map(([k, n], i) => `<i style="flex:${n};opacity:${1 - 0.16 * i}" title="${TYPE[k] || k} ${n}">${n / tot > 0.17 ? (TYPE[k] || k) + " " + n : ""}</i>`).join("")}</div></article>`;
    }).join("");
  }

  map() {
    const f = this.filter, X = (x) => 20 + x * 10, Y = (y) => 26 + y * 10, all = this.R.shots.map((s, i) => [s, i]).filter(([s]) => s.landing && (!f || (f < 0 ? s.rally === (this.r?.i ?? 0) : s.player === f))), many = all.length > 120;
    const dots = all.map(([s, i]) => {
      const end = s.result && s.result !== "in_play", c = colorOf(s.side);
      return `<g data-shot="${i}" style="cursor:pointer">${many ? "" : `<line x1="${X(s.contact[0])}" y1="${Y(s.contact[1])}" x2="${X(s.landing[0])}" y2="${Y(s.landing[1])}" stroke="${c}" stroke-opacity="${f ? 0.4 : 0.16}" stroke-width="1.2"/>`}<circle cx="${X(s.landing[0])}" cy="${Y(s.landing[1])}" r="${many ? 6 : 13}" fill="transparent"/><circle cx="${X(s.landing[0])}" cy="${Y(s.landing[1])}" r="${end ? (many ? 4.6 : 6.5) : many ? 3.2 : 4.6}" fill="${c}" ${many && !end ? 'fill-opacity=".62"' : ""} ${end ? `stroke="#fff" stroke-width="${many ? 1.5 : 2}"` : ""}/></g>`;
    }).join("");
    return `<div class="map"><div class="row" style="padding:0 0 8px">${[[0, "全部"], ...(this.R.rallies.length > 1 ? [[-1, "這一回合"]] : []), ...this.R.players.map((p) => [p.id, this.name(p.id)])].map(([k, n]) => `<button class="chip" data-f="${k}" aria-pressed="${k === f}">${n}</button>`).join("")}</div>
      <svg viewBox="0 0 240 492" role="img" aria-label="每一拍的落點"><rect x="0" y="0" width="240" height="492" rx="8" fill="#0b1f3a"/><rect x="20" y="26" width="200" height="440" fill="#14509e"/><rect x="20" y="176" width="200" height="140" fill="#2f86bb"/>
      <g stroke="#eef4fa" stroke-width="2" fill="none"><rect x="20" y="26" width="200" height="440"/><path d="M20 176h200M20 316h200M120 26v150M120 316v150"/></g><path d="M8 246h224" stroke="#06101c" stroke-width="4"/><path d="M8 246h224" stroke="#fff" stroke-width="1.4"/>${dots}</svg>
      <div class="key"><span><i style="background:var(--near)"></i>${TEAM.near}打的</span><span><i style="background:var(--far)"></i>${TEAM.far}打的</span><span><i style="background:none;box-shadow:inset 0 0 0 2px #fff"></i>決定勝負</span></div>
      <p style="text-align:center;color:var(--mute);font-size:13px;margin-top:6px">點落點可以跳到那一拍；被直接截擊的球沒有落點。</p></div>`;
  }

  about() {
    const m = this.R.meta, r = this.R.rallies, rm = r.map((x) => x.rmse_px).filter((x) => x != null), c = m.calibration || {}, cams = (m.cameras || []).filter((q, i, a) => a.findIndex((v) => Math.hypot(...v.center_ft.map((x, j) => x - q.center_ft[j])) < 6) === i).length, row = (a, b) => `<dt>${a}</dt><dd>${b}</dd>`;
    return `<div class="txt">${window.__NOTE__ ? `<p>${esc(window.__NOTE__)}</p>` : ""}<h3>這些數字怎麼來的</h3><p>程式從一般影片裡找出球場線、球和球員，算出攝影機的位置，再用拋體運動（重力、空氣阻力、彈跳）和匹克球規則，解出每一刻球在三度空間的位置。人物動作來自影片裡的骨架。</p>
      <dl>${row("攝影機", `<span class="n">${cams || "—"}</span> 個機位，球場線吻合 <span class="n">${c.lines_matched == null ? "—" : Math.round(c.lines_matched * 100)}</span>%`)}${row("球可見", `<span class="n">${m.ball_visible == null ? "—" : Math.round(m.ball_visible * 100)}</span>% 的畫面`)}${row("軌跡誤差", `<span class="n">${rm.length ? (rm.reduce((a, b) => a + b, 0) / rm.length).toFixed(2) : "—"}</span> 像素（投影回影片）`)}${row("更新率", `每秒 <span class="n">${Math.round(m.fps || 0)}</span> 格`)}${m.sound ? row("擊球聲", `<span class="n">${m.sound.of}</span> 拍裡聽得到 <span class="n">${m.sound.heard}</span> 拍${m.sound.rest ? `，另外 <span class="n">${m.sound.rest}</span> 拍沒辦法核對` : ""}`) : ""}</dl>
      <h3>可信度</h3><p>標籤上的 ± 是程式估計的一個標準差。單一攝影機看「深度」最不準，所以擊球點前後的位置誤差比左右、高低大；落點因為有地面可以對照，通常準得多。球的轉速沒有量測，畫面上的旋轉只是示意。看不清楚的項目會顯示「—」，不會猜。</p>${m.sound === undefined ? "" : m.sound ? `<h3>用聲音核對</h3><p>每一拍都只從畫面算出來，再拿影片錄到的「啪」聲核對：${m.sound.heard === m.sound.of ? `${m.sound.of} 拍全部聽得到` : `${m.sound.of} 拍裡聽得到 ${m.sound.heard} 拍，其他的可能被別的聲音蓋過`}。如果隨便挑時刻，只會碰巧對上 ${Math.max(1, Math.round(100 * m.sound.chance))}%。時間軸最下面那一排是錄到的聲音，對得上擊球的塗成球隊的顏色。</p>` : "<h3>用聲音核對</h3><p>這段影片沒有聲音，或背景太吵，沒辦法用擊球聲核對。</p>"}
      ${!this.can ? "" : `<h3>實際影片</h3>${this.opts.video ? `<p>球路、落點、球速和戰術紀錄都貼在實際影片上。每一拍的球路顏色是打的那一隊，落點旁邊的數字是第幾拍。想逐格核對 3D 重建，可以左右對照、拖動中間的分界。</p><p><button class="btn" data-see="film">看實際影片</button> <button class="btn" data-cam="video">和 3D 左右對照</button></p>` : `<p>選擇你手機裡的同一支影片，球路、落點、球速和戰術紀錄就會貼在上面。影片只在這台裝置上播放，不會上傳。</p><p><button class="btn" data-see="film">選擇影片</button></p>`}`}
      ${this.opts.back ? `<h3>原始數據</h3><p><a class="btn" href="shots.csv">下載逐拍數據（CSV）</a></p>` : ""}
      <h3>操作</h3><p>實際影片：點一下播放或暫停，左右拖快轉，點兩下看完整畫面。3D 動畫：單指拖曳環繞，兩指縮放與平移，點兩下回到自動鏡頭。鍵盤：空白鍵播放，左右鍵換拍，V 切換影片和 3D，1–8 換鏡頭。</p><p><button class="btn" data-a="unit">換成${unit.metric ? "英制（mph、吋）" : "公制（km/h、公分）"}</button> <button class="btn" data-a="film">存成影片</button></p></div>`;
  }

  // ---- 每幀更新（只在內容改變時動 DOM）
  rally(r) {
    this.r = r; this.rl.innerHTML = this.R.rallies.length > 1 ? `第 <span class="n">${r.i + 1}</span> / <span class="n">${this.R.rallies.length}</span> 回合` : `<span class="n">${r.shots.length}</span> 拍來回`;
    for (const b of this.root.querySelectorAll("[data-r=rally] [data-rally]")) { const on = +b.dataset.rally === r.i; b.setAttribute("aria-pressed", on); if (on) b.parentElement.scrollTo({ left: b.offsetLeft - b.parentElement.clientWidth / 2 + b.offsetWidth / 2, behavior: "smooth" }); }
    this.score(r, false); if (this.tab === "log" || (this.tab === "map" && this.filter < 0)) this.show(this.tab); this.match?.rally(r); this.record.rally(r); this.lineKey = null;
  }

  score(r, after) { if (!this.scored && !this.wins) return; const s = this.wins ? r.won[+after] : after ? r.score_after : r.score_before; for (const k of ["near", "far"]) this.root.querySelector(`[data-s=${k}]`).textContent = s[k]; }

  /** 畫面下面那一條：剛剛這一拍（或這一回合的結果）。資料和字卡一樣，但不蓋住影片 */
  strip(side, id, name, note, [v, u] = []) { const e = this.now; e.style.setProperty("--c", side ? colorOf(side) : "var(--dim)"); e.children[0].textContent = id; e.querySelector("strong").textContent = name; e.querySelector("small").innerHTML = note; e.lastElementChild.innerHTML = v ? `${v}<small>${u}</small>` : ""; }
  shot(s) {
    const c = this.card; c.classList.toggle("off", !s); if (!s) return void this.strip(null, "–", this.r?.partial ? "來回進行中" : "等待發球", this.r ? `<span>這一回合共${num([this.r.shots.length, "拍"])}</span>` : "");
    c.style.setProperty("--c", colorOf(s.side)); c.querySelector(".id").textContent = s.player || "?";
    c.querySelector("strong").textContent = TYPE[s.type] || s.type; c.querySelector(".t1 span").textContent = `第 ${s.n} 拍`;
    const [v, u] = speed(s.speed_mph), t2 = []; c.querySelector(".sp .n").textContent = v; c.querySelector(".sp small").textContent = u;
    if (s.net_clearance_in != null) t2.push(s.net_cord ? "擦網而過" : `過網${num(small(s.net_clearance_in))}`);
    if (s.off_kitchen_ft != null && s.off_kitchen_ft > 0 && s.off_kitchen_ft < 9) t2.push(`離廚房線${num(dist(s.off_kitchen_ft))}`);
    if (s.reaction_s != null && s.volley) t2.push(`反應${num([s.reaction_s.toFixed(2), "秒"])}`); else if (t2.length < 2 && s.contact) t2.push(`擊球高${num(dist(s.contact[2]))}`);
    c.querySelector(".t2").innerHTML = t2.map((x) => `<span>${x}</span>`).join(""); this.strip(s.side, s.player || "?", TYPE[s.type] || s.type, [`第${num([s.n, ""])}/${num([this.R.rallies[s.rally].shots.length, "拍"])}`, ...t2].map((x) => `<span>${x}</span>`).join(""), [v, u]);
    if (this.tab !== "log") return;
    const i = this.R.shots.indexOf(s), e = this.pane.querySelector(`[data-shot="${i}"]`), o = this.pane.querySelector("[aria-current]");
    if (o) o.removeAttribute("aria-current"); if (e) { e.setAttribute("aria-current", "true"); this.follow(e); }
  }

  result(r) {
    this.end.classList.toggle("off", !r); if (r) this.card.classList.add("off"); if (!r) return; this.score(r, true);
    this.end.style.setProperty("--c", r.winner ? colorOf(r.winner) : "var(--dim)"); const s = r.shots.find((x) => x.n === r.decided_by);
    this.end.querySelector("strong").textContent = ending(r.reason, r);
    this.end.querySelector("span").innerHTML = r.winner ? `${TEAM[r.winner]}拿下這一回合${s && this.R.byId[s.player] ? ` · ${this.name(s.player)} ${["winner", "ace"].includes(r.reason) ? "致勝" : "失誤"}` : ""} · ${r.shots.length} 拍` : `${r.shots.length} 拍`;
    const w = words({ kind: "end", e: tactics(r).end }, r); this.strip(w.side, w.player || "–", `${w.name}${w.what ? `：${w.what}` : ""}`, `${r.winner ? `<span>${TEAM[r.winner]}拿下這一回合</span>` : ""}<span>共 ${num([r.shots.length, "拍"])}</span>`, w.unit === "拍" ? [] : [w.value, w.unit]);
  }

  set(key, on, icon) { const b = this.root.querySelector(`.bar [data-a=${key}]`); if (icon) b.innerHTML = svg(icon); if (on != null) { b.setAttribute("aria-pressed", on); b.classList.toggle("on", on); } return b; }
  text(key, s) { this.root.querySelector(`.bar [data-a=${key}]`).textContent = s; }
  playing(on) { this.on = on; this.start.hidden = on || !this.idle; const b = this.set("play", null, on ? "pause" : "play"); this.mini.innerHTML = svg(on ? "pause" : "play"); for (const q of [b, this.mini]) q.setAttribute("aria-label", on ? "暫停" : "播放"); }
  camera(k) {
    this.cam = k; this.row.innerHTML = this.chips(); this.root.classList.toggle("film", this.filming); for (const b of this.root.querySelectorAll(".see button")) b.setAttribute("aria-pressed", (b.dataset.see === "film") === this.filming);
    this.tag.style.opacity = +(k !== "ar"); clearTimeout(this.tagT); if (k === "auto") this.tagT = setTimeout(() => { this.tag.style.opacity = 0; }, 2200); this.tag.textContent = k === "video" ? "左邊影片，右邊 3D" : k === "ar" ? "" : k ? (MODES.find((m) => m[0] === k) || [0, "原機位"])[1] + (k === "auto" ? "鏡頭" : "") : "自由視角";
  }

  /** 影片上的戰術字幕：發球、第三拍掉球還是抽球、丁克打到第幾拍、誰先打破、怎麼結束 */
  caption(q) {
    const key = q ? `${q.kind}${q.s?.n}${q.count ?? ""}` : ""; if (key === this.capKey) return; const c = this.cap, was = this.capKey || ""; this.capKey = key; c.classList.toggle("off", !q); if (!q) return; const w = words(q, this.r);
    c.style.setProperty("--c", w.side ? colorOf(w.side) : "var(--ball)"); c.innerHTML = `${w.player ? `<span class="bd">${w.player}</span>` : ""}<strong>${w.short || w.name}</strong>${w.what ? `<em>${w.what}</em>` : ""}${w.value ? `<b class="n">${w.value}<small>${w.unit}</small></b>` : ""}`;
    c.classList.remove("in", "tick"); void c.offsetWidth; c.classList.add(q.kind === "dinks" && was.startsWith("dinks") ? "tick" : "in"); // 數字往上加的時候只跳一下，不要整條重來
  }
  /** 單位換了：正在顯示的字幕要重寫 */
  renote() { this.capKey = undefined; }
  /** 每一格：戰術分頁的小球場，和還沒開始播時中間的播放鍵 */
  live(t, r, b) { this.record.live(t, r, b); const idle = t <= r.start_t + 0.05 && r.i === 0; if (idle !== this.idle) { this.idle = idle; this.start.hidden = this.on || !idle; } }

  /** 畫面上下要留給按鈕和字幕的高度（像素）；只有一個畫面的時候（hero）下面還有字卡 */
  margins(W) { return document.body.classList.contains("hero") ? [50, 104] : [W < 700 ? 104 : 66, 12]; }

  /** 量測標籤：[{x, y, html, big, ax, ay, w}]，自動錯開 */
  callouts(list, W, H) {
    const [top, foot] = this.margins(W);
    while (this.calPool.length < list.length) { const e = $('<div class="cal"></div>'); this.cals.appendChild(e); this.calPool.push({ e, html: "", w: 0, h: 0 }); }
    let ink = ""; const used = [];
    this.calPool.forEach((p, i) => {
      const c = list[i]; p.e.hidden = !c; if (!c) return;
      if (p.html !== c.html || p.big !== c.big || p.hit !== c.hit) { p.e.innerHTML = p.html = c.html; p.e.classList.toggle("big", !!(p.big = c.big)); p.e.classList.toggle("hit", !!(p.hit = c.hit)); p.w = p.e.offsetWidth; p.h = p.e.offsetHeight; }
      if (c.hit) { const pop = 1 + 0.5 * Math.exp(-c.age * 14), x = clamp(c.x + (c.side < 0 ? -12 - p.w : 12), 4, W - p.w - 4), y = clamp(c.y - p.h * 0.5 - 6 - 10 * (1 - Math.exp(-c.age * 5)), top - 6, H - p.h - foot + 4); used.push({ x, y, w: p.w, h: p.h }); p.e.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) scale(${pop.toFixed(3)})`; p.e.style.opacity = c.w; return; }
      const left = c.side < 0, gap = c.gap || 30; const x = clamp(c.x + (left ? -gap - p.w : gap), 8, W - p.w - 8), lo = top, hi = Math.max(lo, H - p.h - foot), want = clamp(c.y + (c.dy || 0) - p.h / 2, lo, hi);
      const near = used.filter((u) => x < u.x + u.w + 6 && x + p.w + 6 > u.x), free = (v) => v >= lo && v <= hi && near.every((u) => v >= u.y + u.h + 5 || v + p.h + 5 <= u.y);
      const y = [want, ...near.flatMap((u) => [u.y - p.h - 6, u.y + u.h + 6])].filter(free).sort((a, b) => Math.abs(a - want) - Math.abs(b - want))[0] ?? want; // 最近、沒被佔、也不會被下方卡片蓋住的位置
      used.push({ x, y, w: p.w, h: p.h }); p.e.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px)`; p.e.style.opacity = c.w;
      const ex = c.x < x ? x : c.x > x + p.w ? x + p.w : c.x, ey = y + p.h / 2; ink += `<path d="M${c.x.toFixed(1)} ${c.y.toFixed(1)}L${ex.toFixed(1)} ${ey.toFixed(1)}" stroke="#fff" stroke-opacity="${(0.65 * c.w).toFixed(2)}" stroke-width="1.3"/>`;
    });
    if (this.inkHTML !== ink) this.ink.innerHTML = this.inkHTML = ink;
  }

  /** 時間軸：球的高度曲線 */
  timeline(t, r) {
    const c = this.tl, dpr = Math.min(3, window.devicePixelRatio || 1), W = c.clientWidth, H = c.clientHeight, x = this.ctx || (this.ctx = c.getContext("2d")), key = `${r.i}|${W}|${H}|${dpr}`;
    if (!W) return;
    const X = (q) => this.pad + ((q - r.start_t) / (r.end_t - r.start_t)) * (W - 2 * this.pad);
    if (key !== this.lineKey) {
      this.lineKey = key; c.width = W * dpr; c.height = H * dpr; const o = this.base = document.createElement("canvas"); o.width = c.width; o.height = c.height; const g = o.getContext("2d"); g.scale(dpr, dpr);
      const top = Math.max(7, ...r.segs.map((s) => Math.max(s.c[0][2], this.R.ball((s.t0 + s.t1) / 2)?.p[2] || 0))), heard = r.sound, base = H - (heard ? 23 : 15), Y = (z) => base - (z / (top * 1.08)) * (base - 12), pts = [];
      const css = getComputedStyle(document.documentElement), team = (s) => css.getPropertyValue(`--${s.side}`);
      if (heard) { // 影片錄到的聲音，高的就是「啪」；和擊球對得上的塗成那一隊的顏色
        const w = 3, n = Math.floor((W - 2 * this.pad) / w), dt = (r.end_t - r.start_t) / n;
        for (let i = 0; i < n; i++) {
          const q = r.start_t + i * dt, a = Math.round(100 * (q - heard.t0)), b = Math.round(100 * (q + dt - heard.t0)), hit = r.shots.find((s) => s.sound_ms != null && s.t + s.sound_ms / 1000 >= q && s.t + s.sound_ms / 1000 < q + dt); let v = 0;
          for (let k = Math.max(0, a - (hit ? 2 : 0)); k < b + (hit ? 2 : 0) && k < heard.v.length; k++) v = Math.max(v, parseInt(heard.v[k], 36));
          const h = 1 + 11 * (v / 35) ** 1.3; g.fillStyle = hit ? team(hit) : "rgba(160,200,255,.36)"; g.fillRect(this.pad + i * w, H - 1 - h, w - 1, h);
        }
      }
      for (let i = 0; i <= W - 2 * this.pad; i++) { const q = r.start_t + (i / (W - 2 * this.pad)) * (r.end_t - r.start_t), b = this.R.ball(q); if (b) pts.push([this.pad + i, Y(b.p[2]), b.mph]); }
      g.strokeStyle = "rgba(160,200,255,.16)"; g.lineWidth = 1; g.beginPath(); g.moveTo(this.pad, base + 0.5); g.lineTo(W - this.pad, base + 0.5); g.stroke();
      for (const { from, to, count } of tactics(r).exchanges) { // 丁克對打的區段
        const a = X(r.shots[from - 1].t) - 6, w = X(r.shots[to - 1].t) + 6 - a; g.fillStyle = "rgba(232,255,60,.075)"; g.fillRect(a, 3, w, base - 3); g.fillStyle = "rgba(232,255,60,.55)"; g.fillRect(a, 3, w, 1.5);
        if (w > 40) g.fillStyle = "#c9d489", g.font = '600 11px "PingFang TC",sans-serif', g.textAlign = "left", g.fillText(w > 62 ? `丁克 ${count} 拍` : "丁克", a + 5, 16);
      }
      g.setLineDash([3, 4]); g.strokeStyle = "rgba(160,200,255,.34)"; const ny = Y(netHeight(10)); g.beginPath(); g.moveTo(this.pad, ny); g.lineTo(W - this.pad, ny); g.stroke(); g.setLineDash([]);
      g.fillStyle = "#7f95ad"; g.font = `500 11px "PingFang TC",sans-serif`; g.textAlign = "right"; g.lineWidth = 3; g.strokeStyle = "#0b1728"; g.strokeText("網高", W - this.pad, ny - 5); g.fillText("網高", W - this.pad, ny - 5); g.textAlign = "left"; g.lineWidth = 1; g.strokeStyle = "rgba(160,200,255,.3)";
      if (pts.length > 1) {
        const gr = g.createLinearGradient(0, 10, 0, base); gr.addColorStop(0, "rgba(120,180,255,.34)"); gr.addColorStop(1, "rgba(120,180,255,.02)"); g.beginPath(); g.moveTo(pts[0][0], base); pts.forEach((p) => g.lineTo(p[0], p[1])); g.lineTo(pts[pts.length - 1][0], base); g.fillStyle = gr; g.fill();
        g.lineWidth = 1.8; g.lineJoin = "round"; for (let i = 1; i < pts.length; i++) { g.strokeStyle = `#${heat(pts[i][2]).getHexString()}`; g.globalAlpha = 0.75; g.beginPath(); g.moveTo(pts[i - 1][0], pts[i - 1][1]); g.lineTo(pts[i][0], pts[i][1]); g.stroke(); } g.globalAlpha = 1;
      }
      for (const b of r.bounces) { g.fillStyle = b.in === false ? "#ff5a5a" : "rgba(220,232,246,.75)"; g.beginPath(); g.moveTo(X(b.t), base - 1); g.lineTo(X(b.t) - 3.4, base + 5); g.lineTo(X(b.t) + 3.4, base + 5); g.fill(); }
      const mark = new Set(story(r).filter((q) => q.kind !== "dinks" && q.kind !== "serve").map((q) => q.s.n)); // 第三拍、打破丁克、決定勝負的那一拍：外面多一圈
      for (const s of r.shots) { const x0 = X(s.t), y0 = Y(s.contact ? s.contact[2] : 3); g.fillStyle = team(s); g.beginPath(); g.arc(x0, y0, 4.4, 0, 7); g.fill(); g.lineWidth = 1.5; g.strokeStyle = "#0b1728"; g.stroke(); if (mark.has(s.n)) g.beginPath(), g.arc(x0, y0, 7, 0, 7), (g.strokeStyle = "#fff"), g.stroke(); }
    }
    x.setTransform(1, 0, 0, 1, 0, 0); x.clearRect(0, 0, c.width, c.height); x.drawImage(this.base, 0, 0); x.scale(dpr, dpr);
    const px = X(clamp(t, r.start_t, r.end_t)); x.fillStyle = "rgba(11,23,40,.5)"; x.fillRect(px, 0, W - px, H - 14); x.strokeStyle = "#e8ff3c"; x.lineWidth = 2; x.beginPath(); x.moveTo(px, 5); x.lineTo(px, H - 9); x.stroke(); x.fillStyle = "#e8ff3c"; x.beginPath(); x.arc(px, 6, 4.5, 0, 7); x.fill();
    if (W < 640) { const s = `${(t - r.start_t).toFixed(1)} 秒`, right = px > W - 70; x.font = `600 15px "Barlow Condensed","PingFang TC",sans-serif`; x.textAlign = right ? "right" : "left"; const w = x.measureText(s).width; x.fillStyle = "rgba(11,23,40,.92)"; x.beginPath(); x.roundRect(px + (right ? -15 - w : 5), 0, w + 10, 19, 5); x.fill(); x.fillStyle = "#e8ff3c"; x.fillText(s, px + (right ? -10 : 10), 14); }
    c.setAttribute("aria-valuenow", (t - r.start_t).toFixed(1));
    const a = (t - r.start_t).toFixed(1), b = (r.end_t - r.start_t).toFixed(1); if (this.ck !== a + b) { this.ck = a + b; this.clock.innerHTML = `<b>${a}</b> / ${b} 秒`; }
  }

  telemetry(t, b) {
    if (this.tele.offsetParent === null) return; const f = Math.round(t * this.R.fps); if (this.tf === f) return; this.tf = f;
    this.tele.innerHTML = b ? `ballAt(f${String(f).padStart(4, "0")})<br>[${((b.p[0] - 10) * FT).toFixed(2)}, ${((22 - b.p[1]) * FT).toFixed(2)}, ${(b.p[2] * FT).toFixed(2)}] m<br><b>${speed(b.mph).join(" ")}</b>` : "";
  }
}
export { pmDist, pmSmall };
