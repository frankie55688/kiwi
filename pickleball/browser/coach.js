// AI 教練：把這一場的數字排成文字交給 Claude，請它用中文講評。只送數字，不送影片、檔名或任何名字。
// 講評裡的「第 12 拍」會變成按鈕，按下去影片就倒回那一拍。

import { TEAM, TYPE, tactics } from "./tactics.js";
import { games, hinted } from "./score.js";

const WHY = { winner: "致勝球", ace: "發球直接得分", net: "失誤：沒過網", out: "失誤：出界", serve_fault: "發球失誤", two_bounce_fault: "違反兩跳規則", kitchen_fault: "廚房區犯規", unknown: "結果沒拍到" };
const MOST = 240; // 最多列幾拍，再多就只列回合結果
const kmh = (v) => Math.round(v * 1.609), cm = (ft) => Math.round(ft * 30.48), m = (ft) => (ft * 0.3048).toFixed(1), sd = (v) => (v > 0 ? `±${Math.max(1, Math.round(v))}` : "");

/** 球員 id 在時刻 t 的位置（呎）；沒看到就 null */
function feet(r, id, t) {
  const list = r.player_tracks?.[id]; if (!list?.length) return null; const f = t * r.meta.fps; let a = 0, b = list.length;
  while (a < b) { const k = (a + b) >> 1; if (list[k][0] <= f) a = k + 1; else b = k; }
  const p = list[Math.max(0, a - 1)], q = list[Math.min(a, list.length - 1)], z = Math.abs(p[0] - f) <= Math.abs(q[0] - f) ? p : q; return Math.abs(z[0] - f) > 0.6 * r.meta.fps ? null : [z[1], z[2]];
}
const short = (s) => !!s.landing && s.landing[1] > 22 === (s.side === "near"); // 落在自己這邊：沒過網
/** 落點：前後與左右（左右是從打球的人看出去的方向） */
function where(s) {
  if (!s.landing) return ""; if (short(s)) return "沒過網"; const [x, y] = s.landing, d = Math.abs(y - 22), u = s.side === "near" ? x : 20 - x;
  return `${s.landing_in === false ? (s.result === "in_play" ? "壓線" : "出界") : d <= 7 ? "廚房區" : d < 14.5 ? "中場" : "底線附近"}${u < 6.7 ? "左" : u > 13.3 ? "右" : "中"}`; // 落在線外一點點但雙方繼續打：壓線
}

/** 一個回合的戰術紀錄 → 一行字 */
function plan(q) {
  const t = tactics(q), who = (e) => `球員 ${e.player ?? "不明"}`, pace = (e) => (e.speed_mph == null ? "" : ` ${kmh(e.speed_mph)} 公里／時`), won = (e) => (e.won == null ? "" : e.won ? "，後來拿下這一回合" : "，後來沒拿下"), bits = [];
  if (t.third) bits.push(`第三拍 ${who(t.third)} 打${{ drop: "掉球", drive: "抽球", lob: "高吊球" }[t.third.kind]}${pace(t.third)}${won(t.third)}`); if (t.dinks) bits.push(`丁克共 ${t.dinks} 拍`);
  for (const x of t.exchanges) bits.push(`第 ${x.from}–${x.to} 拍丁克對打 ${x.count} 拍${x.broken_by ? `，${who(x.broken_by)} 在第 ${x.broken_by.shot} 拍用${TYPE[x.broken_by.type] || x.broken_by.type}${pace(x.broken_by)} 先打破${won(x.broken_by)}` : ""}`);
  if (t.end) bits.push(t.end.kind === "winner" ? `${who(t.end)} 致勝` : `${who(t.end)} ${t.end.forced ? "被逼出失誤" : "自己失誤（非受迫）"}`); return bits.join("；") || "沒有可以記的";
}

/** 整場的數字 → 給模型看的文字。r.fixed：使用者改過的比分 */
export function sheet(r) {
  const d = r.rallies.length > 1 ? games(r.rallies, r.meta.match, hinted(r.rallies, r.fixed)) : null;
  const ids = r.players.map((p) => +p.id), team = Object.fromEntries(r.players.map((p) => [+p.id, p.team])), out = []; let left = MOST;
  out.push("【球員】"); for (const id of ids) {
    const s = r.player_stats?.[id]; if (!s?.shots) { out.push(`球員 ${id}（${TEAM[team[id]]}）：沒有擊球`); continue; }
    const kinds = Object.entries(s.shot_types).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${TYPE[k] || k} ${n}`).join("、"), bits = [`${s.shots} 拍（${kinds}）`];
    if (s.avg_net_clearance_in != null) bits.push(`平均過網 ${Math.round(s.avg_net_clearance_in * 2.54)} 公分`); if (s.kitchen_time_pct != null) bits.push(`站在網前的時間 ${Math.round(s.kitchen_time_pct)}%`); if (s.distance_ft) bits.push(`移動 ${Math.round(s.distance_ft * 0.3048)} 公尺`);
    if (s.winners) bits.push(`致勝球 ${s.winners}`); if (s.errors) bits.push(`失誤 ${s.errors}`); out.push(`球員 ${id}（${TEAM[team[id]]}）：${bits.join("，")}`);
  }
  if (r.meta.match) {
    const won = (k) => r.rallies.filter((q) => q.winner === k).length, none = r.rallies.filter((q) => !q.winner).length, { parts, found } = r.meta.match, vague = (k) => parts.filter((p) => p.unsure.includes(k)).flatMap((p) => Array.from({ length: p.rallies[1] }, (_, i) => p.rallies[0] + i + 1)).join("、");
    out.push("", `【整場】${r.rallies.length} 個回合，${TEAM.near}拿下 ${won("near")}，${TEAM.far}拿下 ${won("far")}${none ? `，${none} 個沒拍到結果` : ""}。${found > r.rallies.length ? `影片裡總共有大約 ${found} 個回合，其他的還沒分析。` : ""}`);
    for (const k of ["near", "far"]) if (vague(k)) out.push(`第 ${vague(k)} 回合：分不清楚${TEAM[k]}的兩個人，那幾個回合裡這一隊的球員編號可能對調。`);
  }
  if (d) out.push("", `【比分】從發球權和輸贏推出來的，不一定全對：${d.games.map((g) => `第 ${g.n} 局（第 ${g.first + 1} 到 ${g.first + g.count} 回合）${TEAM.near} ${g.after[0]} 比 ${g.after[1]} ${TEAM.far}，${g.winner ? `${TEAM[g.winner]}贏` : "還沒打完"}`).join("；")}。`);
  r.rallies.forEach((q, i) => {
    const p = d?.points[i], won = p ? p.winner : q.winner, last = q.shots.find((s) => s.n === q.decided_by), how = won === q.winner ? `${WHY[q.reason] || q.reason}${last ? `（第 ${last.n} 拍，球員 ${last.player ?? "不明"}）` : ""}` : "怎麼結束的沒拍清楚", end = won ? `${TEAM[won]}拿下${p?.point ? "並得 1 分" : ""}，${how}` : "結果不明";
    out.push("", `【第 ${i + 1} 回合】${p?.sure > 0.6 ? `第 ${p.game} 局 ${p.before.join(" 比 ")}，` : ""}${q.shots.length} 拍，${Math.round(q.duration_s ?? q.end_t - q.start_t)} 秒，${q.server ? `球員 ${q.server} 發球，` : ""}${end}${q.partial ? "（只拍到一部分）" : ""}`);
    out.push(`戰術：${plan(q)}`); if (left < q.shots.length) return; left -= q.shots.length; out.push(`拍 | 球員 | 球種 | 球速 | 過網 | 擊球高 | 怎麼接 | 反應 | 落點 | 落點離對手 | 離廚房線 ${ids.join("/")}`);
    for (const s of q.shots) {
      const land = s.landing, foes = land && !short(s) && (s.landing_in || s.result === "in_play") ? ids.filter((id) => team[id] !== s.side).map((id) => feet(r, id, s.landing_t ?? s.t)).filter(Boolean).map((p) => Math.hypot(p[0] - land[0], p[1] - land[1])) : [];
      const spots = ids.map((id) => { const p = feet(r, id, s.t); return p ? m(team[id] === "near" ? p[1] - 29 : 15 - p[1]) : "?"; }).join("/");
      out.push([s.n, s.player ?? "?", TYPE[s.type] || s.type, s.speed_mph == null ? "" : `${kmh(s.speed_mph)}${sd((s.speed_sd_mph || 0) * 1.609)}`, s.net_clearance_in == null ? "" : `${Math.round(s.net_clearance_in * 2.54)}${sd((s.net_clearance_sd_in || 0) * 2.54)}${s.net_cord ? "擦網" : ""}`,
        s.contact ? cm(s.contact[2]) : "", s.volley == null ? "" : s.volley ? "凌空" : "彈地後", s.reaction_s == null ? "" : s.reaction_s.toFixed(2), where(s), foes.length ? m(Math.min(...foes)) : "", spots].join(" | "));
    }
  });
  if (left < MOST && r.rallies.reduce((n, q) => n + q.shots.length, 0) > MOST) out.push("", "（太長了，有些回合只列結果。）");
  return out.join("\n");
}

/** 第一次講評的請求。who：講給哪位球員聽（0 = 全部人） */
export function brief(r, who = 0) {
  const many = r.rallies.length > 1, cite = many ? "「第 2 回合第 12 拍」" : "「第 12 拍」", mine = r.players.find((p) => +p.id === who);
  return `你是匹克球教練，要講評${r.meta.match ? "一場" : "一段"}雙打。下面的數字是程式從影片算出來的；你看不到影片。

用台灣的繁體中文，口語、直接、像在場邊跟球友說話。不要開場白，不要客套，不要誇張。${mine ? `
這次是講給球員 ${who}（${TEAM[mine.team]}）聽：用「你」稱呼球員 ${who}，重點放在這個人的球和站位，再講搭檔和對手怎麼影響。` : ""}

照這個格式寫，總共 ${r.rallies.length > 6 ? "350 到 550" : "250 到 400"} 字：
## ${r.rallies.length > 6 ? "這場怎麼打的" : many ? "這幾分怎麼打的" : "這一分怎麼打的"}
兩到四句，講清楚${many ? "雙方的打法、分數主要是怎麼來的" : "怎麼從僵持走到結束"}。
## 關鍵的一拍
挑一到兩拍，說明它好在哪裡或壞在哪裡，用數字佐證。
## 下次可以練
兩到三點，每點一行、用「- 」開頭：練什麼、怎麼練、做到什麼程度算好。要對得上這場真的出現的問題。

規定：
- 提到某一拍時，一定完整寫成${cite}，一次一拍，不要寫成「第 12、13 拍」。讀的人可以點它看回放。
- 只能根據下面的數字。看不出來的事（旋轉、意圖、體能、球員是誰）不要猜。
- 「±」是誤差，差距比誤差小就不要比較。球種是程式判斷的，偶爾會錯。樣本很少時，不要說成這個人的習慣。
- 除了上面的標題和「- 」，不要用粗體、表格、表情符號或其他標記。

欄位說明：「戰術」是程式照規則整理的：掉球是從後場輕輕放進對方廚房區，抽球是從後場平平打快，丁克是在網前輕輕放進對方廚房區，先打破是丁克對打時第一個改打快球的人。球速是離拍時的公里／時；過網是球越過網子時高出網頂幾公分；擊球高是公分；反應是對手擊球後隔幾秒打到；落點的左右是從打球的人看出去的方向；落點離對手是落地時離最近的對手幾公尺；離廚房線是擊球當下每位球員離自己的廚房線幾公尺，0 附近是站在網前，5 左右是在底線，負的是踩進廚房區。${r.meta.match ? "橘隊、綠隊和球員編號整場都是同一批人，中間換過場地也一樣。拿下幾個回合不等於比分：只有發球方贏的回合才得分。" : "橘隊是靠近鏡頭的一隊，綠隊在對面。"}

${sheet(r)}`;
}
/** 追問 */
export const follow = (q) => `球友追問：${q}\n\n用同樣的語氣回答，150 字以內，不用標題。只根據前面的數字；數字看不出來的就直說看不出來。和這段比賽、匹克球無關的問題，請對方問這場的事。`;

/** 模型寫的字 → 網頁元素。一律當純文字；「第 N 拍」變成按鈕 */
export function write(text, rallies, go) {
  const make = (tag, s) => { const e = document.createElement(tag); e.append(...link(s, rallies, go, near)); return e; }, near = { i: rallies.length === 1 ? 0 : -1 }, out = []; let ul = null;
  for (const line of text.replace(/\*\*|__|`/g, "").split("\n")) {
    const s = line.trim(); if (!s) { continue; } const h = /^#+\s*(.+)/.exec(s), li = /^(?:[-*•]|\d+[.、)])\s*(.+)/.exec(s);
    if (h) { ul = null; out.push(make("h3", h[1])); } else if (/^#+$/.test(s) || s === "-") continue; else if (li) { if (!ul) out.push((ul = document.createElement("ul"))); ul.append(make("li", li[1])); } else { ul = null; out.push(make("p", s)); }
  }
  return out;
}
function link(s, rallies, go, near) {
  const out = []; let at = 0;
  for (const m of s.matchAll(/第\s*(\d+)\s*回合(?:的)?(?:第\s*(\d+)\s*拍)?|第\s*(\d+)\s*拍/g)) {
    if (m[1]) near.i = m[1] - 1; const n = +(m[2] || m[3] || 0), i = near.i, ok = n && rallies[i]?.shots.some((q) => q.n === n); if (!ok) continue; // 只有真的有這一拍才變成按鈕
    const b = document.createElement("button"); b.type = "button"; b.className = "shot"; b.textContent = m[0].replace(/\s+/g, " "); b.onclick = () => go(i, n, b); out.push(s.slice(at, m.index), b); at = m.index + m[0].length;
  }
  return [...out, s.slice(at)];
}
