// 整場的分局和比分。影片裡沒有人報分，但是規則很嚴格：誰發球、第幾發、站右邊還是左邊發，都由前面每一分的輸贏決定。
// 所以把每個回合看到的（哪一隊發球、哪一位、站哪邊、誰拿下）放在一起，找出最說得通的一條路，就知道是第幾局、幾比幾。
// 沒看到結果的回合，用後面的發球權補；漏掉的回合、看錯的輸贏也算進去；沒有把握的會標出來。檢視器和手機網頁都用這一份。
import { TEAM, HOW, TYPE, tactics } from "./tactics.js";

const SIDES = ["near", "far"], KIND = { drop: "掉球", drive: "抽球", lob: "高吊" };
/** 常見的打法：幾分一局、是不是每球得分；like：大概多常見 */
const FORMS = [{ to: 11, like: 0.9 }, { to: 15, like: 0.04 }, { to: 21, like: 0.01 }, { to: 11, rally: true, like: 0.01 }, { to: 15, rally: true, like: 0.02 }, { to: 21, rally: true, like: 0.02 }];
const MID = { 11: 6, 15: 8, 21: 11 }; // 決勝局打到幾分要換場地

// 狀態：兩隊幾分、誰發球 s、第幾發 n（0、1）、站右邊還是左邊發 p、兩隊各是誰在 0 分時站右邊 r（單打和每球得分：r 是「分數是單數還是雙數」差多少）
const pack = (a, b, s, n, p, r) => (a << 10) | (b << 5) | (s << 4) | (n << 3) | (p << 2) | r, A = (q) => q >> 10, B = (q) => (q >> 5) & 31, S = (q) => (q >> 4) & 1, N = (q) => (q >> 3) & 1, P = (q) => (q >> 2) & 1;
const over = (q, F) => Math.max(A(q), B(q)) >= F.to && Math.abs(A(q) - B(q)) > 1;
/** 這一分由 w 隊拿下之後 */
function next(q, w, F) {
  let a = A(q), b = B(q), s = S(q), n = N(q), p = P(q); const r = q & 3; if ((F.rally || w === s) && Math.max(a, b) < 31) w ? b++ : a++;
  if (!F.two) (s = w), (p = ((w ? b : a) + (r >> w)) & 1); else if (w === s) p ^= 1; else if (!n) (n = 1), (p ^= 1); else (s = w), (n = 0), (p = 0);
  return pack(a, b, s, n, p, r);
}
const openings = (F) => [0, 1].flatMap((s) => (F.two ? [0, 1, 2, 3].map((r) => pack(0, 0, s, 1, 0, r)) : [pack(0, 0, s, 0, 0, 0)])); // 雙打每一局的第一位發球員算「第二發」

/** 從一個回合看到了什麼 → 每一種情況有多說得通 */
function clues(r, team, fix) {
  const serve = r.shots[0]?.role === "serve" ? r.shots[0] : null, on = r.serving ? SIDES.indexOf(r.serving) : -1, who = on >= 0 && r.server != null ? team[on].indexOf(r.server) : -1, hand = on ? -1 : 1; let lean = 0; // lean > 0：站右邊發
  if (serve && on >= 0) { // 站在中線的哪一邊，球又飛向哪一個對角
    if (serve.contact) lean += Math.max(-2.5, Math.min(2.5, (1.2 * hand * (serve.contact[0] - 10)) / Math.hypot(1, serve.contact_sd_ft || 1)));
    if (serve.landing) lean += Math.max(-4, Math.min(4, (-2 * hand * (serve.landing[0] - 10)) / Math.hypot(0.7, serve.landing_sd_ft || 0.5)));
  }
  const right = 1 / (1 + Math.exp(-lean)), side = [0.02 + 0.96 * right, 0.98 - 0.96 * right], won = fix?.winner ?? (r.inferred ? null : r.winner), w = won ? SIDES.indexOf(won) : -1, sure = fix?.winner ? 1 - 1e-9 : 0.94;
  return { on, who, side, two: team[on]?.length > 1, vague: !!r.vague?.includes(r.serving), at: fix?.score, w: w < 0 ? [0.5, 0.5] : w ? [1 - sure, sure] : [sure, 1 - sure] };
}
function fits(q, c, F) {
  const s = S(q); let v = c.on < 0 ? 1 : c.on === s ? 0.985 : 0.015;
  if (c.on === s) { v *= 2 * c.side[P(q)]; if (F.two && c.who >= 0) { const right = (((q & 3) >> s) & 1) ^ ((s ? B(q) : A(q)) & 1); v *= 2 * ((P(q) ? 1 - right : right) === c.who ? (c.vague ? 0.6 : 0.94) : c.vague ? 0.4 : 0.06); } }
  return v;
}

/** 使用者說這個回合開始前是幾比幾：就照他說的，從這裡接著算（誰站哪邊不變） */
const told = (q, at) => (!at || (A(q) === at[0] && B(q) === at[1]) ? [q, 1] : [pack(...at, S(q), N(q), P(q), (q & 3) ^ ((A(q) ^ at[0]) & 1) ^ (((B(q) ^ at[1]) & 1) << 1)), 1e-6]);

/** 一層一層往後推。每一層：q 狀態、f 機率、edge 所有的走法 [從哪裡, 到哪裡, 機率, 走法（誰拿下；+4＝接著開新的一局）]。keep：要不要留著走法 */
function layer(L, out, keep) {
  const id = new Map(), q = [], f = []; let edge = [];
  L.q.forEach((from, i) => out(from, (to, w, c = 0) => { if (!(w > 0)) return; let j = id.get(to); if (j == null) id.set(to, (j = q.push(to) - 1)), f.push(0); f[j] += L.f[i] * w; if (keep) edge.push([i, j, w, c]); }));
  const sum = f.reduce((a, v) => a + v, 0) || 1e-300, least = (keep ? 1e-7 : 1e-5) * sum, to = []; let n = 0; f.forEach((v, j) => (to[j] = v > least ? n++ : -1)); // 太不可能的丟掉
  if (keep) edge = edge.filter((e) => to[e[1]] >= 0).map(([i, j, w, c]) => [i, to[j], w, c]); return { q: q.filter((_, j) => to[j] >= 0), f: f.filter((_, j) => to[j] >= 0).map((v) => v / sum), edge, sum, log: L.log + Math.log(sum) };
}

/** 照某一種打法走一遍 → 每一層；keep：要不要留著走法（決定用哪一種打法之後才需要） */
function walk(all, F, start, keep) {
  const open = openings(F), fresh = new Set(open), first = { q: [], f: [], log: Math.log(F.like) }, add = (q, w) => { first.q.push(q); first.f.push(w); };
  const loose = (a, b, w = 1) => { for (const s of [0, 1]) for (const n of F.two ? [0, 1] : [0]) for (const r of [0, 1, 2, 3]) for (const p of F.two ? [0, 1] : [((s ? b : a) + (r >> s)) & 1]) { const q = pack(a, b, s, n, p, r); if (start || !fresh.has(q)) add(q, (0.3 * w) / 28); } };
  if (start) loose(...start); else { // 多半從一局的開頭拍起；不是的話就從 0 比 0 算起，除非使用者說了後面某個回合是幾比幾：從那裡倒著推
    open.forEach((q) => add(q, 0.7 / open.length)); const k = all.findIndex((r) => r.c.at), at = all[k]?.c.at, far = Math.max(k, all[k]?.nth ?? 0), from = [];
    if (at && far < 60) for (let a = Math.max(0, at[0] - far); a <= at[0]; a++) for (let b = Math.max(0, at[1] - far); b <= at[1]; b++) if (at[0] - a + at[1] - b <= far) from.push([a, b]); if (!from.length) from.push([0, 0]); for (const [a, b] of from) loose(a, b, 1 / from.length);
  }
  const renew = (q, w, c, quit, push) => { if (over(q, F)) for (const o of open) push(o, w / open.length, c | 4); else { push(q, w * (1 - quit), c); if (quit) for (const o of open) push(o, (w * quit) / open.length, c | 4); } };
  const L = [layer(first, (q, push) => push(q, 1), keep)], at = [], go = (w, hold, quit) => L.push(layer(L.at(-1), (q, push) => { for (const e of [0, 1]) renew(next(q, e, F), w[e] * (1 - hold), e, quit, push); if (hold) push(q, hold, 2); }, keep));
  if (!start) for (let i = 0; i < Math.min(24, all[0].nth || 0); i++) go([0.5, 0.5], 0.03, 0); // 前面還有沒分析的回合
  const see = (r, more = () => 1) => { L.push(layer(L.at(-1), (q, push) => { const [to, w] = told(q, r.c.at); push(to, w * fits(to, r.c, F) * more(q)); }, keep)); at.push(L.length - 1); };
  see(all[0]);
  all.forEach((r, k) => {
    const to = all[k + 1], gap = to ? to.t0 - r.t1 : 0, quit = gap < 60 ? 0.002 : gap < 150 ? 0.01 : 0.03;
    go(r.c.w, 0.01, to ? quit : 0); if (!to) return; // 1 %：重打，或不是真的一分
    const blind = to.nth != null && r.nth != null, lost = blind ? Math.max(0, Math.min(24, to.nth - r.nth - 1)) : Math.min(8, Math.max(0, Math.round((gap - 25) / 25))); // 中間漏掉幾個回合
    for (let i = 0; i < lost; i++) go([0.5, 0.5], blind ? 0.03 : 0.5, 0); go([0.5, 0.5], 1 - (gap < 8 ? 0.004 : gap < 22 ? 0.01 : gap < 35 ? 0.05 : 0.25), 0); // 隔得越久，越可能有一個回合沒找到
    const swap = to.turned !== r.turned, unsure = to.loose || r.loose, turn = (q) => { const v = fresh.has(q) ? 0.75 : A(q) + B(q) <= lost + 1 ? 0.4 : Math.max(A(q), B(q)) === MID[F.to] ? 0.1 : 0.003, u = unsure ? 0.7 * v + 0.15 : v; return swap ? u : 1 - u; }; // 換場地：多半是換了一局
    see(to, turn);
  });
  return { L, at, log: L.at(-1).log, fresh };
}

/**
 * 整場 → {form, games, points}。
 * points[k]：第 k 個回合 {game 第幾局（從 1 開始）, nth 這一局的第幾個回合, before、after：[橘隊, 綠隊] 幾分, serving, server 第幾發（1、2；單打和每球得分是 null）, winner, how: "seen"（看到的）| "rule"（從發球權推的）| "clash"（看到的和發球權不合，照發球權）| "fix"（使用者說的）, point 有沒有得分, sure 比分有幾成把握}
 * games[i]：{n, first, count, before, after, winner（打完了才有）, whole 是不是從 0 比 0 開始, sure}
 * hint：{start: [橘隊, 綠隊] 影片開始時幾分, fix: {第幾個回合: {winner, score}}}，使用者自己填的。
 */
export function games(rallies, match, hint = {}) {
  const parts = match?.parts ?? [], part = rallies.map((_, i) => parts.find((p) => i >= p.rallies[0] && i < p.rallies[0] + p.rallies[1]) ?? {}), team = SIDES.map((k) => [...new Set(rallies.flatMap((r) => r.shots.filter((s) => s.side === k && s.player != null).map((s) => s.player)))].sort((a, b) => a - b).slice(0, 2));
  if (!rallies.length) return { form: { to: 11 }, games: [], points: [] };
  const all = rallies.map((r, i) => ({ t0: r.start_t, t1: r.end_t, nth: part[i].order ?? null, turned: !!part[i].turned, loose: !!part[i].unsure?.includes("ends"), c: clues({ ...r, vague: part[i].unsure }, team, hint.fix?.[i]) })), two = team.some((q) => q.length > 1);
  for (let i = 1; i < all.length; i++) if (part[i] === part[i - 1] && all[i].nth != null) all[i].nth = all[i - 1].nth = null; // 同一段裡的幾個回合是連著的
  const forms = FORMS.map((F) => ({ ...F, two: two && !F.rally })), best = forms.map((F) => [walk(all, F, hint.start).log, F]).reduce((a, b) => (b[0] > a[0] ? b : a))[1], { L, at, fresh } = walk(all, best, hint.start, true);
  // 往回推一次：每個回合的比分有幾成把握、誰拿下有幾成把握
  let back = L.at(-1).q.map(() => 1); const odds = [], wins = []; for (let t = L.length - 1; t >= 0; t--) {
    const k = at.indexOf(t); if (k >= 0) { const m = new Map(); let sum = 0; L[t].q.forEach((q, j) => { const v = L[t].f[j] * back[j]; sum += v; m.set(q >> 5, (m.get(q >> 5) || 0) + v); }); odds[k] = { m, sum }; }
    if (!t) break; const w = [0, 0, 0], prev = L[t - 1].q.map(() => 0); for (const [i, j, v, c] of L[t].edge) { const u = (v * back[j]) / L[t].sum; prev[i] += u; w[c & 3] += L[t - 1].f[i] * u; } if (at.includes(t - 1)) { const s = w[0] + w[1] + w[2]; wins[at.indexOf(t - 1)] = w.map((v) => v / s); } back = prev;
  }
  // 挑一條照規則走得通的路，讓「比分對」和「輸贏對」的把握加起來最大（單獨看機率最高的一條路不夠好：漏掉一個回合可能發生在很多地方，機率會被攤薄）
  const from = [L[0].q.map(() => -1)], step = [[]]; let V = L[0].q.map(() => 0); for (let t = 1; t < L.length; t++) {
    const k = at.indexOf(t), p = at.indexOf(t - 1), U = L[t].q.map(() => -Infinity); from[t] = []; step[t] = [];
    for (const [i, j, w, c] of L[t].edge) { const v = V[i] + (p >= 0 ? wins[p][c & 3] : 0) + 1e-4 * Math.log(w); if (v > U[j]) (U[j] = v), (from[t][j] = i), (step[t][j] = c); } V = U.map((v, j) => v + (k >= 0 ? odds[k].m.get(L[t].q[j] >> 5) / odds[k].sum : 0));
  }
  const road = []; for (let t = L.length - 1, j = V.indexOf(Math.max(...V)); t >= 0; j = from[t--][j]) road[t] = { q: L[t].q[j], c: step[t][j] };
  let n = 1, nth = 0; const points = rallies.map((r, k) => {
    const t = at[k], q = road[t].q, c = road[t + 1].c & 3, a = c > 1 ? q : next(q, c, best), side = c > 1 ? null : SIDES[c], seen = r.inferred ? null : r.winner, fixed = hint.fix?.[k]?.winner, clear = wins[k][c] > 0.8, winner = fixed ?? (side && (clear || side === seen) ? side : seen ?? null);
    const o = { game: n, nth: ++nth, before: [A(q), B(q)], after: winner || over(a, best) ? [A(a), B(a)] : [A(q), B(q)], serving: SIDES[S(q)], server: best.two ? N(q) + 1 : null, winner, how: fixed ? "fix" : !winner ? null : winner === seen ? "seen" : seen ? "clash" : "rule", point: !!winner && A(a) + B(a) > A(q) + B(q), end: over(a, best), sure: (odds[k].m.get(q >> 5) || 0) / odds[k].sum };
    for (let i = t + 1; i < (at[k + 1] ?? 0); i++) if (road[i].c & 4) { n++; nth = 0; break; } return o;
  });
  const list = []; points.forEach((p, i) => { const g = list.at(-1); if (g?.n === p.game) (g.count = i - g.first + 1), (g.after = p.after), (g.end = p.end), (g.sure = Math.min(g.sure, p.sure)); else list.push({ n: p.game, first: i, count: 1, before: p.before, after: p.after, end: p.end, whole: hint.start || i ? A(road[at[i]].q) + B(road[at[i]].q) === 0 : fresh.has(road[0].q), sure: p.sure }); });
  return { form: { to: best.to, rally: !!best.rally, two: best.two }, points, games: list.map(({ end, ...g }) => ({ ...g, winner: end ? SIDES[+(g.after[1] > g.after[0])] : null })) };
}

/** 使用者改過的比分是照時間記的（之後又多分析幾個回合，順序就變了）：{start, fix: {"第幾秒": {winner, score}}} → games 要的 hint */
export const hinted = (rallies, saved) => ({ start: saved?.start, fix: Object.fromEntries(Object.entries(saved?.fix ?? {}).map(([t, v]) => [rallies.findIndex((r) => Math.abs(r.start_t - t) < 0.7), v]).filter(([i]) => i >= 0)) });

/** 一個回合怎麼結束的，短短一句：「2 號截擊致勝」「3 號抽球出界」。看到的和發球權不合，就不說是誰（說不準） */
export function finish(r, p) {
  const e = tactics(r).end; if (!p.winner) return HOW.unknown; if (!e || !r.winner || p.winner !== r.winner) return p.how === "fix" ? "" : "從下一球的發球權看出來";
  const who = e.player == null ? "" : `${e.player} 號`; if (e.how === "ace") return `${who}發球得分`; if (["serve_fault", "two_bounce_fault", "kitchen_fault"].includes(e.how)) return `${who}${HOW[e.how]}`;
  return `${who}${TYPE[e.type] || "回球"}${e.kind === "winner" ? "致勝" : e.how === "net" ? (r.nets?.length ? "掛網" : "沒過網") : HOW[e.how] || "失誤"}`;
}
/** 這一局兩隊各有幾次致勝球、失誤、丁克、先打破丁克，第三拍掉球和抽球各幾次 */
export function totals(rallies) {
  const out = { shots: 0, winners: [0, 0], errors: [0, 0], dinks: [0, 0], broke: [0, 0], drops: [0, 0], drives: [0, 0], longest: 0 };
  for (const r of rallies) {
    const t = tactics(r), k = (e) => SIDES.indexOf(e.side); out.shots += r.shots.length; out.longest = Math.max(out.longest, r.shots.length); for (const s of r.shots) if (s.type === "dink") out.dinks[k(s)]++;
    if (t.end) out[t.end.kind === "winner" ? "winners" : "errors"][k(t.end)]++; if (t.third) out[t.third.kind === "drive" ? "drives" : "drops"][k(t.third)] += t.third.kind !== "lob"; for (const x of t.exchanges) if (x.broken_by) out.broke[k(x.broken_by)]++;
  }
  return out;
}

/** 整場的表格（CSV，Excel 打得開）：每個回合一列 */
export function csv(rallies, book) {
  const clock = (s) => { const v = Math.max(0, Math.round(s)), h = Math.floor(v / 3600), m = String(Math.floor(v / 60) % 60), p = String(v % 60).padStart(2, "0"); return h ? `${h}:${m.padStart(2, "0")}:${p}` : `${m}:${p}`; }, kmh = (s) => (s?.speed_mph == null ? "" : Math.round(s.speed_mph * 1.609344)), num = (e) => (e?.player == null ? "" : `${e.player} 號`);
  const head = ["局", "回合", "影片時間", "秒數", "橘隊比分", "綠隊比分", "比分把握 %", "發球隊", "發球員", "第幾發", "發球 km/h", "第三拍", "第三拍球員", "第三拍 km/h", "拍數", "丁克拍數", "最長丁克對打", "誰先打破丁克", "用什麼打破", "最快 km/h", "拿下的隊", "得分", "怎麼結束", "致勝或失誤", "打完橘隊", "打完綠隊"];
  const rows = rallies.map((r, i) => {
    const p = book.points[i], t = tactics(r), b = t.exchanges.at(-1)?.broken_by, fast = r.shots.reduce((a, s) => ((s.speed_mph ?? -1) > (a?.speed_mph ?? -1) ? s : a), null), same = p.winner && p.winner === r.winner;
    return [p.game, p.nth, clock(r.start_t), (r.end_t - r.start_t).toFixed(1), ...p.before, Math.round(100 * p.sure), TEAM[p.serving], t.serve ? num(t.serve) : "", p.server ?? "", kmh(t.serve), t.third ? KIND[t.third.kind] : "", num(t.third), kmh(t.third), r.shots.length, t.dinks, Math.max(0, ...t.exchanges.map((x) => x.count)), num(b), b ? TYPE[b.type] || "" : "", kmh(fast), p.winner ? TEAM[p.winner] : "沒拍到", p.point ? 1 : 0, finish(r, p), same && t.end ? (t.end.kind === "winner" ? "致勝球" : t.end.forced ? "受迫失誤" : "非受迫失誤") : "", ...p.after];
  });
  return `\ufeff${[head, ...rows].map((q) => q.map((v) => (/[",\n]/.test(v) ? `"${String(v).replaceAll('"', '""')}"` : v)).join(",")).join("\r\n")}\r\n`;
}
