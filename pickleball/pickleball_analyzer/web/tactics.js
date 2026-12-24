// 球種的叫法和戰術紀錄。3D 檢視器、手機網頁、AI 教練都用這一份。
// 規則和 analytics.py 相同：新的結果裡已經算好（r.tactics），以前的紀錄沒有，就在這裡補算。

export const TYPE = { serve: "發球", return: "接發球", drop: "掉球", drive: "抽球", dink: "丁克", "speed-up": "加速", counter: "反擊", block: "擋球", reset: "重置", volley: "截擊", lob: "高吊球", smash: "扣殺", groundstroke: "落地球" };
export const HOW = { winner: "致勝球", ace: "發球得分", net: "掛網", out: "出界", serve_fault: "發球失誤", two_bounce_fault: "違反兩跳規則", kitchen_fault: "踩進廚房", unknown: "結果沒拍到" };
/** 兩隊的叫法，跟畫面上塗的顏色一樣。整場比賽中間會換場地，所以不叫近端、遠端 */
export const TEAM = { near: "橘隊", far: "綠隊" };
/** 回合怎麼結束的；"net" 包含球根本沒碰到網子就先落在自己這邊 */
export const ending = (reason, r) => (reason === "net" && r && !(r.nets || []).length ? "沒過網" : HOW[reason] || reason);

const ATTACK = 22, HOT = 20, DRIVE = 24, SIDES = ["near", "far"];
const soft = (s) => ["dink", "drop", "reset"].includes(s.type) || (["volley", "groundstroke", "block"].includes(s.type) && (s.speed_mph ?? 99) < ATTACK);
/** 第三拍是掉球、抽球還是高吊 */
export const third = (s) => (s.type === "lob" ? "lob" : ["drop", "dink", "reset"].includes(s.type) ? "drop" : ["drive", "speed-up", "counter", "smash"].includes(s.type) ? "drive" : (s.speed_mph || 0) >= DRIVE ? "drive" : "drop");
/** 落點離對方底線幾呎；沒落地或落在界外就是 null */
export const depth = (s) => (s.landing && s.landing_in ? (s.side === "near" ? s.landing[1] : 44 - s.landing[1]) : null);

/** 一個回合：{shots, serve, third, dinks, exchanges: [{from, to, count, broken_by}], end} */
export function tactics(r) {
  if (r.tactics) return r.tactics; const { shots } = r, whole = !r.partial, who = (s) => ({ shot: s.n, player: s.player ?? null, side: s.side }), won = (s) => (r.winner ? r.winner === s.side : null), dink = (s) => s.type === "dink";
  const out = { shots: shots.length, serve: null, third: null, dinks: shots.filter(dink).length, exchanges: [], end: null };
  if (whole && shots.length) out.serve = { ...who(shots[0]), speed_mph: shots[0].speed_mph, depth_ft: depth(shots[0]) };
  if (whole && shots.length > 2) out.third = { ...who(shots[2]), kind: third(shots[2]), speed_mph: shots[2].speed_mph, net_clearance_in: shots[2].net_clearance_in, won: won(shots[2]) };
  for (let i = 0; i < shots.length; ) {
    let j = i; while (j < shots.length && (j > i ? soft(shots[j]) : dink(shots[j]))) j++;
    if (shots.slice(i, j).filter(dink).length >= 2) { const b = shots[j]; out.exchanges.push({ from: i + 1, to: j, count: j - i, broken_by: b ? { ...who(b), type: b.type, speed_mph: b.speed_mph, won: won(b) } : null }); }
    i = Math.max(j, i + 1);
  }
  const s = r.decided_by && shots[r.decided_by - 1];
  if (s) {
    const good = ["winner", "ace"].includes(r.reason), before = s.n > 1 ? shots[s.n - 2].type : null;
    out.end = { ...who(s), kind: good ? "winner" : "error", how: r.reason, type: s.type, forced: good ? null : before != null && (["speed-up", "counter", "drive", "smash"].includes(before) || (s.incoming_mph || 0) >= HOT || (s.reaction_s || 9) < 0.55) };
  }
  return (r.tactics = out);
}

/** 整場：{players: {編號: …}, teams: {near, far}, longest: {rally（從 1 開始）, from, to, count} 或 null} */
export function tally(rallies) {
  const blank = () => ({ serves: 0, mph: [], depth: [], third: { drop: { n: 0, won: 0 }, drive: { n: 0, won: 0 }, lob: { n: 0, won: 0 } }, dinks: 0, broke: { n: 0, won: 0 }, winners: 0, errors: { unforced: 0, forced: 0 }, shots: 0 });
  const players = {}, teams = Object.fromEntries(SIDES.map((k) => [k, blank()])), add = (e, f) => { if (e.player != null) f((players[e.player] ??= blank())); f(teams[e.side]); }; let longest = null;
  rallies.forEach((r, i) => {
    const t = tactics(r); for (const s of r.shots) add({ player: s.player, side: s.side }, (b) => { b.shots++; if (s.type === "dink") b.dinks++; });
    if (t.serve) add(t.serve, (b) => { b.serves++; if (t.serve.speed_mph != null) b.mph.push(t.serve.speed_mph); if (t.serve.depth_ft != null) b.depth.push(t.serve.depth_ft); });
    if (t.third) add(t.third, (b) => { const q = b.third[t.third.kind]; q.n++; if (t.third.won) q.won++; });
    for (const x of t.exchanges) { if (!longest || x.count > longest.count) longest = { rally: i + 1, from: x.from, to: x.to, count: x.count }; const b = x.broken_by; if (b) add(b, (q) => { q.broke.n++; if (b.won) q.broke.won++; }); }
    if (t.end) add(t.end, (b) => { if (t.end.kind === "winner") b.winners++; else b.errors[t.end.forced ? "forced" : "unforced"]++; });
  });
  return { players, teams, longest };
}

/** 這一回合的經過，照時間排：[{kind: serve | third | dinks | broke | end, s（那一拍）, e（tactics 裡的那一筆）, x（哪一段丁克）}] */
export function story(r) {
  const t = tactics(r), at = (n) => r.shots[n - 1], out = [];
  if (t.serve) out.push({ kind: "serve", s: at(1), e: t.serve }); if (t.third) out.push({ kind: "third", s: at(3), e: t.third });
  for (const x of t.exchanges) { out.push({ kind: "dinks", s: at(x.from), e: x, x }); if (x.broken_by) out.push({ kind: "broke", s: at(x.broken_by.shot), e: x.broken_by, x }); }
  if (t.end) out.push({ kind: "end", s: at(t.end.shot), e: t.end });
  const rank = { serve: 0, third: 1, dinks: 2, broke: 3, end: 4 }; return out.sort((a, b) => a.s.n - b.s.n || rank[a.kind] - rank[b.kind]);
}

/** 第 t 秒時畫面上該寫什麼（給影片上的字幕用）：{kind, s, e, x, count（丁克打到第幾拍）} 或 null */
export function caption(r, t) {
  const list = (r.story ??= story(r)), since = (q) => t - q.s.t, next = (s) => r.shots[s.n]?.t ?? Infinity, two = (s) => Math.max(1.3, (r.shots[s.n + 1]?.t ?? Infinity) - s.t); // 字幕最多留到兩拍之後
  for (const q of list) { const a = since(q); if (q.kind === "broke" && a >= 0 && a < Math.min(2.6, two(q.s))) return q; }
  for (const q of list) {
    if (q.kind !== "dinks") continue; const last = r.shots[q.x.to - 1], n = r.shots.filter((s) => s.n >= q.x.from && s.n <= q.x.to && s.t <= t).length; // 對打第二拍開始數
    if (n > 1 && t < Math.min(next(last), last.t + 1.6)) return { ...q, s: r.shots[q.x.from + n - 2], count: n };
  }
  for (const q of list) { const a = since(q); if (q.kind === "third" && a >= 0 && a < Math.min(2.2, two(q.s))) return q; if (q.kind === "serve" && a >= 0 && a < Math.min(1.6, next(q.s) - q.s.t)) return q; }
  return null;
}

/** 打完第 n 拍時的數據板，n 從 0 開始 */
function boards(r) {
  const x = tactics(r).exchanges, out = [{ n: 0, s: null, dinks: 0, run: 0, best: 0, top: null, record: false, broke: null, breaks: 0 }];
  for (const s of r.shots) {
    const p = out.at(-1), e = x.find((q) => s.n >= q.from && s.n <= q.to), b = x.find((q) => q.broken_by?.shot === s.n), run = e && s.n > e.from ? s.n - e.from + 1 : 0, fast = s.speed_mph != null && (!p.top || s.speed_mph > p.top.speed_mph);
    out.push({ n: s.n, s, dinks: p.dinks + (s.type === "dink"), run, best: Math.max(p.best, run), top: fast ? s : p.top, record: fast && !!p.top, broke: b ? b.broken_by : p.broke, breaks: p.breaks + !!b });
  }
  return out;
}

/**
 * 打到第 t 秒時的數據板，每個數字都只算到這一刻：
 * n 打了幾拍、s 最後一拍、age 那一拍過了幾秒、dinks 丁克幾拍、run 正在丁克對打的第幾拍（沒有就是 0）、best 到現在最長的對打、
 * top 最快的那一拍、record 剛破紀錄、serve、third、broke 最近一次打破丁克、breaks 打破幾次、end 怎麼結束的（over = 已經分出勝負）
 */
export function live(r, t, over = false) {
  const { shots } = r, x = tactics(r), list = (r.boards ??= boards(r)); let n = 0; while (n < shots.length && shots[n].t <= t + 1e-3) n++;
  const q = list[n]; return { ...q, age: q.s ? t - q.s.t : 9, serve: n > 0 ? x.serve : null, third: n > 2 ? x.third : null, run: over ? 0 : q.run, over, end: over ? x.end : null };
}
