import { FT, MPH } from "./replay.js";
export const TYPE = { serve: "發球", return: "接發球", drop: "吊球", drive: "抽球", dink: "網前小球", "speed-up": "加速", counter: "反擊", block: "擋球", reset: "化解", volley: "截擊", lob: "高吊球", smash: "扣殺", groundstroke: "落地球" };
export const REASON = { winner: "致勝球", ace: "發球直接得分", net: "掛網", out: "出界", serve_fault: "發球失誤", two_bounce_fault: "違反兩跳規則", kitchen_fault: "廚房區犯規", unknown: "結果沒拍到" };
/** 回合怎麼結束的；"net" 包含球根本沒碰到網子就先落在自己這邊 */
export const ending = (reason, r) => (reason === "net" && r && !(r.nets || []).length ? "沒過網" : REASON[reason] || reason);
export const TEAM = { near: "近端", far: "遠端" };
/** 整場比賽：兩隊會換場地，所以不叫近端、遠端 */
export const teams = (match) => Object.assign(TEAM, match ? { near: "橘隊", far: "綠隊" } : { near: "近端", far: "遠端" });
export const WHY = { fastest: "全場最快", rally: "本回合最快", rest: "除發球外最快", tight: "驚險過網", hands: "快手反應" };

/** 單位：metric = 公制（預設）；否則英制 */
export const unit = { metric: true };
const f = (v, d) => (v == null || !Number.isFinite(v) ? "—" : v.toFixed(d));
export const speed = (mph) => [f(mph == null ? null : unit.metric ? mph * 1.609344 : mph, 0), unit.metric ? "km/h" : "mph"];
export const dist = (ft) => (unit.metric ? (Math.abs(ft) * FT < 0.995 ? [f(ft * FT * 100, 0), "公分"] : [f(ft * FT, 1), "公尺"]) : [f(ft, 1), "呎"]);
export const small = (inch) => (unit.metric ? [f(inch == null ? null : inch * 2.54, 0), "公分"] : [f(inch, 1), "吋"]);
export const num = ([v, u]) => `<span class="n">${v}</span>${u}`;
export const pm = (v, d = 0) => (v == null || !Number.isFinite(v) || v <= 0 ? "" : `<i>±${Math.max(v, 10 ** -d).toFixed(d)}</i>`); // 不寫 ±0
export const pmDist = (ft) => (ft == null ? "" : unit.metric ? pm(Math.max(1, ft * FT * 100)) : pm(ft, 1));
export const pmSmall = (inch) => (inch == null ? "" : unit.metric ? pm(Math.max(1, inch * 2.54)) : pm(inch, 1));
export const fps = MPH;
