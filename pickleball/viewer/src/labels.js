import { FT, MPH } from "./replay.js";
export { HOW as REASON, TYPE, ending } from "../../pickleball_analyzer/web/tactics.js";
export const TEAM = { near: "近端", far: "遠端" };
/** 整場比賽：兩隊會換場地，所以不叫近端、遠端 */
export const teams = (match) => Object.assign(TEAM, match ? { near: "橘隊", far: "綠隊" } : { near: "近端", far: "遠端" });
export const WHY = { fastest: "全場最快", rally: "本回合最快", rest: "除發球外最快", broke: "先打破丁克", third: "第三拍", tight: "驚險過網", hands: "快手反應" };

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
