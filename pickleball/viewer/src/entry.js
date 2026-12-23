import { start } from "./main.js";
const el = document.getElementById("replay");
async function read() {
  const s = el.textContent; if (!s.startsWith("gz:")) return JSON.parse(s);
  const raw = Uint8Array.from(atob(s.slice(3)), (c) => c.charCodeAt(0)); return JSON.parse(await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"))).text());
}
const fail = (e) => { console.error(e); const m = document.getElementById("app"), b = document.getElementById("boot"); (b || m).textContent = "這個瀏覽器無法顯示 3D 畫面。請更新系統，或改用新版的 Safari、Chrome 開啟。"; };
read().then((d) => start(d, window.__OPTS__ || {})).then((v) => { window.viewer = v; }).catch(fail);
