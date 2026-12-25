// 打包檢視器：node build.mjs → ../pickleball_analyzer/web/viewer.html（單一檔案，離線可用）和 player.js（逐格放映的解碼端）
// 需要 three、mediabunny 與 esbuild（npm install）。
import esbuild from "esbuild";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url)), read = (f) => fs.readFileSync(path.join(here, f), "utf8");
const js = await esbuild.build({ entryPoints: [path.join(here, "src/entry.js")], bundle: true, minify: true, format: "iife", target: ["safari16", "chrome100"], write: false, legalComments: "none", nodePaths: (process.env.NODE_PATH || "").split(path.delimiter).filter(Boolean) });
const css = (await esbuild.transform(read("src/style.css"), { loader: "css", minify: true })).code;
const fonts = [[500, "Medium"], [600, "SemiBold"], [700, "Bold"]].map(([w, n]) => `@font-face{font-family:"Barlow Condensed";font-weight:${w};font-display:swap;src:url(data:font/woff2;base64,${fs.readFileSync(path.join(here, `fonts/bc-${n}.woff2`)).toString("base64")}) format("woff2")}`).join("");
const code = js.outputFiles[0].text.replace(/<\/script/gi, "<\\/script");
const out = read("src/template.html").replace("/*FONTS*/", () => fonts).replace("/*CSS*/", () => css).replace("/*JS*/", () => `/* three.js (MIT) © three.js authors · Barlow Condensed (OFL) © The Barlow Project Authors */${code}`);
const dir = path.join(here, "../pickleball_analyzer/web"); fs.mkdirSync(dir, { recursive: true }); fs.writeFileSync(path.join(dir, "viewer.html"), out);
const player = await esbuild.build({ entryPoints: [path.join(here, "src/player.js")], bundle: true, minify: true, format: "iife", target: ["safari16", "chrome100"], write: false, legalComments: "none", nodePaths: (process.env.NODE_PATH || "").split(path.delimiter).filter(Boolean) });
fs.writeFileSync(path.join(dir, "player.js"), `/* Mediabunny (MPL-2.0), source: https://github.com/Vanilagy/mediabunny */\n${player.outputFiles[0].text}`);
console.log(`web/viewer.html ${(out.length / 1024).toFixed(0)} KB, web/player.js ${(player.outputFiles[0].text.length / 1024).toFixed(0)} KB`);
