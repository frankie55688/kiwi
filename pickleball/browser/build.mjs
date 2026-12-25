// 打包瀏覽器版 → dist/（一個靜態網站，不需要伺服器程式）。
//
//   npm install && ./build_cv.sh && node build.mjs [--app] [--models 資料夾] [--numpy numpy.whl] [--cv 資料夾] [--demo 結果.json] [--out dist]
//
// --app：做成可以「加入主畫面」的 App（圖示、全螢幕、離線可用）。要放在自己的 https 網址上才有作用。
//
// Python 原始碼（標準函式庫只取用得到的模組）放進 python.json；NumPy 的編譯模組本來就是 WebAssembly；
// 模型權重放在 .wasm 檔的自訂區段裡，這樣任何靜態網頁空間都能放。
import { execFileSync } from "child_process";
import { createHash } from "crypto";
import { build } from "esbuild";
import fs from "fs";
import { createRequire } from "module";
import os from "os";
import path from "path";
import { fileURLToPath } from "url";

const HERE = path.dirname(fileURLToPath(import.meta.url)), APP = path.join(HERE, "../pickleball_analyzer"), need = createRequire(import.meta.url);
const arg = (name, or) => { const i = process.argv.indexOf("--" + name); return i > 0 ? process.argv[i + 1] : or; };
const OUT = path.resolve(arg("out", path.join(HERE, "dist"))), CACHE = path.join(HERE, ".cache"), CV = arg("cv", path.join(HERE, "out"));
const SRC = {
  numpy: ["https://files.pythonhosted.org/packages/17/b2/61f2d05541958d904dd53fc991ad5f40211958b96a78fd79ecc5f3b18d3f/numpy-2.6.0rc1-cp314-cp314-pyemscripten_2026_0_wasm32.whl", arg("numpy")],
  person: ["https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/int8/latest/efficientdet_lite2.tflite", arg("models") && path.join(arg("models"), "effdet_lite2_int8.tflite")],
  pose: ["https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task", arg("models") && path.join(arg("models"), "pose_landmarks_full.tflite")],
};

async function source(name) {
  const [url, local] = SRC[name];
  if (local) return local;
  const file = path.join(CACHE, path.basename(url));
  if (!fs.existsSync(file)) {
    console.log("下載", url);
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url} → ${r.status}`);
    fs.mkdirSync(CACHE, { recursive: true });
    fs.writeFileSync(file, Buffer.from(await r.arrayBuffer()));
  }
  return file;
}

function unzip(file) { // → { 路徑: Buffer }
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pickle-")), out = {};
  execFileSync("python3", ["-I", "-c", "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])", file, dir]);
  for (const f of fs.readdirSync(dir, { recursive: true })) if (fs.statSync(path.join(dir, f)).isFile()) out[f] = fs.readFileSync(path.join(dir, f));
  fs.rmSync(dir, { recursive: true });
  return out;
}

// 權重 → 只有一個自訂區段的 WebAssembly 檔
function wrap(weights) {
  const leb = (v) => { const o = []; do { o.push((v & 127) | (v > 127 ? 128 : 0)); v >>>= 7; } while (v); return Buffer.from(o); };
  const name = Buffer.concat([leb(5), Buffer.from("model")]);
  return Buffer.concat([Buffer.from([0, 97, 115, 109, 1, 0, 0, 0]), Buffer.from([0]), leb(name.length + weights.length), name, weights]);
}

// tflite 檔尾可能附著一份標籤（zip）；模型本身用不到
function bare(buf) { const i = buf.indexOf(Buffer.from([0x50, 0x4b, 3, 4])); return i > 0 && buf.length - i < 20000 ? buf.subarray(0, i) : buf; }

fs.rmSync(OUT, { recursive: true, force: true }); fs.mkdirSync(OUT, { recursive: true });
const put = (name, data) => fs.writeFileSync(path.join(OUT, name), data), copy = (from, to = path.basename(from)) => fs.copyFileSync(from, path.join(OUT, to));

// 1. 我們自己的程式
for (const f of ["index.html", "style.css", "app.js", "crew.js", "live.js", "corners.js", "store.js", "coach.js", "engine.js", "film.js", "clip.js", "zip.js", "cvbind.mjs", "title.woff2", "licenses.txt"]) copy(path.join(HERE, f));
const built = new Intl.DateTimeFormat("zh-TW", { timeZone: "Asia/Taipei", month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false }).format(new Date()); put("index.html", fs.readFileSync(path.join(HERE, "index.html"), "utf8").replace("__BUILT__", built)); // 首頁寫著哪一版，才知道手機上開的是不是新的
for (const f of ["bc-SemiBold.woff2", "bc-Bold.woff2", "picker.js", "tactics.js", "score.js", "player.js"]) copy(path.join(APP, "web", f)); // 和電腦版的網頁共用
copy(path.join(APP, "web/viewer.html"), "viewer.txt"); // 有些網頁空間不提供第二個 .html
{ const d = JSON.parse(fs.readFileSync(arg("demo", new URL("demo.json", import.meta.url)))); d.meta.title = ""; delete d.meta.processing_s; put("demo.json", JSON.stringify(d)); } // 首頁播放的那一段；沒指定就用專案裡那段電腦模擬的，要公開的版本請用它
for (const f of ["cvlite.mjs", "cvlite.wasm"]) copy(path.join(CV, f));
await build({ entryPoints: [path.join(HERE, "net.js")], bundle: true, format: "iife", target: "es2022", outfile: path.join(OUT, "net.js"), logLevel: "warning", minifyWhitespace: true, legalComments: "inline" });
const pkg = (name) => need.resolve.paths(name).map((p) => path.join(p, name)).find((p) => fs.existsSync(p));
const pyodide = fs.realpathSync(pkg("pyodide")), litert = path.join(pkg("@litertjs/core"), "wasm"), bunny = pkg("mediabunny");
for (const f of ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm"]) copy(path.join(pyodide, f));
for (const f of ["", "compat_"].flatMap((k) => [`litert_wasm_${k}internal.js`, `litert_wasm_${k}internal.wasm`])) copy(path.join(litert, f)); // compat：Safari 沒有 relaxed SIMD，會改載入這一份
copy(path.join(bunny, "dist/bundles/mediabunny.min.mjs"), "mediabunny.mjs");

// 2. 模型
for (const name of ["person", "pose"]) {
  let file = await source(name);
  put(`${name}.wasm`, wrap(bare(file.endsWith(".task") ? unzip(file)["pose_landmarks_detector.tflite"] : fs.readFileSync(file))));
}

// 3. Python：實際跑一次分析，看用到哪些模組
const wheel = unzip(await source("numpy")), std = unzip(path.join(pyodide, "python_stdlib.zip")), files = { "browser.py": fs.readFileSync(path.join(HERE, "browser.py")), "cv2.py": fs.readFileSync(path.join(HERE, "cv2.py")), "fast.py": fs.readFileSync(path.join(HERE, "fast.py")) };
for (const f of fs.readdirSync(APP).filter((f) => f.endsWith(".py") && !["__main__.py", "serve.py", "fetch.py", "intake.py", "viewer.py"].includes(f))) files["pickleball_analyzer/" + f] = fs.readFileSync(path.join(APP, f));
const { loadPyodide } = await import(path.join(pyodide, "pyodide.mjs"));
const py = await loadPyodide();
const write = (root, all) => { for (const [f, b] of Object.entries(all)) { py.FS.mkdirTree(path.posix.dirname(root + f)); py.FS.writeFile(root + f, new Uint8Array(b)); } };
write("/app/", files); write("/app/", wheel);
py.registerJsModule("_host", {});
const cvlite = (await import(path.join(CV, "cvlite.mjs"))).default, { bindCv } = await import(path.join(HERE, "cvbind.mjs"));
bindCv(py, await cvlite({ wasmBinary: fs.readFileSync(path.join(CV, "cvlite.wasm")) }));
const used = new Set(JSON.parse(py.runPython(`
import sys; sys.path.insert(0, "/app")
import browser, traceback, linecache, asyncio, json
from pickleball_analyzer.evaluate import evaluate_tracks
evaluate_tracks(3000)
import numpy as np
from pickleball_analyzer import sound
ear = sound.Onsets(48000); ear.add(np.random.default_rng(0).normal(size=480000)); assert len(ear.strength()) == 10000
from pickleball_analyzer import rallies
tap = np.random.default_rng(0).random(60000).astype(np.float32) * 1e-6; tap[2000::1100] = 1.0; found = rallies.find(tap, (np.arange(0, 60, 2.0), np.random.default_rng(1).integers(0, 255, (30, 18, 32), np.uint8)))
try: raise ValueError("x")
except ValueError: traceback.format_exc()
json.dumps(sorted({m.__file__ for m in list(sys.modules.values()) if getattr(m, "__file__", None)}))
`)));
const inZip = [...used].filter((f) => f.includes("python314.zip/")).map((f) => f.split("python314.zip/")[1]), inNumpy = [...used].filter((f) => f.startsWith("/app/numpy/")).map((f) => f.slice(5));
const extra = Object.keys(std).filter((f) => process.argv.includes("--all") ? f.endsWith(".py") : /^(encodings\/(__init__|aliases|ascii|latin_1|utf_8|utf_8_sig|cp437|idna|raw_unicode_escape|unicode_escape)\.py|_?pyodide|collections\/|importlib\/|asyncio\/)/.test(f) && f.endsWith(".py")); // --all：整個標準函式庫（除錯、量測速度時用）
const text = (all, names) => Object.fromEntries([...new Set(names)].sort().map((f) => [f, all[f].toString("utf8")]));
const libs = inNumpy.filter((f) => f.endsWith(".so"));
put("python.json", JSON.stringify({ stdlib: text(std, [...inZip.filter((f) => std[f]), ...extra]), files: { ...text(files, Object.keys(files)), ...text(wheel, inNumpy.filter((f) => f.endsWith(".py"))) }, lock: { info: JSON.parse(fs.readFileSync(path.join(pyodide, "pyodide-lock.json"))).info, packages: {} } }));
libs.forEach((f, i) => put(`numpy${i}.wasm`, wheel[f]));
put("files.json", JSON.stringify({ numpy: libs.map((f, i) => [`numpy${i}.wasm`, f]) }));
if (process.argv.includes("--app")) { // 4. 加入主畫面的 App
  for (const f of ["icon-192.png", "icon-512.png", "mask-512.png", "apple-180.png"]) copy(path.join(HERE, "icons", f));
  put("app.webmanifest", JSON.stringify({ id: "./", name: "匹克球影片分析", short_name: "匹克球分析", lang: "zh-Hant", start_url: "./", scope: "./", display: "standalone", orientation: "any", background_color: "#060e1a", theme_color: "#060e1a", icons: [["icon-192.png", "192x192", "any"], ["icon-512.png", "512x512", "any"], ["mask-512.png", "512x512", "maskable"]].map(([src, sizes, purpose]) => ({ src, sizes, purpose, type: "image/png" })) }));
  const page = path.join(OUT, "index.html"), head = `<link rel="manifest" href="app.webmanifest">\n<link rel="apple-touch-icon" href="apple-180.png">\n<meta name="mobile-web-app-capable" content="yes">\n<meta name="apple-mobile-web-app-capable" content="yes">\n<meta name="apple-mobile-web-app-title" content="匹克球分析">\n<meta name="apple-mobile-web-app-status-bar-style" content="black">\n</head>`;
  fs.writeFileSync(page, fs.readFileSync(page, "utf8").replace("</head>", head).replace("</body>", `<script>navigator.serviceWorker?.register("sw.js").catch(() => {})</script>\n</body>`));
  const hash = (f) => createHash("sha256").update(fs.readFileSync(path.join(OUT, f))).digest("hex").slice(0, 12), all = Object.fromEntries(fs.readdirSync(OUT).filter((f) => f !== "sw.js").sort().map((f) => [f, hash(f)]));
  put("sw.js", fs.readFileSync(path.join(HERE, "sw.js"), "utf8").replace("{} /* build.mjs 填 */", JSON.stringify(all)));
}
const sizes = fs.readdirSync(OUT).map((f) => [f, fs.statSync(path.join(OUT, f)).size]).sort((a, b) => b[1] - a[1]);
for (const [f, n] of sizes) console.log(f.padEnd(30), (n / 1e6).toFixed(2), "MB");
console.log("共", (sizes.reduce((a, [, n]) => a + n, 0) / 1e6).toFixed(1), "MB,", sizes.length, "個檔案");
process.exit(0);
