// 手持或會動的相機：把每一格影片搬回參考畫面的位置。播放時用 CSS（matrix3d），輸出影片時用一張小的 WebGL 畫布。

/** 四個角 → 3×3 透視變換（列優先，最後一個是 1）。from、to：[[x, y] × 4] */
export function homography(from, to) {
  const A = [], n = 8; from.forEach(([x, y], i) => { const [u, v] = to[i]; A.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]); });
  for (let i = 0; i < n; i++) { let p = i; for (let j = i + 1; j < n; j++) if (Math.abs(A[j][i]) > Math.abs(A[p][i])) p = j; [A[i], A[p]] = [A[p], A[i]]; for (let j = 0; j < n; j++) if (j !== i) { const k = A[j][i] / A[i][i]; for (let c = i; c <= n; c++) A[j][c] -= k * A[i][c]; } }
  return [...A.map((r, i) => r[n] / r[i]), 1];
}

/** 3×3 → CSS */
export const css = (h) => `matrix3d(${[h[0], h[3], 0, h[6], h[1], h[4], 0, h[7], 0, 0, 1, 0, h[2], h[5], 0, h[8]].map((v) => +v.toPrecision(9)).join()})`;

/** 影片的一格照四個角的位置畫出來 → 畫布（w × h，沒有畫到的地方透明） */
export class Warp {
  constructor() {
    this.canvas = document.createElement("canvas"); const g = (this.g = this.canvas.getContext("webgl", { premultipliedAlpha: true, preserveDrawingBuffer: true })), sh = (t, s) => { const q = g.createShader(t); g.shaderSource(q, s); g.compileShader(q); return q; }; if (!g) return;
    const p = g.createProgram(); g.attachShader(p, sh(g.VERTEX_SHADER, "attribute vec2 a; varying vec2 v; void main() { v = a * .5 + .5; gl_Position = vec4(a, 0., 1.); }")); g.attachShader(p, sh(g.FRAGMENT_SHADER, "precision highp float; varying vec2 v; uniform sampler2D t; uniform mat3 m; void main() { vec3 q = m * vec3(v.x, 1. - v.y, 1.); vec2 u = q.xy / q.z; float in_ = step(0., u.x) * step(u.x, 1.) * step(0., u.y) * step(u.y, 1.); gl_FragColor = vec4(texture2D(t, u).rgb, 1.) * in_; }")); g.linkProgram(p); g.useProgram(p);
    g.bindBuffer(g.ARRAY_BUFFER, g.createBuffer()); g.bufferData(g.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), g.STATIC_DRAW); g.enableVertexAttribArray(0); g.bindAttribLocation(p, 0, "a"); g.vertexAttribPointer(g.getAttribLocation(p, "a"), 2, g.FLOAT, false, 0, 0);
    this.m = g.getUniformLocation(p, "m"); g.bindTexture(g.TEXTURE_2D, g.createTexture()); for (const [k, v] of [[g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE], [g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE], [g.TEXTURE_MIN_FILTER, g.LINEAR], [g.TEXTURE_MAG_FILTER, g.LINEAR]]) g.texParameteri(g.TEXTURE_2D, k, v);
  }
  /** at：影片左上、右上、右下、左下四個角在畫布上的位置（像素） */
  draw(video, w, h, at) {
    const g = this.g, c = this.canvas; if (!g) return null; if (c.width !== w || c.height !== h) c.width = w, c.height = h; g.viewport(0, 0, w, h); g.texImage2D(g.TEXTURE_2D, 0, g.RGB, g.RGB, g.UNSIGNED_BYTE, video);
    const m = homography(at.map(([x, y]) => [x / w, y / h]), [[0, 0], [1, 0], [1, 1], [0, 1]]); g.uniformMatrix3fv(this.m, false, [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]); g.clearColor(0, 0, 0, 0); g.clear(g.COLOR_BUFFER_BIT); g.drawArrays(g.TRIANGLES, 0, 3); return c;
  }
}
