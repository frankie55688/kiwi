// 把 cvlite.wasm 接到 Pyodide：提供 cv2.py 需要的 _cvlite 模組。
// 兩邊各有自己的記憶體，所以輸入、輸出都要複製一次；一張 1080p 影像約 1 毫秒。
const SIZE = [1, 1, 2, 2, 4, 4, 8]; // 每種型別的位元組數
const bytes = (r, c, t) => r * c * SIZE[t & 7] * ((t >> 3) + 1);

export function bindCv(py, cv) {
  const IN = cv._in_desc() >> 2, OUT = cv._out_desc() >> 2, P = cv._params() >> 3, R = cv._results() >> 3, pm = py._module;
  let D = 0, F = 0;
  py.registerJsModule("_cvlite", {
    share(d, f) { D = d >> 2; F = f >> 3; },
    run(op, n) {
      const mem = pm.HEAPU8, desc = pm.HEAP32.subarray(D, D + 4 * n);
      cv.HEAPF64.set(pm.HEAPF64.subarray(F, F + 32), P);
      let need = 0;
      for (let k = 0; k < n; k++) need += (bytes(desc[4 * k + 1], desc[4 * k + 2], desc[4 * k + 3]) + 31) & ~15;
      let at = (cv._space(need + 16) + 15) & ~15;
      for (let k = 0; k < n; k++) {
        const [ptr, r, c, t] = desc.subarray(4 * k, 4 * k + 4), size = bytes(r, c, t);
        cv.HEAPU8.set(mem.subarray(ptr, ptr + size), at);
        cv.HEAP32.set([at, r, c, t], IN + 4 * k);
        at += (size + 15) & ~15;
      }
      const m = cv._call(op, n);
      if (m > 0) pm.HEAP32.set(cv.HEAP32.subarray(OUT, OUT + 4 * m), D);
      pm.HEAPF64.set(cv.HEAPF64.subarray(R, R + 8), F);
      return m;
    },
    fetch(n) {
      const mem = pm.HEAPU8;
      for (let k = 0; k < n; k++) {
        const [ptr, r, c, t] = cv.HEAP32.subarray(OUT + 4 * k, OUT + 4 * k + 4);
        mem.set(cv.HEAPU8.subarray(ptr, ptr + bytes(r, c, t)), pm.HEAP32[D + 4 * k]);
      }
    },
    text: () => cv.UTF8ToString(cv._error_text()),
  });
}
