#!/usr/bin/env bash
# 把 OpenCV 用得到的部分和 cvlite.cpp 編譯成 WebAssembly → out/cvlite.mjs、out/cvlite.wasm（約 6 分鐘、2 GB 硬碟）。
# 需要 cmake、ninja、python3、node。已經裝了 Emscripten（3.1.46 以上）就用現有的，不然會下載官方的編譯好的版本。
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD; W=${CV_WORK:-$HERE/.cache/cv}; mkdir -p "$W" out

if ! command -v emcc >/dev/null; then
  if [ ! -d "$W/em/install" ]; then
    mkdir -p "$W/em"
    curl -sSfL https://storage.googleapis.com/webassembly/emscripten-releases-builds/linux/21644188d5c473e92f1d7df2f9f60c758a78a486/wasm-binaries.tar.xz | tar xJ -C "$W/em"
  fi
  cat > "$W/em/config" <<CFG
LLVM_ROOT = '$W/em/install/bin'
BINARYEN_ROOT = '$W/em/install'
EMSCRIPTEN_ROOT = '$W/em/install/emscripten'
NODE_JS = '$(command -v node)'
CACHE = '$W/em/cache'
CFG
  export EM_CONFIG=$W/em/config PATH=$W/em/install/emscripten:$PATH
fi

if [ ! -d "$W/src/opencv" ]; then
  mkdir -p "$W/src"
  python3 - "$W/opencv.tar.gz" <<'PY'
import hashlib, json, sys, urllib.request
f = next(x for x in json.load(urllib.request.urlopen("https://pypi.org/pypi/opencv-python-headless/4.14.0.94/json"))["urls"] if x["packagetype"] == "sdist")
data = urllib.request.urlopen(f["url"]).read()
assert hashlib.sha256(data).hexdigest() == f["digests"]["sha256"]
open(sys.argv[1], "wb").write(data)
PY
  tar xzf "$W/opencv.tar.gz" -C "$W/src" --strip-components=1
fi

OFF=$(for f in WITH_PTHREADS_PF ENABLE_PIC WITH_IPP WITH_ITT WITH_OPENCL WITH_EIGEN WITH_LAPACK WITH_PROTOBUF WITH_ADE WITH_FFMPEG WITH_GSTREAMER WITH_V4L WITH_JPEG WITH_PNG WITH_TIFF WITH_WEBP WITH_OPENJPEG WITH_JASPER WITH_OPENEXR WITH_QUIRC WITH_GTK BUILD_TESTS BUILD_PERF_TESTS BUILD_EXAMPLES BUILD_DOCS BUILD_opencv_apps BUILD_opencv_js BUILD_JAVA BUILD_opencv_python3 BUILD_SHARED_LIBS CV_TRACE; do echo "-D$f=OFF"; done)
FLAGS="-msimd128 -fwasm-exceptions -w"
# shellcheck disable=SC2086
emcmake cmake -S "$W/src/opencv" -B "$W/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_LIST=core,imgproc,video,calib3d,features2d,flann -DCPU_BASELINE= -DCPU_DISPATCH= -DCV_ENABLE_INTRINSICS=ON -DBUILD_ZLIB=ON \
  $OFF -DCMAKE_CXX_FLAGS="$FLAGS" -DCMAKE_C_FLAGS="$FLAGS" > "$W/cmake.log"
ninja -C "$W/build" | tail -1

M=$W/src/opencv/modules; L=$W/build/lib
# shellcheck disable=SC2046,SC2086
em++ cvlite.cpp -std=c++17 -O3 $FLAGS -I"$W/build" $(for m in core imgproc video calib3d features2d flann; do echo "-I$M/$m/include"; done) \
  $(for m in calib3d features2d flann video imgproc core; do echo "$L/libopencv_$m.a"; done) "$W/build/3rdparty/lib/libzlib.a" \
  -sMODULARIZE -sEXPORT_ES6 -sEXPORT_NAME=cvlite -sALLOW_MEMORY_GROWTH -sINITIAL_MEMORY=64MB -sMAXIMUM_MEMORY=1GB -sSTACK_SIZE=1MB -sENVIRONMENT=web,worker,node -sFILESYSTEM=0 -sEXPORTED_RUNTIME_METHODS=UTF8ToString -o out/cvlite.mjs
ls -l out
