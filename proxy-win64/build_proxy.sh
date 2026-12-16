#!/usr/bin/env bash
set -euo pipefail

ARMGT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RYGT7_ROOT="${RYGT7_ROOT:-${HOME}/Developer/RyGT7}"
SHADGT_ROOT="${RYGT7_ROOT}/external/shadGT"
OUT_DIR="${ARMGT_PROXY_OUT_DIR:-${ARMGT_ROOT}/build/proxy-win64}"

CLANGXX="${CLANGXX:-${HOME}/Developer/rygt7-tools/llvm-mingw-20261006-ucrt-macos-universal/bin/x86_64-w64-mingw32-clang++}"
GCC15XX="${GCC15XX:-${HOME}/Developer/rygt7-tools/gcc15-mingw/bin/x86_64-w64-mingw32-g++}"
GCC15_OBJCOPY="${GCC15_OBJCOPY:-${HOME}/Developer/rygt7-tools/gcc15-mingw/bin/x86_64-w64-mingw32-objcopy}"
NID_PATCHER="${NID_PATCHER:-${HOME}/Developer/rygt7-tools/host/bin/nid_patcher}"

mkdir -p "${OUT_DIR}/gen" "${OUT_DIR}/obj"

echo "=== [1/2] Generating NID export table for Win64 libSceVideoOut.prx ==="
python3 "${SHADGT_ROOT}/ryty_gpu/gen_exports.py" \
    "${SHADGT_ROOT}/src" \
    "${OUT_DIR}/gen" \
    "libSceVideoOut.prx" \
    core/libraries/gnmdriver/gnmdriver.cpp \
    core/libraries/videoout/video_out.cpp \
    core/libraries/ime/ime_dialog.cpp \
    core/libraries/ime/ime.cpp

# Append C host hooks expected by Ryty's libkernel.prx / libc.prx / libSceSystemService.prx
cat >> "${OUT_DIR}/gen/ryty_exports.def" << 'EOF'
    RytyGpuMapBacking
    RytyGpuMapMemory
    RytyGpuUnmapMemory
    RytyGpuMappingChanged
    RytyGpuProtectionChanged
    RytyGpuInvalidateMemory
    RytyGpuHandleWriteFault
    RytyGpuGuestTsc
    RytyGpuHideSplashScreen
EOF

echo "=== [2/2] Cross-compiling Win64 libSceVideoOut.prx proxy ==="
COMMON_FLAGS=(
    -std=c++23
    -O2
    -shared
    -DFMT_HEADER_ONLY=1
    -DRYTY_GPU=1
    -DNOMINMAX
    -D_WIN32_WINNT=0x0602
    -I"${ARMGT_ROOT}/proxy-win64/include_override"
    -I"${ARMGT_ROOT}/protocol/include"
    -I"${ARMGT_ROOT}/client/include"
    -I"${SHADGT_ROOT}/src"
    -I"${SHADGT_ROOT}"
    -I"${SHADGT_ROOT}/externals/fmt/include"
    -I"${SHADGT_ROOT}/externals/magic_enum/include"
    -Wno-deprecated-declarations
    -Wno-unused-parameter
    -Wno-unused-variable
    -Wno-missing-field-initializers
)

"${CLANGXX}" "${COMMON_FLAGS[@]}" \
    "${ARMGT_ROOT}/proxy-win64/armgt_proxy_entry.cpp" \
    "${ARMGT_ROOT}/proxy-win64/guest_profiler.cpp" \
    "${ARMGT_ROOT}/client/src/client.cpp" \
    "${SHADGT_ROOT}/src/core/libraries/gnmdriver/gnmdriver.cpp" \
    "${SHADGT_ROOT}/src/core/libraries/videoout/video_out.cpp" \
    "${OUT_DIR}/gen/ryty_exports.cpp" \
    "${OUT_DIR}/gen/ryty_exports.def" \
    -o "${OUT_DIR}/libSceVideoOut.prx" \
    -static-libstdc++ -static-libgcc -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic \
    -lkernel32 -luser32

ls -lh "${OUT_DIR}/libSceVideoOut.prx"
echo "=== Built Win64 proxy libSceVideoOut.prx successfully! ==="
