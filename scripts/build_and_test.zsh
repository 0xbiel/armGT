#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h:h}"
BUILD="${ARMGT_BUILD_DIR:-${ROOT}/build}"
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-$(sysctl -n hw.ncpu)}"
cmake_options=(
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_OSX_ARCHITECTURES=arm64
    -DARMGT_ENABLE_SHADGT_ARM64=ON
    -DARMGT_BUILD_SHADGT_RENDERER=OFF
    -DARMGT_BUILD_TESTS=ON
)
if [[ -n "${ARMGT_SHADGT_DIR:-}" ]]; then
    cmake_options+=("-DARMGT_SHADGT_DIR=$ARMGT_SHADGT_DIR")
fi
if [[ -n "${ARMGT_SPIRV_ROOT:-}" ]]; then
    cmake_options+=("-DARMGT_SPIRV_ROOT=$ARMGT_SPIRV_ROOT")
elif [[ ! -f "$BUILD/CMakeCache.txt" ]] && command -v brew >/dev/null; then
    cmake_options+=("-DARMGT_SPIRV_ROOT=$(brew --prefix)")
fi

cmake -S "$ROOT" -B "$BUILD" "${cmake_options[@]}"
# The core can build without shadGT. Require the GCN-to-Metal target here.
cmake --build "$BUILD" --parallel "$jobs" --target armgt_shadgt_metal_graphics
cmake --build "$BUILD" --parallel "$jobs"
xcrun lipo "$BUILD/daemon/armgt-daemon" -verify_arch arm64
ctest --test-dir "$BUILD" --no-tests=error --output-on-failure
