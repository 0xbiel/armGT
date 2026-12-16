#!/bin/sh
# Opt-in arm64 fixture. AIR fragment execution requires macOS 27.2+.
# Pass --cpu-only to verify generated text and ABI without touching the GPU.
set -eu
case "$*" in
    "") run_gpu=yes ;;
    --cpu-only) run_gpu=no ;;
    *) printf 'usage: sh verify_triangle.sh [--cpu-only]\n' >&2; exit 2 ;;
esac
here=$(CDPATH= cd "$(dirname "$0")" && pwd -P)
project=$(CDPATH= cd "$here/../.." && pwd -P)
work=$(mktemp -d "${TMPDIR:-/tmp}/armgt-triangle.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"
cmake -S "$project" -B build -DARMGT_BUILD_TESTS=ON -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0
cmake --build build --target test_direct_triangle --parallel 1
ctest --test-dir build -R '^direct_triangle$' --output-on-failure
cxx() {
    xcrun clang++ -std=c++20 -arch arm64 -mmacosx-version-min=14.0 -O1 \
        -I"$project/include" -Wall -Wextra -Werror "$@"
}
cxx "$here/gpu_export.cpp" build/libarmgt_direct.a -o export
./export
xcrun metal -target air64-apple-macosx14.0 -std=metal3.1 -fno-fast-math -O2 \
    -S -emit-llvm exact.metal -o reference.ll
xcrun metal -target air64-apple-macosx14.0 -std=metal3.1 -fno-fast-math -O2 \
    -S -emit-llvm layer.metal -o reference_layer.ll
for f in reference exact twice reference_layer layer; do
    xcrun metal-as --disable-output "$f.ll"
    xcrun metal-opt --air-verify --air-verification-level=full -disable-output "$f.ll"
done
if [ "$run_gpu" = no ]; then
    cxx -fobjc-arc -fsyntax-only "$here/run_exact.mm"
    printf 'Triangle and layer CPU checks and Metal CLI checks passed. GPU skipped.\n'
    exit 0
fi
cxx -fobjc-arc "$here/run_exact.mm" -framework Foundation -framework Metal -o check
xcrun metal-as exact.ll -o exact.air
xcrun metallib exact.air -o exact.metallib
xcrun metal-as layer.ll -o layer.air
xcrun metallib layer.air -o layer.metallib
printf 'Checking armGT Direct MSL\n'
./check exact.metal
./check layer.metal layer
printf 'Checking armGT Direct AIR\n'
if ! /usr/bin/sw_vers -productVersion | awk -F. '{exit !($1>27 || ($1==27 && $2>=2))}'; then
    printf 'Skipping AIR readback on an older Metal runtime.\n'
    exit 0
fi
./check "$PWD/exact.metallib"
./check "$PWD/layer.metallib" layer
