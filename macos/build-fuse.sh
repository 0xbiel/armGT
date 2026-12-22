#!/bin/bash
# Build armgt-fuse for the launcher: self-contained, and able to run on macOS 14.4. Homebrew's
# LLVM targets the build machine's macOS, so this compiles a small LLVM from the official source.
# Usage: bash macos/build-fuse.sh WORK_FOLDER   (writes WORK_FOLDER/armgt-fuse and licenses)
set -euo pipefail
cd "$(dirname "$0")/.."
version=23.1.6
sha256=d3b86ab29cfb4445a6652e5c2642ccc75e04e38084dde3701d323320f35a31da
rellume_revision=62a32d40154ef4735c2ee230ee090c12375e695b
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
[[ $# -eq 1 ]] || { echo 'Usage: bash macos/build-fuse.sh WORK_FOLDER' >&2; exit 2; }
mkdir -p "$1"
work=$(cd "$1" && pwd -P)
for tool in cmake meson ninja git; do command -v "$tool" >/dev/null || { echo "Missing $tool." >&2; exit 1; }; done
export MACOSX_DEPLOYMENT_TARGET=14.4 CC=/usr/bin/clang CXX=/usr/bin/clang++
archive="$work/llvm.tar.xz"
[[ -f $archive ]] || curl -fL -o "$archive" "https://github.com/llvm/llvm-project/releases/download/llvmorg-$version/llvm-project-$version.src.tar.xz"
echo "$sha256  $archive" | shasum -a 256 -c -
if [[ ! -d $work/src/llvm ]]; then
  mkdir -p "$work/src"
  tar -xJf "$archive" -C "$work/src" --strip-components 1 "llvm-project-$version.src/"{llvm,cmake,third-party,libc}
fi
if [[ ! -f $work/llvm-make/Makefile ]]; then
  cmake -S "$work/src/llvm" -B "$work/llvm-make" -G 'Unix Makefiles' -DCMAKE_BUILD_TYPE=MinSizeRel -DCMAKE_OSX_DEPLOYMENT_TARGET=14.4 \
    -DCMAKE_OSX_ARCHITECTURES=arm64 -DLLVM_TARGETS_TO_BUILD=AArch64 -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF \
    -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_Z3_SOLVER=OFF -DLLVM_ENABLE_LIBEDIT=OFF -DLLVM_ENABLE_FFI=OFF \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_BUILD_TOOLS=OFF
fi
make -C "$work/llvm-make" -j "$jobs" llvm-libraries llvm-config
# The same patched Rellume that prepare-stage.sh uses.
rellume="$work/rellume"
if [[ ! -d $rellume ]]; then
  git clone -q "${ARMGT_RELLUME_SOURCE:-https://github.com/aengelke/rellume.git}" "$rellume"
  git -C "$rellume" checkout -q --detach "$rellume_revision"
  git -C "$rellume" submodule update --init --recursive
  git -C "$rellume" apply "$PWD"/cpu-arm64/rellume-{high-byte,count-zeros,vex-compare,bextr,report-unsupported}.patch
fi
# Rellume asks for every LLVM target it knows. The library itself only needs the core.
sed -i '' "s/modules: \['x86', 'aarch64', 'riscv', 'executionengine'\]/modules: ['core']/" "$rellume/meson.build"
[[ $(git -C "$rellume" rev-parse HEAD) == "$rellume_revision" ]]
printf '[binaries]\nllvm-config = %s\n' "'$work/llvm-make/bin/llvm-config'" > "$work/native.ini"
[[ -f $work/lift/build.ninja ]] || meson setup "$work/lift" "$rellume" --buildtype=minsize -Ddefault_library=static --native-file "$work/native.ini"
ninja -C "$work/lift" -j "$jobs" src/librellume.a subprojects/{fadec/libfadec,frvdec/libfrvdec,farmdec/libfarmdec}.a
config="$work/llvm-make/bin/llvm-config"
# shellcheck disable=SC2046
/usr/bin/clang++ $("$config" --cxxflags) -std=c++20 -Os -arch arm64 -DARMGT_RECOMPILE_MAIN=ArmgtRecompileMain -I "$rellume/include" cpu-arm64/{fuse,recompile}.cpp \
  "$work/lift/src/librellume.a" "$work"/lift/subprojects/*/*.a $("$config" --link-static --ldflags --libs aarch64 passes bitreader linker object) \
  $("$config" --link-static --system-libs) -Wl,-dead_strip -o "$work/armgt-fuse.new"
strip -x "$work/armgt-fuse.new"
if otool -L "$work/armgt-fuse.new" | tail -n +2 | grep -v '^\s*/usr/lib/'; then echo 'armgt-fuse needs a library players do not have.' >&2; exit 1; fi
[[ $(otool -l "$work/armgt-fuse.new" | awk '/minos/{print $2; exit}') == 14.4 ]]
codesign --force --sign - --timestamp=none "$work/armgt-fuse.new"
mv "$work/armgt-fuse.new" "$work/armgt-fuse"
cp "$work/src/llvm/LICENSE.TXT" "$work/LLVM-LICENSE.txt"
cp "$rellume/LICENSE" "$work/Rellume-LICENSE.txt"
echo "Built $work/armgt-fuse"
