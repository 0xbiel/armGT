#!/bin/bash
# Build private CPU inputs separately from the shareable launcher. Never unpack packages.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
fail() { echo "$*" >&2; exit 1; }
[[ $(uname -m) == arm64 ]] || fail 'Use an Apple Silicon Mac in a native Terminal.'
[[ $# -ge 1 && $# -le 2 ]] || fail 'Usage: bash macos/prepare-stage.sh /absolute/path/to/elf [/absolute/path/to/new-stage]'
elf=$1
stage=${2:-"$PWD/local/native-cpu-tools/aot-stage"}
[[ $elf == /* && $stage == /* ]] || fail 'Use full paths, not relative paths.'
if [[ -e $stage || -L $stage ]]; then
  if [[ -d $stage && -f $stage/armgt-game && -x $stage/armgt-game &&
        -s $stage/runtime/libarmgt_runtime.dylib && -s $stage/image-1-0.bin ]]; then
    fail "Stage already exists at $stage. Check that it matches your game before selecting it."
  fi
  fail "Destination exists without a complete stage at $stage. Its contents were left untouched."
fi
[[ -f $elf/eboot.bin && -d $elf/sce_module ]] || fail 'Select an ELF folder with eboot.bin and sce_module/, not a package or a firmware folder.'
python3 - "$elf" <<'PY'
import sys
from pathlib import Path
if sys.version_info < (3,10): sys.exit('Python 3.10 or later is required.')
root=Path(sys.argv[1]); modules=list((root/'sce_module').glob('*.prx'))
if not modules: sys.exit('Missing game modules in sce_module/.')
for src in [root/'eboot.bin',*modules]:
    with src.open('rb') as f:
        if f.read(4)!=b'\x7fELF': sys.exit(f'{src.name} is not a decrypted ELF. Supply your own prepared files.')
PY
for tool in cmake meson ninja git xcrun brew; do command -v "$tool" >/dev/null || fail "Missing $tool. See the CPU setup guide."; done
[[ -f /opt/homebrew/lib/libfreetype.dylib && -d /opt/homebrew/include/freetype2 ]] || fail 'Install FreeType with brew install freetype.'
export SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
export CC=/usr/bin/clang CXX=/usr/bin/clang++
export PATH="${LLVM_PREFIX:-$(brew --prefix llvm)}/bin:$PATH"
llvm=$(llvm-config --version)
case $llvm in 22.*|23.*) ;; *) fail 'Use LLVM 22 or 23 via LLVM_PREFIX.';; esac
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || fail 'CMAKE_BUILD_PARALLEL_LEVEL must be a positive number.'
base="$PWD/local/native-cpu-tools"
mkdir -p "$base"
# Own only our private dependency folders; never patch a user-supplied checkout.
checkout() {
  local dest=$1 remote=$2 revision=$3
  if [[ ! -e $dest ]]; then
    git init -q "$dest"
    git -C "$dest" remote add origin "$remote"
  fi
  [[ -d $dest/.git && $(git -C "$dest" remote get-url origin) == "$remote" ]] || fail "Unexpected checkout: $dest"
  if ! git -C "$dest" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$dest" fetch --depth 1 origin "$revision"
    git -C "$dest" checkout --detach "$revision"
  fi
  [[ $(git -C "$dest" rev-parse HEAD) == "$revision" ]] || fail "Unexpected revision in $dest"
}
if [[ -z ${ARMGT_SHADGT_DIR:-} ]]; then
  export ARMGT_SHADGT_DIR="$base/shadgt-runtime"
  checkout "$ARMGT_SHADGT_DIR" https://github.com/RyGT-Team/shadGT.git 2d5be8edf813216463a31ba090d28856133939af
  git -C "$ARMGT_SHADGT_DIR" submodule update --init -- externals/fmt externals/imgui externals/magic_enum
  # Without this, GT7's compute queues resume at a stale offset after a scene change and the
  # game freezes on its way into a race.
  ring="$PWD/cpu-arm64/shadgt-compute-ring.patch"
  if ! git -C "$ARMGT_SHADGT_DIR" apply --reverse --check "$ring" 2>/dev/null; then
    git -C "$ARMGT_SHADGT_DIR" apply "$ring"
  fi
fi
[[ -f $ARMGT_SHADGT_DIR/src/core/libraries/gnmdriver/gnmdriver.cpp ]] || fail 'ARMGT_SHADGT_DIR must point to a compatible source checkout.'
rellume="$base/rellume-armgt"
checkout "$rellume" https://github.com/aengelke/rellume.git 62a32d40154ef4735c2ee230ee090c12375e695b
git -C "$rellume" submodule update --init --recursive
patches=("$PWD"/cpu-arm64/rellume-{high-byte,count-zeros,vex-compare,bextr,report-unsupported}.patch)
if [[ ! -f $rellume/.git/armgt-patched ]]; then
  git -C "$rellume" diff --quiet HEAD || fail "Unrecognized edits in $rellume"
  git -C "$rellume" apply "${patches[@]}"
  shasum -a 256 "${patches[@]}" > "$rellume/.git/armgt-patched"
fi
shasum -a 256 -c "$rellume/.git/armgt-patched"
# Link the lifter into the compiler. A separate library next to it is one more unsigned file for
# macOS to scan, and XProtect reports that it cannot resolve its @rpath.
lift="$base/lift-static-$llvm"
[[ -f $lift/build.ninja ]] || meson setup "$lift" "$rellume" --buildtype=release --default-library=static
ninja -C "$lift" -j "$jobs" src/librellume.a subprojects/{fadec/libfadec,frvdec/libfrvdec,farmdec/libfarmdec}.a
cmake -S . -B local/native-cpu-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DARMGT_CPU_ONLY=ON -DLLVM_DIR="$(llvm-config --cmakedir)" \
  -DRELLUME_INCLUDE_DIR="$rellume/include" -DRELLUME_LIBRARY="$lift/src/librellume.a;$lift/subprojects/fadec/libfadec.a;$lift/subprojects/frvdec/libfrvdec.a;$lift/subprojects/farmdec/libfarmdec.a"
cmake --build local/native-cpu-build --target armgt-recompile armgt-fuse --parallel "$jobs"
python3 -m venv "$base/venv"
"$base/venv/bin/python" -m pip install -r cpu-arm64/requirements.txt
# Build the runtime's fallback fonts from shadGT's local inputs, never from PS4 firmware.
bash macos/build-fonts.sh local/generated_fonts/imgui_fonts
printf '[armGT stage] macOS %s (%s), LLVM %s, %s workers, %s UTC\n' \
  "$(sw_vers -productVersion)" "$(sw_vers -buildVersion)" "$llvm" "$jobs" "$(date -u '+%Y-%m-%d %H:%M:%S')"
"$base/venv/bin/python" -u cpu-arm64/stage_aot.py "$elf" "$stage" \
  --compiler "$PWD/local/native-cpu-build/cpu-arm64/armgt-recompile" --all-functions --jobs "$jobs" \
  --entry eboot.bin+0x33499a0
# Join the hottest functions back together. The stage already works without this.
"$base/venv/bin/python" -u cpu-arm64/fuse_stage.py "$stage" "$elf" --jobs "$jobs" \
  --compiler "$PWD/local/native-cpu-build/cpu-arm64/armgt-fuse" || echo 'Continuing without joined functions.'
echo "Choose this Native stage in armGT: $stage"
