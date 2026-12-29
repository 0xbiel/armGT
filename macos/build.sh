#!/bin/bash
# Build the selected branch's renderer next to, never inside, the launcher.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -m) == arm64 ]] || { echo 'Run from a native arm64 Terminal on an Apple Silicon Mac.' >&2; exit 1; }
output=${ARMGT_BUILD_ROOT:-"$PWD/build"}
mkdir -p "$output"
output=$(cd "$output" && pwd -P)
case ${1:-} in
  --launcher-only) ;;
  '')
    if [[ -f direct/CMakeLists.txt ]]; then
      branch=direct
      shadgt=OFF
      xcrun --find metal-as >/dev/null
      xcrun --find metallib >/dev/null
    else
      branch=main
      shadgt=ON
      # Without this the renderer needs the build machine's macOS. Direct does need its own.
      export MACOSX_DEPLOYMENT_TARGET=14.0
      : "${ARMGT_SHADGT_DIR:?Set ARMGT_SHADGT_DIR to a compatible shadGT source checkout.}"
      for f in src/shader_recompiler/ir/passes/{guarded_resource_proof_pass,hoist_wave64_sections_pass}.cpp src/video_core/renderer_vulkan/geometry_vertex_pull.cpp externals/sirit/CMakeLists.txt; do
        [[ -f $ARMGT_SHADGT_DIR/$f ]] || { echo "Missing $f. Check your shadGT revision and submodules." >&2; exit 1; }
      done
    fi
    cmake -S . -B "$output/$branch" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
      -DARMGT_CPU_ONLY=OFF -DARMGT_BUILD_TESTS=OFF -DARMGT_BUILD_SHADGT_RENDERER=OFF \
      -DARMGT_ENABLE_SHADGT_ARM64="$shadgt" \
      -DARMGT_SHADGT_DIR="${ARMGT_SHADGT_DIR:-}" -DARMGT_SPIRV_ROOT="${ARMGT_SPIRV_ROOT:-$(brew --prefix)}" \
      -DARMGT_PGO_PROFILE="${ARMGT_PGO_PROFILE:-}"
    cmake --build "$output/$branch" --target armgt-daemon-app --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
    ;;
  *) echo 'Usage: bash macos/build.sh [--launcher-only]' >&2; exit 2;;
esac
# Always assemble a fresh bundle from an allowlist, including when rebuilding.
tmp=$(mktemp -d "$output/.app.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
app="$tmp/armGT.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources" "$tmp/armGT.iconset"
cp macos/Info.plist "$app/Contents/"
cp LICENSE NOTICE.md scripts/{launch_gt7_armgt,armgt_memory,armgt_renderer_app,armgt_runtime_update,armgt_server}.py "$app/Contents/Resources/"
# A standalone launcher build can omit the runtime. Never copy a private stage.
if [[ ${branch:-} == main || ( ${1:-} == --launcher-only && -n ${ARMGT_SHADGT_DIR:-} && -f cpu-arm64/runtime_build.py ) ]]; then
  python3 cpu-arm64/runtime_build.py "$output/runtime-build" "$app/Contents/Resources/runtime.a" "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
fi
# Optional: the tool that joins a stage's game functions (macos/build-fuse.sh). It works from the
# player's own game files. Nothing from the game is included.
if [[ -n ${ARMGT_FUSE_DIR:-} ]]; then
  cpu="$app/Contents/Resources/cpu"
  mkdir -p "$app/Contents/Helpers" "$cpu/lib"
  cp "$ARMGT_FUSE_DIR/armgt-fuse" "$app/Contents/Helpers/"
  ln -s armgt-fuse "$app/Contents/Helpers/armgt-recompile"
  # The open fallback fonts let the app build a player's first stage, too.
  : "${ARMGT_SHADGT_DIR:?The stage tools need shadGT for their fallback fonts.}"
  bash macos/build-fonts.sh "$output/fonts" "$app/Contents/Resources/fonts.o"
  { echo 'fonts.o contains Noto Sans, Noto Sans Arabic, Noto Sans CJK, Noto Sans Symbols 2, Noto Sans Thai and ProggyVector, unmodified.'
    sed -n '/src\/imgui\/renderer\/fonts/,/SPDX-License-Identifier/p' "$ARMGT_SHADGT_DIR/REUSE.toml" | sed -n 's/^path = "src\/imgui\/renderer\/fonts\/\(.*\)"/\n\1/p; s/^SPDX-[A-Za-z-]* = "\(.*\)"/\1/p'
    printf '\n\n'; cat "$ARMGT_SHADGT_DIR/LICENSES/OFL-1.1.txt"; printf '\n\n'; cat "$ARMGT_SHADGT_DIR/LICENSES/MIT.txt"; } > "$app/Contents/Resources/Fonts-LICENSE.txt"
  cp "$ARMGT_FUSE_DIR/LLVM-LICENSE.txt" "$ARMGT_FUSE_DIR/Rellume-LICENSE.txt" "$app/Contents/Resources/"
  cp cpu-arm64/aot_entry.cpp cpu-arm64/native_sync.hpp cpu-arm64/{fuse_stage,game_elf,rebuild_stage,stage_aot,gen_service_nids,guest_memory,jit_one,jump_tables,prx_module,elf_image,aot_vectors,aot_vex_generic,aot_x87}.py cpu-arm64/aot_*.hpp cpu-arm64/hot-functions-1.71.inc "$cpu/"
  python3 -m venv "$tmp/pip"
  "$tmp/pip/bin/python" -m pip install -q --disable-pip-version-check --no-compile --no-deps --only-binary :all: \
    --platform macosx_11_0_arm64 --python-version 3.9 --target "$cpu/lib" -r cpu-arm64/requirements.txt
  rm -rf "$cpu/lib/bin" "$cpu/lib/capstone/include"
  for f in "$app/Contents/Helpers/armgt-fuse" "$cpu/lib/capstone/lib/libcapstone.dylib"; do
    needs=$(otool -l "$f" | awk '/minos|^ *version [0-9]/{print $2; exit}')
    [[ $(printf '%s\n14.4\n' "$needs" | sort -V | tail -1) == 14.4 ]] || { echo "$f needs macOS $needs" >&2; exit 1; }
    codesign --force --sign - --timestamp=none "$f"
  done
fi
xcrun swiftc -parse-as-library -D ARMGT_ICON_TOOL macos/Icon.swift -o "$tmp/icon-tool"
"$tmp/icon-tool" "$tmp/armGT.iconset"
iconutil -c icns "$tmp/armGT.iconset" -o "$app/Contents/Resources/armGT.icns"
# Official builds opt into the signed release channel. Local builds stay offline.
updater=()
if [[ -n ${ARMGT_SPARKLE_DIR:-} ]]; then
  framework="$ARMGT_SPARKLE_DIR/Sparkle.framework"
  codesign --verify --deep --strict "$framework"
  mkdir -p "$app/Contents/Frameworks"
  ditto "$framework" "$app/Contents/Frameworks/Sparkle.framework"
  cp "$ARMGT_SPARKLE_DIR/LICENSE" "$app/Contents/Resources/Sparkle-LICENSE.txt"
  updater=(-D ARMGT_UPDATES -F "$ARMGT_SPARKLE_DIR" -framework Sparkle -Xlinker -rpath -Xlinker @executable_path/../Frameworks)
fi
xcrun swiftc ${updater[@]+"${updater[@]}"} -O -j 1 -target arm64-apple-macosx14.0 -parse-as-library \
  macos/Session.swift macos/StageBuild.swift macos/KeyMap.swift macos/Controls.swift macos/ShaderCache.swift macos/PackageImport.swift macos/LANRelay.swift macos/Tracks.swift macos/Icon.swift macos/Style.swift macos/LANPage.swift macos/Launcher.swift -o "$app/Contents/MacOS/armGT"
codesign --force --sign - --timestamp=none "$app"
codesign --verify --strict "$app"
if [[ -e "$output/armGT.app" || -L "$output/armGT.app" ]]; then
  [[ ! -L "$output/armGT.app" && $(plutil -extract CFBundleIdentifier raw "$output/armGT.app/Contents/Info.plist") == org.armgt.player ]] || { echo 'Choose another ARMGT_BUILD_ROOT to avoid replacing an unrelated app.' >&2; exit 1; }
  mv "$output/armGT.app" "$tmp/previous.app"
  mv "$app" "$output/armGT.app" || { mv "$tmp/previous.app" "$output/armGT.app"; exit 1; }
else
  mv "$app" "$output/armGT.app"
fi
echo "Built $output/armGT.app"
