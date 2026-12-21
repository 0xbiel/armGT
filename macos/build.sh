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
cp LICENSE NOTICE.md scripts/{launch_gt7_armgt,armgt_memory,armgt_renderer_app,armgt_runtime_update}.py "$app/Contents/Resources/"
# A standalone launcher build can omit the runtime. Never copy a private stage.
if [[ ${branch:-} == main || ( ${1:-} == --launcher-only && -n ${ARMGT_SHADGT_DIR:-} && -f cpu-arm64/runtime_build.py ) ]]; then
  python3 cpu-arm64/runtime_build.py "$output/runtime-build" "$app/Contents/Resources/runtime.a" "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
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
  macos/Session.swift macos/ShaderCache.swift macos/PackageImport.swift macos/Icon.swift macos/Launcher.swift -o "$app/Contents/MacOS/armGT"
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
