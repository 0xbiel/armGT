#!/bin/bash
# Package the launcher and corresponding source, not a local game installation.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${ARMGT_BUILD_ROOT:-"$PWD/build"}
mkdir -p "$out"
tmp=$(mktemp -d "$out/.package.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
src="$tmp/armGT-launcher-source"
mkdir -p "$src/macos" "$src/scripts"
cp LICENSE NOTICE.md "$src/"
cp macos/{Launcher.swift,Style.swift,LANPage.swift,Session.swift,StageBuild.swift,KeyMap.swift,Controls.swift,ShaderCache.swift,PackageImport.swift,LANRelay.swift,Tracks.swift,Icon.swift,SessionTests.swift,Info.plist,build.sh,package.sh,release.sh,dmg.py} "$src/macos/"
cp scripts/{armgt_memory,armgt_renderer_app,armgt_runtime_update,armgt_server,launch_gt7_armgt}.py "$src/scripts/"
cat > "$src/README.md" <<'GUIDE'
# armGT launcher source

On an Apple Silicon Mac with Xcode run `bash macos/build.sh --launcher-only`, then `open build/armGT.app`.
The app needs Python 3 and a separately built armGT renderer, extracted game and native stage. This source archive contains only the launcher. See the full armGT project for CPU staging and renderer builds.

Test without a game: `mkdir -p build && xcrun swiftc -parse-as-library macos/Session.swift macos/StageBuild.swift macos/KeyMap.swift macos/ShaderCache.swift macos/PackageImport.swift macos/LANRelay.swift macos/Tracks.swift macos/SessionTests.swift -o build/session-tests && build/session-tests`.
GUIDE
# Build from the exact source to be shipped, not an existing .app in the build tree.
ARMGT_BUILD_ROOT="$tmp/compiled" bash "$src/macos/build.sh" --launcher-only
ditto -c -k --norsrc --keepParent "$tmp/compiled/armGT.app" "$tmp/armGT-launcher.zip"
ditto -c -k --norsrc --keepParent "$src" "$tmp/armGT-launcher-source.zip"
ditto -x -k "$tmp/armGT-launcher.zip" "$tmp/verify"
codesign --verify --strict "$tmp/verify/armGT.app"
mv "$tmp/armGT-launcher.zip" "$tmp/armGT-launcher-source.zip" "$out/"
echo "Launcher and source ZIPs: $out"
