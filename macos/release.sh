#!/bin/bash
# Assemble the player download: launcher, both renderers with SPIRV-Tools bundled, and notices.
# No game files, native stage, fonts, firmware, keys or package tool are included.
# Usage: bash macos/release.sh VERSION armGT.app shadGT-Renderer.app Direct-Renderer.app OUTPUT_DIR
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -eq 5 ]] || { echo 'Usage: bash macos/release.sh VERSION armGT.app MAIN_RENDERER.app DIRECT_RENDERER.app OUTPUT_DIR' >&2; exit 2; }
version=$1 launcher=$2 main=$3 direct=$4 out=$5
spirv=${ARMGT_SPIRV_ROOT:-$(brew --prefix spirv-tools)}
for app in "$launcher" "$main" "$direct"; do [[ -d $app/Contents/MacOS ]] || { echo "Not an app: $app" >&2; exit 1; }; done
[[ $(plutil -extract CFBundleIdentifier raw "$launcher/Contents/Info.plist") == org.armgt.player ]] || { echo 'Unexpected launcher.' >&2; exit 1; }
mkdir -p "$out"
tmp=$(mktemp -d "$out/.release.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
root="$tmp/armGT"
mkdir -p "$root/main/daemon" "$root/direct/daemon"
ditto "$launcher" "$root/armGT.app"
ditto "$main" "$root/main/daemon/armGT Renderer.app"
ditto "$direct" "$root/direct/daemon/armGT Renderer.app"

# Replace Homebrew's SPIRV-Tools with private copies inside each renderer.
bundle_spirv() {
  local app=$1 exe="$1/Contents/MacOS/armgt-daemon" fw="$1/Contents/Frameworks" lib
  mkdir -p "$fw"
  for lib in libSPIRV-Tools libSPIRV-Tools-opt; do
    cp "$(readlink -f "$spirv/lib/$lib.dylib")" "$fw/$lib.dylib"
    chmod 644 "$fw/$lib.dylib"
    install_name_tool -id "@rpath/$lib.dylib" "$fw/$lib.dylib"
    while read -r dep _; do
      case $dep in */$lib.dylib) install_name_tool -change "$dep" "@rpath/$lib.dylib" "$exe";; esac
    done < <(otool -L "$exe" | tail -n +2)
  done
  install_name_tool -add_rpath @loader_path "$fw/libSPIRV-Tools-opt.dylib"
  otool -l "$exe" | grep -q '@executable_path/../Frameworks' || install_name_tool -add_rpath @executable_path/../Frameworks "$exe"
  if otool -L "$exe" "$fw"/*.dylib | grep -q /opt/homebrew; then echo "Homebrew path left in $app" >&2; exit 1; fi
  codesign --force --sign - --timestamp=none "$fw"/*.dylib
  codesign --force --sign - --timestamp=none "$app"
  codesign --verify --strict "$app"
}
bundle_spirv "$root/main/daemon/armGT Renderer.app"
bundle_spirv "$root/direct/daemon/armGT Renderer.app"

cp LICENSE NOTICE.md "$root/"
cp "$spirv/LICENSE" "$root/SPIRV-Tools-LICENSE.txt"
cat > "$root/README.txt" <<GUIDE
armGT $version for Apple Silicon Macs

Contents: armGT.app (launcher), the shadGT renderer (main/) and the experimental Direct renderer (direct/).
Keep these folders together. The launcher finds both renderers automatically.

First launch: macOS blocks apps that aren't notarized. Open armGT.app once, then go to
System Settings > Privacy & Security and click Open Anyway. When you press Play, armGT asks
you to trust the renderer and clears the download flag on it.

You also need:
- Your own extracted copy of Gran Turismo 7 (CUSA24769 v1.71), or your own .pkg plus
  LibOrbisPkg's PkgTool.Core (Game files > Install from package).
- A native stage built from your game's decrypted elf/ folder (see the project README).
No PS4 system folder or fonts are required.

Not included: game files, native stages, firmware, fonts, keys or a package tool.
Source code: armGT (GPL-2.0-or-later) is on GitHub; the matching shadGT source archive is
attached to the same release. SPIRV-Tools is included under Apache-2.0 (SPIRV-Tools-LICENSE.txt).
GUIDE
zip="$out/armGT-$version-macOS-arm64.zip"
rm -f "$zip"
ditto -c -k --norsrc --keepParent "$root" "$zip"
ditto -x -k "$zip" "$tmp/verify"
for app in "$tmp/verify/armGT/armGT.app" "$tmp/verify/armGT/main/daemon/armGT Renderer.app" "$tmp/verify/armGT/direct/daemon/armGT Renderer.app"; do
  codesign --verify --strict "$app"
done
echo "Release ZIP: $zip"
