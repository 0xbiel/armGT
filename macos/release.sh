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
[[ -s $launcher/Contents/Resources/runtime.a ]] || { echo 'Build the main launcher with runtime updates enabled.' >&2; exit 1; }
mkdir -p "$out"
tmp=$(mktemp -d "$out/.release.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
sparkle=${ARMGT_SPARKLE_DIR:?Point ARMGT_SPARKLE_DIR at the verified Sparkle distribution}
[[ $(plutil -extract CFBundleShortVersionString raw "$launcher/Contents/Info.plist") == "$version" ]]
[[ -d "$launcher/Contents/Frameworks/Sparkle.framework" ]]
[[ $("$sparkle/bin/generate_keys" --account org.armgt.player -p) == $(plutil -extract SUPublicEDKey raw "$launcher/Contents/Info.plist") ]] || { echo 'Unexpected update signing key.' >&2; exit 1; }
root="$tmp/disk"
app="$root/armGT.app"
helpers="$app/Contents/Helpers"
mkdir -p "$root"
ditto "$launcher" "$app"
mkdir -p "$helpers"
ditto "$main" "$helpers/armGT-main.app"
ditto "$direct" "$helpers/armGT-direct.app"

# Replace Homebrew's SPIRV-Tools with private copies inside a renderer that loads them. shadGT
# contains them already when ARMGT_SPIRV_ROOT had static libraries, which it needs for macOS 14.
bundle_spirv() {
  local app=$1 exe="$1/Contents/MacOS/armgt-daemon" fw="$1/Contents/Frameworks" lib
  if otool -L "$exe" | grep -q 'libSPIRV-Tools'; then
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
    codesign --force --sign - --timestamp=none "$fw"/*.dylib
  fi
  if find "$app" -type f \( -name armgt-daemon -o -name '*.dylib' \) -exec otool -L {} + | grep -q '^[[:space:]]*/opt/homebrew'; then
    echo "Homebrew path left in $app" >&2; exit 1
  fi
  codesign --force --sign - --timestamp=none "$app"
  codesign --verify --strict "$app"
}
# The player download promises macOS 14 for everything except Direct.
needs_macos_14() {
  local file needs
  while IFS= read -r file; do
    needs=$(otool -l "$file" 2>/dev/null | awk '/minos/{print $2; exit}')
    [[ -z $needs || $(printf '%s\n14.4\n' "$needs" | sort -V | tail -1) == 14.4 ]] || { echo "$file needs macOS $needs" >&2; exit 1; }
  done < <(find "$1" -type f \( -perm -100 -o -name '*.dylib' \) -not -path '*/armGT-direct.app/*')
}
bundle_spirv "$helpers/armGT-main.app"
bundle_spirv "$helpers/armGT-direct.app"
needs_macos_14 "$app"
cp "$spirv/LICENSE" "$app/Contents/Resources/SPIRV-Tools-LICENSE.txt"
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict "$app"

# Sparkle receives a single application at the ZIP root, not an installer folder.
mkdir "$tmp/feed"
name="armGT-$version-macOS-arm64"
ditto -c -k --norsrc --keepParent "$app" "$tmp/feed/$name.zip"
ditto -x -k "$tmp/feed/$name.zip" "$tmp/verify"
codesign --verify --deep --strict "$tmp/verify/armGT.app"
"$sparkle/bin/generate_appcast" --account org.armgt.player --maximum-deltas 0 \
  --download-url-prefix "https://github.com/0xbiel/armGT/releases/download/v$version/" "$tmp/feed"
"$sparkle/bin/sign_update" --account org.armgt.player --verify "$tmp/feed/appcast.xml"
python3 macos/dmg.py "$app" "$version" "$tmp/$name.dmg"
hdiutil verify -quiet "$tmp/$name.dmg"
mv "$tmp/feed/appcast.xml" "$tmp/feed/$name.zip" "$tmp/$name.dmg" "$out/"
echo "Verified installer, update ZIP and signed feed: $out"
