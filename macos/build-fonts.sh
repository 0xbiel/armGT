#!/bin/bash
# Generate the runtime's fallback fonts from shadGT's open fonts, never from PS4 firmware.
# Usage: ARMGT_SHADGT_DIR=... bash macos/build-fonts.sh OUTPUT_FOLDER [OBJECT]
# Writes the sources to OUTPUT_FOLDER. With OBJECT, also compiles them for the launcher.
set -euo pipefail
: "${ARMGT_SHADGT_DIR:?Set ARMGT_SHADGT_DIR to a shadGT source checkout.}"
mkdir -p "$1"
out=$(cd "$1" && pwd -P)
tool=$(mktemp -d)
trap 'rm -rf "$tool"' EXIT
xcrun clang++ -O2 "$ARMGT_SHADGT_DIR/externals/imgui/misc/fonts/binary_to_compressed_c.cpp" -o "$tool/font-embed"
for f in NotoSans-Regular.ttf NotoSansArabic-Regular.ttf NotoSansCJK-Regular.ttc NotoSansSymbols2-Regular.ttf NotoSansThai-Regular.ttf ProggyVector-Regular.ttf; do
  name=$(echo "$f" | tr '[:upper:]-' '[:lower:]_')
  # From inside its folder, so that no private path ends up in the generated comment.
  (cd "$ARMGT_SHADGT_DIR/src/imgui/renderer/fonts" && "$tool/font-embed" -nostatic "$f" "imgui_font_${name%.*}") > "$out/$name.g.cpp.tmp"
  mv "$out/$name.g.cpp.tmp" "$out/$name.g.cpp"
done
if [[ -n ${2:-} ]]; then
  ln -s "$out" "$tool/imgui_fonts"
  xcrun clang++ -std=c++20 -O2 -arch arm64 -mmacosx-version-min=14.4 -I "$tool" -I "$ARMGT_SHADGT_DIR/src/imgui/renderer" \
    -c "$ARMGT_SHADGT_DIR/src/imgui/renderer/font_data.cpp" -o "$2"
fi
