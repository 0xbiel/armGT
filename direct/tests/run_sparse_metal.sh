#!/bin/sh
# Build only the synthetic fixture, through independent MSL and AIR paths.
set -eu
if [ "$#" -ne 3 ]; then exit 2; fi
for tool in metal metal-as metal-opt metallib; do
    xcrun --find "$tool" >/dev/null || exit 77
done
out=$(mktemp -d "${TMPDIR:-/tmp}/armgt-sparse.XXXXXXXX")
trap 'rm -rf "$out"' EXIT
"$1" "$out/fixture"
xcrun metal -std=metal3.1 -fno-fast-math -O2 -c "$3" -o "$out/reference.air"
xcrun metallib "$out/reference.air" -o "$out/reference.metallib"
xcrun metal -std=metal3.1 -fno-fast-math -O2 -c "$out/fixture.metal" -o "$out/msl.air"
xcrun metallib "$out/msl.air" -o "$out/msl.metallib"
xcrun metal-as "$out/fixture.ll" -o "$out/direct.air"
xcrun metal-opt --air-verify "$out/direct.air" -o "$out/verified.air"
xcrun metallib "$out/verified.air" -o "$out/air.metallib"
"$2" "$out/reference.metallib" "$out/msl.metallib" "$out/air.metallib"
