"""Rebuild the native runtime of an existing stage against its cached guest objects.

Usage: relink_aot.py STAGE [--full]
After changing runtime or service sources (aot_startup.cpp, aot_services.cpp, ...),
only libarmgt_runtime.dylib is rebuilt incrementally (<1s). The first run on an older
monolithic stage (or --full) links armgt-game against @executable_path/runtime/libarmgt_runtime.dylib.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from stage_aot import build_runtime_dylib, link_runtime  # noqa: E402


def _links_runtime_dylib(binary: Path) -> bool:
    if not binary.is_file():
        return False
    out = subprocess.check_output(["/usr/bin/otool", "-L", str(binary)], text=True)
    return "@executable_path/runtime/libarmgt_runtime.dylib" in out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--full", action="store_true", help="Force full relink of armgt-game")
    args = parser.parse_args()
    runtime = args.stage / "runtime"
    if not (runtime / "aot_image.inc").is_file() or not (runtime / "objects.txt").is_file():
        sys.exit(f"{args.stage} predates relinkable stages; stage it again with stage_aot.py")
    binary = args.stage / "armgt-game"
    dylib = runtime / "libarmgt_runtime.dylib"
    start = time.monotonic()
    if not args.full and _links_runtime_dylib(binary):
        rebuilt = build_runtime_dylib(runtime, dylib)
        print(f"Rebuilt {dylib.name} ({rebuilt} TU(s)) in {time.monotonic() - start:.2f}s")
        return
    # Objects inside the stage are recorded relative to it; cached objects are absolute.
    objects = [args.stage / line for line in (runtime / "objects.txt").read_text().splitlines() if line]
    missing = [obj for obj in objects if not obj.is_file()]
    if missing:
        sys.exit(f"{len(missing)} guest objects are gone (first: {missing[0]}); stage it again")
    resolved = runtime / "objects.resolved.txt"
    resolved.write_text("".join(f"{obj}\n" for obj in objects))
    output = args.stage / "armgt-game.relink"
    link_runtime(runtime, resolved, output)
    os.replace(output, binary)
    print(f"Relinked {binary} + {dylib.name} in {time.monotonic() - start:.2f}s")


if __name__ == "__main__":
    main()
