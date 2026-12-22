#!/usr/bin/env python3
"""Fuzz fused guest functions (cpu-arm64/fuse.cpp) against the separate pieces they replace.

Usage: test_fused.py STAGE ELF_FOLDER TOOLS [--functions FILE] [--part K/N] [--cases N] [--seed N]
TOOLS holds armgt-fuse and armgt-recompile. Each function starts at each of its entry points
from random registers and memory. Calls reach a stand-in that scrambles registers and sometimes
returns elsewhere. Bad pointers must fault at the same access. Flags are compared except after a
call or return, where the guest's calling convention leaves them undefined.
"""
import argparse
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cpu-arm64"))
from fuse_stage import Guest, build_objects, llvm_clang, run  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("stage", type=Path)
parser.add_argument("elf", type=Path)
parser.add_argument("tools", type=Path)
parser.add_argument("--functions", type=Path, default=ROOT / "cpu-arm64/hot-functions-1.71.inc")
parser.add_argument("--part", default="0/1", help="check every Nth function, starting at K")
parser.add_argument("--cases", type=int, default=10, help="per entry point")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--jobs", type=int, default=4)
args = parser.parse_args()

image = (args.stage / "runtime/aot_image.inc").read_text()
base = int(re.search(r'\{"eboot\.bin",(\d+),', image)[1])
guest = Guest((args.elf / "eboot.bin").resolve(), base)
tools, sdk = args.tools.resolve(), run("xcrun", "--show-sdk-path").strip()
part, parts = map(int, args.part.split("/"))
functions = [base + int(l, 16) for l in args.functions.read_text().splitlines() if l and l[0] != "#"]
starts = set(guest.starts)
functions = [f for f in functions if f in starts and guest.bounds(f)[1] - f <= 60000
             and not any(f <= x < guest.bounds(f)[1] for x in guest.overrides)][part::parts]

with tempfile.TemporaryDirectory(prefix="armgt-fused-test-") as folder:
    work = Path(folder)
    include = ("-std=c++20", "-O2", "-arch", "arm64", "-w", "-I", ROOT / "cpu-arm64")
    run("xcrun", "clang++", *include, "-Wl,-export_dynamic", ROOT / "tests/fused_verify.cpp", "-o", work / "verify")
    (work / "segments").write_text("\n".join(" ".join(m) for m in re.findall(r'\{(\d+),(\d+),(\d+),"(image-1-\d+\.bin)"\}', image)) + "\n")
    objects = build_objects(guest, functions, work, tools / "armgt-fuse", args.jobs, batch=1)

    def check(item):
        entry, obj = item
        name = obj.with_suffix("")
        spec = [line.split() for line in name.with_suffix(".spec").read_text().splitlines()]
        source = name.with_suffix(".cpp").read_text().replace("armgt_vec_", "armgt_guest_")
        Path(f"{name}.ref.cpp").write_text(source)
        run(llvm_clang(), *include, "-ffp-contract=off", "-fno-math-errno", "-mcpu=apple-m1", "-isysroot", sdk, "-c", f"{name}.ref.cpp", "-o", f"{name}.v.o")
        pieces, lifted = [f"{name}.v.o"], [hex(int(l[1], 16) - base) for l in spec if l[0] == "S"]
        if lifted:
            run(tools / "armgt-recompile", guest.elf, f"{name}.s.o", "--cfg", hex(base), "--no-chain-exits", "--cpu", "apple-m1",
                "--within", f"{entry:#x},{guest.bounds(entry)[1]:#x}", *lifted)
            pieces.append(f"{name}.s.o")
        run("xcrun", "clang++", "-arch", "arm64", "-dynamiclib", *pieces, "-o", f"{name}.ref.dylib")
        Path(f"{name}.syms").write_text("\n".join(s for s in run("nm", "-gjU", f"{name}.ref.dylib").split()
                                                  if s.startswith("_armgt_guest_1")))
        outside = [s for s in run("nm", "-uj", obj).split() if s.startswith("_armgt_guest_")]
        Path(f"{name}.stub.s").write_text(".text\n.p2align 2\n" + "".join(f".globl {s}\n{s}:\n" for s in outside)
                                          + "b _fakeCallee\n.data\n.p2align 3\n.globl _armgt_fused_step\n_armgt_fused_step: .quad 0\n")
        run("xcrun", "clang", "-arch", "arm64", "-c", f"{name}.stub.s", "-o", f"{name}.stub.o")
        run("xcrun", "clang++", "-arch", "arm64", "-dynamiclib", "-Wl,-undefined,dynamic_lookup", obj, f"{name}.stub.o", "-o", f"{name}.t.dylib")
        Path(f"{name}.entries").write_text("".join(f"{l[1]} armgt_fused_{entry:x}\n" for l in spec if l[0] == "E"))
        result = subprocess.run([str(x) for x in (work / "verify", f"{name}.t.dylib", f"{name}.ref.dylib", f"{name}.syms", f"{name}.entries",
                                 args.cases, args.seed, args.stage.resolve(), work / "segments")], capture_output=True, text=True)
        return entry, result.returncode, result.stdout.strip()

    # build_objects groups one function per object, in order.
    totals, bad = [0, 0, 0, 0], []
    with ThreadPoolExecutor(args.jobs) as pool:
        for entry, code, text in pool.map(check, zip(functions, objects)):
            numbers = re.search(r"ok (\d+) to-fault (\d+) skipped (\d+) bad (\d+)", text)
            if numbers:
                totals = [a + int(b) for a, b in zip(totals, numbers.groups())]
            if code or not numbers:
                bad.append(entry)
                print(f"{entry - base:#x} exit {code}: {text}", flush=True)
print("%d functions: %d runs completed, %d stopped at the same fault, %d skipped, %d differ" % (len(functions), *totals))
sys.exit(bool(bad))
