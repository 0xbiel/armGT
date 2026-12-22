#!/usr/bin/env python3
"""Join a stage's hot guest functions back into single native functions.

Usage: fuse_stage.py STAGE ELF_FOLDER --compiler armgt-fuse [--functions FILE] [--jobs N]
       fuse_stage.py STAGE --undo

The stage compiles each guest function as many small native functions. This builds
runtime/libarmgt_fused.dylib, where a whole function is one native function, and makes the
original entry of each one return to the dispatcher so every caller reaches the new code. The
untouched executable stays next to it as armgt-game.unfused. Do not run the game meanwhile.
"""
import argparse
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# Bump when the joined code or the function list changes, so armGT rebuilds older stages.
VERSION = 1
MARKER = "runtime/fused.txt"
FAILED = "runtime/fused-failed.txt"
LIBRARY = "runtime/libarmgt_fused.dylib"
TEXT_BASE = 0x100000000  # the executable's __TEXT, at file offset 0
RET = struct.pack("<I", 0xD65F03C0)
# Runtime-wrapped PRT entries, as in stage_aot.py.
WRAPPED = (0x271C3D3, 0x271C3D7, 0x271C3DF, 0x271C3E7, 0x271C905)


def runtime_overrides():
    """Guest offsets the runtime replaces with its own code: leave those functions alone."""
    out = set(WRAPPED)
    for name in ("livery", "biquad", "local_shop", "race_options", "room_name", "local_players", "lan"):
        for line in re.finditer(r"constexpr\s+Address\s+([^;]+);", (HERE / f"aot_{name}.hpp").read_text()):
            out.update(int(v, 16) for v in re.findall(r"=\s*(0x[0-9a-fA-F]+)", line[1]))
    return out


class Guest:
    def __init__(self, elf, base):
        from elf_image import Image
        self.elf, self.base = elf, base
        image = Image(elf, base, 1)
        self.starts = sorted(image.function_starts)
        self.code = next(s for s in image.segments if s.flags & 1)
        self.low = base + self.code.start
        self.high = self.low + self.code.size
        self.bytes = bytes(self.code.data)
        self.segments = [(base + s.start, s.data) for s in image.segments]
        self.overrides = {base + x for x in runtime_overrides()}

    def bounds(self, pc):
        k = bisect_right(self.starts, pc) - 1
        return self.starts[k], self.starts[k + 1] if k + 1 < len(self.starts) else self.high

    def decode(self, md, pc):
        return next(md.disasm(self.bytes[pc - self.low:pc - self.low + 15], pc, 1), None)

    def tables(self, low, high, md):
        """Targets of a function's switch tables.

        Any rip-relative `lea` may load a table of displacements, however far it is from the
        jump: an interpreter loads it once before its loop. Keep tables whose entries land on
        instructions of this function."""
        from capstone.x86_const import X86_OP_IMM, X86_REG_RIP
        from jit_one import find_jump_table_targets
        leas, starts, jumps, pc = set(), set(), False, low
        while pc < high:
            insn = self.decode(md, pc)
            if not insn:
                pc += 1
                continue
            starts.add(pc)
            if insn.mnemonic == "jmp" and insn.operands[0].type != X86_OP_IMM:
                jumps = True
            elif insn.mnemonic == "lea" and insn.operands[1].mem.base == X86_REG_RIP:
                leas.add(pc + insn.size + insn.operands[1].mem.disp)
            pc += insn.size
        if not jumps:
            return []
        out = set(find_jump_table_targets(self.code, self.low, self.segments, low, high, md))
        leas = sorted(leas)
        for k, table in enumerate(leas):
            segment = next(((a, d) for a, d in self.segments if a <= table < a + len(d)), None)
            if not segment or low <= table < high:
                continue
            start, data = segment
            stop = min(leas[k + 1] if k + 1 < len(leas) else table + 16384, table + 16384, start + len(data))
            found = []
            for at in range(table, stop - 3, 4):
                target = table + struct.unpack_from("<i", data, at - start)[0]
                if not low <= target < high:
                    break
                found.append(target)
            if len(found) >= 2:
                out.update(found)
        return sorted(out & starts)  # a target inside an instruction is data after the table

    def analyze(self, entry):
        """Split a function into pieces. Returns spec lines, vector lowerings and entry points."""
        from aot_vectors import lower_vector
        from capstone import CS_ARCH_X86, CS_GRP_CALL, CS_GRP_INT, CS_GRP_JUMP, CS_GRP_RET, CS_MODE_64, Cs
        from capstone.x86_const import X86_OP_IMM
        md = Cs(CS_ARCH_X86, CS_MODE_64)
        md.detail = True
        low, high = self.bounds(entry)
        if low != entry:
            raise ValueError(f"{entry - self.base:#x} is not a function start")
        tables = self.tables(low, high, md)
        insns, vectors = {}, {}
        leaders, entries = {entry, *tables}, {entry, *tables}
        calls, returns, indirect = set(), set(), set()
        queue = deque(leaders)
        while queue:
            pc = queue.popleft()
            while pc not in insns and low <= pc < high:
                insn = self.decode(md, pc)
                if not insn:
                    break
                after = pc + insn.size
                insns[pc] = (after, False)
                code = lower_vector(insn)
                if code is not None:
                    vectors[pc] = code
                    leaders |= {pc, after}
                elif insn.group(CS_GRP_CALL):
                    insns[pc] = (after, True)
                    calls.add(pc)
                    leaders.add(after)
                    if low <= after < high:
                        entries.add(after)
                        queue.append(after)
                    break
                elif insn.group(CS_GRP_JUMP):
                    insns[pc] = (after, True)
                    if insn.operands[0].type != X86_OP_IMM:
                        indirect.add(pc)
                    elif low <= insn.operands[0].imm < high:
                        leaders.add(insn.operands[0].imm)
                        queue.append(insn.operands[0].imm)
                    if insn.mnemonic == "jmp":
                        break
                    leaders.add(after)
                elif insn.group(CS_GRP_RET) or insn.group(CS_GRP_INT):
                    insns[pc] = (after, True)
                    if insn.group(CS_GRP_RET):
                        returns.add(pc)
                    break
                pc = after
        segments, owner = [], {}
        for start in sorted(leaders & insns.keys() - vectors.keys()):
            pc = start
            while True:
                last = pc
                pc, ends = insns[last]
                if ends or pc in leaders or pc not in insns or pc in vectors:
                    break
            segments.append((start, pc))
            owner[last] = start
        entries &= insns.keys()
        spec = [f"F {entry:x}", *(f"S {a:x} {b:x}" for a, b in segments), *(f"V {a:x}" for a in sorted(vectors)),
                *(f"E {a:x}" for a in sorted(entries))]
        if tables:
            spec += [f"J {owner[j]:x} " + " ".join(f"{t:x}" for t in tables) for j in sorted(indirect)]
        for pc in sorted(calls):
            after = insns[pc][0]
            spec.append(f"K {owner[pc]:x} {after:x}" if after in entries else f"C {owner[pc]:x}")
        spec += [f"C {owner[pc]:x}" for pc in sorted(returns)]
        return spec, vectors, sorted(entries)


def run(*command, **options):
    result = subprocess.run([str(c) for c in command], capture_output=True, text=True, **options)
    if result.returncode:
        raise RuntimeError(f"{Path(str(command[0])).name} failed: {result.stderr.strip()[-1200:]}")
    return result.stdout


def llvm_clang():
    """Xcode's clang, which runtime updates already need. ARMGT_FUSE_CLANG picks another."""
    return os.environ.get("ARMGT_FUSE_CLANG") or run("xcrun", "--find", "clang++").strip()


def worker_count():
    """Leave two cores free, and about 2 GB of memory for each worker."""
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") >> 31
    return max(1, min((os.cpu_count() or 4) - 2, memory))


def build_objects(guest, functions, work, compiler, jobs, batch=6, progress=None):
    """Compile fused functions. Returns the object files."""
    clang, sdk = llvm_clang(), run("xcrun", "--show-sdk-path").strip()
    groups = [functions[i::max(1, -(-len(functions) // batch))] for i in range(max(1, -(-len(functions) // batch)))]

    def build(item):
        k, group = item
        name, vectors = work / f"fused-{k}", {}
        spec = [f"B {guest.base:x}", *(f"X {x:x}" for x in sorted(guest.overrides))]
        if batch > 1:
            spec += [f"G {x:x}" for x in functions]
        for entry in group:
            lines, lowered, _ = guest.analyze(entry)
            spec += lines
            vectors.update(lowered)
        name.with_suffix(".spec").write_text("\n".join(spec) + "\n")
        source = "".join(code for _, code in sorted(vectors.items())).replace("armgt_guest_", "armgt_vec_")
        name.with_suffix(".cpp").write_text(
            '#include "aot_state.hpp"\n#include "aot_x87.hpp"\n#include <cstdlib>\n#include <cstring>\n'
            + source.replace("armgt_vec_trap", "armgt_guest_trap"))
        run(clang, "-std=c++20", "-O2", "-ffp-contract=off", "-fno-math-errno", "-arch", "arm64", "-mcpu=apple-m1",
            "-mmacosx-version-min=14.4", "-isysroot", sdk, "-I", HERE, "-w", "-emit-llvm", "-c",
            name.with_suffix(".cpp"), "-o", name.with_suffix(".bc"))
        run(compiler, name.with_suffix(".spec"), guest.elf, name.with_suffix(".bc"), name.with_suffix(".o"))
        return name.with_suffix(".o")

    pool = ThreadPoolExecutor(jobs)
    try:
        objects = []
        for obj in pool.map(build, enumerate(groups)):
            objects.append(obj)
            if progress:
                progress(100 * len(objects) // len(groups))
        return objects
    finally:
        pool.shutdown(cancel_futures=True)  # Stop also cancels what has not started


def link(objects, compiled, work, output):
    """Link the library. Targets the stage never compiled get a `ret`: pc is already stored."""
    wanted = set()
    for k in range(0, len(objects), 200):
        wanted |= {s for s in run("nm", "-uj", *objects[k:k + 200]).split() if s.startswith("_armgt_guest_")}
    extra = work / "extra.s"
    extra.write_text(".text\n.p2align 2\n" + "".join(f".private_extern {s}\n.globl {s}\n{s}:\n" for s in sorted(wanted - compiled))
                     + "ret\n.const\n.globl _armgt_fused_anchor\n_armgt_fused_anchor: .byte 1\n"
                     ".data\n.p2align 3\n.globl _armgt_fused_step\n_armgt_fused_step: .quad 0\n")
    (work / "objects.txt").write_text("".join(f"{o}\n" for o in objects))
    run("xcrun", "clang", "-arch", "arm64", "-mmacosx-version-min=14.4", extra, "-dynamiclib",
        "-Wl,-undefined,dynamic_lookup", "-Wl,-no_compact_unwind", "-filelist", work / "objects.txt", "-lc++", "-o", output)


def redirect(executable, symbols, functions, output):
    """Copy the executable and make each function's original entry return to the dispatcher."""
    try:
        run("cp", "-c", executable, output)
    except RuntimeError:  # not APFS
        shutil.copyfile(executable, output)
        output.chmod(0o755)
    with output.open("r+b") as f:
        for entry in functions:
            f.seek(symbols[f"_armgt_guest_{entry:x}"] - TEXT_BASE)
            f.write(RET)
    run("codesign", "-f", "-s", "-", "--identifier", "armgt-game", output)


def undo(stage):
    original = stage / "armgt-game.unfused"
    if original.is_file():
        os.replace(original, stage / "armgt-game")
    for name in (MARKER, LIBRARY, FAILED):
        (stage / name).unlink(missing_ok=True)


class Unsupported(Exception):
    """This stage cannot use joined functions. It keeps working as it is."""


def current(stage):
    marker = stage / MARKER
    return (marker.is_file() and marker.read_text().split() == [str(VERSION)]
            and (stage / LIBRARY).is_file() and (stage / "armgt-game.unfused").is_file())


def fuse(stage, elf, compiler, functions, jobs, progress=None):
    """Join functions in a stage that is not running. Returns how many."""
    if b"armgt_fused_step" not in (stage / "runtime/libarmgt_runtime.dylib").read_bytes():
        raise Unsupported("its runtime cannot load joined functions; update it first")
    image = (stage / "runtime/aot_image.inc").read_text()
    base = re.search(r'\{"eboot\.bin",(\d+),', image)
    segment = re.search(r'\{(\d+),(\d+),\d+,"image-1-0\.bin"\}', image)
    if not base or not segment or not (elf / "eboot.bin").is_file():
        raise Unsupported("its layout or game files are not recognized")
    base, (start, size) = int(base[1]), map(int, segment.groups())
    guest = Guest((elf / "eboot.bin").resolve(), base)
    listing = functions.read_text().splitlines()
    wanted = next((l.split()[-1] for l in listing if l.startswith("# code sha256 ")), None)
    if wanted and wanted != hashlib.sha256(guest.bytes).hexdigest():
        raise Unsupported("the function list is for another game version")
    with (stage / "image-1-0.bin").open("rb") as f:
        if start != guest.low or f.read(size) != guest.bytes[:size]:
            raise Unsupported("eboot.bin does not match the game this stage was built from")
    source = stage / "armgt-game.unfused"
    if not source.is_file():
        source = stage / "armgt-game"
    if shutil.disk_usage(stage).free < 2 * source.stat().st_size + (1 << 30):
        raise RuntimeError("not enough free space next to the stage")
    symbols = {}
    for line in run("nm", "-gU", source).splitlines():
        address, _, name = line.split()
        if name.startswith("_armgt_guest_"):
            symbols[name] = int(address, 16)
    starts, chosen = set(guest.starts), []
    for entry in (base + int(l, 16) for l in listing if l and l[0] != "#"):
        if entry not in starts or f"_armgt_guest_{entry:x}" not in symbols:
            continue
        low, high = guest.bounds(entry)
        if high - low <= 60000 and not any(low <= x < high for x in guest.overrides):
            chosen.append(entry)
    if not chosen:
        raise Unsupported("none of the listed functions are in it")
    with tempfile.TemporaryDirectory(prefix=".armgt-fuse-", dir=stage / "runtime") as folder:
        work = Path(folder)
        objects = build_objects(guest, chosen, work, compiler, jobs, progress=progress)
        link(objects, symbols.keys(), work, work / "library")
        redirect(source, symbols, chosen, work / "game")
        # Nothing in the stage changes before this point. The marker comes first: the runtime
        # refuses to start a stage that has only part of the rest.
        (work / "marker").write_text(f"{VERSION}\n")
        os.replace(work / "marker", stage / MARKER)
        os.replace(work / "library", stage / LIBRARY)
        if source.name == "armgt-game":
            try:
                os.link(source, stage / "armgt-game.unfused")
            except OSError:  # no hard links on this disk
                os.replace(source, stage / "armgt-game.unfused")
        os.replace(work / "game", stage / "armgt-game")
    (stage / FAILED).unlink(missing_ok=True)
    return len(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", type=Path)
    parser.add_argument("elf", type=Path, nargs="?", help="folder with eboot.bin")
    parser.add_argument("--compiler", type=Path, help="armgt-fuse")
    parser.add_argument("--functions", type=Path, default=HERE / "hot-functions-1.71.inc")
    parser.add_argument("--jobs", type=int, default=worker_count())
    parser.add_argument("--undo", action="store_true", help="restore the stage's own code")
    args = parser.parse_args()
    stage = args.stage.resolve()
    if not (stage / "armgt-game").is_file() or not (stage / "runtime/aot_image.inc").is_file():
        sys.exit(f"{stage} is not a complete stage")
    if args.undo:
        undo(stage)
        print("Restored the stage's own code.")
        return
    if not args.elf or not args.compiler:
        parser.error("ELF_FOLDER and --compiler are required")
    begin = time.monotonic()
    print("Joining the busiest game functions...", flush=True)
    try:
        count = fuse(stage, args.elf, args.compiler.resolve(), args.functions, args.jobs)
    except (Unsupported, RuntimeError, OSError) as error:
        sys.exit(f"The stage was left as it was: {error}")
    print(f"Joined {count} functions in {time.monotonic() - begin:.0f} s. Undo with: fuse_stage.py {args.stage} --undo")


if __name__ == "__main__":
    main()
