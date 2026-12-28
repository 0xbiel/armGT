#!/usr/bin/env python3
"""On-demand native arm64 JIT helper for missed switch-table / indirect targets.

Usage: jit_one.py ELF_PATH BASE_HEX OFFSET_HEX OUT_DYLIB [--compiler PATH]
       jit_one.py ELF_PATH BASE_HEX switches OUT_DYLIB --stage ARMGT_GAME [--compiler PATH]
Walks the reachable intra-function CFG starting at OFFSET_HEX (and, if OFFSET_HEX
lies inside a function with a large switch table >256 entries, discovers all
switch-table targets in the enclosing function in one pass), compiles all
Rellume-unsupported vector/x87 instructions in one C++ unit and all remaining
CFG entry points in batches, links them into OUT_DYLIB, and writes exported
_armgt_guest_* symbol names to the matching .syms file.

The second form compiles, in one go, every switch target of the module that the stage lacks.
"""

import argparse
import multiprocessing
import os
import re
import struct
import subprocess
import sys
import tempfile
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if (HERE / "lib").is_dir():  # inside the launcher
    sys.path.insert(1, str(HERE / "lib"))

from aot_vectors import lower_vector  # noqa: E402
from capstone import (  # noqa: E402
    CS_ARCH_X86,
    CS_GRP_CALL,
    CS_GRP_INT,
    CS_GRP_JUMP,
    CS_GRP_RET,
    CS_MODE_64,
    Cs,
)
from capstone.x86_const import X86_OP_IMM, X86_OP_MEM, X86_OP_REG, X86_REG_RIP  # noqa: E402
from elf_image import Image  # noqa: E402
from jump_tables import INDIRECT_JUMP, enclosing, switch_targets  # noqa: E402


def default_compiler() -> Path:
    env = os.environ.get("ARMGT_RECOMPILER")
    if env and Path(env).is_file():
        return Path(env)
    repo = HERE.parent
    for cand in (
        repo / "local/native-cpu-tools/armgt-build/cpu-arm64/armgt-recompile",
        repo / "local/native-cpu-build/cpu-arm64/armgt-recompile",
    ):
        if cand.is_file():
            return cand
    raise SystemExit("armgt-recompile not found; set ARMGT_RECOMPILER")


def find_jump_table_targets(code_seg, seg_start: int, data_segs, func_low: int, func_high: int,
                            decoder: Cs) -> list[int]:
    """Scan [func_low, func_high) for RIP-relative dword switch tables of any size (up to 4096)."""
    if func_high <= func_low or (func_high - func_low) > 0x40000:
        return []
    off = func_low - seg_start
    end = func_high - seg_start
    if off < 0 or end > code_seg.size:
        return []
    insns = list(decoder.disasm(bytes(code_seg.data[off:end]), func_low))
    targets: list[int] = []
    for i, insn in enumerate(insns):
        if insn.mnemonic != "jmp" or not insn.operands or insn.operands[0].type != X86_OP_REG:
            continue
        # Look back up to 16 instructions for `lea base, [rip + disp]` + `movsxd dst, dword ptr [base + idx*4]`.
        window = insns[max(0, i - 16) : i]
        base_reg = None
        for prev in reversed(window):
            if (prev.mnemonic == "movsxd" and len(prev.operands) == 2
                    and prev.operands[1].type == X86_OP_MEM
                    and prev.operands[1].mem.scale == 4
                    and prev.operands[1].mem.disp == 0
                    and prev.operands[1].mem.base != 0):
                base_reg = prev.operands[1].mem.base
                break
        if base_reg is None:
            continue
        table_addr = None
        for prev in reversed(window):
            if (prev.mnemonic == "lea" and len(prev.operands) == 2
                    and prev.operands[0].type == X86_OP_REG and prev.operands[0].reg == base_reg
                    and prev.operands[1].type == X86_OP_MEM
                    and prev.operands[1].mem.base == X86_REG_RIP
                    and prev.operands[1].mem.index == 0):
                table_addr = prev.address + prev.size + prev.operands[1].mem.disp
                break
        if table_addr is None:
            continue
        for data_start, buf in data_segs:
            t_off = table_addr - data_start
            if not (0 <= t_off <= len(buf) - 4):
                continue
            count = 0
            while count < 4096 and t_off + (count + 1) * 4 <= len(buf):
                disp = struct.unpack_from("<i", buf, t_off + count * 4)[0]
                dest = table_addr + disp
                if not (func_low <= dest < func_high):
                    break
                targets.append(dest)
                count += 1
            break
    return targets


def code_segment(image: Image, offset: int):
    return next((seg for seg in image.segments if (seg.flags & 1) and seg.start <= offset < seg.start + seg.size), None)


def discover_local_cfg(image: Image, start_offset: int, max_insns: int = 65536):
    """Walk the intra-function CFG reachable from start_offset and any enclosing switch tables."""
    code_seg = code_segment(image, start_offset)
    if code_seg is None:
        return [], {}
    seg_start = image.base + code_seg.start
    data_segs = [(image.base + s.start, s.data) for s in image.segments]
    start_pc = image.base + start_offset
    func_low, func_high = enclosing(sorted(image.function_starts), start_pc, seg_start + code_seg.size)
    decoder = Cs(CS_ARCH_X86, CS_MODE_64)
    decoder.detail = True
    # Pull in all switch-table targets in the enclosing function at once, so that a switch
    # missed by stage_aot compiles in one pass instead of pausing the game for every case.
    targets = [start_pc]
    targets += find_jump_table_targets(code_seg, seg_start, data_segs, func_low, func_high, decoder)
    for found in switch_targets(code_seg.data, seg_start, data_segs, func_low, func_high, decoder).values():
        targets += found
    return walk(image, code_seg, targets, decoder, max_insns=max_insns)


def _missing_in(low: int, high: int):
    seg_start, code, data_segs, stage = _missing_in.context
    return [t for targets in switch_targets(code, seg_start, data_segs, low, high).values() for t in targets if t not in stage]


def missing_switch_targets(image: Image, code_seg, stage: set[int]) -> list[int]:
    """Every switch target in the module that the stage has no code for."""
    seg_start = image.base + code_seg.start
    code = bytes(code_seg.data)
    starts = sorted(p for p in image.function_starts if seg_start <= p < seg_start + len(code))
    functions = set()
    for jump in INDIRECT_JUMP.finditer(code):
        # A table switch loads its entry with movsxd shortly before the jump.
        if re.search(rb"[\x48-\x4f]\x63", code[max(0, jump.start() - 160):jump.start()]):
            functions.add(enclosing(starts, seg_start + jump.start(), seg_start + len(code)))
    _missing_in.context = seg_start, code, [(image.base + s.start, bytes(s.data)) for s in image.segments], stage
    # Forked workers inherit the game's code and the stage's symbols without copying them.
    with multiprocessing.get_context("fork").Pool(max(1, min(8, (os.cpu_count() or 2) - 2))) as pool:
        found = pool.starmap(_missing_in, sorted(functions), chunksize=16)
    return sorted({target for targets in found for target in targets})


def stage_symbols(binary: Path) -> set[int]:
    prefix = "_armgt_guest_"
    with subprocess.Popen(["/usr/bin/nm", "-jU", str(binary)], stdout=subprocess.PIPE, text=True) as nm:
        result = {int(line[len(prefix):], 16) for line in nm.stdout
                  if line.startswith(prefix) and "." not in line}
    if nm.returncode or not result:
        raise SystemExit(f"Cannot read the stage's code list from {binary}")
    return result


def walk(image: Image, code_seg, targets, decoder, stage=frozenset(), max_insns: int = 65536):
    """The entry points and native vector code reachable from targets, without what the stage has."""
    seg_start = image.base + code_seg.start
    seg_end = seg_start + code_seg.size
    starts = sorted(image.function_starts)
    roots: set[int] = set()
    vectors: dict[int, str] = {}
    seen: set[int] = set()
    queue = deque()

    def root(pc: int):
        if seg_start <= pc < seg_end and pc not in stage:
            roots.add(pc - image.base)

    def enqueue(pc: int):
        if seg_start <= pc < seg_end and pc not in stage:
            roots.add(pc - image.base)
            if pc not in seen:
                queue.append(pc)

    for target in targets:
        enqueue(target)

    while queue and len(seen) < max_insns:
        pc = queue.popleft()
        func_low, func_high = enclosing(starts, pc, seg_end)
        while pc not in seen and len(seen) < max_insns:
            if not (seg_start <= pc < seg_end):
                break
            seen.add(pc)
            off = pc - seg_start
            insn = next(decoder.disasm(bytes(code_seg.data[off : off + 15]), pc, count=1), None)
            if not insn:
                break
            lowered = lower_vector(insn)
            if lowered is not None:
                if pc not in stage:
                    vectors[pc] = lowered
                pc += insn.size
                root(pc)
                continue
            pc += insn.size
            if insn.group(CS_GRP_CALL):
                root(pc)
                continue
            if insn.group(CS_GRP_JUMP):
                op = insn.operands[0]
                if op.type == X86_OP_IMM:
                    dest = op.imm
                    if func_low <= dest < func_high or abs(dest - insn.address) < 0x10000:
                        enqueue(dest)
                if insn.mnemonic == "jmp":
                    break
            if insn.group(CS_GRP_RET) or insn.group(CS_GRP_INT):
                break

    cfg_offsets = sorted(off for off in roots if (image.base + off) not in vectors)
    return cfg_offsets, vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf_path", type=Path)
    parser.add_argument("base", type=lambda s: int(s, 0))
    parser.add_argument("offset", type=lambda s: s if s == "switches" else int(s, 0))
    parser.add_argument("out_dylib", type=Path)
    parser.add_argument("--compiler", type=Path, default=None)
    parser.add_argument("--stage", type=Path, default=None)
    args = parser.parse_args()
    if (args.offset == "switches") != (args.stage is not None):
        parser.error("--stage belongs to the switches form")

    compiler = args.compiler or default_compiler()
    out_dylib = args.out_dylib.resolve()
    out_dylib.parent.mkdir(parents=True, exist_ok=True)
    clang = subprocess.check_output(["xcrun", "--find", "clang++"], text=True).strip()
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()

    with tempfile.TemporaryDirectory(dir=out_dylib.parent) as tmp:
        work = Path(tmp)
        objs = []

        image = Image(args.elf_path, args.base, 1)
        entries = []
        if args.offset == "switches":
            stage = stage_symbols(args.stage)
            decoder = Cs(CS_ARCH_X86, CS_MODE_64)
            decoder.detail = True
            code_seg = max((s for s in image.segments if s.flags & 1), key=lambda s: s.size)
            targets = missing_switch_targets(image, code_seg, stage)
            cfg_offsets, vectors = walk(image, code_seg, targets, decoder, stage, max_insns=1 << 20)
            entries = targets
            if not targets:
                print("The stage has every switch target.")
                return
        else:
            cfg_offsets, vectors = discover_local_cfg(image, args.offset)
            entries = [args.base + args.offset]

        if vectors:
            src = work / "vec.cpp"
            obj = work / "vec.o"
            header = '#include "aot_state.hpp"\n#include "aot_x87.hpp"\n#include <cstdlib>\n#include <cstring>\n'
            body = "".join(code for _, code in sorted(vectors.items()))
            src.write_text(header + body)
            subprocess.run(
                [clang, "-std=c++20", "-O2", "-ffp-contract=off", "-fno-math-errno",
                 "-arch", "arm64", "-fPIC", "-isysroot", sdk,
                 "-I", str(HERE), "-c", str(src), "-o", str(obj)],
                check=True,
            )
            objs.append(obj)

        if cfg_offsets:
            # Batch cfg_offsets in chunks of 256 so argv stays short and recompiler stays fast.
            # Unlike the AOT executable, this dylib contains only a local subset of targets.
            # Dispatch exits through the runtime so a branch outside the subset (including
            # a wrapped target) never becomes an unresolved direct symbol at link time.
            def recompile(idx):
                cfg_obj = work / f"cfg-{idx}.o"
                subprocess.run(
                    ["/usr/bin/arch", "-arm64", str(compiler), str(args.elf_path), str(cfg_obj),
                     "--cfg", hex(args.base), "--no-chain-exits", *map(hex, cfg_offsets[idx : idx + 256])],
                    check=True,
                )
                return cfg_obj

            with ThreadPoolExecutor(max(1, min(6, (os.cpu_count() or 2) - 2))) as pool:
                objs += pool.map(recompile, range(0, len(cfg_offsets), 256))

        if not objs:
            raise SystemExit(f"Nothing compiled for {args.elf_path}+{args.offset:#x}")

        tmp_dylib = work / "jit.dylib"
        subprocess.run(
            [clang, "-arch", "arm64", "-isysroot", sdk, "-dynamiclib",
             *map(str, objs), "-o", str(tmp_dylib)],
            check=True,
        )
        symbols = subprocess.check_output(["/usr/bin/nm", "-gjU", str(tmp_dylib)], text=True).splitlines()
        guest_syms = [s for s in symbols if s.startswith("_armgt_guest_")]
        exported = set(guest_syms)
        if absent := [f"_armgt_guest_{pc:x}" for pc in entries if f"_armgt_guest_{pc:x}" not in exported]:
            raise SystemExit(f"JIT library does not export {len(absent)} requested entries, such as {absent[0]}")
        syms_tmp = work / "jit.syms"
        syms_tmp.write_text("".join(f"{s}\n" for s in guest_syms))
        # The runtime discovers a complete pair by looking for the dylib.
        os.replace(syms_tmp, out_dylib.with_suffix(".syms"))
        os.replace(tmp_dylib, out_dylib)
        if args.stage:
            print(f"Prepared {len(entries)} switch targets.")


if __name__ == "__main__":
    main()
