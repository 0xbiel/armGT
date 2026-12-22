#!/usr/bin/env python3
"""On-demand native arm64 JIT helper for missed switch-table / indirect targets.

Usage: jit_one.py ELF_PATH BASE_HEX OFFSET_HEX OUT_DYLIB [--compiler PATH]
Walks the reachable intra-function CFG starting at OFFSET_HEX (and, if OFFSET_HEX
lies inside a function with a large switch table >256 entries, discovers all
switch-table targets in the enclosing function in one pass), compiles all
Rellume-unsupported vector/x87 instructions in one C++ unit and all remaining
CFG entry points in batches, links them into OUT_DYLIB, and writes exported
_armgt_guest_* symbol names to the matching .syms file.
"""

import argparse
import os
import struct
import subprocess
import sys
import tempfile
from bisect import bisect_right
from collections import deque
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


def discover_local_cfg(image: Image, start_offset: int, max_insns: int = 65536):
    """Walk the intra-function CFG reachable from start_offset and any enclosing switch tables."""
    code_seg = None
    for seg in image.segments:
        if (seg.flags & 1) and seg.start <= start_offset < seg.start + seg.size:
            code_seg = seg
            break
    if code_seg is None:
        return [], {}

    seg_start = image.base + code_seg.start
    seg_end = seg_start + code_seg.size
    data_segs = [(image.base + s.start, s.data) for s in image.segments]

    sorted_starts = sorted(image.function_starts)
    start_pc = image.base + start_offset
    k = bisect_right(sorted_starts, start_pc) - 1
    func_low = sorted_starts[k] if k >= 0 else start_pc
    func_high = sorted_starts[k + 1] if k + 1 < len(sorted_starts) else seg_end

    decoder = Cs(CS_ARCH_X86, CS_MODE_64)
    decoder.detail = True

    roots = {start_offset}
    vectors: dict[int, str] = {}
    seen: set[int] = set()
    queue = deque([start_pc])

    def enqueue(pc: int):
        if seg_start <= pc < seg_end:
            roots.add(pc - image.base)
            if pc not in seen:
                queue.append(pc)

    # Pull in all switch-table targets in the enclosing function at once so giant switches
    # (e.g. 697-case VM/factory switches missed by stage_aot's 256-entry cap) compile in 1 pass.
    for dest in find_jump_table_targets(code_seg, seg_start, data_segs, func_low, func_high, decoder):
        enqueue(dest)

    while queue and len(seen) < max_insns:
        pc = queue.popleft()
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
                vectors[pc] = lowered
                pc += insn.size
                if seg_start <= pc < seg_end:
                    roots.add(pc - image.base)
                continue
            pc += insn.size
            if insn.group(CS_GRP_CALL):
                if seg_start <= pc < seg_end:
                    roots.add(pc - image.base)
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
    parser.add_argument("offset", type=lambda s: int(s, 0))
    parser.add_argument("out_dylib", type=Path)
    parser.add_argument("--compiler", type=Path, default=None)
    args = parser.parse_args()

    compiler = args.compiler or default_compiler()
    out_dylib = args.out_dylib.resolve()
    out_dylib.parent.mkdir(parents=True, exist_ok=True)
    clang = subprocess.check_output(["xcrun", "--find", "clang++"], text=True).strip()
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()

    with tempfile.TemporaryDirectory(dir=out_dylib.parent) as tmp:
        work = Path(tmp)
        objs = []

        image = Image(args.elf_path, args.base, 1)
        cfg_offsets, vectors = discover_local_cfg(image, args.offset)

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
            for idx in range(0, len(cfg_offsets), 256):
                chunk = cfg_offsets[idx : idx + 256]
                cfg_obj = work / f"cfg-{idx}.o"
                subprocess.run(
                    ["/usr/bin/arch", "-arm64", str(compiler), str(args.elf_path), str(cfg_obj),
                     "--cfg", hex(args.base), "--no-chain-exits", *map(hex, chunk)],
                    check=True,
                )
                objs.append(cfg_obj)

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
        entry = f"_armgt_guest_{args.base + args.offset:x}"
        if entry not in guest_syms:
            raise SystemExit(f"JIT library does not export requested entry {entry}")
        syms_tmp = work / "jit.syms"
        syms_tmp.write_text("".join(f"{s}\n" for s in guest_syms))
        # The runtime discovers a complete pair by looking for the dylib.
        os.replace(syms_tmp, out_dylib.with_suffix(".syms"))
        os.replace(tmp_dylib, out_dylib)


if __name__ == "__main__":
    main()
