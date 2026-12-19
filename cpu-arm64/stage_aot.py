"""Stage a private arm64 Mach-O startup executable from PS4 ELF files."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from bisect import bisect_right
from itertools import groupby
from pathlib import Path

from aot_vectors import GPR_WIDTHS, chain_lowered, lower_vector
from gen_service_nids import nid
from capstone import (
    CS_ARCH_X86,
    CS_GRP_CALL,
    CS_GRP_INT,
    CS_GRP_JUMP,
    CS_GRP_RET,
    CS_MODE_64,
    Cs,
)
from capstone.x86_const import X86_OP_IMM, X86_OP_MEM, X86_OP_REG, X86_REG_EFLAGS, X86_REG_RIP
from elf_image import RELOC, Image
from guest_memory import retail_memory_pools


def relative_jump_table(instructions, find_base=None):
    """Recognize an unsigned bounded switch over signed RIP-relative dword entries.

    find_base(register, address) may supply the table address when the `lea` that loads
    the table base lies outside `instructions` (a loop-invariant base)."""
    jump = instructions[-1]
    if jump.mnemonic != "jmp" or jump.operands[0].type != X86_OP_REG or len(instructions) < 4:
        return None
    add = instructions[-2]
    target = jump.operands[0].reg
    if (add.mnemonic != "add" or any(op.type != X86_OP_REG for op in add.operands)
            or add.operands[0].reg != target):
        return None
    # Either `add offset, base` or `add base, offset` forms the jump target.
    for dst, base in ((target, add.operands[1].reg), (add.operands[1].reg, target)):
        table = _relative_jump_table(instructions, jump, dst, base, find_base)
        if table:
            return table
    return None


def _relative_jump_table(instructions, jump, dst, base, find_base):
    def last_write(register, stop):
        key = GPR_WIDTHS.get(jump.reg_name(register))
        if key is None:
            return -1, None
        for i in range(stop - 1, -1, -1):
            insn = instructions[i]
            if any(GPR_WIDTHS.get(insn.reg_name(reg)) == key for reg in insn.regs_access()[1]):
                return i, insn
        return -1, None

    load_index, load = last_write(dst, len(instructions) - 2)
    if (not load or load.mnemonic != "movsxd" or load.operands[0].reg != dst
            or load.operands[1].type != X86_OP_MEM):
        return None
    indexed = load.operands[1].mem
    if indexed.base != base or not indexed.index or indexed.scale != 4 or indexed.disp or indexed.segment:
        return None
    lea_index, lea = last_write(base, len(instructions) - 2)
    if not lea and find_base:
        address = find_base(base, jump.address)
        return (address, None) if address is not None else None
    if (not lea or lea_index >= load_index or lea.mnemonic != "lea" or lea.operands[0].reg != base
            or lea.operands[1].mem.base != X86_REG_RIP or lea.operands[1].mem.index):
        return None
    index_write, _ = last_write(indexed.index, load_index)
    for i in range(lea_index - 1, index_write + 1, -1):
        if instructions[i].mnemonic not in ("ja", "jae"):
            continue
        compare = next((prior for prior in reversed(instructions[index_write + 1:i])
                        if X86_REG_EFLAGS in prior.regs_access()[1]
                        or prior.group(CS_GRP_CALL) or prior.group(CS_GRP_JUMP)), None)
        if not compare or compare.mnemonic != "cmp":
            continue
        index, limit = compare.operands
        if (index.type == X86_OP_REG and index.size in (4, 8) and limit.type == X86_OP_IMM
                and GPR_WIDTHS.get(compare.reg_name(index.reg)) == GPR_WIDTHS.get(load.reg_name(indexed.index))):
            count = limit.imm + (instructions[i].mnemonic == "ja")
            if 0 < count <= 256:
                return lea.address + lea.size + lea.operands[1].mem.disp, count
    # The bound check can sit in a predecessor block (`cmp; ja; jmp table_block`).
    # The caller then reads entries while they stay inside the enclosing function.
    return lea.address + lea.size + lea.operands[1].mem.disp, None


def startup_targets(images, roots, host_exports, instruction_limit, observed=(), guard_acquire=None,
                    foreign=frozenset()):
    """Follow static branches, PLT slots, and initializer arrays before native linking."""
    decoder = Cs(CS_ARCH_X86, CS_MODE_64)
    decoder.detail = True
    code = [
        (im, im.base + s.start, s) for im in images for s in im.segments if s.flags & 1
    ]
    relocated_slots = {
        im.base + addr for im in images for table in im.relocations
        for addr, info, _ in RELOC.iter_unpack(table) if info & 0xffffffff in (1,6,7,8)
    }
    function_starts = {pc for im in images for pc in im.function_starts}
    for im in images:
        function_starts.update(im.base+offset for _, flags, _, section, offset, _ in im.symbols
                               if section and flags & 15 == 2)
    sorted_starts = sorted(function_starts)
    base_cache = {}

    def table_base(register, address):
        """The unique `lea register, [rip + table]` in the function containing address."""
        k = bisect_right(sorted_starts, address) - 1
        if k < 0:
            return None
        key = (sorted_starts[k], register)
        if key not in base_cache:
            found = set()
            for _, seg_start, seg in code:
                if seg_start <= address < seg_start + seg.size:
                    begin = sorted_starts[k] - seg_start
                    end = min(address - seg_start, begin + 0x20000)
                    for insn in decoder.disasm(bytes(seg.data[begin:end]), sorted_starts[k]):
                        if (insn.mnemonic == "lea" and insn.operands[0].reg == register
                                and insn.operands[1].mem.base == X86_REG_RIP and not insn.operands[1].mem.index):
                            found.add(insn.address + insn.size + insn.operands[1].mem.disp)
                    break
            base_cache[key] = found.pop() if len(found) == 1 else None
        return base_cache[key]
    scanned_slots = set()
    data = [(im.base + s.start, s.data) for im in images for s in im.segments]
    # Finish known startup paths and their immediate callees (including return
    # sites) before spending the budget on speculative discovery.
    # The last observed PCs are nearest the startup frontier. Explore their
    # callees before spending the speculative budget on older paths.
    known = deque(reversed(observed))
    callees, speculative, imports, continuations, remaining_callees = (
        deque(), deque(), deque(), deque(), deque()
    )
    seen = set()
    visited = Counter()
    init_ranges = {im.path.name: (im.init, min((v for v in im.function_starts if im.init is not None and v > im.init),
                                              default=im.init or 0)) for im in images if im.init is not None}
    vectors = {}

    def target(pc, queue):
        for im, start, seg in code:
            if start <= pc < start + seg.size:
                roots[im.path.name].add(pc - im.base)
                # Parallel whole-program discovery: another worker walks functions it owns.
                if pc not in seen and pc not in foreign:
                    queue.append(pc)
                return

    def pointer(pc):
        for start, buf in data:
            if start <= pc <= start + len(buf) - 8:
                return struct.unpack_from("<Q", buf, pc - start)[0]
        return 0

    # libc calls the application's allocator through the replacement table in
    # PT_SCE_PROCPARAM. These callbacks need native entry points before startup.
    proc = images[0].proc_param
    if proc and pointer(proc) >= 0x40 and pointer(proc + 8) & 0xffffffff == 0x4942524f:
        libc = pointer(proc + 0x38)
        if libc and pointer(libc) >= 0x38:
            allocator = pointer(libc + 0x30)
            if allocator and pointer(allocator) == 0x78 and pointer(allocator + 8) == 2:
                for slot in range(allocator + 0x10, allocator + 0x78, 8):
                    if slot in relocated_slots:
                        target(pointer(slot), known)

    def inspect_table(first):
        # Retail PRX constructors also walk legacy forward and reverse pointer
        # tables. Only follow contiguous slots that the ELF loader relocated.
        for direction in (8, -8):
            slot = first if direction == 8 else first - 8
            while slot in relocated_slots and slot not in scanned_slots:
                scanned_slots.add(slot)
                pc = pointer(slot)
                if pc not in function_starts:
                    break
                target(pc, known)
                slot += direction

    for im in images:
        for entry in sorted(roots[im.path.name]):
            known.append(im.base + entry)
        if roots[im.path.name]:
            for start, size in im.initializer_arrays:
                if size % 8 or size > 1 << 20:
                    raise ValueError(f"invalid initializer array in {im.path.name}")
                for offset in range(0, size, 8):
                    target(pointer(im.base + start + offset), known)

    # Compile the linker's padded PLT stubs even when a function pointer is the
    # only way to reach one. The native stub reads its relocated slot at runtime.
    jump_slots = {im.base + addr for im in images for table in im.relocations
                  for addr, info, _ in RELOC.iter_unpack(table) if info & 0xffffffff == 7}
    guard_targets = {guard_acquire} if guard_acquire is not None else set()
    for im, start, seg in code:
        offset = seg.data.find(b"\xff\x25")
        while offset >= 0:
            if (start + offset) % 16 == 0 and seg.data[offset + 6:offset + 16] == b"\xcc" * 10:
                displacement, = struct.unpack_from("<i", seg.data, offset + 2)
                slot = start + offset + 6 + displacement
                if slot in jump_slots:
                    roots[im.path.name].add(start + offset - im.base)
                    destination = pointer(slot)
                    target(destination, imports)
                    if destination == guard_acquire:
                        guard_targets.add(start + offset)
            offset = seg.data.find(b"\xff\x25", offset + 2)

    # This stage covers startup. Exhaustive whole-game discovery needs function boundaries
    # and indirect-branch targets beyond those present in the ELF relocation metadata.
    while known or callees or speculative or imports or continuations or remaining_callees:
        pending = known or callees or speculative or imports or continuations or remaining_callees
        next_calls = callees if pending is known else speculative
        if pending is continuations:
            # Include direct callees of the functions already lifted past the
            # budget. Scan their local control flow without expanding another layer.
            next_calls = remaining_callees
        budgeted = pending is speculative or pending is imports
        pc = pending.popleft()
        if pc in host_exports:
            continue
        part = next(
            ((im, start, s) for im, start, s in code if start <= pc < start + s.size), None
        )
        if not part:
            continue
        current, start, seg = part
        module = current.path.name
        recent = deque(maxlen=16)
        while pc not in seen:
            if budgeted and visited[module] >= instruction_limit:
                # A native function can return to any of its call fallthroughs.
                # Finish this CFG even when expanding another callee is too costly.
                continuations.append(pc)
                break
            seen.add(pc)
            if budgeted:
                visited[module] += 1
            offset = pc - start
            if offset < 0 or offset >= seg.size:
                break
            insn = next(
                decoder.disasm(bytes(seg.data[offset : offset + 15]), pc, count=1), None
            )
            if not insn:
                break
            recent.append(insn)
            if lowered := lower_vector(insn):
                vectors[pc] = lowered
                pc += insn.size
                if pc < start + seg.size:
                    roots[current.path.name].add(pc - current.base)
                continue
            pc += insn.size
            init_range = init_ranges.get(module)
            if (init_range and init_range[0] <= insn.address < init_range[1]
                    and insn.mnemonic == "lea" and insn.operands[-1].type == X86_OP_MEM):
                mem = insn.operands[-1].mem
                if mem.base == X86_REG_RIP and not mem.index:
                    inspect_table(pc + mem.disp)
            if insn.group(CS_GRP_CALL) or insn.group(CS_GRP_JUMP):
                op = insn.operands[0]
                call = insn.group(CS_GRP_CALL)
                call_target = None
                if op.type == X86_OP_IMM:
                    if call:
                        call_target = op.imm
                    else:
                        pending.appendleft(op.imm)
                elif (
                    op.type == X86_OP_MEM
                    and op.mem.base == X86_REG_RIP
                    and not op.mem.index
                ):
                    destination = pointer(pc + op.mem.disp)
                    if call:
                        call_target = destination
                    elif pending is not continuations and pending is not remaining_callees:
                        target(destination, pending)
                elif not call and (table := relative_jump_table(tuple(recent), table_base)):
                    address, count = table
                    for data_start, buffer in data:
                        offset = address - data_start
                        if not 0 <= offset <= len(buffer) - (count or 1) * 4:
                            continue
                        if count is None:
                            k = bisect_right(sorted_starts, insn.address) - 1
                            low = sorted_starts[k] if k >= 0 else insn.address
                            high = sorted_starts[k + 1] if k + 1 < len(sorted_starts) else insn.address + 0x10000
                            count = 0
                            while count < 256 and offset + (count + 1) * 4 <= len(buffer):
                                dest = address + struct.unpack_from("<i", buffer, offset + count * 4)[0]
                                if not low <= dest < high:
                                    break
                                count += 1
                            if not count:
                                break
                        displacements = struct.unpack_from(f"<{count}i", buffer, offset)
                        destinations = [address + displacement for displacement in displacements]
                        if all(start <= dest < start + seg.size and abs(dest - insn.address) < 0x10000
                               for dest in destinations):
                            for dest in destinations:
                                target(dest, pending)
                        break
                if call:
                    if pc < start + seg.size:
                        roots[current.path.name].add(pc - current.base)
                    if call_target is not None and pending is not remaining_callees:
                        target(call_target, next_calls)
                    if call_target in guard_targets:
                        target(guard_acquire, known)
                        offset = pc - start
                        suffix = list(decoder.disasm(bytes(seg.data[offset:offset + 30]), pc, count=2))
                        if (pending is not known and len(suffix) == 2 and suffix[0].bytes == b"\x85\xc0"
                                and suffix[1].mnemonic in ("je", "jne")):
                            # Follow the whole guarded initialization path at
                            # startup priority, including calls after the first.
                            target(pc, known)
                            break
                    continue
                if insn.mnemonic == "jmp":
                    break
            if insn.group(CS_GRP_RET) or insn.group(CS_GRP_INT):
                break

    # Explicitly requested entries must still get their native vector lowering
    # when speculative analysis of a different function reaches the work limit.
    for im, start, seg in code:
        for entry in tuple(roots[im.path.name]):
            pc = im.base + entry
            while start <= pc < start + seg.size and pc not in vectors:
                offset = pc - start
                insn = next(decoder.disasm(bytes(seg.data[offset:offset+15]),pc,count=1), None)
                if not insn or not (lowered := lower_vector(insn)):
                    break
                vectors[pc] = lowered
                pc += insn.size
                if pc < start + seg.size:
                    roots[im.path.name].add(pc-im.base)
    return vectors


_PARALLEL = {}


def _discover_chunk(index):
    images, roots, host_exports, instruction_limit, observed, guard_acquire, chunks, starts = _PARALLEL["args"]
    lo, hi = chunks[index]
    owned = {}
    for im in images:
        mine = set()
        for offset in roots[im.path.name]:
            pc = im.base + offset
            # Function starts belong to their address range; other seeds go to worker 0.
            if (lo <= pc < hi) if pc in starts else index == 0:
                mine.add(offset)
        owned[im.path.name] = mine
    foreign = frozenset(pc for pc in starts if not lo <= pc < hi)
    vectors = startup_targets(images, owned, host_exports, instruction_limit,
                              observed if index == 0 else (), guard_acquire, foreign)
    return owned, vectors


def parallel_targets(images, roots, host_exports, instruction_limit, observed, guard_acquire, jobs):
    """Whole-program discovery split by function address ranges across forked workers."""
    import multiprocessing
    starts = sorted({im.base + offset for im in images for offset in roots[im.path.name]
                     if im.base + offset in im.function_starts})
    if not starts:  # No unwind table: discover from entry points instead of splitting empty ranges.
        return startup_targets(images, roots, host_exports, instruction_limit, observed, guard_acquire)
    size = (len(starts) + jobs - 1) // jobs
    chunks = []
    for i in range(0, len(starts), size):
        lo = starts[i]
        hi = starts[i + size] if i + size < len(starts) else 1 << 64
        chunks.append((lo, hi))
    chunks[0] = (0, chunks[0][1])
    _PARALLEL["args"] = (images, roots, host_exports, instruction_limit, observed, guard_acquire, chunks, set(starts))
    vectors = {}
    with multiprocessing.get_context("fork").Pool(len(chunks)) as pool:
        for owned, found in pool.imap_unordered(_discover_chunk, range(len(chunks))):
            for name, offsets in owned.items():
                roots[name].update(offsets)
            vectors.update(found)
    return vectors


KERNEL_FUNCTIONS = {
    "rNhWz+lvOMU": "SetThreadDestructor",
    "pB-yGZ2nQ9o": "SetAtexitCount",
    "WhCc1w3EhSI": "SetAtexitReport",
    "vNe1w4diLCs": "TlsAddress",
    "p5EcQeEeJAE": "SetApplicationHeap",
    "188x57JYp0g": "SemCreate",
    "Zxa0VhQVTsk": "SemWait",
    "4czppHBiriw": "SemSignal",
    "12wOHk8ywb0": "SemPoll",
    "4DM06U2BNEY": "SemCancel",
    "R1Jvn8bSCW8": "SemDelete",
    "BNowx2l588E": "CounterFrequency",
    "fgxnMeTNUtY": "Counter",
    "4J2sUJmuHZQ": "ProcessMicros",
    "-2IRUCO--PM": "ReadTsc",
    "WB66evu8bsU": "CompiledSdk",
    "rTXw65xmLIA": "AllocateDirect",
    "B+vc2AO2Zrc": "AllocateMainDirect",
    "7oxv3PPCumo": "ReserveVirtual",
    "L-Q3LEjIbgA": "MapDirect",
    "NcaWUxfMNIQ": "MapNamedDirect",
    "usHTMoFoBTM": "EnableAliases",
    "cQke9UuBQOk": "Unmap",
    "hwVSPCmp5tM": "CheckedRelease",
    "MBuItvba6z8": "Release",
    "2SKEx6bSq-4": "BatchMap",
    "pO96TwzOm5E": "GetDirectMemorySize",
    "WslcK1FQcGI": "IsNeoMode",
    "959qrazPIrg": "GetProcessParameter",
    "bnZxYgAFeA0": "GetSanitizerAllocator",
}


SYSMODULE_FUNCTIONS = {
    "fMP5NHUOaMk": "SysmoduleIsLoaded",
    "g8cM39EUZ6o": "SysmoduleLoad",
    "eR2bZFAAU0Q": "SysmoduleUnload",
}


LIBC_FUNCTIONS = {
    "ob5xAW4ln-0": "Strchr",
    "9yDWMxEFdJU": "Strrchr",
    "Ovb2dSJOAuE": "Strcmp",
    "aesyjrHVWy4": "Strncmp",
    "5jNubw4vlAA": "Strnlen",
    "8u8lPzUEq+U": "Memchr",
    "8zTFvBIAIN8": "Memset",
    "Q3VBxCXhUHs": "Memcpy",
    "+P6FRGH4LfA": "Memmove",
    "DfivPArhucg": "Memcmp",
    "j4ViWNHEgww": "Strlen",
}


SYNC_FUNCTIONS = {
    "EjllaAqAPZo": ("CondAttrClock", False, ('libScePosix', 'libkernel')),
    "c-bxj027czs": ("CondAttrClock", True, ('libkernel',)),
    "dJcuQVn6-Iw": ("CondAttrDestroy", False, ('libScePosix', 'libkernel')),
    "waPcxYiR3WA": ("CondAttrDestroy", True, ('libkernel',)),
    "mKoTx03HRWA": ("CondAttrInit", False, ('libScePosix', 'libkernel')),
    "m5-2bsNfv7s": ("CondAttrInit", True, ('libkernel',)),
    "mkx2fVhNMsg": ("CondBroadcast", False, ('libScePosix', 'libkernel')),
    "JGgj7Uvrl+A": ("CondBroadcast", True, ('libkernel',)),
    "RXXqi4CtF8w": ("CondDestroy", False, ('libScePosix', 'libkernel')),
    "g+PZd2hiacg": ("CondDestroy", True, ('libkernel',)),
    "0TyVk4MSLt0": ("CondInit", False, ('libScePosix', 'libkernel')),
    "2Tb92quprl0": ("CondInit", True, ('libkernel',)),
    "2MOy+rUfuhQ": ("CondSignal", False, ('libScePosix', 'libkernel')),
    "kDh-NfxgMtE": ("CondSignal", True, ('libkernel',)),
    "Op8TBGY5KHg": ("CondWait", False, ('libScePosix', 'libkernel')),
    "WKAXJ4XBPQ4": ("CondWait", True, ('libkernel',)),
    "HF7lK46xzjY": ("MutexAttrDestroy", False, ('libScePosix', 'libkernel')),
    "smWEktiyyG0": ("MutexAttrDestroy", True, ('libkernel',)),
    "dQHWEsJtoE4": ("MutexAttrInit", False, ('libScePosix', 'libkernel')),
    "n2MMpvU8igI": ("MutexAttrInit", True, ('libkernel',)),
    "F8bUHwAG284": ("MutexAttrInit", True, ('libkernel',)),
    "mDmgMOGVUqg": ("MutexAttrType", False, ('libScePosix', 'libkernel')),
    "iMp8QpE+XO4": ("MutexAttrType", True, ('libkernel',)),
    "ltCfaGr2JGE": ("MutexDestroy", False, ('libScePosix', 'libkernel')),
    "2Of0f+3mhhE": ("MutexDestroy", True, ('libkernel',)),
    "ttHNfU+qDBU": ("MutexInit", False, ('libScePosix', 'libkernel')),
    "cmo1RIYva9o": ("MutexInit", True, ('libkernel',)),
    "qH1gXoq71RY": ("MutexInit", True, ('libkernel',)),
    "7H0iTOciTLo": ("MutexLock", False, ('libScePosix', 'libkernel')),
    "9UK1vLZQft4": ("MutexLock", True, ('libkernel',)),
    "K-jXhbt2gn4": ("MutexTry", False, ('libScePosix', 'libkernel')),
    "upoVrzMHFeE": ("MutexTry", True, ('libkernel',)),
    "2Z+PpY6CaJg": ("MutexUnlock", False, ('libScePosix', 'libkernel')),
    "tn3VlD0hG60": ("MutexUnlock", True, ('libkernel',)),
}


THREAD_FUNCTIONS = {
    "EotR8a3ASf4": ("Self", False), "aI+OeCz8xrQ": ("Self", True),
    "mqULNdimTn0": ("KeyCreate", False), "geDaqgH9lTg": ("KeyCreate", True),
    "6BpEZuDT7YI": ("KeyDelete", False), "PrdHuuDekhY": ("KeyDelete", True),
    "0-KXaS70xy4": ("GetSpecific", False), "eoht7mQOCmo": ("GetSpecific", True),
    "WrOLvHU0yQM": ("SetSpecific", False), "+BzXYkqYeLE": ("SetSpecific", True),
    "FJrT5LuUBAU": ("Exit", False), "3kg7rT0NQIs": ("Exit", True),
    "OxhIB8LB-PQ": ("Create", False), "Jmi+9w9u0E4": ("Create", False),
    "6UgtwV+0zb4": ("Create", True),
    "h9CcP3J0oVM": ("Join", False), "onNY9Byn-W8": ("Join", True),
    "nsYoNRywwNg": ("AttrInit", True), "62KCwEMmzcM": ("AttrDestroy", True),
    "x1X76arYMxU": ("AttrCurrent", True), "8+s5BzZjxSg": ("AttrGetMask", True),
    "3qxgM4ezETA": ("AttrSetMask", True), "-quPa4SEJUw": ("AttrGetStack", True),
    "2Q0z6rnBrTE": ("AttrSetSize", False),
}
THREAD_FUNCTIONS.update({
    nid("scePthreadAttrSetdetachstate"): ("AttrSetDetach", True), nid("pthread_attr_setdetachstate"): ("AttrSetDetach", False),
    nid("scePthreadAttrGetdetachstate"): ("AttrGetDetach", True), nid("pthread_attr_getdetachstate"): ("AttrGetDetach", False),
    nid("scePthreadAttrSetinheritsched"): ("AttrSetInherit", True), nid("pthread_attr_setinheritsched"): ("AttrSetInherit", False),
    nid("scePthreadAttrGetinheritsched"): ("AttrGetInherit", True), nid("pthread_attr_getinheritsched"): ("AttrGetInherit", False),
    nid("scePthreadAttrSetschedpolicy"): ("AttrSetPolicy", True), nid("pthread_attr_setschedpolicy"): ("AttrSetPolicy", False),
    nid("scePthreadAttrGetschedpolicy"): ("AttrGetPolicy", True), nid("pthread_attr_getschedpolicy"): ("AttrGetPolicy", False),
    nid("scePthreadAttrSetschedparam"): ("AttrSetParam", True), nid("pthread_attr_setschedparam"): ("AttrSetParam", False),
    nid("scePthreadAttrGetschedparam"): ("AttrGetParam", True), nid("pthread_attr_getschedparam"): ("AttrGetParam", False),
    nid("scePthreadAttrSetstacksize"): ("AttrSetSize", True), nid("pthread_attr_setstacksize"): ("AttrSetSize", False),
    nid("scePthreadAttrGetstacksize"): ("AttrGetSize", True), nid("pthread_attr_getstacksize"): ("AttrGetSize", False),
})


def import_row(key, address):
    nid, library, module = key
    function = (
        KERNEL_FUNCTIONS.get(nid, "Unavailable")
        if (library, module) == (("libkernel", 1), "libkernel")
        else "Unavailable"
    )
    if (library, module) == (("libc", 1), "libc"):
        function = LIBC_FUNCTIONS.get(nid, "Unavailable")
    if (library, module) == (("libSceSysmodule", 1), "libSceSysmodule"):
        function = SYSMODULE_FUNCTIONS.get(nid, "Unavailable")
    if key == ("NWtTN10cJzE", ("libSceLibcInternalExt", 1), "libSceLibcInternal"):
        function = "HeapTraceInfo"
    sync, encoded = "None", False
    if nid in SYNC_FUNCTIONS and module == "libkernel" and library[1] == 1:
        op, orbis, aliases = SYNC_FUNCTIONS[nid]
        if library[0] in aliases:
            sync, encoded = op, orbis
    thread = "None"
    if nid in THREAD_FUNCTIONS and module == "libkernel" and library[1] == 1:
        op, orbis = THREAD_FUNCTIONS[nid]
        if library[0] == "libkernel" or (library[0] == "libScePosix" and not orbis):
            thread, encoded = op, orbis
    return f"{{{address},{json.dumps(str(key))},KernelFunction::{function},SyncOp::{sync},ThreadOp::{thread},{str(encoded).lower()}}}"


RUNTIME_SOURCES = ("aot_startup.cpp", "native_direct_memory.cpp", "native_sync.cpp", "aot_threads.cpp",
                   "aot_semaphore.cpp", "aot_services.cpp", "aot_service_kernel.cpp",
                   "aot_service_equeue.cpp", "aot_service_system.cpp", "aot_service_io.cpp",
                   "aot_service_fiber.cpp", "aot_service_online_save.cpp")


def _dep_is_fresh(obj_path: Path, dep_path: Path, src_path: Path, flags_path: Path, flags_text: str) -> bool:
    if not obj_path.is_file() or not dep_path.is_file() or not flags_path.is_file():
        return False
    if flags_path.read_text() != flags_text:
        return False
    obj_mtime = obj_path.stat().st_mtime
    if src_path.stat().st_mtime > obj_mtime:
        return False
    # Parse Make-style .d depfile emitted by clang -MMD -MF.
    raw = dep_path.read_text().replace("\\\n", " ")
    _, _, rhs = raw.partition(":")
    for token in rhs.split():
        p = Path(token)
        if not p.is_file() or p.stat().st_mtime > obj_mtime:
            return False
    return True


def build_runtime_dylib(runtime_dir: Path, dylib_path: Path, jobs: int | None = None):
    """Incrementally compile the native runtime sources in parallel and link libarmgt_runtime.dylib."""
    here = Path(__file__).resolve().parent
    repo_root = here.parent
    shadgt_root = Path(os.environ.get("ARMGT_SHADGT_DIR", "external/shadGT"))
    obj_dir = runtime_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    clang = subprocess.check_output(["xcrun", "--find", "clang++"], text=True).strip()
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    base_flags = [
        "-std=c++20", "-O2", "-arch", "arm64", "-fPIC",
        "-isysroot", sdk,
        "-I", str(here),
        "-I", str(repo_root / "protocol/include"),
        "-I", str(repo_root / "client/include"),
    ]
    if (shadgt_root / "externals/stb").is_dir():
        base_flags.extend(["-I", str(shadgt_root / "externals/stb")])
    shadgt_flags = [
        "-std=c++23", "-O2", "-arch", "arm64", "-fPIC",
        "-isysroot", sdk,
        "-DFMT_HEADER_ONLY=1", "-DRYTY_GPU=1",
        "-Wno-deprecated-declarations", "-Wno-unused-parameter",
        "-Wno-unused-variable", "-Wno-missing-field-initializers",
        "-Wno-ignored-attributes",
        "-I", str(here / "shadgt_compat"),
        "-I", str(repo_root / "proxy-win64/include_override"),
        "-I", str(here),
        "-I", str(repo_root / "protocol/include"),
        "-I", str(repo_root / "client/include"),
        "-I", str(shadgt_root / "src"),
        "-I", str(shadgt_root),
        "-I", str(shadgt_root / "externals/fmt/include"),
        "-I", str(shadgt_root / "externals/magic_enum/include"),
    ]

    compile_items: list[tuple[Path, list[str]]] = [
        (here / name, base_flags) for name in RUNTIME_SOURCES
    ]
    compile_items.append((repo_root / "client/src/client.cpp", base_flags))
    if (shadgt_root / "src/core/libraries/gnmdriver/gnmdriver.cpp").is_file():
        compile_items.append((here / "aot_service_graphics.cpp", shadgt_flags))
        compile_items.append((shadgt_root / "src/core/libraries/gnmdriver/gnmdriver.cpp", shadgt_flags))
        compile_items.append((shadgt_root / "src/core/libraries/videoout/video_out.cpp", shadgt_flags))

    ft_inc = Path("/opt/homebrew/include/freetype2")
    ft_lib = Path("/opt/homebrew/lib/libfreetype.dylib")
    extra_link_flags: list[str] = []
    if (
        ft_inc.is_dir()
        and ft_lib.is_file()
        and (shadgt_root / "src/core/libraries/font/font.cpp").is_file()
    ):
        font_flags = [*shadgt_flags, "-I", str(ft_inc)]
        compile_items.append((here / "aot_service_font.cpp", font_flags))
        compile_items.append((shadgt_root / "src/core/libraries/font/font.cpp", font_flags))
        compile_items.append((shadgt_root / "src/core/libraries/font/font_internal.cpp", font_flags))
        compile_items.append((shadgt_root / "src/core/libraries/font/fontft.cpp", font_flags))
        compile_items.append((shadgt_root / "src/core/libraries/font/fontft_internal.cpp", font_flags))
        gen_fonts_dir = repo_root / "local/generated_fonts"
        if (gen_fonts_dir / "imgui_fonts/notosans_regular.ttf.g.cpp").is_file():
            font_data_flags = ["-std=c++20", "-O2", "-arch", "arm64", "-fPIC", "-isysroot", sdk,
                               "-I", str(gen_fonts_dir),
                               "-I", str(shadgt_root / "src/imgui/renderer")]
            compile_items.append((shadgt_root / "src/imgui/renderer/font_data.cpp", font_data_flags))
        extra_link_flags.extend(["-L/opt/homebrew/lib", "-lfreetype", "-Wl,-rpath,/opt/homebrew/lib"])

    def compile_one(item: tuple[Path, list[str]]):
        src, flags = item
        flags_text = "\n".join([clang, *flags]) + "\n"
        stem = src.stem
        obj = obj_dir / f"{stem}.o"
        dep = obj_dir / f"{stem}.d"
        flg = obj_dir / f"{stem}.flags"
        if _dep_is_fresh(obj, dep, src, flg, flags_text):
            return obj, False
        tmp_obj = obj.with_suffix(".o.tmp")
        subprocess.run(
            [clang, *flags, "-MMD", "-MF", str(dep), "-c", str(src), "-o", str(tmp_obj)],
            check=True,
        )
        os.replace(tmp_obj, obj)
        flg.write_text(flags_text)
        return obj, True

    max_workers = jobs or min(len(compile_items), os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(compile_one, compile_items))
    objs = [obj for obj, _ in results]
    rebuilt = sum(1 for _, did in results if did)
    if rebuilt == 0 and dylib_path.is_file():
        return rebuilt
    tmp_dylib = dylib_path.with_suffix(".dylib.tmp")
    subprocess.run(
        [clang, "-arch", "arm64", "-isysroot", sdk, "-dynamiclib",
         "-install_name", "@executable_path/runtime/libarmgt_runtime.dylib",
         *map(str, objs), "-lz", "-framework", "AudioToolbox", "-framework", "CoreAudio",
         *extra_link_flags, "-o", str(tmp_dylib)],
        check=True,
    )
    os.replace(tmp_dylib, dylib_path)
    return rebuilt


def link_runtime(include_dir, object_list, output, jobs=None):
    """Build libarmgt_runtime.dylib and link the thin guest Mach-O executable against it."""
    include_dir = Path(include_dir)
    dylib_path = include_dir / "libarmgt_runtime.dylib"
    build_runtime_dylib(include_dir, dylib_path, jobs)
    clang = subprocess.check_output(["xcrun", "--find", "clang++"], text=True).strip()
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    here = Path(__file__).resolve().parent
    subprocess.run(
        [clang, "-std=c++20", "-O2", "-arch", "arm64", "-isysroot", sdk,
         str(here / "aot_entry.cpp"),
         "-I", str(here), "-I", str(include_dir),
         "-Xlinker", "-filelist", "-Xlinker", str(object_list),
         str(dylib_path),
         "-o", str(output)],
        check=True,
    )


def file_digest(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").digest()


def address_batches(entries, address):
    for _, page_entries in groupby(entries, key=lambda entry: address(entry) >> 16):
        page = list(page_entries)
        for first in range(0, len(page), 256):
            yield page[first:first + 256]


def cached_object(cache, inputs, emit):
    obj = cache / (hashlib.sha256(inputs).hexdigest() + ".o")
    if obj.is_file():
        return obj, True
    with tempfile.TemporaryDirectory(dir=cache) as temp_object:
        temporary = Path(temp_object) / "batch.o"
        emit(temporary)
        temporary.replace(obj)
    return obj, False


def stage(elf_dir, destination, compiler, extra, instruction_limit, jobs, object_cache, all_functions=False):
    if object_cache is not None:
        object_cache = object_cache.resolve()
        object_cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        libraries = subprocess.check_output(
            ["/usr/bin/arch", "-arm64", compiler, "--codegen-libraries"], text=True
        ).splitlines()
        if len(libraries) != 2:
            raise ValueError("expected the loaded LLVM and Rellume library paths")
        compiler_inputs = b"armgt --cfg\0" + b"".join(file_digest(path) for path in [compiler, *libraries])
    sources = [elf_dir / "eboot.bin", *sorted((elf_dir / "sce_module").glob("*.prx"))]
    images = [
        Image(path, 0x10000000000 + (i << 30), i + 1) for i, path in enumerate(sources)
    ]
    modules = {image.path.name: image for image in images}
    preload = [
        modules[name] for name in ("libSceFios2.prx", "libc.prx") if name in modules
    ]
    roots = {image.path.name: set() for image in images}
    for image in preload:
        if image.init is None:
            raise ValueError(f"{image.path.name} has no initializer")
        roots[image.path.name].add(image.init - image.base)
    roots[images[0].path.name].add(images[0].entry)
    if images[0].init is not None:
        roots[images[0].path.name].add(images[0].init - images[0].base)
    if all_functions:
        # Whole-program staging: every function the unwind tables describe is a root,
        # so indirect calls (vtables, callbacks) resolve without runtime discovery.
        for image in images:
            roots[image.path.name].update(start - image.base for start in image.function_starts)
    observed = []
    for entry in extra:
        name, addr = entry.rsplit("+", 1)
        offset = int(addr, 0)
        roots[name].add(offset)
        observed.append(modules[name].base + offset)

    guard_address = images[-1].base + (1 << 30)
    exports = {("f7uOxY9mM1U", ("libkernel", 1), "libkernel"): guard_address}
    missing = {}
    for image in images:
        for name, flags, _, section, value, _ in image.symbols:
            if section and flags >> 4 in (1, 2) and "#" in image.string(name):
                key = image.identity(name)
                address = image.base + value
                if exports.setdefault(key, address) != address:
                    raise ValueError(f"ambiguous export {key}")
    rows, segments, code_objects, targets = {}, [], [], []
    lifted_objects = []
    # eboot-relative entries Runtime::override_fast_target wraps (aot_startup.cpp PRT fixups):
    # never chain lifted exits into or out of them.
    eboot_no_chain = (0x271c3d3, 0x271c3d7, 0x271c3df, 0x271c3e7, 0x271c905)

    def no_chain_args(image):
        if image.path.name != "eboot.bin":
            return []
        return ["--no-chain", ",".join(hex(image.base + off) for off in eboot_no_chain)]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError(f"stage already exists: {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        package = work / "package"
        package.mkdir()
        for image in images:
            image.relocate(exports, missing)

        def read_parameter(address, size):
            for im in images:
                for seg in im.segments:
                    offset = address - im.base - seg.start
                    if seg.flags & 4 and 0 <= offset <= seg.size - size:
                        return int.from_bytes(
                            seg.data[offset : offset + size], "little"
                        )
            raise ValueError(f"unmapped process parameter at {address:#x}")

        direct_size, _ = retail_memory_pools(read_parameter, images[0].proc_param)
        host_exports = {pc: key for key, pc in exports.items()
                        if key[1:] == (("libc", 1), "libc") and key[0] in LIBC_FUNCTIONS}
        guard_acquire = exports.get(("3GPpjQdAMTw", ("libc", 1), "libc"))
        phase_start = time.monotonic()
        if all_functions and jobs > 1:
            vectors = parallel_targets(images, roots, host_exports, instruction_limit, observed, guard_acquire, jobs)
        else:
            vectors = startup_targets(images, roots, host_exports, instruction_limit, observed, guard_acquire)
        print(f"Discovery took {time.monotonic() - phase_start:.0f}s", flush=True)
        targets.extend(vectors)
        for image in images:
            name = image.path.name
            end = max(s.start + s.size for s in image.segments)
            start = image.base + image.entry if image is images[0] else image.init or 0
            rows[name] = (
                f"{{{json.dumps(name)},{image.base},{image.base + end},{start},{image.proc_param}}}"
            )
            for index, s in enumerate(image.segments):
                addr = image.base + s.start
                if addr % 0x4000:
                    raise ValueError(f"unaligned image segment {name}+{s.start:#x}")
                filename = f"image-{image.modid}-{index}.bin"
                (package / filename).write_bytes(s.data)
                # The ELF text is data. All executable instructions live in Mach-O __TEXT.
                prot = (1 if s.flags & 4 else 0) | (2 if s.flags & 2 else 0)
                segments.append(f'{{{addr},{s.size},{prot},"{filename}"}}')
            entries = sorted(e for e in roots[name] if image.base + e not in vectors and image.base + e not in host_exports)
            if object_cache is not None and entries:
                image_inputs = (compiler_inputs + file_digest(image.path) + struct.pack("<Q", image.base)
                                + " ".join(no_chain_args(image)).encode())

            def compile_batch(batch):
                def emit(output):
                    subprocess.run(
                        ["/usr/bin/arch", "-arm64", compiler, image.path, output,
                         "--cfg", hex(image.base), *no_chain_args(image), *map(hex, batch)],
                        check=True,
                    )

                if object_cache is None:
                    obj = work / f"{image.modid}-{batch[0]:x}.o"
                    emit(obj)
                    cached = False
                else:
                    offsets = struct.pack(f"<{len(batch)}Q", *batch)
                    obj, cached = cached_object(object_cache, image_inputs + offsets, emit)
                # Cached objects keep their exported symbol list beside them; nm is a process per object.
                listing = obj.with_suffix(".syms")
                if cached and listing.is_file():
                    symbols = listing.read_text().splitlines()
                else:
                    symbols = subprocess.check_output(["/usr/bin/nm", "-gjU", obj], text=True).splitlines()
                    if object_cache is not None:
                        temporary = listing.with_suffix(f".syms.{os.getpid()}")
                        temporary.write_text("\n".join(symbols) + "\n")
                        temporary.replace(listing)
                return obj, cached, [
                    int(sym.removeprefix("_armgt_guest_"), 16)
                    for sym in symbols
                    if sym.startswith("_armgt_guest_")
                ]

            # Keep unrelated address ranges in the same batches as new roots are added.
            batches = list(address_batches(entries, lambda entry: entry))
            reused = 0
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                for batch, (obj, cached, addresses) in zip(batches, pool.map(compile_batch, batches), strict=True):
                    code_objects.append((image.base + batch[0], obj))
                    lifted_objects.append(obj)
                    targets.extend(addresses)
                    reused += cached
            if object_cache is not None and batches:
                print(f"{name}: reused {reused} of {len(batches)} native object files", flush=True)

        def table(kind, name, items):
            items = list(items)
            return (
                f"static const std::array<{kind},{len(items)}> {name} = {{{{\n"
                + ",\n".join(items)
                + "\n}};\n"
            )

        vector_flags = ["-std=c++20", "-O2", "-ffp-contract=off", "-fno-math-errno", "-arch", "arm64",
                        "-I", str(Path(__file__).resolve().parent)]
        vector_header = b'#include "aot_state.hpp"\n#include "aot_x87.hpp"\n#include <cstdlib>\n#include <cstring>\n'
        if object_cache is not None and vectors:
            clang = subprocess.check_output(["xcrun", "--find", "clang++"], text=True).strip()
            header = subprocess.check_output(
                ["xcrun", "clang++", *vector_flags, "-E", "-P", "-dD", "-x", "c++", "-"], input=vector_header
            )
            vector_inputs = (b"armgt vector\0" + file_digest(clang) + hashlib.sha256(header).digest()
                             + "\0".join(vector_flags).encode() + b"\0")

        # Every vector translation unit shares one header set; parse it once per stage.
        clang_path = subprocess.check_output(["xcrun", "--find", "clang++"], text=True).strip()
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        vector_flags = [*vector_flags, "-isysroot", sdk]
        precompiled = work / "vectors.pch"
        if vectors:
            header_source = work / "vectors.hpp"
            header_source.write_bytes(vector_header)
            subprocess.run([clang_path, *vector_flags, "-x", "c++-header", header_source, "-o", precompiled], check=True)

        target_set = set(targets)

        def compile_vectors(batch):
            source = work / f"vectors-{batch[0][0]:x}.cpp"
            body = "".join(chain_lowered(code, target_set)[0] for _, code in batch).encode()
            contents = vector_header + body

            def emit(output):
                source.write_bytes(body)
                subprocess.run([clang_path, *vector_flags, "-include-pch", precompiled, "-c", source, "-o", output],
                               check=True)

            if object_cache is not None:
                return cached_object(object_cache, vector_inputs + contents, emit)
            obj = source.with_suffix(".o")
            emit(obj)
            return obj, False

        vector_batches = list(address_batches(sorted(vectors.items()), lambda entry: entry[0]))
        reused_vectors = 0
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for batch, (obj, cached) in zip(vector_batches, pool.map(compile_vectors, vector_batches), strict=True):
                code_objects.append((batch[0][0], obj))
                reused_vectors += cached
        if object_cache is not None and vector_batches:
            print(f"Reused {reused_vectors} of {len(vector_batches)} vector object files", flush=True)

        # A lifted block often jumps to a neighboring vector instruction and back.
        # Keep the two kinds of code together so arm64 branches usually reach
        # directly, even when the full image exceeds the branch range. Use guest
        # addresses here because cached object filenames are content hashes.
        objects = [obj for _, obj in sorted(code_objects, key=lambda entry: entry[0])]

        # Lifted exits tail-call their constant targets (recompile.cpp ChainExits). Give every
        # referenced target without compiled code a bare `ret`: the exit already stored s->pc,
        # so Runtime::run dispatches it (import, JIT or error) exactly as before.
        def chained_refs(obj):
            return [s for s in subprocess.check_output(["/usr/bin/nm", "-uj", obj], text=True).split()
                    if s.startswith("_armgt_guest_")]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            refs = set().union(*pool.map(chained_refs, lifted_objects)) if lifted_objects else set()
        unbacked = sorted(r for r in refs if int(r[len("_armgt_guest_"):], 16) not in target_set)
        if unbacked:
            stubs_source = work / "chain-stubs.s"
            stubs_source.write_text(".text\n.p2align 2\n" + "".join(f".globl {r}\n{r}:\n" for r in unbacked) + "ret\n")
            stubs_object = stubs_source.with_suffix(".o")
            subprocess.run(["xcrun", "clang", "-arch", "arm64", "-c", stubs_source, "-o", stubs_object], check=True)
            objects.append(stubs_object)

        # The dispatch table consists of guest addresses and Mach-O relocations.
        # Assemble it directly so Clang need not parse hundreds of thousands of C++ declarations.
        if not targets:
            raise ValueError("no native entry points were compiled")
        table_source = work / "targets.s"
        table_object = table_source.with_suffix(".o")
        with table_source.open("w") as output:
            output.write(".section __DATA_CONST,__const\n.p2align 3\n.globl _targets\n_targets:\n")
            for address in sorted(targets):
                output.write(f".quad {address:#x}, _armgt_guest_{address:x}\n")
        subprocess.run(
            ["xcrun", "clang", "-arch", "arm64", "-c", table_source, "-o", table_object],
            check=True,
        )
        objects.append(table_object)
        object_list = work / "objects.txt"
        object_list.write_text("".join(f"{obj}\n" for obj in objects))

        (work / "aot_image.inc").write_text(
            f'extern "C" const Target targets[{len(targets)}];\n'
            + f"constexpr Address direct_memory_size = {direct_size};\n"
            + f"constexpr Address guard_address = {guard_address};\n"
            + f"constexpr Address executable_base = {images[0].base};\n"
            + table("TlsTemplate", "tls_templates",
                    (f"{{{t.address},{t.initialized},{t.size},{t.alignment}}}" if (t:=im.tls) else "{0,0,0,16}" for im in images))
            + table("Segment", "segments", segments)
            + table("Module", "images", rows.values())
            + table(
                "Module", "startup", (rows[i.path.name] for i in [*preload, images[0]])
            )
            + table(
                "Import", "imports", [*(import_row(key, a) for key, a in missing.items()), *(import_row(key, a) for a, key in host_exports.items())]
            )
        )
        # Keep the link inputs so relink_aot.py can rebuild the runtime alone.
        runtime = package / "runtime"
        runtime.mkdir()
        (runtime / "aot_image.inc").write_bytes((work / "aot_image.inc").read_bytes())
        # The game directory (/app0) holds sce_sys beside the decrypted ELF directory.
        app0 = elf_dir.resolve().parent
        if (app0 / "sce_sys").is_dir():
            (runtime / "app0.txt").write_text(f"{app0}\n")
        kept = []
        for index, obj in enumerate(objects):
            obj = Path(obj)
            if obj.is_relative_to(work):  # temporary objects (dispatch table, uncached code)
                copy = runtime / f"{index}-{obj.name}"
                copy.write_bytes(obj.read_bytes())
                obj = copy.relative_to(package)
            kept.append(obj)
        (runtime / "objects.txt").write_text("".join(f"{obj}\n" for obj in kept))
        link_runtime(runtime, object_list, package / "armgt-game", jobs)
        os.rename(package, destination)
    print(f"Staged {len(targets)} native entry points in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf_dir", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument(
        "--entry",
        action="append",
        default=[],
        help="Additional image+offset to compile",
    )
    parser.add_argument("--discovery-instructions", type=int, default=32768, help="Speculative instruction discovery limit per ELF module after known paths and their callees")
    parser.add_argument("--entry-file", type=Path, help="Previously observed image+offset targets, one per line")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                        help="Maximum number of parallel offline compiler processes")
    parser.add_argument("--object-cache", type=Path, help="Reuse offline CPU compiler objects in this directory")
    parser.add_argument("--all-functions", action="store_true",
                        help="Compile every function described by the ELF unwind tables (whole program)")
    args = parser.parse_args()
    if args.entry_file:
        args.entry.extend(args.entry_file.read_text().splitlines())
    if args.discovery_instructions <= 0:
        parser.error("discovery limit must be positive")
    if args.jobs <= 0:
        parser.error("jobs must be positive")
    stage(args.elf_dir, args.stage, args.compiler, args.entry, args.discovery_instructions, args.jobs, args.object_cache,
          args.all_functions)
