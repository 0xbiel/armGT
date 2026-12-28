"""Find every target of a function's switch tables (signed dwords relative to the table).

The compiler may schedule other instructions between the parts of a switch and may load the
table's address far away, for example before a loop. So this follows the registers instead of
expecting a fixed sequence. If it can't tell which table a jump uses, it returns the targets of
all tables in the function: compiling too much only costs space, a missing target stops the game."""
import re
import struct
from bisect import bisect_right

from capstone import CS_ARCH_X86, CS_GRP_CALL, CS_GRP_JUMP, CS_GRP_RET, CS_MODE_64, Cs
from capstone.x86_const import X86_OP_MEM, X86_OP_REG, X86_REG_RIP

WINDOW = 24
MAX_ENTRIES = 4096
MAX_FUNCTION = 0x40000
INDIRECT_JUMP = re.compile(rb"\xff[\xe0-\xe7]")


def _family(insn, register):
    """rax for eax, ax and al, so that a write to any part counts."""
    name = insn.reg_name(register) or ""
    if name.startswith("r") and name[1:2].isdigit():
        return name.rstrip("dwb")
    core = name.lstrip("er") if len(name) == 3 else name
    return {"al": "ax", "ah": "ax", "bl": "bx", "bh": "bx", "cl": "cx", "ch": "cx", "dl": "dx", "dh": "dx",
            "sil": "si", "dil": "di", "bpl": "bp", "spl": "sp"}.get(core if core else name, core or name)


def _writer(insns, stop, register, reference):
    """The last instruction before `stop` that writes `register`, within one straight run."""
    family = _family(reference, register)
    for i in range(stop - 1, max(-1, stop - 1 - WINDOW), -1):
        insn = insns[i]
        if any(_family(insn, reg) == family for reg in insn.regs_access()[1]):
            return i
        if insn.group(CS_GRP_CALL) or insn.group(CS_GRP_RET) or insn.mnemonic == "jmp":
            return None
    return None


def _table_address(insn):
    if insn.mnemonic == "lea" and insn.operands[1].type == X86_OP_MEM:
        mem = insn.operands[1].mem
        if mem.base == X86_REG_RIP and not mem.index:
            return insn.address + insn.size + mem.disp
    return None


def _tables(insns):
    """(jump address, table address) of each register jump. The table is None if it isn't certain."""
    for i, jump in enumerate(insns):
        if jump.mnemonic != "jmp" or jump.operands[0].type != X86_OP_REG:
            continue
        table = None
        a = _writer(insns, i, jump.operands[0].reg, jump)
        if a is None or insns[a].mnemonic != "add" or any(op.type != X86_OP_REG for op in insns[a].operands):
            yield jump.address, None
            continue
        first, second = (op.reg for op in insns[a].operands)
        for offset, base in ((first, second), (second, first)):
            load = _writer(insns, a, offset, insns[a])
            if load is None or insns[load].mnemonic != "movsxd" or insns[load].operands[1].type != X86_OP_MEM:
                continue
            mem = insns[load].operands[1].mem
            if mem.scale != 4 or mem.disp or not mem.index or mem.base != base:
                continue
            near = _writer(insns, a, base, insns[a])
            if near is not None:
                address = _table_address(insns[near])
            else:
                # Loaded outside this run: accept it if the function gives the register one table only.
                found = {_table_address(insn) for insn in insns
                         if insn.mnemonic == "lea" and insn.operands[0].reg == base}
                found.discard(None)
                address = found.pop() if len(found) == 1 else None
            table = address
            break
        yield jump.address, table


def switch_targets(code, start, segments, low, high, decoder=None):
    """{jump address: [targets]} for the function [low, high) in the code segment loaded at `start`."""
    if not low < high <= start + len(code) or low < start or high - low > MAX_FUNCTION:
        return {}
    body = bytes(code[low - start:high - start])
    if not INDIRECT_JUMP.search(body):
        return {}
    if decoder is None:
        decoder = Cs(CS_ARCH_X86, CS_MODE_64)
        decoder.detail = True
    insns = list(decoder.disasm(body, low))
    boundaries = {insn.address for insn in insns}

    def read(table):
        for data_start, data in segments:
            offset = table - data_start
            if not 0 <= offset <= len(data) - 4:
                continue
            targets = []
            while len(targets) < MAX_ENTRIES and offset + len(targets) * 4 + 4 <= len(data):
                target = table + struct.unpack_from("<i", data, offset + len(targets) * 4)[0]
                # Entries stay inside the function and never point into an instruction.
                if target not in boundaries:
                    break
                targets.append(target)
            return targets
        return []

    result, unknown = {}, []
    for jump, table in _tables(insns):
        targets = read(table) if table is not None else []
        if targets:
            result[jump] = targets
        else:
            unknown.append(jump)
    if unknown:
        # One entry that happens to point at an instruction is more likely other data.
        tables = {_table_address(insn) for insn in insns} - {None}
        every = sorted({target for table in tables if len(found := read(table)) > 1 for target in found})
        if every:
            result.update((jump, every) for jump in unknown)
    return result


def enclosing(sorted_starts, pc, end):
    """The bounds of the function that contains pc."""
    k = bisect_right(sorted_starts, pc)
    return (sorted_starts[k - 1] if k else pc), (sorted_starts[k] if k < len(sorted_starts) else end)
