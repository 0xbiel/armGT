"""Handle wide VEX moves and scalar broadcasts on the native startup backend."""

from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from capstone.x86_const import X86_INS_VBROADCASTF128, X86_INS_VBROADCASTSD, X86_INS_VBROADCASTSS, X86_INS_VMOVDQA, X86_INS_VMOVDQU, X86_INS_VMOVAPS, X86_INS_VMOVAPD, X86_INS_VMOVUPD, X86_INS_VMOVUPS, X86_OP_MEM, X86_OP_REG
from guest_memory import accessible_prefix, permitted
from unicorn import UC_PROT_EXEC, UC_PROT_READ, UC_PROT_WRITE
from unicorn import x86_const as x86


class WideMove:
    def __init__(self):
        self.decoder = Cs(CS_ARCH_X86, CS_MODE_64)
        self.decoder.detail = True

    def handle(self, cpu, user):
        pc = cpu.reg_read(x86.UC_X86_REG_RIP)
        length = accessible_prefix(cpu, pc, 15, UC_PROT_EXEC)
        if not length:
            return False
        code = cpu.mem_read(pc, length)
        if code[:1] not in (b"\xc4", b"\xc5"):
            return False
        insn = next(self.decoder.disasm(bytes(code), pc, count=1), None)
        if not insn or insn.id not in (X86_INS_VMOVUPS, X86_INS_VMOVUPD, X86_INS_VMOVDQA, X86_INS_VMOVDQU, X86_INS_VMOVAPS, X86_INS_VMOVAPD, X86_INS_VBROADCASTSS, X86_INS_VBROADCASTSD, X86_INS_VBROADCASTF128) or insn.addr_size != 8:
            return False
        dst, src = insn.operands
        broadcast = insn.id in (X86_INS_VBROADCASTSS, X86_INS_VBROADCASTSD, X86_INS_VBROADCASTF128)
        element_size = {X86_INS_VBROADCASTSS: 4, X86_INS_VBROADCASTSD: 8, X86_INS_VBROADCASTF128: 16}.get(insn.id)
        if broadcast and (dst.type != X86_OP_REG or dst.size not in (16, 32) or
                          src.type != X86_OP_MEM or src.size != element_size):
            return False
        if not broadcast and (dst.size != 32 or src.size != 32):
            return False

        def register(op):
            return getattr(x86, "UC_X86_REG_" + insn.reg_name(op).upper())

        def location(op):
            mem = op.mem
            if mem.segment:
                return None
            base = 0
            if mem.base:
                base = (
                    pc + insn.size
                    if insn.reg_name(mem.base) == "rip"
                    else cpu.reg_read(register(mem.base))
                )
            index = cpu.reg_read(register(mem.index)) if mem.index else 0
            address = (base + mem.scale * index + mem.disp) & ((1 << 64) - 1)
            if insn.id in (X86_INS_VMOVDQA, X86_INS_VMOVAPS, X86_INS_VMOVAPD) and address % op.size:
                return None
            return address

        if src.type == X86_OP_REG:
            value = cpu.reg_read(register(src.reg))
        elif src.type == X86_OP_MEM:
            address = location(src)
            if address is None or not permitted(cpu, address, src.size, UC_PROT_READ):
                return False
            data = cpu.mem_read(address, src.size)
            value = int.from_bytes(data * (dst.size // element_size if broadcast else 1), "little")
        else:
            return False
        if dst.type == X86_OP_REG:
            if broadcast and dst.size == 16:
                # VEX.128 clears the upper half of the architectural YMM register.
                wide = insn.reg_name(dst.reg).upper().replace("XMM", "YMM")
                cpu.reg_write(getattr(x86, "UC_X86_REG_" + wide), value)
            else:
                cpu.reg_write(register(dst.reg), value)
        elif dst.type == X86_OP_MEM:
            address = location(dst)
            if address is None or not permitted(cpu, address, 32, UC_PROT_WRITE):
                return False
            cpu.mem_write(address, value.to_bytes(32, "little"))
        else:
            return False
        cpu.reg_write(x86.UC_X86_REG_RIP, pc + insn.size)
        return True
