"""ELF thread-local storage for the modules in a PS4 process at startup."""

import struct
from elf_image import TlsImage as TlsImage

from guest_memory import permitted
from unicorn import UC_PROT_READ, UC_PROT_WRITE


def align(value, alignment):
    return (value + alignment - 1) & -alignment


class ThreadLocals:
    def __init__(self, cpu, templates, base):
        # Variant II TLS places the executable's block immediately below FS.base.
        main = templates[0]
        self.tcb = base + (align(main.size, main.alignment) if main else 0)
        dtv = align(self.tcb + 0x40, 8)
        entries = [1, len(templates)]
        cursor = dtv + 8 * (len(templates) + 2)
        self.blocks = {}
        for modid, template in enumerate(templates, 1):
            address = 0
            if template and template.size:
                if modid == 1:
                    if base % template.alignment:
                        raise ValueError("misaligned primary TLS block")
                    address = base
                else:
                    address = align(cursor, template.alignment)
                    cursor = address + template.size
                self.blocks[modid] = (address, template.size)
            entries.append(address)

        cpu.mem_map(base, align(cursor - base, 0x4000), UC_PROT_READ | UC_PROT_WRITE)
        for modid, (address, _) in self.blocks.items():
            template = templates[modid - 1]
            if template.initialized:
                if not permitted(cpu, template.address, template.initialized, UC_PROT_READ):
                    raise ValueError("ELF TLS template is outside readable guest memory")
                cpu.mem_write(address, bytes(cpu.mem_read(template.address, template.initialized)))
        cpu.mem_write(self.tcb, struct.pack("<QQ", self.tcb, dtv))
        cpu.mem_write(dtv, struct.pack(f"<{len(entries)}Q", *entries))

    def resolve(self, cpu, pointer):
        if not permitted(cpu, pointer, 16, UC_PROT_READ):
            raise ValueError(f"unreadable guest TLS index at {pointer:#x}")
        modid, offset = struct.unpack("<QQ", cpu.mem_read(pointer, 16))
        block = self.blocks.get(modid)
        if block is None or offset >= block[1]:
            raise ValueError(f"invalid guest TLS index module={modid} offset={offset:#x}")
        return block[0] + offset
