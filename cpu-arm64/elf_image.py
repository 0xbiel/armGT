"""Load PS4 ELF data and resolve its module-qualified relocations."""

import struct
from dataclasses import dataclass

from elftools.elf.elffile import ELFFile


@dataclass(frozen=True)
class TlsImage:
    address: int
    initialized: int
    size: int
    alignment: int

    def __post_init__(self):
        if (
            self.initialized > self.size
            or self.size > 1 << 30
            or self.alignment <= 0
            or self.alignment & (self.alignment - 1)
        ):
            raise ValueError("invalid ELF TLS segment")


PAGE = 0x4000
SCE_DYNLIBDATA = 0x61000000
SCE_RELRO = 0x61000010
SCE_JMPREL, SCE_PLTRELSZ = 0x61000029, 0x6100002D
SCE_RELA, SCE_RELASZ = 0x6100002F, 0x61000031
SCE_STRTAB, SCE_STRSZ = 0x61000035, 0x61000037
SCE_SYMTAB, SCE_SYMTABSZ = 0x61000039, 0x6100003F
SYMBOL = struct.Struct("<IBBHQQ")
RELOC = struct.Struct("<QQq")


def region(data, offset, size):
    if offset < 0 or size < 0 or offset + size > len(data):
        raise ValueError(f"ELF table exceeds its segment at {offset:#x}")
    return memoryview(data)[offset : offset + size]


def encoded_id(number):
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-"
    result = alphabet[number & 63]
    while number >= 64:
        number >>= 6
        result = alphabet[number & 63] + result
    return result


@dataclass
class Segment:
    start: int
    size: int
    flags: int
    data: bytearray


class Image:
    def __init__(self, path, base, modid):
        self.path, self.base, self.modid = path, base, modid
        self.segments = []
        self.tls = None
        self.proc_param = 0
        self.function_starts = set()
        with path.open("rb") as f:
            elf = ELFFile(f)
            if (elf.elfclass, elf.little_endian, elf.header.e_machine) != (
                64,
                True,
                "EM_X86_64",
            ):
                raise ValueError(f"{path} must be a little-endian PS4 x86-64 ELF")
            self.entry = elf.header.e_entry
            metadata = dynamic = None
            for block in elf.iter_segments():
                h = block.header
                if h.p_type in ("PT_LOAD", SCE_RELRO) and h.p_memsz:
                    if h.p_filesz > h.p_memsz or h.p_vaddr + h.p_memsz > (1 << 30):
                        raise ValueError("unsupported ELF load extent")
                    # Materialize BSS once. Apply relocations here before protecting guest pages.
                    data = bytearray(h.p_memsz)
                    data[: h.p_filesz] = block.data()
                    self.segments.append(Segment(h.p_vaddr, h.p_memsz, h.p_flags, data))
                elif h.p_type == 0x61000001:  # PT_SCE_PROCPARAM
                    self.proc_param = base + h.p_vaddr
                elif h.p_type == "PT_TLS":
                    self.tls = TlsImage(
                        base + h.p_vaddr, h.p_filesz, h.p_memsz, h.p_align or 1
                    )
                elif h.p_type == "PT_GNU_EH_FRAME":
                    data = block.data()
                    # GT7 uses a version-1 header, udata4 count and a table of
                    # data-relative signed 32-bit function/FDE offsets.
                    if len(data) >= 12 and data[:4] == bytes.fromhex("01 1b 03 3b"):
                        count, = struct.unpack_from("<I", data, 8)
                        for first, _ in struct.iter_unpack("<ii",region(data,12,count*8)):
                            self.function_starts.add(base + h.p_vaddr + first)
                elif h.p_type == SCE_DYNLIBDATA:
                    metadata = block.data()
                elif h.p_type == "PT_DYNAMIC":
                    dynamic = block.data()
        if metadata is None or dynamic is None:
            raise ValueError(f"{path} lacks PS4 dynamic metadata")
        entries = []
        for tag, value in struct.iter_unpack("<QQ", dynamic):
            if not tag:
                break
            entries.append((tag, value))
        tags = dict(entries)
        self.init = base + tags[12] if 12 in tags else None
        self.initializer_arrays = [
            (tags[t], tags[n]) for t, n in ((32, 33), (25, 27)) if tags.get(n)
        ]

        def table(offset_tag, size_tag):
            return region(metadata, tags[offset_tag], tags[size_tag])

        self.strings = bytes(table(SCE_STRTAB, SCE_STRSZ))
        self.symbols = list(SYMBOL.iter_unpack(table(SCE_SYMTAB, SCE_SYMTABSZ)))
        self.relocations = [
            table(t, z)
            for t, z in ((SCE_RELA, SCE_RELASZ), (SCE_JMPREL, SCE_PLTRELSZ))
            if tags.get(z, 0)
        ]
        self.libs, self.modules = {}, {}
        for tag, value in entries:
            if tag in (0x61000013, 0x61000015, 0x6100000D, 0x6100000F):
                names = self.libs if tag in (0x61000013, 0x61000015) else self.modules
                names[encoded_id(value >> 48)] = (
                    self.string(value & 0xFFFFFFFF),
                    (value >> 32) & 0xFFFF,
                )

    def string(self, offset):
        return self.strings[offset : self.strings.index(0, offset)].decode()

    def identity(self, name):
        nid, lib, module = self.string(name).split("#")
        return nid, self.libs[lib], self.modules[module][0]

    def relocate(self, exports, imports, first_import=0x700000000000):
        targets = {}
        for table in self.relocations:
            for location, info, addend in RELOC.iter_unpack(table):
                kind, sym = info & 0xFFFFFFFF, info >> 32
                if kind == 8:  # R_X86_64_RELATIVE
                    value = self.base + addend
                elif kind == 16:  # R_X86_64_DTPMOD64
                    value = self.modid
                elif kind in (1, 6, 7):
                    if sym not in targets:
                        name, flags, _, section, addr, _ = self.symbols[sym]
                        if section or flags >> 4 == 0:
                            targets[sym] = self.base + addr
                        else:
                            key = self.identity(name)
                            if key in exports:
                                targets[sym] = exports[key]
                            else:
                                # Distinct unmapped addresses keep missing code and data imports observable.
                                targets[sym] = imports.setdefault(
                                    key, first_import + len(imports) * PAGE
                                )
                    value = targets[sym] + (addend if kind == 1 else 0)
                else:
                    raise ValueError(f"{self.path.name} unsupported relocation {kind}")
                segment = next(
                    (
                        s
                        for s in self.segments
                        if s.start <= location <= s.start + s.size - 8
                    ),
                    None,
                )
                if segment is None:
                    raise ValueError(f"relocation outside guest image at {location:#x}")
                struct.pack_into(
                    "<Q",
                    segment.data,
                    location - segment.start,
                    value & 0xFFFFFFFFFFFFFFFF,
                )
