"""PS4 direct-memory allocations backed by shareable macOS file pages."""

import ctypes
import mmap
import os
import struct
import tempfile

from guest_memory import permitted
from unicorn import UC_PROT_READ, UC_PROT_WRITE

PAGE = 0x4000
ARENA = 0x200000000
ARENA_END = 0x600000000000


def round_up(n, step):
    return ((n + step - 1) // step) * step


def first_gap(start, end, length, alignment, intervals):
    at = round_up(start, alignment)
    for first, last in sorted(intervals):
        if last <= at:
            continue
        if at + length <= first:
            break
        at = round_up(last, alignment)
    return at if at + length <= end else None


class DirectMemory:
    def __init__(self, cpu, size):
        self.cpu = cpu
        self.size = size
        self.allocations = []
        self.views = {}
        self.reservations = []
        self.allow_aliases = False
        self.mapped_offsets = []
        self.backing = tempfile.NamedTemporaryFile(prefix="armgt-native-dmem-")
        os.ftruncate(self.backing.fileno(), size)

    def allocate(self, start, end, length, alignment, kind, out):
        if (not length or length % PAGE or alignment % PAGE or kind > 10
                or start >= 1 << 63 or end >= 1 << 63 or not out):
            return 22
        if not permitted(self.cpu, out, 8, UC_PROT_WRITE):
            return 14
        address = first_gap(start, min(end, self.size), length, alignment or PAGE,
                            [(a, b) for a, b, _ in self.allocations])
        if address is None:
            return 35  # PS4 EAGAIN
        self.cpu.mem_write(out, struct.pack("<Q", address))
        self.allocations.append((address, address + length, kind))
        return 0

    def reserve(self, out, length, flags, alignment):
        if not permitted(self.cpu, out, 8, UC_PROT_READ | UC_PROT_WRITE):
            return 14
        if not length or length % PAGE or (alignment and (
                alignment < PAGE or alignment > 0x80000000 or alignment & (alignment - 1))):
            return 22
        if flags & ~(0x10 | 0x80 | 0x400000):
            raise RuntimeError(f"unsupported reserve flags {flags:#x}")
        preferred = struct.unpack("<Q", self.cpu.mem_read(out, 8))[0]
        if flags & 0x10 and (not preferred or preferred % (alignment or PAGE)):
            return 22
        occupied = [(a, b + 1) for a, b, _ in self.cpu.mem_regions()]
        address = first_gap(preferred or ARENA, ARENA_END, length, alignment or PAGE,
                            occupied + self.reservations)
        if address is None or flags & 0x10 and address != preferred:
            return 12
        self.reservations.append((address, address + length))
        self.cpu.mem_write(out, struct.pack("<Q", address))
        return 0

    def map(self, out, length, prot, flags, offset, alignment):
        if (not length or length % PAGE or offset % PAGE or alignment % PAGE
                or (alignment and alignment & (alignment - 1))):
            return 22
        if prot & 4:
            return 13
        if flags & ~(0x10 | 0x80 | 0x400000) or prot & ~0x33:
            raise RuntimeError(f"unsupported direct memory flags {flags:#x} or protection {prot:#x}")
        if not permitted(self.cpu, out, 8, UC_PROT_READ | UC_PROT_WRITE):
            return 14
        if not any(a <= offset and offset + length <= b for a, b, _ in self.allocations):
            return 12
        if not self.allow_aliases and any(first < offset + length and last > offset
                                          for first, last in self.mapped_offsets):
            return 16
        preferred = struct.unpack("<Q", self.cpu.mem_read(out, 8))[0]
        fixed = flags & 0x10
        if fixed and (not preferred or preferred % (alignment or PAGE)):
            return 22
        begin = preferred or ARENA
        occupied = [(a, b + 1) for a, b, _ in self.cpu.mem_regions()]
        if not fixed or flags & 0x80:
            occupied.extend(self.reservations)
        address = first_gap(begin, ARENA_END, length, alignment or PAGE, occupied)
        if fixed and address != preferred:
            if not flags & 0x80:
                raise RuntimeError("fixed replacement of an existing guest mapping is unsupported")
            return 12
        if address is None:
            return 12
        view = mmap.mmap(self.backing.fileno(), length, access=mmap.ACCESS_WRITE, offset=offset)
        host = ctypes.addressof(ctypes.c_char.from_buffer(view))
        permissions = prot & 3
        if permissions & UC_PROT_WRITE:
            permissions |= UC_PROT_READ
        try:
            self.cpu.mem_map_ptr(address, length, permissions, host)
        except Exception:
            view.close()
            raise
        self.views[address] = view
        self.mapped_offsets.append((offset, offset + length))
        remaining = []
        for first, last in self.reservations:
            if first >= address + length or last <= address:
                remaining.append((first, last))
            else:
                if first < address:
                    remaining.append((first, address))
                if last > address + length:
                    remaining.append((address + length, last))
        self.reservations = remaining
        self.cpu.mem_write(out, struct.pack("<Q", address))
        return 0

    def batch_map(self, entries, count, out):
        layout = struct.Struct("<QQQBBhi")
        if out and not permitted(self.cpu, out, 4, UC_PROT_WRITE):
            return 14
        completed = result = 0
        count = ctypes.c_int32(count).value
        for i in range(count):
            entry = entries + i * layout.size
            if not entries:
                result = 22
                break
            if not permitted(self.cpu, entry, layout.size, UC_PROT_READ):
                result = 14
                break
            _, offset, length, prot, _, _, operation = layout.unpack(self.cpu.mem_read(entry, layout.size))
            if not length or operation not in range(5):
                result = 22
                break
            if operation != 0:
                raise RuntimeError(f"unsupported batch mapping operation {operation} at entry {i}")
            result = self.map(entry, length, prot, 0x10, offset, PAGE)
            if result:
                break
            completed += 1
        if out:
            self.cpu.mem_write(out, struct.pack("<I", completed))
        return result

    def close(self):
        for address, view in self.views.items():
            self.cpu.mem_unmap(address, len(view))
            view.close()
        self.views.clear()
        self.backing.close()
