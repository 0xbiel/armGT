"""Run PS4 process startup with an arm64-hosted CPU recompiler on macOS."""

import argparse
import platform
import secrets
import struct
import sys
from pathlib import Path

from direct_memory import DirectMemory
from elf_image import Image, PAGE
from guest_memory import base_ps4_memory_sizes, permitted
from guest_tls import ThreadLocals
from kernel_imports import KernelImports
from unicorn import (
    UC_ARCH_X86,
    UC_HOOK_CODE,
    UC_HOOK_INSN,
    UC_HOOK_INSN_INVALID,
    UC_HOOK_MEM_INVALID,
    UC_MODE_64,
    UC_MEM_FETCH_UNMAPPED,
    UC_PROT_EXEC,
    UC_PROT_READ,
    UC_PROT_WRITE,
    Uc,
    UcError,
)
from unicorn.x86_const import (
    UC_X86_INS_SYSCALL,
    UC_X86_REG_FS_BASE,
    UC_X86_REG_RAX,
    UC_X86_REG_RDI,
    UC_X86_REG_RDX,
    UC_X86_REG_RIP,
    UC_X86_REG_RSI,
    UC_X86_REG_RSP,
    UC_X86_REG_YMM0,
)
from sysmodule import SystemModules
from vector_move import WideMove

def boot(elf_dir, instruction_budget, preflight=False):
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("native guest startup requires an arm64 macOS process")
    # The stock 2.1.4 build leaves YMM[255:128] stale on VEX.128 VXORPS.
    probe = Uc(UC_ARCH_X86, UC_MODE_64)
    probe.mem_map(0x1000, 0x1000)
    probe.mem_write(0x1000, bytes.fromhex("c5f857c0"))
    probe.reg_write(UC_X86_REG_YMM0, (1 << 256) - 1)
    probe.emu_start(0x1000, 0x1004, count=1)
    if probe.reg_read(UC_X86_REG_YMM0):
        raise RuntimeError("CPU translator lacks VEX upper-lane clearing. Build cpu-arm64/translator as described in cpu-arm64/README.md")
    del probe
    print("using the native arm64 macOS CPU translator", flush=True)
    paths = [elf_dir / "eboot.bin", *sorted((elf_dir / "sce_module").glob("*.prx"))]
    images = [
        Image(path, 0x100000000 + (i << 30), i + 1) for i, path in enumerate(paths)
    ]
    exports, imports = {}, {}
    for image in images:
        for name, flags, _, section, value, _ in image.symbols:
            if (
                section
                and flags >> 4 in (1, 2)
                and b"#" in image.strings[name : image.strings.index(0, name)]
            ):
                key = image.identity(name)
                if key in exports and exports[key] != image.base + value:
                    raise ValueError(f"ambiguous export {key}")
                exports[key] = image.base + value
    cpu = Uc(UC_ARCH_X86, UC_MODE_64)
    kernel_data = 0x500000000000
    cpu.mem_map(kernel_data, PAGE, UC_PROT_READ)
    cpu.mem_write(kernel_data, secrets.token_bytes(8))
    exports[("f7uOxY9mM1U", ("libkernel", 1), "libkernel")] = kernel_data
    service = kernel_data + PAGE
    kernel = KernelImports(cpu, service, exports)
    kernel.bind("vNe1w4diLCs", lambda index, *_: tls.resolve(cpu, index))
    kernel.bind("2SKEx6bSq-4", lambda *args: direct.batch_map(*args), orbis_error=True)
    kernel.bind("7oxv3PPCumo", lambda *args: direct.reserve(*args), orbis_error=True, argc=4)
    kernel.bind("rTXw65xmLIA", lambda *args: direct.allocate(*args), orbis_error=True, argc=6)
    kernel.bind("L-Q3LEjIbgA", lambda *args: direct.map(*args), orbis_error=True, argc=6)
    def map_named(out, length, prot, flags, offset, alignment, name):
        if not name:
            return 14
        for i in range(32):
            if not permitted(cpu, name + i, 1, UC_PROT_READ):
                return 14
            if cpu.mem_read(name + i, 1) == b"\x00":
                return direct.map(out, length, prot, flags, offset, alignment)
        return 63
    kernel.bind("NcaWUxfMNIQ", map_named, orbis_error=True, argc=7)
    kernel.bind("pO96TwzOm5E", lambda *_: direct_size)
    kernel.bind("WslcK1FQcGI", lambda *_: 0)  # Retail base PS4, as used for pool sizing.
    def compiled_sdk_version(out, *_):
        if not permitted(cpu, out, 4, UC_PROT_WRITE):
            return 14
        cpu.mem_write(out, bytes(cpu.mem_read(images[0].proc_param + 16, 4)))
        return 0
    kernel.bind("WB66evu8bsU", compiled_sdk_version, orbis_error=True)
    kernel.bind("959qrazPIrg", lambda *_: images[0].proc_param)
    trace_mask = service + PAGE
    cpu.mem_map(trace_mask, PAGE, UC_PROT_READ | UC_PROT_WRITE)

    def heap_trace_info(pointer, second, third):
        if not permitted(cpu, pointer + 12, 20, UC_PROT_WRITE):
            raise ValueError("unwritable libc heap trace info")
        # Leave size and flags supplied by libc intact. Its 64-slot table follows the mask.
        cpu.mem_write(pointer + 12, struct.pack("<IQQ", 0, trace_mask, trace_mask + 8))

    kernel.bind("NWtTN10cJzE", heap_trace_info, library="libSceLibcInternalExt",
                module="libSceLibcInternal")
    SystemModules(cpu).install(kernel)
    kernel.install()
    for image in images:
        image.relocate(exports, imports)
        for s in image.segments:
            start = image.base + s.start
            page = start & -PAGE
            end = (start + s.size + PAGE - 1) & -PAGE
            prot = (UC_PROT_READ if s.flags & 4 else 0) | (
                UC_PROT_WRITE if s.flags & 2 else 0
            )
            if s.flags & 1:
                prot |= UC_PROT_EXEC
            cpu.mem_map(page, end - page, prot)
            cpu.mem_write(start, bytes(s.data))
        print(f"loaded {image.path.name} at {image.base:#x}", flush=True)

    direct_size, flexible_size = base_ps4_memory_sizes(cpu, images[0].proc_param)
    print(f"retail PS4 memory pools: direct={direct_size:#x} flexible={flexible_size:#x}", flush=True)
    if preflight:
        print("Native arm64 CPU backend and ELF images ready for process startup")
        return 0

    tls = ThreadLocals(cpu, [image.tls for image in images], 0x881000000)
    cpu.reg_write(UC_X86_REG_FS_BASE, tls.tcb)
    cpu.mem_write(tls.tcb + 16, struct.pack("<Q", kernel.entry_thread))

    stack = 0x600000000000
    stack_size = 2 << 20
    kernel.entry_stack = (stack, stack_size)
    cpu.mem_map(stack, stack_size, UC_PROT_READ | UC_PROT_WRITE)
    string = b"/app0/eboot.bin\0"
    args = stack + PAGE
    cpu.mem_write(args + 0x200, string)
    cpu.mem_write(args, struct.pack("<QQ", 1, args + 0x200))
    cpu.mem_write(args + 8 * 34, struct.pack("<Q", images[0].base + images[0].entry))
    sp = stack + stack_size - 24
    missing = {value: key for key, value in imports.items()}

    def describe(pc):
        for image in images:
            if any(
                image.base + s.start <= pc < image.base + s.start + s.size
                for s in image.segments
            ):
                return f"{image.path.name}+{pc - image.base:#x}"
        return f"{pc:#x}"

    def fault(uc, access, addr, size, value, user):
        culprit = missing.get(addr & -PAGE)
        print(
            f"guest memory access {addr:#x} at {describe(uc.reg_read(UC_X86_REG_RIP))}"
            + (f" requires {culprit}" if culprit else ""),
            file=sys.stderr,
        )
        if culprit and access == UC_MEM_FETCH_UNMAPPED:
            sp = uc.reg_read(UC_X86_REG_RSP)
            if permitted(uc, sp, 8, UC_PROT_READ):
                caller, = struct.unpack("<Q", uc.mem_read(sp, 8))
                arg0 = uc.reg_read(UC_X86_REG_RDI)
                print(f"guest return address {describe(caller)}, first argument {arg0:#x}", file=sys.stderr)
        return False

    stopped_by_syscall = False

    def syscall(uc, user):
        nonlocal stopped_by_syscall
        stopped_by_syscall = True
        print(
            f"unbound PS4 syscall at {describe(uc.reg_read(UC_X86_REG_RIP))}",
            file=sys.stderr,
        )
        uc.emu_stop()

    cpu.hook_add(UC_HOOK_INSN_INVALID, WideMove().handle)
    cpu.hook_add(UC_HOOK_MEM_INVALID, fault)
    cpu.hook_add(UC_HOOK_INSN, syscall, None, 1, 0, UC_X86_INS_SYSCALL)
    # These two bundled libraries are on libkernel's retail preload list, in this
    # order. NpCppWebApi is an on-demand sysmodule and has no startup call here.
    bundled = {image.path.name: image for image in images[1:]}
    preload = iter([bundled[name] for name in ("libSceFios2.prx", "libc.prx") if name in bundled])
    returned = service + 0x100
    cpu.mem_write(returned, b"\xcc")
    starting = None

    def next_entry():
        nonlocal starting
        starting = next(preload, None)
        cpu.reg_write(UC_X86_REG_RSP, sp)
        if starting:
            if starting.init is None:
                raise ValueError(f"{starting.path.name} has no DT_INIT")
            print(f"starting {starting.path.name} at {describe(starting.init)}", flush=True)
            cpu.mem_write(sp, struct.pack("<Q", returned))
            cpu.reg_write(UC_X86_REG_RDI, 0)
            cpu.reg_write(UC_X86_REG_RSI, 0)
            cpu.reg_write(UC_X86_REG_RDX, starting.proc_param)
            return starting.init
        entry = images[0].base + images[0].entry
        cpu.mem_write(sp, struct.pack("<QQ", 1, args + 0x200))
        cpu.reg_write(UC_X86_REG_RDI, args)
        cpu.reg_write(UC_X86_REG_RSI, 0x710000000000)
        print(f"native arm64 CPU backend entering {describe(entry)}", flush=True)
        return entry

    def module_return(uc, pc, size, user):
        result = uc.reg_read(UC_X86_REG_RAX) & 0xffffffff
        if result:
            raise RuntimeError(f"{starting.path.name} initializer returned {result:#x}")
        print(f"initialized {starting.path.name}", flush=True)
        uc.reg_write(UC_X86_REG_RIP, next_entry())

    cpu.hook_add(UC_HOOK_CODE, module_return, None, returned, returned)
    direct = DirectMemory(cpu, direct_size)
    try:
        cpu.emu_start(next_entry(), 0, count=instruction_budget)
    except UcError as error:
        print(error, file=sys.stderr)
    else:
        if kernel.exit_status is not None:
            print(f"guest entry thread exited with status {kernel.exit_status:#x}")
        elif not stopped_by_syscall:
            print(f"native CPU instruction budget {instruction_budget} exhausted", flush=True)
    finally:
        direct.close()
    print(f"guest stopped at {describe(cpu.reg_read(UC_X86_REG_RIP))}", flush=True)
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf_dir", type=Path)
    parser.add_argument("--instructions", type=int, default=100000)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.instructions <= 0:
        parser.error("--instructions must be positive")
    try:
        sys.exit(boot(args.elf_dir, args.instructions, args.preflight))
    except (ValueError, OSError, RuntimeError, UcError) as error:
        parser.exit(1, f"native guest startup: {error}\n")
