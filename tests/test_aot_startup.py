"""Stage synthetic PS4 ELF images and run their recompiled Mach-O initializers."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from elftools.elf.elffile import ELFFile

ROOT = Path(__file__).resolve().parents[1]


def elf(path, code, prx, imports=(), tls=None, proc_param=None, relative=(), init_array=None,
        library="libkernel", exports=()):
    strings = bytearray(b"\0" + library.encode() + b"\0")
    symbols = bytearray(24)
    relocs = bytearray()
    for i, (location, nid) in enumerate(imports, 1):
        symbols.extend(struct.pack("<IBBHQQ", len(strings), 0x12, 0, 0, 0, 0))
        strings.extend(nid.encode() + b"#A#A\0")
        relocs.extend(struct.pack("<QQq", location, (i << 32) | 7, 0))
    for nid, address in exports:
        symbols.extend(struct.pack("<IBBHQQ", len(strings), 0x12, 0, 1, address, 0))
        strings.extend(nid.encode() + b"#A#A\0")
    metadata = strings + symbols + relocs
    tags = [(0x61000035, 0), (0x61000037, len(strings)), (0x61000039, len(strings)),
            (0x6100003F, len(symbols)), (0x61000029, len(strings)+len(symbols)),
            (0x6100002D, len(relocs)), (0x61000015,(1<<32)+1), (0x6100000F,(1<<32)+1)]
    if relative:
        rela = b"".join(struct.pack("<QQq", location, 8, target) for location, target in relative)
        tags.extend([(0x6100002F, len(metadata)), (0x61000031, len(rela))])
        metadata.extend(rela)
    if prx:
        tags.append((12, 0))
    if init_array is not None:
        tags.extend([(25, init_array), (27, 8)])
    dynamic = b"".join(struct.pack("<QQ", *tag) for tag in [*tags, (0, 0)])
    hdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + bytes(9),
        3,
        62,
        1,
        0,
        64,
        0,
        0,
        64,
        56,
        3 + (tls is not None) + (proc_param is not None),
        0,
        0,
        0,
    )
    for kind, offset, length in (
        (1, 0x4000, len(code)),
        (2, 0x200, len(dynamic)),
        (0x61000000, 0x1000, len(metadata)),
    ):
        hdr += struct.pack("<IIQQQQQQ", kind, 5, offset, 0, 0, length, length, 0x4000)
    if tls is not None:
        hdr += struct.pack("<IIQQQQQQ",7,4,0x4000+tls,tls,0,16,16,16)
    if proc_param is not None:
        hdr += struct.pack("<IIQQQQQQ",0x61000001,4,0x4000+proc_param,proc_param,0,0x40,0x40,8)
    path.write_bytes(((hdr.ljust(0x200, b"\0") + dynamic).ljust(0x1000, b"\0") + metadata).ljust(0x4000,b"\0") + code)


def check(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src, out = root / "elf", root / "stage"
        modules = src / "sce_module"
        modules.mkdir(parents=True)
        # Load 32 unaligned bytes into YMM3, copy to YMM9, store on the stack.
        code = bytearray.fromhex("c5fc101df9000000 c57c10cb c57c114c24b9")
        continuation = len(code)
        value = bytes(range(32))
        for off in range(0, 32, 4):
            code.extend(
                bytes.fromhex("817c24") + bytes([0xB9 + off]) + value[off : off + 4]
            )
            code.extend(bytes.fromhex("7406 b801000000 c3"))  # mismatch returns 1
        code.extend(bytes.fromhex("31c0c3"))
        elf(modules / "libSceFios2.prx", code.ljust(0x101, b"\0") + value, True)
        # Reach a callback via a register, as libc does when using the game's allocator.
        # Only the process parameter and its relocated tables identify the callback.
        program = bytearray(0x400)
        entry = bytes.fromhex(
            "49 89 f4 48 8b 05 c6 02 00 00 ff d0"  # call initializer at [0x2d0]
            "83 f8 09 75 0c"                       # require result 9
            "48 8b 05 28 02 00 00 ff d0 41 ff e4"  # call allocator callback at [0x240]
            "b8 01 00 00 00 41 ff e4"
        )
        program[:len(entry)] = entry
        # Call the counter-frequency import through the address of a PS4 jump stub.
        callback = bytes.fromhex("48 8d 05 39 00 00 00 ff d0 48 85 c0 74 05 b8 2a 00 00 00 c3")
        program[0x80:0x80 + len(callback)] = callback
        program[0xc0:0xd0] = b"\xff\x25" + struct.pack("<i", 0x2c0 - 0xc6) + b"\xcc" * 10
        program[0xd0:0xd8] = bytes.fromhex("e8 0b 00 00 00 ff c0 c3")
        program[0xe0:0xe6] = bytes.fromhex("e8 1b 02 00 00 c3")
        # This callee is beyond the immediate initializer dependency. The
        # speculative limit expires before its indirect call's return site.
        nested = bytes.fromhex("48 8d 05 b9 fd ff ff ff d0 48 85 c0 74 05 e8 2d 00 00 00 c3")
        program[0x300:0x300 + len(nested)] = nested
        program[0x340:0x346] = bytes.fromhex("b8 08 00 00 00 c3")
        struct.pack_into("<QQ", program, 0x100, 0x40, 0x4942524f)
        struct.pack_into("<Q", program, 0x180, 0x38)
        struct.pack_into("<QQ", program, 0x220, 0x78, 2)
        elf(src / "eboot.bin", program, False, imports=[(0x2c0, "BNowx2l588E")], proc_param=0x100,
            relative=[(0x138, 0x180), (0x1b0, 0x220), (0x240, 0x80), (0x2d0, 0xd0)],
            init_array=0x2d0)
        subprocess.run(
            [
                sys.executable,
                ROOT / "cpu-arm64/stage_aot.py",
                src,
                out,
                "--compiler",
                compiler,
                "--discovery-instructions",
                "1",
            ],
            check=True,
            timeout=45,
        )
        # The PRX starts with three lowered AVX instructions. Its vector
        # entry must precede its lifted continuation in the linked binary.
        # This catches appending every vector batch after all lifted code.
        symbols = subprocess.check_output(["/usr/bin/nm", "-njU", out / "armgt-game"], text=True).splitlines()
        base = 0x10000000000 + (1 << 30)
        assert symbols.index(f"_armgt_guest_{base:x}") < symbols.index(f"_armgt_guest_{base + continuation:x}")
        result = subprocess.run(
            ["/usr/bin/arch", "-arm64", out / "armgt-game"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert (
            result.returncode == 1 and "Initialized libSceFios2.prx" in result.stdout
        ), result
        assert "eboot.bin returned 0x2a" in result.stderr, result
        # Change a byte in the high half of the loaded data. The compiled initializer
        # must catch it before handing off to the main executable.
        with (out / "image-2-0.bin").open("r+b") as f:
            f.seek(0x101 + 27)
            f.write(b"\xff")
        result = subprocess.run(
            [out / "armgt-game"], check=False, capture_output=True, text=True, timeout=5
        )
        assert (
            result.returncode == 2 and "libSceFios2.prx returned 0x1" in result.stderr
        ), result


def check_guarded_initializer(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src, out = root / "elf", root / "stage"
        modules = src / "sce_module"
        modules.mkdir(parents=True)
        guard = "3GPpjQdAMTw"
        # Enter the wrapper after the call discovery limit. Its guard is called
        # through a relocated PS4 PLT stub, and only success calls the initializer.
        program = bytearray(0x108)
        entry = bytes.fromhex("49 89 f4 e8 38 00 00 00 41 ff e4")
        program[:len(entry)] = entry
        program[0x40:0x46] = bytes.fromhex("e8 1b 00 00 00 c3")
        guarded = bytes.fromhex("31 c0 e8 39 00 00 00 85 c0 74 0d e8 10 00 00 00 31 c0 90 e8 18 00 00 00 c3")
        program[0x60:0x60 + len(guarded)] = guarded
        program[0x80:0x81] = b"\xc3"
        program[0x90:0x96] = bytes.fromhex("e8 3b 00 00 00 c3")
        program[0xa0:0xb0] = b"\xff\x25" + struct.pack("<i", 0x100 - 0xa6) + b"\xcc" * 10
        program[0xd0:0xd6] = bytes.fromhex("b8 2a 00 00 00 c3")
        elf(src / "eboot.bin", program, False, imports=[(0x100, guard)], library="libc")
        implementation = bytes.fromhex("31 c0 c3").ljust(0x20, b"\x90") + bytes.fromhex("b8 01 00 00 00 c3")
        elf(modules / "libc.prx", implementation, True, library="libc", exports=[(guard, 0x20)])
        subprocess.run([sys.executable, ROOT / "cpu-arm64/stage_aot.py", src, out, "--compiler", compiler,
                        "--discovery-instructions", "1"], check=True, timeout=45)
        result = subprocess.run(["/usr/bin/arch", "-arm64", out / "armgt-game"],
                                capture_output=True, text=True, check=False, timeout=5)
        assert result.returncode == 1 and "eboot.bin returned 0x2a" in result.stderr, result


def check_threads(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src, out = root / "elf", root / "stage"
        src.mkdir()
        obj = root / "fixture.o"
        subprocess.run(["xcrun","clang","-target","x86_64-unknown-freebsd","-c",
                        Path(__file__).with_name("aot_thread_startup.S"),"-o",obj],check=True)
        with obj.open("rb") as f:
            module = ELFFile(f)
            code = module.get_section_by_name(".text").data()
            # Local labels and import slots must be fully resolved before packaging.
            assert module.get_section_by_name(".rela.text") is None
            addresses = {sym.name: sym["st_value"] for sym in module.get_section_by_name(".symtab").iter_symbols()}
        nids = {"key_create":"mqULNdimTn0","key_set":"WrOLvHU0yQM","key_get":"0-KXaS70xy4",
                "create":"OxhIB8LB-PQ","join":"h9CcP3J0oVM",
                "thread_self":"aI+OeCz8xrQ","thread_attr_init":"nsYoNRywwNg",
                "thread_attr_current":"x1X76arYMxU","thread_attr_getmask":"8+s5BzZjxSg",
                "thread_attr_setmask":"3qxgM4ezETA","thread_attr_destroy":"62KCwEMmzcM"}
        nids.update({"mutex_attr_init":"F8bUHwAG284","mutex_attr_type":"iMp8QpE+XO4",
                     "mutex_attr_destroy":"smWEktiyyG0","mutex_init":"cmo1RIYva9o",
                     "mutex_lock":"7H0iTOciTLo","mutex_unlock":"2Z+PpY6CaJg",
                     "cond_signal":"2MOy+rUfuhQ","cond_wait":"Op8TBGY5KHg"})
        elf(src/"eboot.bin", code, False, [(addresses[n],nid) for n,nid in nids.items()], addresses["tls_template"])
        subprocess.run([sys.executable, ROOT/"cpu-arm64/stage_aot.py",src,out,"--compiler",compiler,
                        "--entry",f"eboot.bin+{addresses['worker']}", "--entry",f"eboot.bin+{addresses['dtor']}"],
                       check=True,timeout=45)
        for _ in range(3):
            result = subprocess.run(["/usr/bin/arch","-arm64",out/"armgt-game"],capture_output=True,
                                    text=True,check=False,timeout=5)
            assert result.returncode == 1 and "eboot.bin returned 0x2a" in result.stderr, result


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
    check_guarded_initializer(Path(sys.argv[1]).resolve())
    check_threads(Path(sys.argv[1]).resolve())
