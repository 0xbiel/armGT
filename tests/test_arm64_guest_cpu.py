"""Compile guest instructions from an ELF and execute the resulting Mach-O on Apple Silicon."""

import struct
import subprocess
import sys
import tempfile
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from launch_gt7_armgt import native_direct_memory

# lock inc dword [rdi]; dec ecx; jne entry
increment = bytes.fromhex("f0ff07ffc975f9")
# mov esi,[rax]; cmp rdx,rsi; jne entry
poll = bytes.fromhex("8b304839f275f9")
with tempfile.TemporaryDirectory(prefix="armgt-cpu-") as directory:
    work = Path(directory)
    image = work / "test.elf"
    offset = 0x1000
    vaddr = 0x4000
    header = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + bytes(9),
        2,
        62,
        1,
        vaddr,
        64,
        0,
        0,
        64,
        56,
        1,
        0,
        0,
        0,
    )
    # Store a byte at [rdi+1], then load the adjacent byte from [rdi+2].
    byte_copy = bytes.fromhex("c647016a 0fb64702 eb00")
    code = increment + poll + bytes.fromhex("c70778563412 8b4704 eb00") + byte_copy
    segment = struct.pack(
        "<IIQQQQQQ", 1, 5, offset, vaddr, 0, len(code), len(code), offset
    )
    image.write_bytes((header + segment).ljust(offset, b"\0") + code)
    output = work / "blocks.o"
    subprocess.run([sys.argv[1], image, output, "0x4000", "0x4007", "0x400e", "0x4019"], check=True)
    subprocess.run(["/usr/bin/lipo", "-verify_arch", "arm64", output], check=True)
    exe = work / "cpu-test"
    source = Path(__file__).with_suffix(".mm")
    subprocess.run(
        [
            "xcrun",
            "clang++",
            "-O2",
            "-arch",
            "arm64",
            "-std=c++20",
            "-fobjc-arc",
            "-I", str(source.parents[1] / "protocol/include"),
            source,
            source.parents[1] / "cpu-arm64/native_direct_memory.cpp",
            output,
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-o",
            exe,
        ],
        check=True,
    )
    helper = work / "metal-peer"
    subprocess.run(["xcrun", "clang++", "-arch", "arm64", "-std=c++20", "-fobjc-arc",
                    "-I", str(source.parents[1] / "protocol/include"),
                    source.with_name("native_cpu_shared_metal.mm"), "-framework", "Metal",
                    "-framework", "Foundation", "-o", helper], check=True)
    subprocess.run([exe, helper], check=True, timeout=15)
    with native_direct_memory() as fd:
        subprocess.run(["/usr/bin/arch", "-arm64", exe, helper], check=True, timeout=15,
                       pass_fds=(fd,), env={**os.environ, "ARMGT_NATIVE_DIRECT_FD": str(fd)})
    for address in ("0x3fff", hex(vaddr + len(code))):
        result = subprocess.run(
            [sys.argv[1], image, output, address], check=False, capture_output=True
        )
        if result.returncode == 0 or b"outside executable" not in result.stderr:
            raise RuntimeError(
                f"invalid code address {address} was accepted or misdiagnosed"
            )
