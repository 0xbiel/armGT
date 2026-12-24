#!/usr/bin/env python3
"""Compile one optional game module, so an existing stage can load it while the game runs.

Usage: prx_module.py ELF_DIR NAME.prx OUT_DYLIB [--compiler PATH]

A stage holds the executable and sce_module/*.prx. GT7 also ships logiWheel.prx, Logitech's own
steering wheel driver, and loads it with sceKernelLoadStartModule. This builds that module from the
player's own files into one library: its code, its relocated data and the tables that
aot_prx_module.hpp needs to connect it to the running stage.
"""

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if (HERE / "lib").is_dir():  # inside the launcher
    sys.path.insert(1, str(HERE / "lib"))

from elf_image import Image  # noqa: E402
from jit_one import default_compiler  # noqa: E402
from stage_aot import LIBC_FUNCTIONS, import_row, startup_targets  # noqa: E402

FIRST_IMPORT = 0x710000000000  # The stage's own imports start at 0x700000000000.
VERSION = 1  # aot_prx_module.hpp accepts only this layout.


def exports_of(image, exports):
    for name, flags, _, section, value, _ in image.symbols:
        if section and flags >> 4 in (1, 2) and "#" in image.string(name):
            exports.setdefault(image.identity(name), image.base + value)


def data_symbol(index):
    return f"armgt_prx_data_{index}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("elf_dir", type=Path)
    parser.add_argument("name")
    parser.add_argument("out_dylib", type=Path)
    parser.add_argument("--compiler", type=Path)
    args = parser.parse_args()
    compiler = args.compiler or default_compiler()
    out = args.out_dylib.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    # The same order and addresses as stage_aot.stage(). One more gigabyte holds the stack guard.
    sources = [args.elf_dir / "eboot.bin", *sorted((args.elf_dir / "sce_module").glob("*.prx"))]
    base = 0x10000000000 + ((len(sources) + 1) << 30)
    guard = 0x10000000000 + (len(sources) << 30)
    exports = {("f7uOxY9mM1U", ("libkernel", 1), "libkernel"): guard}
    for index, path in enumerate(sources):
        if index:  # The driver only uses libc and system libraries.
            exports_of(Image(path, 0x10000000000 + (index << 30), index + 1), exports)
    image = Image(args.elf_dir / args.name, base, len(sources) + 2)
    if image.tls and image.tls.size:
        raise SystemExit(f"{args.name} has thread-local data, which a late module can't add")
    own = {}
    exports_of(image, own)
    missing = {}
    image.relocate({**exports, **own}, missing, FIRST_IMPORT)

    roots = {image.path.name: {pc - base for pc in (*image.function_starts, *own.values())}}
    code = [(base + s.start, base + s.start + s.size) for s in image.segments if s.flags & 1]
    roots[image.path.name] = {r for r in roots[image.path.name] if any(a <= base + r < b for a, b in code)}
    if image.init is not None:
        roots[image.path.name].add(image.init - base)
    host = {pc: key for key, pc in exports.items() if key[1:] == (("libc", 1), "libc") and key[0] in LIBC_FUNCTIONS}
    vectors = startup_targets([image], roots, host, 1 << 24, (), exports.get(("3GPpjQdAMTw", ("libc", 1), "libc")))
    entries = sorted(r for r in roots[image.path.name] if base + r not in vectors)

    clang = subprocess.check_output(["xcrun", "--find", "clang++"], text=True).strip()
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    flags = [clang, "-std=c++20", "-O2", "-ffp-contract=off", "-fno-math-errno", "-arch", "arm64", "-fPIC",
             "-isysroot", sdk, "-I", str(HERE)]
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)

        def lift(index):
            obj = work / f"cfg-{index}.o"
            subprocess.run(["/usr/bin/arch", "-arm64", str(compiler), str(image.path), str(obj), "--cfg", hex(base),
                            "--no-chain-exits", *map(hex, entries[index:index + 256])], check=True)
            return obj

        lowered = [code for _, code in sorted(vectors.items())]

        def vector(index):
            source, obj = work / f"vectors-{index}.cpp", work / f"vectors-{index}.o"
            source.write_text('#include "aot_state.hpp"\n#include "aot_x87.hpp"\n#include <cstdlib>\n#include <cstring>\n'
                              + "".join(lowered[index:index + 512]))
            subprocess.run([*flags, "-c", str(source), "-o", str(obj)], check=True)
            return obj

        with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) // 2)) as pool:
            objects = [*pool.map(lift, range(0, len(entries), 256)), *pool.map(vector, range(0, len(lowered), 512))]
        symbols = sorted({line for obj in objects
                          for line in subprocess.check_output(["/usr/bin/nm", "-gjU", obj], text=True).splitlines()
                          if line.startswith("_armgt_guest_")})
        targets = [int(s.removeprefix("_armgt_guest_"), 16) for s in symbols]

        assembly = [".section __DATA_CONST,__const\n.p2align 3\n.globl _armgt_prx_targets\n_armgt_prx_targets:\n"]
        assembly += [f".quad {pc:#x}, _armgt_guest_{pc:x}\n" for pc in targets]
        rows = []
        for index, segment in enumerate(image.segments):
            (work / f"data-{index}.bin").write_bytes(segment.data)
            assembly.append(f'.section __DATA_CONST,__const\n.p2align 4\n.globl _{data_symbol(index)}\n_{data_symbol(index)}:\n'
                            f'.incbin "{work / f"data-{index}.bin"}"\n')
            protection = (1 if segment.flags & 4 else 0) | (2 if segment.flags & 2 else 0)
            rows.append(f"{{{base + segment.start},{segment.size},{protection},{data_symbol(index)}}}")
        (work / "tables.s").write_text("".join(assembly))
        declarations = "".join(f'extern "C" const char {data_symbol(i)}[];\n' for i in range(len(rows)))
        table = ('#include "aot_prx_module.hpp"\nusing armgt::aot::SyncOp;\nextern "C" const Target armgt_prx_targets[];\n' + declarations
                 + "static const PrxSegment segments[] = {" + ",\n".join(rows) + "};\n"
                 + "static const Import imports[] = {" + ",\n".join(import_row(k, a) for k, a in missing.items()) + "};\n"
                 + "static const PrxExport exported[] = {"
                 + ",\n".join(f"{{{json.dumps(key[0])},{pc}}}" for key, pc in own.items()) + "};\n"
                 + 'extern "C" __attribute__((visibility("default"))) const PrxModule armgt_prx_module = {'
                 + f"{VERSION}, {json.dumps(args.name)}, {base}, {base + max(s.start + s.size for s in image.segments)}, "
                 + f"{image.init or 0}, armgt_prx_targets, {len(targets)}, segments, {len(rows)}, "
                 + f"imports, {len(missing)}, exported, {len(own)}}};\n")
        (work / "tables.cpp").write_text(table)
        library = work / "module.dylib"
        subprocess.run([*flags, "-dynamiclib", str(work / "tables.cpp"), "-x", "assembler", str(work / "tables.s"),
                        "-x", "none", *map(str, objects), "-o", str(library)], check=True)
        os.replace(library, out)
    print(f"Built {out.name}: {len(targets)} entry points, {len(missing)} imports")
    if os.environ.get("ARMGT_PRX_LIST"):
        for key in missing:
            print(key)


if __name__ == "__main__":
    main()
