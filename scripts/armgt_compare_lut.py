#!/usr/bin/env python3
"""Build a private armGT Compare workload for the 64³ color transform.

    python3 scripts/armgt_compare_lut.py /private/cs-14.bin /private/case --mode 0
    python3 scripts/armgt_compare_lut.py --detile /private/out/lut.bin /private/lut.rgba16f

The command stream and constants are derived inputs. The caller supplies the
code-only compute probe. The generated data.bin contains that code and must
stay private. --detile converts a runner's tiled bytes to logical RGBA16F.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct


# R256 compute probe. Constrain the synthetic resource layout to this shader.
_CODE_SIZE = 2469 * 4
SHADER_SHA256 = "977fca0d6ab63915d53f1c8c55358795c26f6dda7ec7add27355d0692350c0ed"
# workgroup, PGM_RSRC1/2, group count, indirect, submission source
_DISPATCH = (4, 4, 4, 0x2C00C4, 0x1398, 16, 16, 16, 0, "GFX")
_PAGE = 16 * 1024
_SIDE = 64
SIZE = _SIDE**3 * 8


def _dispatch(shader: Path, manifest: Path | None) -> tuple:
    if manifest is None:
        manifest = shader.with_name("manifest.tsv")
        if not manifest.exists():
            return _DISPATCH
    # Probe indices reflect first-seen order and can change between runs.
    match = re.fullmatch(r"cs-([1-9][0-9]*)\.bin", shader.name)
    if not match:
        raise ValueError("use the original cs-N.bin name with a probe manifest")
    with manifest.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("oversized compute probe manifest")
    rows = [line.split("\t") for line in raw.decode("ascii").splitlines()]
    selected = [row for row in rows if row[0] == match[1]]
    if len(selected) != 1 or len(selected[0]) != 11:
        raise ValueError("expected exactly one matching dispatch in manifest")
    row = selected[0]
    dispatch = (*map(int, row[1:10]), row[10])
    if dispatch != _DISPATCH:
        raise ValueError("unsupported color transform dispatch")
    return dispatch


def _program(shader: Path) -> bytes:
    with shader.open("rb") as stream:
        code = stream.read(_CODE_SIZE + 1)
    digest = hashlib.sha256(code).digest()
    if len(code) != _CODE_SIZE or digest.hex() != SHADER_SHA256:
        raise ValueError("expected the verified 64³ color transform code-only probe")
    # ReadMetalGuestShader expects an OrbShdr record. Compute probes omit it.
    # Preserve the code, restore its declared gap, and use an independent key.
    token, count = struct.unpack_from("<II", code)
    offset = (count + 1) * 8
    if token != 0xBEEB03FF or not len(code) <= offset <= _PAGE - 28:
        raise ValueError("invalid shader metadata offset")
    record = struct.pack("<8sI4x8s4x", b"OrbShdr", len(code) << 8, digest[:8])
    return code.ljust(offset, b"\0") + record


def _constants(mode: float) -> bytes:
    if not math.isfinite(mode) or abs(mode) > 3.4028234663852886e38:
        raise ValueError("mode must be a finite float32")
    # Unit scale, identity 3x4 color transform, and a selectable tone curve.
    data = [1.0] * 32
    data[9], data[10] = mode, 0.0
    data += [float(r == c) for r in range(3) for c in range(4)]
    result = bytearray(struct.pack("<44f", *data))
    struct.pack_into("<3I", result, 4 * 4, _SIDE, _SIDE, _SIDE)
    return bytes(result)


def _commands(shader: int, table: int, output: int, dispatch: tuple) -> bytes:
    # T#0 is a Thick1D volume. The store writes physical A, B, G, R.
    # V#8 is a zero-stride 176-byte constant block.
    last = _SIDE - 1
    user = (
        output >> 8, (12 << 20) | (7 << 26), last | (last << 14),
        (10 << 28) | (19 << 20) | 0x977, last | (last << 13), 0, 0, 0,
        table & 0xFFFFFFFF, table >> 32, 44 * 4, 0x24FAC,
    )
    words = (
        0xC0027602, 0x20C, shader >> 8, shader >> 40,  # PGM_LO/HI
        0xC0027602, 0x212, *dispatch[3:5],           # PGM_RSRC1/2
        0xC0037602, 0x204, 0, 0, 0,                  # START_X/Y/Z
        0xC0037602, 0x207, *dispatch[:3],            # NUM_THREAD_X/Y/Z
        0xC00C7602, 0x240, *user,                    # USER_DATA_0..11
        0xC0031502, *dispatch[5:8], 1,               # DISPATCH_DIRECT
    )
    return struct.pack(f"<{len(words)}I", *words)


def _save(path: Path, data: bytes) -> None:
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
        out.write(data)


def _build(shader: Path, destination: Path, mode: float, manifest: Path | None) -> None:
    program = _program(shader)
    dispatch = _dispatch(shader, manifest)
    constants = _constants(mode)
    # Allocate independent synthetic pages. No addresses from the capture.
    code, table, output = (page * _PAGE for page in range(1, 4))
    commands = _commands(code, table, output, dispatch)
    workload = {
        "version": 1, "name": "color-lut-64", "origin": "derived", "complete": True,
        "issues": [],
        "regions": [{"address": code, "size": _PAGE}, {"address": table, "size": _PAGE},
                    {"address": output, "size": SIZE}],
        "steps": [
            {"op": "write", "address": code, "offset": 0, "size": len(program)},
            {"op": "write", "address": table, "offset": len(program), "size": len(constants)},
            {"op": "gfx", "category": "color-lut", "offset": len(program) + len(constants),
             "size": len(commands)},
            {"op": "sync"},
        ],
        "outputs": [{"name": "lut", "kind": "compute", "address": output,
                     "size": SIZE, "format": "bytes"}],
    }
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("workload destination must be empty")
    _save(destination / "data.bin", program + constants + commands)
    _save(destination / "workload.json", (json.dumps(workload, indent=2) + "\n").encode())


def build(shader: Path, destination: Path, *, mode: float = 0.0) -> None:
    """Use a matching adjacent manifest.tsv if present, or verified R256 metadata."""
    _build(shader, destination, mode, None)


def detile(packed: bytes) -> bytes:
    """Return tightly packed RGBA half bits, X fastest, with all bit patterns intact."""
    if len(packed) != SIZE:
        raise ValueError("expected one complete 64³ RGBA16F tiled volume")
    # See Thick1DIndex in metal_guest_texture.cpp. For 64 bpp each 8x8x4
    # microtile uses x0 y0 z0 x1 y1 z1 x2 y2 in increasing bit order.
    result = bytearray(SIZE)
    pixel = struct.Struct("<4H")
    xoffset = [(x // 8) * 256 + (x & 1) + ((x & 2) << 2) + ((x & 4) << 4)
               for x in range(_SIDE)]
    dest = 0
    for z in range(_SIDE):
        plane = (z // 4) * 16384 + ((z & 1) << 2) + ((z & 2) << 4)
        for y in range(_SIDE):
            row = plane + (y // 8) * 2048 + ((y & 1) << 1) + ((y & 2) << 3) + ((y & 4) << 5)
            for x in xoffset:
                a, b, g, r = pixel.unpack_from(packed, (row + x) * 8)
                pixel.pack_into(result, dest, r, g, b, a)
                dest += 8
    return bytes(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--manifest", type=Path, help="compute probe manifest.tsv")
    parser.add_argument("--mode", type=float, help="synthetic tone curve selector, default 0")
    parser.add_argument("--detile", action="store_true", help="convert raw tiled output to linear RGBA16F")
    args = parser.parse_args()
    try:
        if args.detile:
            if args.manifest is not None or args.mode is not None:
                parser.error("--detile only takes source and destination")
            with args.source.open("rb") as stream:
                _save(args.destination, detile(stream.read(SIZE + 1)))
        else:
            _build(args.source, args.destination, 0.0 if args.mode is None else args.mode, args.manifest)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
