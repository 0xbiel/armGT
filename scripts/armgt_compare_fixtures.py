"""Small synthetic PM4 workloads and independent CPU oracles for armGT Compare.

The GFX7 programs and register recipes come from the hand-authored examples in
tests/test_arm64_direct_raster.mm and tests/test_arm64_gcn_metal_raster.mm.
No game, compiler, host ABI or previously rendered image is needed to build them.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path


_BASE = 0x7201000000
_VS, _LITERAL, _BUFFER_PS, _TEXTURE_PS, _CS = (_BASE + n * 256 for n in range(5))
_INDEX = _BASE + 0x500
_COLOR = _BASE + 0x1000
_BUFFER = _BASE + 0x2000
_IMAGE = _BASE + 0x4000
_SNAPSHOTS = _BASE + 0x8000
_DEPTH = _BASE + 0x10000
_DEPTH_SIZE = 256 * 128 * 4
_DEPTH_COLOR = _DEPTH + 2 * _DEPTH_SIZE
_QUARTER, _HALF, _ONE = 0x3E800000, 0x3F000000, 0x3F800000
_DEPTH_CASES = ("depth", "depth-clip", "depth-visibility")


def fixtures() -> list[str]:
    return ["triangle", "buffer", "texture", "compute", *_DEPTH_CASES, "mini-frame", "unsupported"]


def _words(*words: int) -> bytes:
    return struct.pack(f"<{len(words)}I", *words)


def _shader(*words: int) -> bytes:
    code = _words(*words)
    return code + b"OrbShdr\x01" + _words(len(code) << 8) + bytes(16)


# Vertex ID 0,1,2 generates the right triangle (-.75,-.75), (.75,-.75),
# (-.75,.25), at z=.25 and w=1. Register v5 needs two VGPR blocks.
_VERTEX = _shader(
    0xBEEB03FF, 0, 0x7E0602FF, 0x3F400000, 0x7E0802FF, _QUARTER,
    0x7E0A02FF, 0xBF400000, 0x7D840081, 0x00020705, 0x7D840082,
    0x00040905, 0x7E0A02F2, 0xF80008CF, 0x05040201, 0xBF810000,
)
# Literal and buffer shaders share the same (red, 0, .75, 1) export.
_EXPORT = (0x7E020280, 0x7E0402FF, 0x3F400000, 0x7E0602F2, 0xF800180F, 0x03020100, 0xBF810000)
_FRAGMENTS = {
    _LITERAL: _shader(0xBEEB03FF, 0, 0x7E0002FF, _QUARTER, *_EXPORT),
    _BUFFER_PS: _shader(0xBEEB03FF, 0, 0xE0300000, 0x80000000, 0xBF8C0000, *_EXPORT),
    # Sample (0,0) from T#0 and S#2. Export all four channels.
    _TEXTURE_PS: _shader(0xBEEB03FF, 0, 0x7E000280, 0x7E020280, 0xF0800F00,
                         0x00400400, 0xBF8C0000, 0xF800180F, 0x07060504, 0xBF810000),
}
# Linear lane index = (group ID << 5) + local ID. Predicate on s5 before
# storing s4 through a descriptor with 99 valid dwords.
_FILL = _shader(0x8F078506, 0x4A000007, 0x7DA80005, 0x7E060204,
                0xE0102000, 0x80000300, 0xBF810000)


def _packet(opcode: int, *body: int) -> bytes:
    return _words(0xC0000000 | ((len(body) - 1) << 16) | opcode, *body)


def _raster(shader: int, *, strip: bool = False, depth: bool = False, clipper: int | None = None) -> bytes:
    """Set up an indexed draw to a linear BGRA8 attachment."""
    user = ()
    if shader == _BUFFER_PS:
        user = (_BUFFER & 0xFFFFFFFF, _BUFFER >> 32, 4, 0)
    elif shader == _TEXTURE_PS:
        user = (_IMAGE >> 8, 10 << 20, 63 | 63 << 14, 0x90800FAC,
                0, 0, 0, 0, 0x3092, 0xFFF000, 0, 0)
    target, width, height = (_DEPTH_COLOR, 256, 128) if depth else (_COLOR, 32, 32)
    # CB_COLOR0_PITCH and SLICE are encoded in units of 8 pixels and 8x8 tiles.
    pitch = width // 8 - 1
    tiles = width * height // 64 - 1
    return (
        _packet(0x7600, 0x48, _VS >> 8, 0, 1, 0)
        + _packet(0x7600, 0x08, shader >> 8, 0, 0x41 if shader == _TEXTURE_PS else 0,
                  2 * len(user), *user)
        + _packet(0x7900, 0x242, 5 if strip else 4)
        + _packet(0x6900, 0x1C5, 9)
        + _packet(0x6900, 0x08E, 15, 15)
        + (b"" if depth else _packet(0x6900, 0x200, 0))
        + _packet(0x6900, 0x202, 0xCC0010)
        + (b"" if clipper is None else _packet(0x6900, 0x204, clipper))
        + _packet(0x6900, 0x1E0, 0)
        + _packet(0x6900, 0x318, target >> 8, pitch, tiles, 0, 0x828, 8)
        + _packet(0x2600, _INDEX & 0xFFFFFFFF, _INDEX >> 32)
    )


_DRAW = _packet(0x3500, 3, 0, 3, 0)
_RESET_DEPTH = (_packet(0x6900, 0x10, 0, 0, 0, 0, 0, 0, 0, 0)
                + _packet(0x6900, 0x000, 0) + _packet(0x6900, 0x200, 0))


def _depth_clear(clear: int, clipper: int | None) -> bytes:
    # A live color target and fragment stage exercise both raster compilers.
    # Select PA_CL_CLIP_CNTL independently of the default full-target viewport.
    db = _DEPTH >> 8
    return (
        _raster(_LITERAL, depth=True, clipper=clipper)
        + _packet(0x6900, 0x10, 0xA0000003, 0, db, 0, db, 0, 31 | 15 << 11, 511)
        + _packet(0x6900, 0x00B, clear)
        + _packet(0x6900, 0x000, 0x61)
        + _packet(0x6900, 0x200, 0x76)
        + _DRAW
    )


def _covered(width: int, height: int):
    # At full viewport the legs start at (width/8, height/8). Test the
    # pixel center, excluding centers on the bottom-right edge.
    dx, dy = 3 * width // 4, height // 2
    for y in range(dy):
        for x in range(dx):
            if (2 * x + 1) * dy + (2 * y + 1) * dx < 2 * dx * dy:
                yield x + width // 8, y + height // 8


def _triangle(red: int, width: int = 32, height: int = 32) -> bytes:
    raw = bytearray(_words(0xFF000000) * (width * height))
    for x, y in _covered(width, height):
        struct.pack_into("<I", raw, 4 * (y * width + x), 0xFF0000BF | (red << 16))
    return bytes(raw)


def _depth_triangle(zero_to_w: bool) -> bytes:
    # One 256x128 Depth2DThin64 macrotile, layer zero, 32 bits per sample.
    # Each 8x8 microtile has four 64-byte splits, each with a rotated bank.
    # See Depth2DThin64Offset in metal_guest_texture.cpp.
    raw = bytearray(_words(_HALF) * (256 * 128))
    z = 0.25 if zero_to_w else (0.25 + 1.0) / 2
    for x, y in _covered(256, 128):
        morton = (x & 1) | ((y & 1) << 1) | ((x & 2) << 1) | ((y & 2) << 2)
        split = ((x & 4) >> 2) | ((y & 4) >> 1)
        pipe = ((x >> 3) ^ (y >> 3) ^ ((x >> 4) & 1)) & 7
        bank = (x >> 6) ^ ((y >> 6) << 2) ^ (((y >> 5) & 1) << 3) ^ ((9 * split) & 15)
        index = morton | (((y >> 3) & 3) << 4) | (pipe << 6) | (bank << 9) | (split << 13)
        struct.pack_into("<f", raw, 4 * index, z)
    return bytes(raw)


class _Workload:
    def __init__(self) -> None:
        self.data = bytearray()
        self.steps = []
        self.outputs = []
        self.expected = {}

    def submit(self, op: str, data: bytes, **fields) -> None:
        self.steps.append(dict(op=op, offset=len(self.data), size=len(data), **fields))
        self.data.extend(data)

    def write(self, address: int, data: bytes) -> None:
        self.submit("write", data, address=address)

    def sync(self) -> None:
        self.steps.append({"op": "sync"})

    def observe(self, name: str, address: int, kind: str, value: bytes, **layout) -> None:
        self.outputs.append(dict(name=name, address=address, kind=kind, size=len(value), **layout))
        self.expected[name] = value

    def snapshot(self, source: int, dest: int, size: int) -> None:
        # A separate DMA preserves each pass before the target gets reused.
        dma = _packet(0x5000, 0, source & 0xFFFFFFFF, source >> 32, dest & 0xFFFFFFFF, dest >> 32, size)
        self.submit("gfx", dma, category="readback")
        self.sync()

    def draw(self, name: str, shader: int, red: int, *, strip: bool = False) -> None:
        self.submit("gfx", _raster(shader, strip=strip) + _DRAW, category=name)
        dest = _SNAPSHOTS + len(self.outputs) * 4096
        self.snapshot(_COLOR, dest, 4096)
        self.observe(name, dest, "color", _triangle(red), format="bgra8", width=32, height=32)

    def dispatch(self, fill: int, count: int, *, ace: bool = False) -> None:
        commands = (
            _packet(0x7602, 0x20C, _CS >> 8, 0)
            + _packet(0x7602, 0x212, 0xC1, 0x8C)
            + _packet(0x7602, 0x207, 32, 1, 1)
            + _packet(0x7602, 0x240, _BUFFER & 0xFFFFFFFF, (_BUFFER >> 32) | (4 << 16),
                      99, 0x24004, fill, count)
            + _packet(0x1502, 4, 1, 1, 1)
        )
        if ace:
            self.submit("asc", commands, queue=1, category="ace-fill")
        else:
            self.submit("gfx", commands, category="gfx-fill")
        self.sync()

    def depth(self, name: str = "depth", *, clipper: int | None = None) -> None:
        clear = _QUARTER if clipper is None else _HALF
        draw = b"" if clipper is None else _packet(0x6900, 0x000, 0x60) + _DRAW
        commands = _depth_clear(clear, clipper) + draw + _RESET_DEPTH
        self.submit("gfx", commands, category="depth-clear" if clipper is None else name)
        dest = _DEPTH + (3 if clipper else 1) * _DEPTH_SIZE
        self.snapshot(_DEPTH, dest, _DEPTH_SIZE)
        raw = _words(clear) * (256 * 128) if clipper is None else _depth_triangle(bool(clipper))
        self.observe(name, dest, "depth", raw, format="bytes")

    def visibility(self) -> None:
        # Clear through a scratch attachment. Rebind the color target so
        # only fragments passing the subsequent depth test can light it.
        # GreaterEqual passes for converted z=.625 and fails for raw z=.25.
        target = _DEPTH + _DEPTH_SIZE
        dest = _DEPTH_COLOR + _DEPTH_SIZE
        self.write(target, _words(0xFF000000) * (256 * 128))
        commands = (
            _depth_clear(_HALF, 0)
            + _packet(0x6900, 0x318, target >> 8)
            + _packet(0x6900, 0x000, 0x60)
            + _packet(0x6900, 0x200, 0x66)
            + _DRAW + _RESET_DEPTH
        )
        self.submit("gfx", commands, category="depth-visibility")
        self.snapshot(target, dest, _DEPTH_SIZE)
        self.observe("visible", dest, "color", _triangle(64, 256, 128),
                     format="bgra8", width=256, height=128)


def _make(name: str) -> _Workload:
    if name not in fixtures():
        raise ValueError(f"Unknown synthetic fixture {name!r}")
    frame = _Workload()
    mini = name == "mini-frame"
    if name != "compute":
        frame.write(_VS, _VERTEX)
        frame.write(_INDEX, struct.pack("<4H", 0, 1, 2, 0))
    if name != "compute" and name not in _DEPTH_CASES:
        frame.write(_COLOR, _words(0xFF000000) * (32 * 32))
    if name in ("triangle", "unsupported"):
        # A three-index strip is equivalent to the list on the reference path.
        # Direct currently rejects indexed strips with this shader export.
        frame.write(_LITERAL, _FRAGMENTS[_LITERAL])
        frame.draw("color", _LITERAL, 64, strip=name == "unsupported")
    if mini or name == "buffer":
        frame.write(_BUFFER_PS, _FRAGMENTS[_BUFFER_PS])
    if mini or name == "compute":
        frame.write(_CS, _FILL)
        frame.write(_BUFFER, _words(0x33333333) * 128)
        frame.dispatch(_QUARTER, 108)
        if mini:
            frame.draw("after-gfx", _BUFFER_PS, 64)
        frame.dispatch(_HALF, 47, ace=True)
        if mini:
            frame.draw("after-ace", _BUFFER_PS, 128)
        result = _words(_HALF) * 47 + _words(_QUARTER) * 52 + _words(0x33333333) * 29
        if mini:
            # CPU overwrite at the same address, without changing the descriptor.
            frame.write(_BUFFER, _words(_ONE))
            frame.draw("after-cpu", _BUFFER_PS, 255)
            result = _words(_ONE) + result[4:]
        frame.observe("lanes", _BUFFER, "compute", result, format="r32u", width=128, height=1)
    if name == "buffer":
        frame.write(_BUFFER, _words(_QUARTER))
        frame.draw("before", _BUFFER_PS, 64)
        frame.write(_BUFFER, _words(_HALF))
        frame.draw("after", _BUFFER_PS, 128)
    if mini or name == "texture":
        frame.write(_TEXTURE_PS, _FRAGMENTS[_TEXTURE_PS])
        frame.write(_IMAGE, _words(0xFFBF0040) * (64 * 64))
        frame.draw("sample", _TEXTURE_PS, 64)
        frame.write(_IMAGE, _words(0xFFBF0080))
        frame.draw("resample", _TEXTURE_PS, 128)
    if mini or name in _DEPTH_CASES:
        frame.write(_LITERAL, _FRAGMENTS[_LITERAL])
        if name == "depth-clip":
            frame.depth("minus-w-to-w", clipper=0)
            frame.depth("zero-to-w", clipper=1 << 19)
        elif name == "depth-visibility":
            frame.visibility()
        else:
            frame.depth()
    return frame


def expected(name: str) -> dict[str, bytes]:
    """Return exact bytes per named output, including untouched guard values."""
    return _make(name).expected


def build(name: str, destination: Path) -> None:
    """Write a synthetic Compare v1 bundle without replacing an existing workload."""
    frame = _make(name)
    # Cover all DMA snapshots and the unobserved color attachment of the depth pass.
    size = 0xC000
    if name in _DEPTH_CASES or name == "mini-frame":
        extra = 2 if name in ("depth-clip", "depth-visibility") else 1
        size = _DEPTH_COLOR - _BASE + _DEPTH_SIZE * extra
    manifest = dict(version=1, name=name, origin="synthetic", complete=True, issues=[],
                    regions=[dict(address=_BASE, size=size)], steps=frame.steps, outputs=frame.outputs)
    destination.mkdir(parents=True, mode=0o700, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError(f"Fixture destination must be empty: {destination}")
    with (destination / "data.bin").open("xb") as data:
        data.write(frame.data)
    with (destination / "workload.json").open("x", encoding="utf-8") as out:
        json.dump(manifest, out, indent=2)
        out.write("\n")
