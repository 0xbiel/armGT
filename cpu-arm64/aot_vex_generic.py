"""Table-driven lowering of AVX1, F16C, BMI1, SSE4.2 CRC32, and PAUSE to portable C++.

Each lowering is a small function over the V256 helpers in aot_vex.hpp. Element loops
favor clarity over speed; tests/vex_difftest.py checks every form against the x86
instruction itself. VEX.128 forms clear bits 255:128 of the destination, and 256-bit
pack, unpack, shuffle, shift, and align forms operate within each 128-bit lane.
"""

from capstone.x86_const import X86_OP_IMM, X86_OP_MEM, X86_OP_REG

from aot_vectors import GPR_WIDTHS, VECTOR_REGS, memory_address

ELEMENT = {"b": ("u8", "i8", 1), "w": ("u16", "i16", 2), "d": ("u32", "i32", 4), "q": ("u64", "i64", 8)}


def _binary_table():
    t = {}
    for s, (u, i, n) in ELEMENT.items():
        t[f"vpadd{s}"] = (u, "a + b")
        t[f"vpsub{s}"] = (u, "a - b")
        t[f"vpcmpgt{s}"] = (i, "a > b ? -1 : 0")
    for s, (u, i, n) in list(ELEMENT.items())[:3]:
        t[f"vpmins{s}"] = (i, "a < b ? a : b")
        t[f"vpmaxs{s}"] = (i, "a > b ? a : b")
        t[f"vpminu{s}"] = (u, "a < b ? a : b")
        t[f"vpmaxu{s}"] = (u, "a > b ? a : b")
        t[f"vpsign{s}"] = (i, f"b < 0 ? int{n * 8}_t(uint{n * 8}_t(0) - uint{n * 8}_t(a)) : b == 0 ? int{n * 8}_t(0) : a")
    for s, (u, i, n) in list(ELEMENT.items())[:2]:
        bits = n * 8
        t[f"vpadds{s}"] = (i, f"vex_saturate<int{bits}_t>(int32_t(a) + int32_t(b))")
        t[f"vpsubs{s}"] = (i, f"vex_saturate<int{bits}_t>(int32_t(a) - int32_t(b))")
        t[f"vpaddus{s}"] = (u, f"vex_saturate<uint{bits}_t>(int32_t(a) + int32_t(b))")
        t[f"vpsubus{s}"] = (u, f"vex_saturate<uint{bits}_t>(int32_t(a) - int32_t(b))")
        t[f"vpavg{s}"] = (u, "(uint32_t(a) + uint32_t(b) + 1) >> 1")
    t["vpmullw"] = ("u16", "uint16_t(uint32_t(a) * uint32_t(b))")
    t["vpmulhw"] = ("i16", "int16_t((int32_t(a) * int32_t(b)) >> 16)")
    t["vpmulhuw"] = ("u16", "uint16_t((uint32_t(a) * uint32_t(b)) >> 16)")
    t["vpandn"] = ("u64", "~a & b")
    t["vandnps"] = ("u64", "~a & b")
    t["vandnpd"] = ("u64", "~a & b")
    return t


BINARY = _binary_table()
# The element-wise equality mask for the selected unsigned width.
for _s, (_u, _i, _n) in ELEMENT.items():
    BINARY[f"vpcmpeq{_s}"] = (_u, f"a == b ? uint{_n * 8}_t(~uint{_n * 8}_t(0)) : uint{_n * 8}_t(0)")

UNARY = {
    "vpabsb": ("i8", "uint8_t", "a < 0 ? uint8_t(0u - uint8_t(a)) : uint8_t(a)"),
    "vpabsw": ("i16", "uint16_t", "a < 0 ? uint16_t(0u - uint16_t(a)) : uint16_t(a)"),
    "vpabsd": ("i32", "uint32_t", "a < 0 ? 0u - uint32_t(a) : uint32_t(a)"),
    "vrcpps": ("f32", "float", "vex_rcp(a)"),
    "vrsqrtps": ("f32", "float", "vex_rsqrt(a)"),
}
PACK = {"vpacksswb": ("i16", "i8", "int8_t"), "vpackuswb": ("i16", "u8", "uint8_t"),
        "vpackssdw": ("i32", "i16", "int16_t"), "vpackusdw": ("i32", "u16", "uint16_t")}
UNPACK = {}
for _s, _bytes in (("bw", 1), ("wd", 2), ("dq", 4), ("qdq", 8)):
    UNPACK[f"vpunpckl{_s}"] = (_bytes, False)
    UNPACK[f"vpunpckh{_s}"] = (_bytes, True)
UNPACK.update({"vunpcklps": (4, False), "vunpckhps": (4, True), "vunpcklpd": (8, False), "vunpckhpd": (8, True)})
SHIFTS = {"vpsllw": ("u16", "<<", False), "vpslld": ("u32", "<<", False), "vpsllq": ("u64", "<<", False),
          "vpsrlw": ("u16", ">>", False), "vpsrld": ("u32", ">>", False), "vpsrlq": ("u64", ">>", False),
          "vpsraw": ("i16", ">>", True), "vpsrad": ("i32", ">>", True)}
WIDEN = {f"vpmov{sign}x{a}{b}": (sa, sb, sign == "s")
         for sign in "zs" for a, sa in (("b", 1), ("w", 2), ("d", 4)) for b, sb in (("w", 2), ("d", 4), ("q", 8))
         if sb > sa}
SCALAR_TYPES = {1: ("u8", "uint8_t"), 2: ("u16", "uint16_t"), 4: ("u32", "uint32_t"), 8: ("u64", "uint64_t")}


def _reg(insn, operand, width=None):
    if operand.type != X86_OP_REG or (width and operand.size != width):
        return None
    return VECTOR_REGS.get(insn.reg_name(operand.reg))


def _gpr(insn, operand):
    if operand.type != X86_OP_REG:
        return None
    return GPR_WIDTHS.get(insn.reg_name(operand.reg))


def _source(insn, operand, name, bytes_):
    """Read a vector register or `bytes_` of memory into V256 `name`."""
    if (r := _reg(insn, operand)) is not None:
        return [f"V256 {name} = vex_reg(s, {r});"]
    if operand.type == X86_OP_MEM and (addr := memory_address(insn, operand)):
        return [f"V256 {name} = vex_load({addr}, {bytes_});"]
    return None


def _dest(insn, operand, width):
    """Write V256 r to a vector register (VEX zeroing) or memory."""
    if (r := _reg(insn, operand)) is not None:
        return [f"vex_set(s, {r}, r, {width});"]
    if operand.type == X86_OP_MEM and (addr := memory_address(insn, operand)):
        return [f"vex_store({addr}, r, {operand.size});"]
    return None


def _loop(width, size, body):
    return f"for (unsigned k = 0; k < {width // size}; ++k) {{ {body} }}"


def _lanes(width, body):
    return f"for (unsigned L = 0; L < {width // 16}; ++L) {{ {body} }}"


def lower_generic(insn):
    op = insn.mnemonic
    ops = insn.operands
    lines = _lower(insn, op, ops)
    if lines is None:
        return None
    lines.append(f"s->pc = {insn.address + insn.size}ull;")
    return (f'extern "C" void armgt_guest_{insn.address:x}(ThreadState* s) {{\n'
            + "\n".join(lines) + "\n}\n")


def _imm(ops):
    return ops[-1].imm & 0xff if ops and ops[-1].type == X86_OP_IMM else None


TRAPS = {"ud2", "int3", "hlt", "int"}
STRING_COMPARES = {f"{v}pcmp{kind}str{out}" for v in ("", "v") for kind in "ie" for out in "im"}


def _string_compare(insn, op, ops):
    imm = ops[2].imm & 0xff
    if _reg(insn, ops[0], 16) is None or ops[1].size != 16:
        return None
    a, b = _source(insn, ops[0], "x", 16), _source(insn, ops[1], "y", 16)
    if not b:
        return None
    words = "true" if imm & 1 else "false"
    if "pcmpi" in op:
        lengths = [f"int la = vex_string_length(x, {words}), lb = vex_string_length(y, {words});"]
    else:
        # Explicit lengths: |EAX| and |EDX| (RAX and RDX with REX.W or VEX.W).
        data = bytes(insn.bytes)
        if data[0] == 0xC4:
            wide = data[2] >> 7
        else:
            rex = next((x for x in data[:data.index(0x0F)] if 0x40 <= x <= 0x4F), 0)
            wide = rex >> 3 & 1
        kind = "int64_t" if wide else "int32_t"
        lengths = [f"{kind} ra = {kind}(s->gpr[0]), rb = {kind}(s->gpr[2]);",
                   "int la = ra < -16 || ra > 16 ? 16 : int(ra < 0 ? -ra : ra);",
                   "int lb = rb < -16 || rb > 16 ? 16 : int(rb < 0 ? -rb : rb);"]
    body = a + b + lengths + [f"uint32_t r2 = vex_string_compare(s, x, y, la, lb, {imm});"]
    n = 8 if imm & 1 else 16
    if op.endswith("i"):
        index = "31 - __builtin_clz(r2)" if imm & 0x40 else "__builtin_ctz(r2)"
        return body + [f"s->gpr[1] = r2 ? uint32_t({index}) : {n}u;"]
    # Mask form writes XMM0 (VEX.128 also clears the upper lane).
    expand = (f"for (int k = 0; k < {n}; ++k) " +
              ("m.u16[k] = (r2 >> k & 1) ? 0xffff : 0;" if imm & 1 else "m.u8[k] = (r2 >> k & 1) ? 0xff : 0;"))
    fill = [expand] if imm & 0x40 else ["m.u32[0] = r2;"]
    if op.startswith("v"):
        store = ["vex_set(s, 0, m, 16);"]
    else:
        store = ["std::memcpy(&s->xmm[0], m.u8, 16);"]
    return body + ["V256 m{};", *fill, *store]


def _lower(insn, op, ops):
    from aot_x87 import is_x87, lower_x87
    if is_x87(insn):
        return lower_x87(insn)
    if op == "pause":
        return [f"armgt::aot::GuestPause({insn.address}ull);"]
    if op == "xgetbv":
        # XCR0 reports x87, SSE, and AVX state, matching the Jaguar CPU.
        return ["if (uint32_t(s->gpr[1]) != 0) armgt_guest_trap(\"xgetbv\", %dull);" % insn.address,
                "s->gpr[0] = 7;", "s->gpr[2] = 0;"]
    if op in TRAPS:
        # Reaching a trap ends the guest; report its address instead of a missing entry.
        return [f'armgt_guest_trap("{op}", {insn.address}ull);']
    if op in ("cvtss2si", "cvtsd2si", "cvttss2si", "cvttsd2si") and len(ops) == 2:
        g = _gpr(insn, ops[0])
        if g is None or ops[0].size not in (4, 8):
            return None
        kind, size = ("f32", 4) if "ss" in op else ("f64", 8)
        a = _source(insn, ops[1], "x", size)
        if not a:
            return None
        bits = ops[0].size * 8
        trunc = "true" if op.startswith("cvtt") else "false"
        return a + [f"s->gpr[{g}] = uint{bits}_t(vex_to_int<int{bits}_t>(x.{kind}[0], {trunc}));"]
    if op in ("extrq", "insertq") and ops[-1].type == X86_OP_IMM and ops[-2].type == X86_OP_IMM:
        return _sse4a(insn, op, ops)
    if op in ("cmpxchg16b", "lock cmpxchg16b") and len(ops) == 1 and ops[0].type == X86_OP_MEM:
        addr = memory_address(insn, ops[0])
        if not addr:
            return None
        # LSE CASP gives the same single-copy atomicity as LOCK CMPXCHG16B. Only ZF changes.
        return [f"auto* target = reinterpret_cast<unsigned __int128*>({addr});",
                "unsigned __int128 expected = (static_cast<unsigned __int128>(s->gpr[2]) << 64) | s->gpr[0];",
                "unsigned __int128 desired = (static_cast<unsigned __int128>(s->gpr[1]) << 64) | s->gpr[3];",
                "bool equal = __atomic_compare_exchange_n(target, &expected, desired, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);",
                "reinterpret_cast<uint8_t*>(&s->flags)[0] = equal;",
                "if (!equal) { s->gpr[0] = uint64_t(expected); s->gpr[2] = uint64_t(expected >> 64); }"]
    if op in ("andn", "blsr", "blsi"):
        return _bmi(insn, op, ops)
    if op in STRING_COMPARES and len(ops) == 3 and ops[2].type == X86_OP_IMM:
        return _string_compare(insn, op, ops)

    if op == "crc32":
        return _crc32(insn, ops)
    vex = insn.bytes[0] in (0xC4, 0xC5)
    if not vex or insn.addr_size != 8:
        return None
    if not ops:
        return None
    width = ops[0].size if ops[0].type == X86_OP_REG else None

    if op in BINARY and len(ops) == 3:
        kind, expr = BINARY[op]
        width = ops[0].size
        if width not in (16, 32) or _reg(insn, ops[0], width) is None or _reg(insn, ops[1], width) is None:
            return None
        if width == 32 and not op.startswith("vandn"):
            return None  # 256-bit integer ops are AVX2.
        a, b = _source(insn, ops[1], "x", width), _source(insn, ops[2], "y", width)
        if not a or not b:
            return None
        size = int(kind[1:]) // 8
        body = f"auto a = x.{kind}[k]; auto b = y.{kind}[k]; r.{kind}[k] = ({expr});"
        return a + b + ["V256 r{};", _loop(width, size, body)] + _dest(insn, ops[0], width)

    if op in UNARY and len(ops) == 2:
        kind, out, expr = UNARY[op]
        width = ops[0].size
        if width not in (16, 32) or _reg(insn, ops[0], width) is None or (width == 32 and op.startswith("vpabs")):
            return None
        a = _source(insn, ops[1], "x", width)
        if not a:
            return None
        size = int(kind[1:]) // 8
        out_kind = {"uint8_t": "u8", "uint16_t": "u16", "uint32_t": "u32", "float": "f32"}[out]
        return a + ["V256 r{};", _loop(width, size, f"auto a = x.{kind}[k]; r.{out_kind}[k] = ({expr});")] + \
            _dest(insn, ops[0], width)

    if op in ("vrcpss", "vrsqrtss") and len(ops) == 3:
        expr = "vex_rcp(y.f32[0])" if op == "vrcpss" else "vex_rsqrt(y.f32[0])"
        a, b = _source(insn, ops[1], "x", 16), _source(insn, ops[2], "y", 4)
        if not a or not b or _reg(insn, ops[0], 16) is None:
            return None
        return a + b + ["V256 r = x;", f"r.f32[0] = {expr};", "std::memset(r.u8 + 16, 0, 16);"] + _dest(insn, ops[0], 16)

    if op in PACK and len(ops) == 3 and ops[0].size == 16:
        src, dst, ctype = PACK[op]
        a, b = _source(insn, ops[1], "x", 16), _source(insn, ops[2], "y", 16)
        if not a or not b:
            return None
        n = 16 // (int(src[1:]) // 8)
        return a + b + ["V256 r{};",
                        f"for (unsigned k = 0; k < {n}; ++k) {{ r.{dst}[k] = vex_saturate<{ctype}>(x.{src}[k]);"
                        f" r.{dst}[k + {n}] = vex_saturate<{ctype}>(y.{src}[k]); }}"] + _dest(insn, ops[0], 16)

    if op in UNPACK and len(ops) == 3:
        size, high = UNPACK[op]
        width = ops[0].size
        if width not in (16, 32) or (width == 32 and op.startswith("vp")):
            return None
        a, b = _source(insn, ops[1], "x", width), _source(insn, ops[2], "y", width)
        if not a or not b:
            return None
        half = 8 // size
        base = half if high else 0
        body = (f"for (unsigned k = 0; k < {half}; ++k) {{"
                f" std::memcpy(r.u8 + L * 16 + (2 * k) * {size}, x.u8 + L * 16 + (k + {base}) * {size}, {size});"
                f" std::memcpy(r.u8 + L * 16 + (2 * k + 1) * {size}, y.u8 + L * 16 + (k + {base}) * {size}, {size}); }}")
        return a + b + ["V256 r{};", _lanes(width, body)] + _dest(insn, ops[0], width)

    if op in ("vpshufd", "vpshuflw", "vpshufhw", "vpermilps", "vpermilpd") and len(ops) == 3 and \
            ops[2].type == X86_OP_IMM:
        width = ops[0].size
        imm = _imm(ops)
        if width not in (16, 32) or (width == 32 and op in ("vpshufd", "vpshuflw", "vpshufhw")):
            return None
        a = _source(insn, ops[1], "x", width)
        if not a:
            return None
        if op in ("vpshufd", "vpermilps"):
            body = "".join(f"r.u32[L * 4 + {i}] = x.u32[L * 4 + {(imm >> (2 * i)) & 3}]; " for i in range(4))
        elif op == "vpshuflw":
            body = "".join(f"r.u16[L * 8 + {i}] = x.u16[L * 8 + {(imm >> (2 * i)) & 3}]; " for i in range(4))
            body += "std::memcpy(r.u8 + L * 16 + 8, x.u8 + L * 16 + 8, 8);"
        elif op == "vpshufhw":
            body = "std::memcpy(r.u8 + L * 16, x.u8 + L * 16, 8);"
            body += "".join(f"r.u16[L * 8 + {4 + i}] = x.u16[L * 8 + {4 + ((imm >> (2 * i)) & 3)}]; " for i in range(4))
        else:
            body = ("for (unsigned j = 0; j < 2; ++j) r.u64[L * 2 + j] = "
                    f"x.u64[L * 2 + (({imm}u >> (L * 2 + j)) & 1)];")
        return a + ["V256 r{};", _lanes(width, body)] + _dest(insn, ops[0], width)

    if op in ("vpermilps", "vpermilpd") and len(ops) == 3:
        width = ops[0].size
        if width not in (16, 32) or _reg(insn, ops[1], width) is None:
            return None
        a, b = _source(insn, ops[1], "x", width), _source(insn, ops[2], "y", width)
        if not a or not b:
            return None
        if op == "vpermilps":
            body = "for (unsigned j = 0; j < 4; ++j) r.u32[L * 4 + j] = x.u32[L * 4 + (y.u32[L * 4 + j] & 3)];"
        else:
            body = "for (unsigned j = 0; j < 2; ++j) r.u64[L * 2 + j] = x.u64[L * 2 + ((y.u64[L * 2 + j] >> 1) & 1)];"
        return a + b + ["V256 r{};", _lanes(width, body)] + _dest(insn, ops[0], width)

    if op in SHIFTS:
        kind, direction, arithmetic = SHIFTS[op]
        if ops[0].size != 16 or len(ops) != 3:
            return None
        bits = int(kind[1:])
        a = _source(insn, ops[1], "x", 16)
        if not a:
            return None
        if ops[2].type == X86_OP_IMM:
            count = [f"uint64_t count = {ops[2].imm & 0xff};"]
        else:
            count_src = _source(insn, ops[2], "c", 16)
            if not count_src:
                return None
            count = count_src + ["uint64_t count = c.u64[0];"]
        if arithmetic:
            body = f"r.{kind}[k] = x.{kind}[k] >> (count > {bits - 1} ? {bits - 1} : count);"
        else:
            body = f"r.{kind}[k] = count > {bits - 1} ? 0 : x.{kind}[k] {direction} count;"
        return a + count + ["V256 r{};", _loop(16, bits // 8, body)] + _dest(insn, ops[0], 16)

    if op in ("vpslldq", "vpsrldq") and len(ops) == 3 and ops[0].size == 16:
        imm = _imm(ops)
        a = _source(insn, ops[1], "x", 16)
        if not a or imm is None:
            return None
        if op == "vpslldq":
            body = f"for (int k = 0; k < 16; ++k) r.u8[k] = k - {imm} >= 0 ? x.u8[k - {imm}] : 0;"
        else:
            body = f"for (int k = 0; k < 16; ++k) r.u8[k] = k + {imm} < 16 ? x.u8[k + {imm}] : 0;"
        return a + ["V256 r{};", body] + _dest(insn, ops[0], 16)

    if op in ("vextractf128",) and len(ops) == 3:
        imm = _imm(ops)
        if _reg(insn, ops[1], 32) is None:
            return None
        a = _source(insn, ops[1], "x", 32)
        return a + ["V256 r{};", f"std::memcpy(r.u8, x.u8 + {16 * (imm & 1)}, 16);"] + _dest(insn, ops[0], 16)

    if op == "vinsertf128" and len(ops) == 4:
        imm = _imm(ops)
        if _reg(insn, ops[0], 32) is None or _reg(insn, ops[1], 32) is None:
            return None
        a, b = _source(insn, ops[1], "x", 32), _source(insn, ops[2], "y", 16)
        if not b:
            return None
        return a + b + ["V256 r = x;", f"std::memcpy(r.u8 + {16 * (imm & 1)}, y.u8, 16);"] + _dest(insn, ops[0], 32)

    if op == "vperm2f128" and len(ops) == 4:
        imm = _imm(ops)
        if _reg(insn, ops[0], 32) is None or _reg(insn, ops[1], 32) is None:
            return None
        a, b = _source(insn, ops[1], "x", 32), _source(insn, ops[2], "y", 32)
        if not b:
            return None
        lines = a + b + ["V256 r{};"]
        for lane in range(2):
            control = (imm >> (4 * lane)) & 0xf
            if control & 8:
                continue
            src = "x" if control & 3 < 2 else "y"
            lines.append(f"std::memcpy(r.u8 + {16 * lane}, {src}.u8 + {16 * (control & 1)}, 16);")
        return lines + _dest(insn, ops[0], 32)

    if op in ("vpextrb", "vpextrw", "vpextrd", "vpextrq", "vextractps") and len(ops) == 3:
        size = {"vpextrb": 1, "vpextrw": 2, "vpextrd": 4, "vpextrq": 8, "vextractps": 4}[op]
        imm = _imm(ops)
        if _reg(insn, ops[1], 16) is None:
            return None
        kind, ctype = SCALAR_TYPES[size]
        index = imm & (16 // size - 1)
        lines = _source(insn, ops[1], "x", 16) + [f"{ctype} value = x.{kind}[{index}];"]
        if (g := _gpr(insn, ops[0])) is not None:
            return lines + [f"s->gpr[{g}] = uint64_t(value);"]
        if ops[0].type == X86_OP_MEM and (addr := memory_address(insn, ops[0])):
            return lines + [f"std::memcpy(reinterpret_cast<void*>({addr}), &value, {size});"]
        return None

    if op in ("vpinsrb", "vpinsrw", "vpinsrd", "vpinsrq") and len(ops) == 4:
        size = {"vpinsrb": 1, "vpinsrw": 2, "vpinsrd": 4, "vpinsrq": 8}[op]
        imm = _imm(ops)
        if _reg(insn, ops[0], 16) is None or _reg(insn, ops[1], 16) is None:
            return None
        kind, ctype = SCALAR_TYPES[size]
        lines = _source(insn, ops[1], "x", 16)
        if (g := _gpr(insn, ops[2])) is not None:
            lines.append(f"{ctype} value = {ctype}(s->gpr[{g}]);")
        elif ops[2].type == X86_OP_MEM and (addr := memory_address(insn, ops[2])):
            lines += [f"{ctype} value;", f"std::memcpy(&value, reinterpret_cast<const void*>({addr}), {size});"]
        else:
            return None
        return lines + ["V256 r = x;", f"r.{kind}[{imm & (16 // size - 1)}] = value;"] + _dest(insn, ops[0], 16)

    if op in ("vroundps", "vroundpd") and len(ops) == 3:
        width = ops[0].size
        imm = _imm(ops)
        kind = "f32" if op == "vroundps" else "f64"
        a = _source(insn, ops[1], "x", width)
        if not a or width not in (16, 32):
            return None
        return a + ["V256 r{};", _loop(width, int(kind[1:]) // 8, f"r.{kind}[k] = vex_round(x.{kind}[k], {imm}u);")] + \
            _dest(insn, ops[0], width)

    if op in ("vroundss", "vroundsd") and len(ops) == 4:
        imm = _imm(ops)
        kind, size = ("f32", 4) if op == "vroundss" else ("f64", 8)
        a, b = _source(insn, ops[1], "x", 16), _source(insn, ops[2], "y", size)
        if not a or not b or _reg(insn, ops[0], 16) is None:
            return None
        return a + b + ["V256 r = x;", f"r.{kind}[0] = vex_round(y.{kind}[0], {imm}u);",
                        "std::memset(r.u8 + 16, 0, 16);"] + _dest(insn, ops[0], 16)

    if op in ("vcvttpd2dq", "vcvtpd2dq", "vcvtpd2ps") and len(ops) == 2:
        src_width = ops[1].size
        if src_width not in (16, 32) or _reg(insn, ops[0], 16) is None:
            return None
        a = _source(insn, ops[1], "x", src_width)
        if not a:
            return None
        n = src_width // 8
        if op == "vcvtpd2ps":
            body = f"for (unsigned k = 0; k < {n}; ++k) r.f32[k] = float(x.f64[k]);"
        else:
            body = (f"for (unsigned k = 0; k < {n}; ++k) r.i32[k] = "
                    f"vex_to_int<int32_t>(x.f64[k], {'true' if op == 'vcvttpd2dq' else 'false'});")
        return a + ["V256 r{};", body] + _dest(insn, ops[0], 16)

    if op in ("vcvtps2pd", "vcvtdq2pd") and len(ops) == 2:
        width = ops[0].size
        if width not in (16, 32) or _reg(insn, ops[0], width) is None:
            return None
        n = width // 8
        a = _source(insn, ops[1], "x", n * 4)
        if not a:
            return None
        src = "f32" if op == "vcvtps2pd" else "i32"
        return a + ["V256 r{};", f"for (unsigned k = 0; k < {n}; ++k) r.f64[k] = double(x.{src}[k]);"] + \
            _dest(insn, ops[0], width)

    if op in ("vcvtps2dq", "vcvttps2dq") and len(ops) == 2:
        width = ops[0].size
        a = _source(insn, ops[1], "x", width)
        if not a or width not in (16, 32):
            return None
        trunc = "true" if op == "vcvttps2dq" else "false"
        return a + ["V256 r{};", _loop(width, 4, f"r.i32[k] = vex_to_int<int32_t>(x.f32[k], {trunc});")] + \
            _dest(insn, ops[0], width)

    if op in ("vcvtss2si", "vcvtsd2si", "vcvttss2si", "vcvttsd2si") and len(ops) == 2:
        g = _gpr(insn, ops[0])
        if g is None or ops[0].size not in (4, 8):
            return None
        kind, size = ("f32", 4) if "ss" in op else ("f64", 8)
        a = _source(insn, ops[1], "x", size)
        if not a:
            return None
        bits = ops[0].size * 8
        trunc = "true" if op.startswith("vcvtt") else "false"
        return a + [f"s->gpr[{g}] = uint{bits}_t(vex_to_int<int{bits}_t>(x.{kind}[0], {trunc}));"]

    if op == "vcvtps2ph" and len(ops) == 3:
        imm = _imm(ops)
        if imm & 3 and not imm & 4:
            return None  # Directed rounding is not lowered.
        src_width = ops[1].size
        if _reg(insn, ops[1], src_width) is None:
            return None
        n = src_width // 4
        lines = _source(insn, ops[1], "x", src_width) + [
            "V256 r{};", f"for (unsigned k = 0; k < {n}; ++k) {{ _Float16 h = _Float16(x.f32[k]);"
            " std::memcpy(&r.u16[k], &h, 2); }"]
        if (dst := _reg(insn, ops[0], 16)) is not None:
            return lines + [f"vex_set(s, {dst}, r, 16);"]
        if ops[0].type == X86_OP_MEM and (addr := memory_address(insn, ops[0])):
            return lines + [f"vex_store({addr}, r, {n * 2});"]
        return None

    if op == "vcvtph2ps" and len(ops) == 2:
        width = ops[0].size
        n = width // 4
        a = _source(insn, ops[1], "x", n * 2)
        if not a or _reg(insn, ops[0], width) is None:
            return None
        return a + ["V256 r{};", f"for (unsigned k = 0; k < {n}; ++k) {{ _Float16 h; std::memcpy(&h, &x.u16[k], 2);"
                                 " r.f32[k] = float(h); }"] + _dest(insn, ops[0], width)

    if op in ("vptest", "vtestps", "vtestpd") and len(ops) == 2:
        width = ops[0].size
        if width not in (16, 32) or _reg(insn, ops[0], width) is None:
            return None
        a, b = _source(insn, ops[0], "x", width), _source(insn, ops[1], "y", width)
        if not b:
            return None
        mask = {"vptest": "~uint64_t(0)", "vtestps": "0x8000000080000000ull", "vtestpd": "0x8000000000000000ull"}[op]
        return a + b + ["bool zf = true, cf = true;",
                        f"for (unsigned k = 0; k < {width // 8}; ++k) {{ uint64_t m = {mask};"
                        " if (x.u64[k] & y.u64[k] & m) zf = false; if (~x.u64[k] & y.u64[k] & m) cf = false; }",
                        "vex_flags(s, zf, false, cf, false);"]

    if op in WIDEN and len(ops) == 2:
        src_size, dst_size, signed = WIDEN[op]
        width = ops[0].size
        if width != 16 or _reg(insn, ops[0], 16) is None:
            return None
        n = width // dst_size
        a = _source(insn, ops[1], "x", n * src_size)
        if not a:
            return None
        src_kind = ("i" if signed else "u") + str(src_size * 8)
        dst_kind = ("i" if signed else "u") + str(dst_size * 8)
        return a + ["V256 r{};", f"for (unsigned k = 0; k < {n}; ++k) r.{dst_kind}[k] = x.{src_kind}[k];"] + \
            _dest(insn, ops[0], 16)

    if op in ("vmovlpd", "vmovlps", "vmovhpd", "vmovhps") and len(ops) == 3:
        if _reg(insn, ops[0], 16) is None or _reg(insn, ops[1], 16) is None or ops[2].type != X86_OP_MEM:
            return None
        addr = memory_address(insn, ops[2])
        if not addr:
            return None
        offset = 8 if op.startswith("vmovh") else 0
        return _source(insn, ops[1], "x", 16) + ["V256 r = x;", "std::memset(r.u8 + 16, 0, 16);",
                                                 f"std::memcpy(r.u8 + {offset}, reinterpret_cast<const void*>({addr}), 8);"] + \
            _dest(insn, ops[0], 16)

    if op in ("vmovlpd", "vmovhpd", "vmovhps") and len(ops) == 2 and ops[0].type == X86_OP_MEM:
        offset = 8 if op.startswith("vmovh") else 0
        addr = memory_address(insn, ops[0])
        if not addr or _reg(insn, ops[1], 16) is None:
            return None
        return _source(insn, ops[1], "x", 16) + [f"std::memcpy(reinterpret_cast<void*>({addr}), x.u8 + {offset}, 8);"]

    if op == "vmovhlps" and len(ops) == 3:
        if _reg(insn, ops[2], 16) is None:
            return None
        return _source(insn, ops[1], "x", 16) + _source(insn, ops[2], "y", 16) + [
            "V256 r{};", "std::memcpy(r.u8, y.u8 + 8, 8);", "std::memcpy(r.u8 + 8, x.u8 + 8, 8);"] + _dest(insn, ops[0], 16)

    if op in ("vmaskmovps", "vmaskmovpd") and len(ops) == 3:
        size, kind = (4, "u32") if op == "vmaskmovps" else (8, "u64")
        if ops[2].type == X86_OP_MEM:  # Load: only selected elements touch memory.
            width = ops[0].size
            addr = memory_address(insn, ops[2])
            if not addr or _reg(insn, ops[1], width) is None:
                return None
            return _source(insn, ops[1], "m", width) + [
                "V256 r{};", f"Address base = {addr};",
                f"for (unsigned k = 0; k < {width // size}; ++k) if (m.{kind}[k] >> {size * 8 - 1})"
                f" std::memcpy(&r.{kind}[k], reinterpret_cast<const void*>(base + k * {size}), {size});"] + \
                _dest(insn, ops[0], width)
        if ops[0].type == X86_OP_MEM:  # Store: unselected elements are left untouched.
            width = ops[2].size
            addr = memory_address(insn, ops[0])
            if not addr or _reg(insn, ops[1], width) is None or _reg(insn, ops[2], width) is None:
                return None
            return _source(insn, ops[1], "m", width) + _source(insn, ops[2], "x", width) + [
                f"Address base = {addr};",
                f"for (unsigned k = 0; k < {width // size}; ++k) if (m.{kind}[k] >> {size * 8 - 1})"
                f" std::memcpy(reinterpret_cast<void*>(base + k * {size}), &x.{kind}[k], {size});"]
        return None

    if op in ("vmovntdq", "vmovntps", "vmovntpd") and len(ops) == 2 and ops[0].type == X86_OP_MEM:
        width = ops[1].size
        return _source(insn, ops[1], "r", width) + _dest(insn, ops[0], width)

    if op in ("vlddqu", "vmovntdqa") and len(ops) == 2:
        width = ops[0].size
        a = _source(insn, ops[1], "r", width)
        return a + _dest(insn, ops[0], width) if a else None

    if op == "vblendpd" and len(ops) == 4:
        width = ops[0].size
        imm = _imm(ops)
        a, b = _source(insn, ops[1], "x", width), _source(insn, ops[2], "y", width)
        if not a or not b or _reg(insn, ops[0], width) is None:
            return None
        return a + b + ["V256 r{};", _loop(width, 8, f"r.u64[k] = (({imm}u >> k) & 1) ? y.u64[k] : x.u64[k];")] + \
            _dest(insn, ops[0], width)

    if op == "vpblendvb" and len(ops) == 4 and ops[0].size == 16:
        a, b, m = (_source(insn, ops[1], "x", 16), _source(insn, ops[2], "y", 16), _source(insn, ops[3], "m", 16))
        if not a or not b or not m:
            return None
        return a + b + m + ["V256 r{};", "for (unsigned k = 0; k < 16; ++k) r.u8[k] = (m.u8[k] & 0x80) ? y.u8[k] : x.u8[k];"] + \
            _dest(insn, ops[0], 16)

    if op == "vpalignr" and len(ops) == 4 and ops[0].size == 16:
        imm = _imm(ops)
        a, b = _source(insn, ops[1], "x", 16), _source(insn, ops[2], "y", 16)
        if not a or not b:
            return None
        return a + b + ["uint8_t cat[32]; std::memcpy(cat, y.u8, 16); std::memcpy(cat + 16, x.u8, 16);",
                        "V256 r{};", f"for (unsigned k = 0; k < 16; ++k) r.u8[k] = k + {imm} < 32 ? cat[k + {imm}] : 0;"] + \
            _dest(insn, ops[0], 16)

    if op in ("vaddsubps", "vaddsubpd") and len(ops) == 3:
        width = ops[0].size
        kind = "f32" if op.endswith("ps") else "f64"
        a, b = _source(insn, ops[1], "x", width), _source(insn, ops[2], "y", width)
        if not a or not b:
            return None
        return a + b + ["V256 r{};", _loop(width, int(kind[1:]) // 8,
                                           f"r.{kind}[k] = (k & 1) ? x.{kind}[k] + y.{kind}[k] : x.{kind}[k] - y.{kind}[k];")] + \
            _dest(insn, ops[0], width)

    if op in ("vhsubps", "vhsubpd", "vphsubd", "vphsubw", "vphaddw", "vphsubsw", "vphaddsw") and len(ops) == 3:
        width = ops[0].size
        kind = {"vhsubps": "f32", "vhsubpd": "f64", "vphsubd": "i32", "vphsubw": "i16",
                "vphaddw": "i16", "vphsubsw": "i16", "vphaddsw": "i16"}[op]
        if op.startswith("vp") and width != 16:
            return None
        a, b = _source(insn, ops[1], "x", width), _source(insn, ops[2], "y", width)
        if not a or not b:
            return None
        bits = int(kind[1:])
        n = 16 // (bits // 8)
        sign = "+" if "add" in op else "-"
        def pair(v, i):
            first, second = f"{v}.{kind}[L * {n} + {2 * i}]", f"{v}.{kind}[L * {n} + {2 * i + 1}]"
            if op in ("vphsubsw", "vphaddsw"):
                return f"vex_saturate<int16_t>(int32_t({first}) {sign} int32_t({second}))"
            if kind.startswith("i"):
                return f"int{bits}_t(uint{bits}_t(uint{bits}_t({first}) {sign} uint{bits}_t({second})))"
            return f"{first} {sign} {second}"
        body = " ".join([f"r.{kind}[L * {n} + {i}] = {pair('x', i)};" for i in range(n // 2)] +
                        [f"r.{kind}[L * {n} + {n // 2 + i}] = {pair('y', i)};" for i in range(n // 2)])
        return a + b + ["V256 r{};", _lanes(width, body)] + _dest(insn, ops[0], width)

    if op in ("vpmuludq", "vpmuldq") and len(ops) == 3 and ops[0].size == 16:
        a, b = _source(insn, ops[1], "x", 16), _source(insn, ops[2], "y", 16)
        if not a or not b:
            return None
        expr = ("uint64_t(x.u32[2 * k]) * uint64_t(y.u32[2 * k])" if op == "vpmuludq"
                else "uint64_t(int64_t(x.i32[2 * k]) * int64_t(y.i32[2 * k]))")
        return a + b + ["V256 r{};", f"for (unsigned k = 0; k < 2; ++k) r.u64[k] = {expr};"] + _dest(insn, ops[0], 16)

    if op == "vpmaddwd" and len(ops) == 3 and ops[0].size == 16:
        a, b = _source(insn, ops[1], "x", 16), _source(insn, ops[2], "y", 16)
        if not a or not b:
            return None
        return a + b + ["V256 r{};", "for (unsigned k = 0; k < 4; ++k) r.u32[k] = uint32_t(int32_t(x.i16[2 * k]) * y.i16[2 * k])"
                                     " + uint32_t(int32_t(x.i16[2 * k + 1]) * y.i16[2 * k + 1]);"] + _dest(insn, ops[0], 16)

    if op == "vpmaddubsw" and len(ops) == 3 and ops[0].size == 16:
        a, b = _source(insn, ops[1], "x", 16), _source(insn, ops[2], "y", 16)
        if not a or not b:
            return None
        return a + b + ["V256 r{};", "for (unsigned k = 0; k < 8; ++k) r.i16[k] = vex_saturate<int16_t>("
                                     "int32_t(x.u8[2 * k]) * y.i8[2 * k] + int32_t(x.u8[2 * k + 1]) * y.i8[2 * k + 1]);"] + \
            _dest(insn, ops[0], 16)

    if op == "vpsadbw" and len(ops) == 3 and ops[0].size == 16:
        a, b = _source(insn, ops[1], "x", 16), _source(insn, ops[2], "y", 16)
        if not a or not b:
            return None
        return a + b + ["V256 r{};", "for (unsigned k = 0; k < 2; ++k) { uint64_t sum = 0;"
                                     " for (unsigned j = 0; j < 8; ++j) { int d = int(x.u8[k * 8 + j]) - int(y.u8[k * 8 + j]);"
                                     " sum += d < 0 ? -d : d; } r.u64[k] = sum; }"] + _dest(insn, ops[0], 16)

    if op == "vpmovmskb" and len(ops) == 2 and ops[1].size == 16:
        g = _gpr(insn, ops[0])
        if g is None or _reg(insn, ops[1], 16) is None:
            return None
        return _source(insn, ops[1], "x", 16) + [
            "uint64_t mask = 0;", "for (unsigned k = 0; k < 16; ++k) mask |= uint64_t(x.u8[k] >> 7) << k;",
            f"s->gpr[{g}] = mask;"]

    if op == "vphminposuw" and len(ops) == 2:
        a = _source(insn, ops[1], "x", 16)
        if not a or _reg(insn, ops[0], 16) is None:
            return None
        return a + ["V256 r{};", "unsigned index = 0;",
                    "for (unsigned k = 1; k < 8; ++k) if (x.u16[k] < x.u16[index]) index = k;",
                    "r.u16[0] = x.u16[index]; r.u16[1] = uint16_t(index);"] + _dest(insn, ops[0], 16)
    return None


def _bmi(insn, op, ops):
    dst = _gpr(insn, ops[0])
    size = ops[0].size
    if dst is None or size not in (4, 8):
        return None
    ctype = f"uint{size * 8}_t"
    sources = ops[1:]
    values = []
    for index, operand in enumerate(sources):
        if (g := _gpr(insn, operand)) is not None:
            values.append(f"{ctype} v{index} = {ctype}(s->gpr[{g}]);")
        elif operand.type == X86_OP_MEM and (addr := memory_address(insn, operand)):
            values += [f"{ctype} v{index};", f"std::memcpy(&v{index}, reinterpret_cast<const void*>({addr}), {size});"]
        else:
            return None
    sign = f"(result >> {size * 8 - 1}) & 1"
    if op == "andn":
        return values + [f"{ctype} result = ~v0 & v1;", f"s->gpr[{dst}] = result;",
                         f"vex_flags(s, result == 0, {sign}, false, false);"]
    if op == "blsr":
        return values + [f"{ctype} result = v0 & (v0 - 1);", f"s->gpr[{dst}] = result;",
                         f"vex_flags(s, result == 0, {sign}, v0 == 0, false);"]
    return values + [f"{ctype} result = v0 & ({ctype})(0 - v0);", f"s->gpr[{dst}] = result;",
                     f"vex_flags(s, result == 0, {sign}, v0 != 0, false);"]


def _crc32(insn, ops):
    dst = _gpr(insn, ops[0])
    src = ops[1]
    size = src.size
    if dst is None or size not in (1, 2, 4, 8):
        return None
    ctype = f"uint{size * 8}_t"
    if src.type == X86_OP_REG:
        name = insn.reg_name(src.reg)
        if size < 4:
            return None  # Byte and word register sources need sub-register decoding.
        g = GPR_WIDTHS.get(name)
        if g is None:
            return None
        value = [f"{ctype} value = {ctype}(s->gpr[{g}]);"]
    elif src.type == X86_OP_MEM and (addr := memory_address(insn, src)):
        value = [f"{ctype} value;", f"std::memcpy(&value, reinterpret_cast<const void*>({addr}), {size});"]
    else:
        return None
    builtin = {1: "__builtin_arm_crc32cb", 2: "__builtin_arm_crc32ch", 4: "__builtin_arm_crc32cw",
               8: "__builtin_arm_crc32cd"}[size]
    return value + [f"s->gpr[{dst}] = uint32_t({builtin}(uint32_t(s->gpr[{dst}]), value));"]


def _sse4a(insn, op, ops):
    """AMD SSE4a EXTRQ/INSERTQ immediate forms on the low quadword (upper quadword kept)."""
    length = ops[-2].imm & 0x3f
    index = ops[-1].imm & 0x3f
    bits = length or 64
    if bits + index > 64:
        return None  # Architecturally undefined.
    mask = (1 << bits) - 1
    dst = _reg(insn, ops[0], 16)
    if dst is None:
        return None
    if op == "extrq" and len(ops) == 3:
        return [f"uint64_t value; std::memcpy(&value, &s->xmm[{dst}], 8);",
                f"value = (value >> {index}) & {mask:#x}ull;",
                f"std::memcpy(&s->xmm[{dst}], &value, 8);"]
    if op == "insertq" and len(ops) == 4 and (src := _reg(insn, ops[1], 16)) is not None:
        return [f"uint64_t value, field; std::memcpy(&value, &s->xmm[{dst}], 8); std::memcpy(&field, &s->xmm[{src}], 8);",
                f"value = (value & ~({mask:#x}ull << {index})) | ((field & {mask:#x}ull) << {index});",
                f"std::memcpy(&s->xmm[{dst}], &value, 8);"]
    return None
