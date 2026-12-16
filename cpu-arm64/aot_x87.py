"""Native lowerings for x87 instructions (Rellume does not lift them).

Forms are decoded from the escape opcode and ModRM byte instead of Capstone's operand
names, which swap FSUB/FSUBR and FDIV/FDIVR for the DC and DE register encodings.
Runtime helpers live in aot_x87.hpp.
"""

from capstone.x86_const import X86_OP_MEM

from aot_vectors import memory_address

_PREFIXES = {0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3}

_OPS = {0: "X87_ADD", 1: "X87_MUL", 4: "X87_SUB", 5: "X87_SUB", 6: "X87_DIV", 7: "X87_DIV"}

_MEMORY_OPERAND = {
    0xD8: "x87_load_float(a)",
    0xDC: "x87_load_double(a)",
    0xDA: "x87_load_int<int32_t>(a)",
    0xDE: "x87_load_int<int16_t>(a)",
}

_CONSTANTS = {
    0xE8: "0x8000000000000000ull, 0x3fff",  # FLD1
    0xE9: "0xD49A784BCD1B8AFEull, 0x4000",  # FLDL2T
    0xEA: "0xB8AA3B295C17F0BCull, 0x3fff",  # FLDL2E
    0xEB: "0xC90FDAA22168C235ull, 0x4000",  # FLDPI
    0xEC: "0x9A209A84FBCFF799ull, 0x3ffd",  # FLDLG2
    0xED: "0xB17217F7D1CF79ACull, 0x3ffe",  # FLDLN2
    0xEE: "0, 0",                           # FLDZ
}

_FLAGS = "auto* f = reinterpret_cast<const uint8_t*>(&s->flags);"
# Rellume flag bytes: ZF, SF, PF (odd parity of the byte means PF=0), CF, OF, AF.
_CONDITIONS = {
    0: "f[3]",
    1: "f[0]",
    2: "(f[3] || f[0])",
    3: "!__builtin_parity(f[2])",
}

POP = "x87_pop(s);"

# One-operand and two-operand D9 forms evaluated through double precision.
_UNARY = {
    0xF0: "std::expm1(x * 0.69314718055994530942)",
    0xFA: "std::sqrt(x)",
    0xFE: "std::sin(x)",
    0xFF: "std::cos(x)",
}


def is_x87(insn):
    return insn.mnemonic in ("wait", "fwait") or _escape(insn) is not None


def _escape(insn):
    data = bytes(insn.bytes)
    i = 0
    while i < len(data) and (data[i] in _PREFIXES or 0x40 <= data[i] <= 0x4F):
        i += 1
    if i + 1 >= len(data) or not 0xD8 <= data[i] <= 0xDF:
        return None
    return data[i], data[i + 1]


def lower_x87(insn):
    """Return C++ statements for an x87 instruction, or None when it is not handled."""
    if insn.mnemonic in ("wait", "fwait"):
        return []
    decoded = _escape(insn)
    if not decoded:
        return None
    escape, modrm = decoded
    reg = (modrm >> 3) & 7
    if modrm >= 0xC0:
        return _register_form(escape, reg, modrm & 7, modrm)
    operand = next((op for op in insn.operands if op.type == X86_OP_MEM), None)
    address = memory_address(insn, operand) if operand is not None else None
    if not address:
        return None
    body = _memory_form(escape, reg)
    return None if body is None else [f"Address a = {address};"] + body


def _arith(reg, other, dst, flip, pop):
    if reg in (2, 3):
        lines = [f"x87_compare_status(s, x87_st(s, 0), {other});"]
        return lines + [POP] * (reg == 3) + [POP] * pop
    reverse = bool(reg & 1) if reg >= 4 else False
    reverse ^= flip and reg >= 4
    return [f"x87_binary(s, {_OPS[reg]}, {dst}, {other}, {str(reverse).lower()}, {str(pop).lower()});"]


def _memory_form(escape, reg):
    if escape in _MEMORY_OPERAND:
        return _arith(reg, _MEMORY_OPERAND[escape], 0, False, False)
    rounding = "x87_rounding(s)"
    table = {
        0xD9: {
            0: ["x87_push(s, x87_load_float(a));"],
            2: ["x87_store_float(a, x87_st(s, 0), x87_rounding(s));"],
            3: ["x87_store_float(a, x87_st(s, 0), x87_rounding(s));", POP],
            4: ["x87_load_environment(s, a);"],
            5: ["std::memcpy(&s->x87.control, reinterpret_cast<const void*>(a), 2);",
                "s->x87.control = x87_canonical_control(s->x87.control);"],
            6: ["x87_store_environment(s, a);"],
            7: ["std::memcpy(reinterpret_cast<void*>(a), &s->x87.control, 2);"],
        },
        0xDB: {
            0: ["x87_push(s, x87_load_int<int32_t>(a));"],
            1: ["x87_store_int<int32_t>(a, x87_st(s, 0), 3);", POP],
            2: [f"x87_store_int<int32_t>(a, x87_st(s, 0), {rounding});"],
            3: [f"x87_store_int<int32_t>(a, x87_st(s, 0), {rounding});", POP],
            5: ["x87_push(s, x87_load80(a));"],
            7: ["x87_store80(a, x87_st(s, 0));", POP],
        },
        0xDD: {
            0: ["x87_push(s, x87_load_double(a));"],
            1: ["x87_store_int<int64_t>(a, x87_st(s, 0), 3);", POP],
            2: ["x87_store_double(a, x87_st(s, 0), x87_rounding(s));"],
            3: ["x87_store_double(a, x87_st(s, 0), x87_rounding(s));", POP],
            4: ["x87_restore(s, a);"],
            6: ["x87_save(s, a);"],
            7: ["uint16_t status = x87_status_word(s);",
                "std::memcpy(reinterpret_cast<void*>(a), &status, 2);"],
        },
        0xDF: {
            0: ["x87_push(s, x87_load_int<int16_t>(a));"],
            1: ["x87_store_int<int16_t>(a, x87_st(s, 0), 3);", POP],
            2: [f"x87_store_int<int16_t>(a, x87_st(s, 0), {rounding});"],
            3: [f"x87_store_int<int16_t>(a, x87_st(s, 0), {rounding});", POP],
            5: ["x87_push(s, x87_load_int<int64_t>(a));"],
            7: [f"x87_store_int<int64_t>(a, x87_st(s, 0), {rounding});", POP],
        },
    }
    return table.get(escape, {}).get(reg)


def _register_form(escape, reg, i, modrm):
    st_i = f"x87_st(s, {i})"
    if escape == 0xD8:
        return _arith(reg, st_i, 0, False, False)
    if escape in (0xDC, 0xDE):
        if escape == 0xDE and reg == 3:
            return [f"x87_compare_status(s, x87_st(s, 0), x87_st(s, 1));", POP, POP] if i == 1 else None
        if reg in (2, 3):
            return None if escape == 0xDE else _arith(reg, st_i, 0, False, False)
        return _arith(reg, "x87_st(s, 0)", i, True, escape == 0xDE)
    if escape == 0xD9:
        return _d9_register(reg, i, modrm, st_i)
    if escape in (0xDA, 0xDB) and reg <= 3:
        condition = _CONDITIONS[reg]
        if escape == 0xDB:
            condition = f"!{condition}"
        return [_FLAGS, f"if ({condition}) x87_st(s, 0) = {st_i};"]
    if escape == 0xDA:
        if modrm == 0xE9:  # FUCOMPP
            return ["x87_compare_status(s, x87_st(s, 0), x87_st(s, 1));", POP, POP]
        return None
    if escape == 0xDB:
        if modrm == 0xE2:  # FNCLEX
            return ["s->x87.status &= 0x7f00;"]
        if modrm == 0xE3:
            return ["x87_init(s);"]
        if modrm in (0xE0, 0xE1, 0xE4):  # FNENI, FNDISI, FNSETPM: no effect
            return []
        if reg in (5, 6):  # FUCOMI, FCOMI
            return [f"x87_compare_flags(s, x87_st(s, 0), {st_i});"]
        return None
    if escape == 0xDD:
        if reg == 0:
            return [f"s->x87.valid &= ~(1u << ((s->x87.top + {i}) & 7));"]
        if reg == 1:
            return _exchange(st_i)
        if reg in (2, 3):
            return [f"{st_i} = x87_st(s, 0);"] + [POP] * (reg == 3)
        if reg in (4, 5):
            return [f"x87_compare_status(s, x87_st(s, 0), {st_i});"] + [POP] * (reg == 5)
        return None
    if escape == 0xDF:
        if modrm == 0xE0:  # FNSTSW AX
            return ["s->gpr[0] = (s->gpr[0] & ~0xffffull) | x87_status_word(s);"]
        if reg in (5, 6):  # FUCOMIP, FCOMIP
            return [f"x87_compare_flags(s, x87_st(s, 0), {st_i});", POP]
        if reg == 0:  # FFREEP
            return [f"s->x87.valid &= ~(1u << ((s->x87.top + {i}) & 7));", POP]
        if reg == 1:
            return _exchange(st_i)
        if reg in (2, 3):
            return [f"{st_i} = x87_st(s, 0);", POP]
        return None
    return None


def _exchange(st_i):
    return [f"X87Register t = x87_st(s, 0);", f"x87_st(s, 0) = {st_i};", f"{st_i} = t;"]


def _d9_register(reg, i, modrm, st_i):
    if reg == 0:
        return [f"X87Register v = {st_i};", "x87_push(s, v);"]
    if reg == 1:
        return _exchange(st_i)
    if reg == 3:  # FSTP1 alias
        return [f"{st_i} = x87_st(s, 0);", POP]
    if modrm == 0xD0:  # FNOP
        return []
    if modrm == 0xE0:
        return ["x87_st(s, 0).sign_exponent ^= 0x8000;"]
    if modrm == 0xE1:
        return ["x87_st(s, 0).sign_exponent &= 0x7fff;"]
    if modrm == 0xE4:  # FTST
        return ["x87_compare_status(s, x87_st(s, 0), X87Register{});"]
    if modrm == 0xE5:
        return ["x87_examine(s);"]
    if modrm in _CONSTANTS:
        return [f"x87_push(s, X87Register{{{_CONSTANTS[modrm]}, {{}}}});"]
    head = ["X87Register a = x87_st(s, 0), b = x87_st(s, 1);",
            "double x = x87_to_double(a), y = x87_to_double(b);", "(void)y;"]
    head = ["X87Rounding rounding(s);"] + head
    # FSIN, FCOS, FPTAN, FSINCOS leave the stack unchanged and set C2 when |x| >= 2^63.
    def trig(body):
        return head + ["if (x87_exponent(a) >= 16383 + 63 && !x87_nan(a)) {",
                       "x87_condition(s, (s->x87.status >> 14) & 1, true, false, (s->x87.status >> 8) & 1);",
                       "} else {", *body, "}"]
    if modrm in _UNARY:
        body = [f"x87_st(s, 0) = x87_result({_UNARY[modrm]}, a, a);",
                "x87_condition(s, (s->x87.status >> 14) & 1, false, false, (s->x87.status >> 8) & 1);"]
        return trig(body) if modrm in (0xFE, 0xFF) else head + body
    if modrm == 0xF1:  # FYL2X
        return head + ["x87_st(s, 1) = x87_apply(X87_MUL, b, x87_log2(a), x87_rounding(s));", POP]
    if modrm == 0xF9:  # FYL2XP1
        return head + ["x87_st(s, 1) = x87_apply(X87_MUL, b, x87_result(std::log1p(x) * 1.44269504088896340736, a, a), x87_rounding(s));", POP]
    if modrm == 0xF3:  # FPATAN
        return head + ["x87_st(s, 1) = x87_result(std::atan2(y, x), a, b);", POP]
    if modrm == 0xF2:  # FPTAN
        return trig(["x87_st(s, 0) = x87_result(std::tan(x), a, a);",
                       "x87_push(s, X87Register{0x8000000000000000ull, 0x3fff, {}});",
                       "x87_condition(s, (s->x87.status >> 14) & 1, false, false, (s->x87.status >> 8) & 1);"])
    if modrm == 0xFB:  # FSINCOS
        return trig(["x87_st(s, 0) = x87_result(std::sin(x), a, a);",
                       "x87_push(s, x87_result(std::cos(x), a, a));",
                       "x87_condition(s, (s->x87.status >> 14) & 1, false, false, (s->x87.status >> 8) & 1);"])
    if modrm == 0xF4:
        return ["x87_extract(s);"]
    if modrm == 0xF5:
        return ["x87_remainder(s, true);"]
    if modrm == 0xF8:
        return ["x87_remainder(s, false);"]
    if modrm == 0xF6:
        return ["s->x87.top = (s->x87.top - 1) & 7;"]
    if modrm == 0xF7:
        return ["s->x87.top = (s->x87.top + 1) & 7;"]
    if modrm == 0xFC:
        return ["x87_round_to_integer(s);"]
    if modrm == 0xFD:
        return ["x87_scale(s);"]
    return None
