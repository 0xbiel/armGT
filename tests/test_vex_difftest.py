#!/usr/bin/env python3
"""Differential test of lowered x86 instructions against the x86 instructions themselves.

Usage: test_vex_difftest.py SAMPLES [--cases N]
SAMPLES lists "<module> <offset>" pairs of instructions in the GT7 ELF files (or
"bytes <hex>" for synthetic encodings). Each instruction runs with random register,
flag, and memory state in an x86-64 reference process (Rosetta, test tooling only) and
through its arm64 lowering from cpu-arm64/aot_vectors.py. Every GPR, YMM register,
arithmetic flag, and memory byte must match.
"""
import argparse
import math
import os
import pathlib
import random
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cpu-arm64"))
from capstone import CS_ARCH_X86, CS_MODE_64, Cs  # noqa: E402
from capstone.x86_const import X86_OP_MEM, X86_REG_RIP  # noqa: E402

from aot_vectors import GPRS, lower_vector  # noqa: E402

ELF = pathlib.Path("/Volumes/SSD/gt7/CUSA24769-v1.71/elf")
MEM = 1024
STATE = struct.Struct("<16QQ512s512s")
CASE = struct.Struct("<QQII16s" + "16QQ512s512s" + f"{MEM}s")
RESULT = struct.Struct("<16QQ512s512s" + f"{MEM}s")
FLAG_MASK = 0x8D5  # CF PF AF ZF SF OF
NOT_EXECUTABLE = {"ud2", "int3", "hlt", "int", "extrq", "insertq"}
FLAG_MASKS_EXTRA = {"lock cmpxchg16b": 0x40, "cmpxchg16b": 0x40}
APPROXIMATE = {"vrcpps", "vrsqrtps", "vrcpss", "vrsqrtss"}
# Flags the reference must agree on. PTEST/VTEST clear AF, OF, PF, and SF per the Intel SDM
# (as Jaguar does), but Rosetta leaves them unchanged, so only ZF and CF are compared.
# BMI1 leaves AF and PF undefined.
FLAG_MASKS = {"vptest": 0x41, "vtestps": 0x41, "vtestpd": 0x41,
              "andn": 0x8C1, "blsr": 0x8C1, "blsi": 0x8C1}
# x87: the arm64 lowering rounds arithmetic through double precision, so arithmetic
# results are compared with a tolerance. Exception flags and C1 (round-up) are not
# modelled; FNSTENV instruction and operand pointers are not reproduced.
X87_ARITHMETIC = ("fadd", "fsub", "fmul", "fdiv", "fiadd", "fisub", "fimul", "fidiv", "fsqrt", "fsin",
                  "fcos", "fptan", "fpatan", "fyl2x", "f2xm1", "fprem", "fsincos", "fscale")
X87_STATUS_WITH_C1 = ("fxam", "fprem", "fcom", "fucom", "ftst", "fcomi", "fucomi")
# Transcendentals round their argument to double first (GT7 does not use them at gap sites).
X87_TRANSCENDENTAL = ("fsin", "fcos", "fptan", "fsincos", "fpatan", "f2xm1", "fyl2x", "fyl2xp1")
# Rosetta truncates these constants; Jaguar rounds them to nearest (FLDPI = ...C235).
X87_CONSTANTS = ("fldpi", "fldl2t", "fldl2e", "fldlg2", "fldln2")


def is_x87(insn):
    from aot_x87 import is_x87 as check
    return check(insn)


def random_extended(rng):
    style = rng.randrange(6)
    if style == 0:
        return struct.pack("<d", rng.uniform(-1e6, 1e6))
    if style == 1:  # full 64-bit mantissa within the double exponent range
        return struct.pack("<QH", rng.getrandbits(64) | 1 << 63, (rng.getrandbits(1) << 15) | rng.randrange(16383 - 60, 16383 + 60))
    if style == 2:  # integers and halves, for rounding and integer stores
        return struct.pack("<d", rng.randrange(-2 ** 40, 2 ** 40) / rng.choice((1, 2, 4)))
    specials = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, -2.5, 3.0, 2.0 ** 62, -(2.0 ** 63), 1e300,
                float("inf"), -float("inf"), float("nan"), math.pi]
    return struct.pack("<d", rng.choice(specials))


def x87_image(rng):
    """FXSAVE image with ST(0)..ST(6) valid, ST(7) empty, and a random TOP."""
    fx = bytearray(512)
    top = rng.randrange(8)
    control = 0x037f | ((rng.randrange(4) << 10) if rng.random() < 0.25 else 0)
    valid = 0xff & ~(1 << ((top + 7) & 7))
    struct.pack_into("<HHB", fx, 0, control, top << 11, valid)
    struct.pack_into("<I", fx, 24, 0x1f80)
    for i in range(7):
        raw = random_extended(rng)
        if len(raw) == 8:
            from_double = struct.unpack("<d", raw)[0]
            raw = double_to_extended(from_double)
        fx[32 + 16 * i:32 + 16 * i + 10] = raw
    return bytes(fx)


def double_to_extended(value):
    bits, = struct.unpack("<Q", struct.pack("<d", value))
    sign = (bits >> 63) << 15
    exponent, fraction = bits >> 52 & 0x7ff, bits & (2 ** 52 - 1)
    if exponent == 0x7ff:
        mantissa = (0xC000000000000000 | fraction << 11) if fraction else 1 << 63
        return struct.pack("<QH", mantissa, sign | 0x7fff)
    if exponent == 0:
        return struct.pack("<QH", 0, sign)  # random values never use double denormals here
    return struct.pack("<QH", 1 << 63 | fraction << 11, sign | (exponent - 1023 + 16383))


def extended_value(raw):
    mantissa, se = struct.unpack("<QH", raw)
    exponent = se & 0x7fff
    if exponent == 0x7fff:
        return math.nan if mantissa << 1 & (2 ** 64 - 1) else math.copysign(math.inf, -(se >> 15) or 1)
    try:
        value = math.ldexp(mantissa, (exponent or 1) - 16383 - 63)
    except OverflowError:
        value = math.inf
    return -value if se >> 15 else value


def extended_close(e, a, bits):
    """Same sign and magnitudes within a relative 2^-bits (exact integer arithmetic)."""
    (me, se), (ma, sa) = struct.unpack("<QH", e), struct.unpack("<QH", a)
    if se >> 15 != sa >> 15 or (se & 0x7fff) == 0x7fff or (sa & 0x7fff) == 0x7fff:
        return False
    ee, ea = (se & 0x7fff) or 1, (sa & 0x7fff) or 1
    low = min(ee, ea)
    ve, va = me << (ee - low), ma << (ea - low)
    return abs(ve - va) << bits <= max(ve, va, 1)


def extended_fraction(raw):
    from fractions import Fraction
    mantissa, se = struct.unpack("<QH", raw)
    value = Fraction(mantissa) * Fraction(2) ** (((se & 0x7fff) or 1) - 16383 - 63)
    return -value if se >> 15 else value


def exact_remainder(insn, initial, actual):
    """FPREM/FPREM1 checked against exact rational arithmetic (Rosetta errs for large
    exponent gaps). Returns True when the lowering's ST(0) and quotient bits are exact."""
    raw_x, raw_y = initial[32:42], initial[48:58]
    if any((struct.unpack("<QH", r)[1] & 0x7fff) == 0x7fff for r in (raw_x, raw_y)):
        return False
    x, y = extended_fraction(raw_x), extended_fraction(raw_y)
    if not y or not x:
        return False
    q = x / y
    n = math.trunc(q)
    if insn.mnemonic == "fprem1":
        n = math.floor(q)
        fraction = q - n
        if fraction > 0.5 or (fraction == 0.5 and n % 2):
            n += 1
    status, = struct.unpack_from("<H", actual, 2)
    top = status >> 11 & 7
    got = extended_fraction(actual[32:42])
    bits = abs(n) & 7
    flags = (bits >> 2 & 1) << 8 | (bits & 1) << 9 | (bits >> 1 & 1) << 14
    return got == x - n * y and status & 0x4700 == flags


def precise_logarithm(insn, initial, actual):
    """FYL2X/FYL2XP1 against a 60-digit Decimal evaluation (Rosetta's FYL2XP1 loses
    precision for tiny arguments). True when the lowering is within 2^-50."""
    from decimal import Decimal, getcontext
    getcontext().prec = 60

    def value(raw):
        mantissa, se = struct.unpack("<QH", raw)
        if (se & 0x7fff) == 0x7fff:
            return None
        v = Decimal(mantissa) * Decimal(2) ** (((se & 0x7fff) or 1) - 16383 - 63)
        return -v if se >> 15 else v
    x, y, got = value(initial[32:42]), value(initial[48:58]), value(actual[32:42])
    if None in (x, y, got):
        return False
    argument = x + 1 if insn.mnemonic == "fyl2xp1" else x
    if argument <= 0:
        return False
    true = y * argument.ln() / Decimal(2).ln()
    return abs(got - true) <= abs(true) * Decimal(2) ** -50


def compare_x87(insn, expected, actual, initial):
    problems = []
    ec, es, et = struct.unpack_from("<HHB", expected)
    ac, as_, at = struct.unpack_from("<HHB", actual)
    status_mask = 0x7f00 if insn.mnemonic.startswith(X87_STATUS_WITH_C1) else 0x7d00
    if ec != ac:
        problems.append(f"x87 control expected {ec:#x} got {ac:#x}")
    if (es ^ as_) & status_mask:
        problems.append(f"x87 status expected {es & status_mask:#x} got {as_ & status_mask:#x}")
    if et != at:
        problems.append(f"x87 tags expected {et:#x} got {at:#x}")
    if insn.mnemonic in ("fprem", "fprem1") and (es >> 10 & 1 or exact_remainder(insn, initial, actual)):
        return []  # a partial reduction step in the reference (C2 = 1), or an exact remainder
    top = es >> 11 & 7
    arithmetic = insn.mnemonic.startswith(X87_ARITHMETIC)
    transcendental = insn.mnemonic.startswith(X87_TRANSCENDENTAL)
    argument = abs(extended_value(initial[32:42]))
    if transcendental and not argument <= 2.0 ** 20:
        return []  # large arguments depend on the argument reduction; GT7 does not reach these
    if insn.mnemonic == "f2xm1" and not argument <= 1:
        return []  # undefined outside [-1, 1]
    if insn.mnemonic == "fyl2xp1" and not argument < 1 - math.sqrt(2) / 2:
        return []  # undefined outside |x| < 1 - sqrt(2)/2
    if insn.mnemonic in ("fyl2x", "fyl2xp1") and precise_logarithm(insn, initial, actual):
        return []
    for i in range(8):
        if not et >> ((top + i) & 7) & 1:
            continue
        e, a = expected[32 + 16 * i:42 + 16 * i], actual[32 + 16 * i:42 + 16 * i]
        if e == a:
            continue
        ev, av = extended_value(e), extended_value(a)
        if math.isnan(ev) and math.isnan(av):
            continue
        if insn.mnemonic in X87_CONSTANTS and e[8:] == a[8:] and abs(int.from_bytes(e[:8], "little") - int.from_bytes(a[:8], "little")) == 1:
            continue
        if transcendental and (not math.isfinite(ev) or not math.isfinite(av)
                               or abs(ev - av) <= abs(ev) * 2.0 ** -20 + 2.0 ** -40):
            continue
        if arithmetic and extended_close(e, a, 50):
            continue
        problems.append(f"st({i}) expected {e.hex()} got {a.hex()}")
    return problems


def module_bytes(name, offset):
    path = ELF / name if name == "eboot.bin" else ELF / "sce_module" / name
    data = path.read_bytes()
    phoff, = struct.unpack_from("<Q", data, 0x20)
    size, count = struct.unpack_from("<HH", data, 0x36)
    for i in range(count):
        kind, flags, file_offset, vaddr, _, filesz, _, _ = struct.unpack_from("<IIQQQQQQ", data, phoff + i * size)
        if kind == 1 and flags & 1 and vaddr <= offset < vaddr + filesz:
            return data[file_offset + offset - vaddr:file_offset + offset - vaddr + 15]
    raise ValueError(f"{name}+{offset:#x} is not code")


def random_vector(rng):
    style = rng.randrange(4)
    if style == 0:
        return rng.randbytes(32)
    if style == 1:
        return b"".join(struct.pack("<f", rng.uniform(-1e3, 1e3)) for _ in range(8))
    if style == 2:
        return b"".join(struct.pack("<d", rng.uniform(-1e6, 1e6)) for _ in range(4))
    specials = [0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 65504.0, 1e-8, 3e9, -3e9, 2.0 ** 31, float("inf")]
    return b"".join(struct.pack("<f", rng.choice(specials)) for _ in range(8))


def default_x87():
    fx = bytearray(512)
    struct.pack_into("<HHB", fx, 0, 0x037f, 0, 0)
    struct.pack_into("<I", fx, 24, 0x1f80)
    return bytes(fx)


def plan(insn, rng):
    """Choose code and memory addresses so every memory operand lands mid-window."""
    code = 0x300000000 + rng.randrange(0x1000) * 0x40000
    mem_addr = 0x400000000 + rng.randrange(0x1000) * 0x40000
    fixed = {}
    for op in insn.operands:
        if op.type != X86_OP_MEM:
            continue
        target = mem_addr + MEM // 2
        disp = op.mem.disp
        if op.mem.base == X86_REG_RIP:
            code = target - disp - insn.size
            if abs(target - code) < 0x8000:
                return None
        else:
            index = 0
            if op.mem.index:
                index = rng.randrange(4)
                fixed[GPRS.index(insn.reg_name(op.mem.index))] = index
            if op.mem.base:
                base = GPRS.index(insn.reg_name(op.mem.base))
                fixed[base] = (target - disp - index * op.mem.scale) & (2 ** 64 - 1)
            elif op.mem.index:
                return None
    return code, mem_addr, fixed


def float_equal(a, b, approximate):
    if math.isnan(a) and math.isnan(b):
        return True
    if approximate and math.isfinite(a) and math.isfinite(b):
        return abs(a - b) <= abs(b) * 1.5 * 2 ** -12 + 1e-30
    return struct.pack("<f", a) == struct.pack("<f", b)


def compare(insn, expected, actual, mem_offset, initial):
    eg, ef, ey, ex, em = expected[:16], expected[16], expected[17], expected[18], expected[19]
    ag, af, ay, ax, am = actual[:16], actual[16], actual[17], actual[18], actual[19]
    problems = compare_x87(insn, ex, ax, initial)
    if insn.mnemonic in ("fnstenv", "fstenv"):
        # Instruction and operand pointers (bytes 12..27) are not reproduced, and Rosetta
        # reports every non-empty register as "zero" in the tag word, so compare emptiness.
        def empties(tags):
            word = int.from_bytes(tags, "little")
            return sum(3 << 2 * i for i in range(8) if word >> 2 * i & 3 == 3).to_bytes(2, "little")
        em = em[:mem_offset + 8] + empties(em[mem_offset + 8:mem_offset + 10]) + em[mem_offset + 10:mem_offset + 12] + em[mem_offset + 28:]
        am = am[:mem_offset + 8] + empties(am[mem_offset + 8:mem_offset + 10]) + am[mem_offset + 10:mem_offset + 12] + am[mem_offset + 28:]
    for i in range(16):
        if eg[i] != ag[i]:
            problems.append(f"{GPRS[i]} expected {eg[i]:#x} got {ag[i]:#x}")
    mask = FLAG_MASKS.get(insn.mnemonic, FLAG_MASKS_EXTRA.get(insn.mnemonic, FLAG_MASK))
    if is_x87(insn) and not insn.mnemonic.startswith(("fcomi", "fucomi")):
        mask = 0
    if (ef ^ af) & mask:
        problems.append(f"flags expected {ef & mask:#x} got {af & mask:#x}")
    if em != am:
        at = next(i for i in range(len(em)) if em[i] != am[i])
        lo = max(at - 4, 0)
        problems.append(f"memory differs at +{at - mem_offset}: expected {em[lo:lo + 16].hex()} got {am[lo:lo + 16].hex()}")
    approximate = insn.mnemonic in APPROXIMATE
    for r in range(16):
        e, a = ey[r * 32:(r + 1) * 32], ay[r * 32:(r + 1) * 32]
        if e == a:
            continue
        floats_ok = all(float_equal(x, y, approximate) for x, y in
                        zip(struct.unpack("<8f", a), struct.unpack("<8f", e)))
        doubles_ok = all((math.isnan(x) and math.isnan(y)) or x == y for x, y in
                         zip(struct.unpack("<4d", a), struct.unpack("<4d", e)))
        if not (floats_ok or doubles_ok):
            problems.append(f"ymm{r} expected {e.hex()} got {a.hex()}")
    return problems


def build_x86(work):
    exe = work / "x86_ref"
    src = ROOT / "tests/vex_difftest"
    subprocess.run(["xcrun", "clang", "-arch", "x86_64", "-O1", "-mavx", src / "x86_ref.c", src / "x86_ref.S",
                    "-o", exe], check=True)
    return exe


DRIVER = r'''
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
struct State { uint64_t gpr[16]; uint64_t rflags; uint8_t ymm[16][32]; uint8_t fx[512]; };
struct Case { uint64_t code_addr, mem_addr; uint32_t insn_len, index; uint8_t insn[16]; State state; uint8_t mem[1024]; };
struct Result { State state; uint8_t mem[1024]; };
static void (*const functions[])(ThreadState*) = { FUNCTIONS };
int main(int, char** argv) {
    FILE* in = std::fopen(argv[1], "rb");
    FILE* out = std::fopen(argv[2], "wb");
    Case c;
    while (std::fread(&c, sizeof c, 1, in) == 1) {
        uint64_t page = c.mem_addr & ~uint64_t(0x3fff);
        if (mmap(reinterpret_cast<void*>(page), 0x8000, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0)
            == MAP_FAILED) return 3;
        std::memcpy(reinterpret_cast<void*>(c.mem_addr), c.mem, 1024);
        ThreadState s{};
        s.pc = c.code_addr;
        for (int i = 0; i < 16; ++i) s.gpr[i] = c.state.gpr[i];
        auto* f = reinterpret_cast<uint8_t*>(&s.flags);
        uint64_t rf = c.state.rflags;
        f[0] = rf >> 6 & 1; f[1] = rf >> 7 & 1; f[2] = (rf >> 2 & 1) ? 0 : 1; f[3] = rf & 1;
        f[4] = rf >> 11 & 1; f[5] = rf >> 4 & 1; f[6] = rf >> 10 & 1;
        for (int r = 0; r < 16; ++r) { std::memcpy(&s.xmm[r], c.state.ymm[r], 16); std::memcpy(&s.ymm_high[r], c.state.ymm[r] + 16, 16); }
        uint16_t fsw;
        std::memcpy(&s.x87.control, c.state.fx, 2);
        std::memcpy(&fsw, c.state.fx + 2, 2);
        s.x87.status = fsw & ~0x3800;
        s.x87.top = (fsw >> 11) & 7;
        s.x87.valid = c.state.fx[4];
        for (int i = 0; i < 8; ++i) x87_st(&s, i) = x87_load80(reinterpret_cast<Address>(c.state.fx + 32 + 16 * i));
        functions[c.index](&s);
        Result res{};
        for (int i = 0; i < 16; ++i) res.state.gpr[i] = s.gpr[i];
        bool pf = (__builtin_popcount(f[2]) & 1) == 0;
        res.state.rflags = (rf & ~uint64_t(0xCD5)) | uint64_t(f[0]) << 6 | uint64_t(f[1]) << 7 | uint64_t(pf) << 2 |
                           uint64_t(f[3]) | uint64_t(f[4]) << 11 | uint64_t(f[5]) << 4 | uint64_t(f[6]) << 10;
        for (int r = 0; r < 16; ++r) { std::memcpy(res.state.ymm[r], &s.xmm[r], 16); std::memcpy(res.state.ymm[r] + 16, &s.ymm_high[r], 16); }
        std::memcpy(res.state.fx, c.state.fx, 512);
        uint16_t status = x87_status_word(&s);
        std::memcpy(res.state.fx, &s.x87.control, 2);
        std::memcpy(res.state.fx + 2, &status, 2);
        res.state.fx[4] = s.x87.valid;
        for (int i = 0; i < 8; ++i) x87_store80(reinterpret_cast<Address>(res.state.fx + 32 + 16 * i), x87_st(&s, i));
        std::memcpy(res.mem, reinterpret_cast<void*>(c.mem_addr), 1024);
        munmap(reinterpret_cast<void*>(page), 0x8000);
        std::fwrite(&res, sizeof res, 1, out);
    }
    return 0;
}
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("samples", type=pathlib.Path)
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    decoder = Cs(CS_ARCH_X86, CS_MODE_64)
    decoder.detail = True
    tests = []
    for line in args.samples.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        first, second = line.split()[:2]
        raw = bytes.fromhex(second) if first == "bytes" else module_bytes(first, int(second, 16))
        probe = next(decoder.disasm(raw, 0, 1))
        if probe.mnemonic in NOT_EXECUTABLE:
            print(f"NOT RUN {line}: {probe.mnemonic} (trap, or SSE4a unsupported by the reference)")
            continue
        tests.append((line, raw[:probe.size]))
    with tempfile.TemporaryDirectory() as temp:
        work = pathlib.Path(temp)
        x86 = build_x86(work)
        sources, cases, meta = [], [], []
        for label, raw in tests:
            insn0 = next(decoder.disasm(raw, 0, 1))
            layout = plan(insn0, rng)
            if not layout:
                print(f"SKIP {label}: memory operand too close to code")
                continue
            code, mem_addr, fixed = layout
            insn = next(decoder.disasm(raw, code, 1))
            lowered = lower_vector(insn)
            if lowered:
                # Each sample gets a distinct native symbol even if two share an address.
                lowered = lowered.replace(f"armgt_guest_{insn.address:x}", f"armgt_guest_{insn.address:x}_{len(sources)}")
            if not lowered:
                print(f"UNLOWERED {label}: {insn.mnemonic} {insn.op_str}")
                continue
            index = len(sources)
            sources.append(lowered)
            for _ in range(args.cases):
                gprs = [rng.getrandbits(64) for _ in range(16)]
                gprs[4] = mem_addr + MEM // 2 if 4 not in fixed else gprs[4]
                for reg, value in fixed.items():
                    gprs[reg] = value
                memory = bytearray(rng.randbytes(MEM))
                if insn.mnemonic.endswith("cmpxchg16b") and rng.random() < 0.5:
                    # Exercise the successful exchange as well as the reload path.
                    gprs[0], gprs[2] = struct.unpack_from("<QQ", memory, MEM // 2)
                rflags = 0x202 | (rng.getrandbits(12) & FLAG_MASK)
                ymm = b"".join(random_vector(rng) for _ in range(16))
                if is_x87(insn):
                    # Typed values for x87 memory operands; random bytes elsewhere.
                    raw_value = random_extended(rng)
                    if len(raw_value) == 8:
                        raw_value = double_to_extended(struct.unpack("<d", raw_value)[0])
                    width = next((op.size for op in insn.operands if op.type == X86_OP_MEM), 0)
                    sample = {10: raw_value,
                              8: struct.pack("<d", extended_value(raw_value)) if rng.random() < 0.7 else rng.randbytes(8),
                              4: struct.pack("<f", max(-3e38, min(3e38, extended_value(raw_value))))
                              if rng.random() < 0.7 and not math.isnan(extended_value(raw_value)) else rng.randbytes(4),
                              2: rng.randbytes(2)}.get(width)
                    if sample:
                        memory[MEM // 2:MEM // 2 + len(sample)] = sample
                if "pcmp" in insn.mnemonic and "str" in insn.mnemonic:
                    # Strings over a small alphabet, with terminators and short explicit lengths.
                    def text(size):
                        return bytes(rng.choice(b"\0abc\x80\xff") if rng.random() < 0.9 else rng.randrange(256)
                                     for _ in range(size))
                    ymm = b"".join(text(32) for _ in range(16))
                    memory[MEM // 2:MEM // 2 + 16] = text(16)
                    for reg in (0, 2):  # explicit lengths, unless the register addresses memory
                        if reg not in fixed:
                            gprs[reg] = rng.choice((rng.randrange(-20, 21), rng.getrandbits(64))) & (2 ** 64 - 1)
                state = (*gprs, rflags, ymm, x87_image(rng) if is_x87(insn) else default_x87())
                cases.append(CASE.pack(code, mem_addr, len(raw), index, raw.ljust(16, b"\0"), *state, bytes(memory)))
                meta.append((label, insn, state[-1]))
        names = ", ".join(src.split("void ", 1)[1].split("(", 1)[0] for src in sources)
        driver = work / "driver.cpp"
        driver.write_text('#include "aot_state.hpp"\n#include "aot_x87.hpp"\n#include <cstdlib>\n#include <cstring>\n'
                          + "".join(sources) + DRIVER.replace("FUNCTIONS", names))
        arm = work / "driver"
        subprocess.run(["xcrun", "clang++", "-std=c++20", "-O1", "-ffp-contract=off", "-fno-math-errno", "-arch", "arm64",
                        "-I", ROOT / "cpu-arm64", driver, "-o", arm], check=True)
        case_file = work / "cases.bin"
        case_file.write_bytes(b"".join(cases))
        subprocess.run(["arch", "-x86_64", x86, case_file, work / "x86.bin"], check=True)
        subprocess.run(["arch", "-arm64", arm, case_file, work / "arm.bin"], check=True)
        expected = (work / "x86.bin").read_bytes()
        actual = (work / "arm.bin").read_bytes()
        failures = {}
        for i, (label, insn, initial) in enumerate(meta):
            e = RESULT.unpack_from(expected, i * RESULT.size)
            a = RESULT.unpack_from(actual, i * RESULT.size)
            problems = compare(insn, e, a, MEM // 2, initial)
            if problems:
                if label not in failures and os.environ.get("DIFFTEST_DUMP"):
                    print(f"{label}: initial x87 st0 {initial[32:42].hex()} st1 {initial[48:58].hex()} "
                          f"control {initial[:2].hex()}")
                failures.setdefault(label, (insn, problems))
        for label, (insn, problems) in failures.items():
            print(f"FAIL {label}: {insn.mnemonic} {insn.op_str}: {'; '.join(problems[:3])}")
        print(f"{len(sources) - len(failures)} of {len(sources)} instruction forms match over "
              f"{args.cases} random cases each")
        return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
