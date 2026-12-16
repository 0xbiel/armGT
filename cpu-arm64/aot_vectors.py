"""Lower startup VEX instructions to native vector code."""

from capstone.x86_const import X86_OP_IMM, X86_OP_MEM, X86_OP_REG

GPRS = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", *(f"r{i}" for i in range(8, 16)))
VECTOR_REGS = {f"{prefix}{i}": i for i in range(16) for prefix in ("xmm", "ymm")}
MOVES = {"vmovups", "vmovupd", "vmovdqu", "vmovaps", "vmovapd", "vmovdqa"}
LOGICAL = {"vxorps":"^","vxorpd":"^","vpxor":"^","vandps":"&","vandpd":"&","vpand":"&",
           "vorps":"|","vorpd":"|","vpor":"|"}
LANE_OPS = {"vphaddd", "vpaddd", "vpsubd", "vpmulld", "vpcmpeqb", "vpshufb", "vcvtdq2ps",
            "vmovddup", "vmovsldup", "vmovshdup", "vhaddps", "vhaddpd", "vcvttps2dq",
            "vblendvps", "vblendvpd"}
IMMEDIATE_LANE_OPS = {"vpsrld", "vpblendw", "vblendps", "vdpps"}
GPR_WIDTHS = {alias: i for i, name in enumerate(GPRS)
              for alias in (name, "e" + name[1:] if i < 8 else name+"d")}

BROADCAST = {"vbroadcastss":4,"vbroadcastsd":8,"vbroadcastf128":16}
FP_ARITHMETIC = {
    "v" + op + suffix: (op, kind, suffix.startswith("s"))
    for op in ("add", "sub", "mul", "div", "min", "max", "sqrt")
    for suffix, kind in (("ps", "32"), ("pd", "64"), ("ss", "32"), ("sd", "64"))
}
INT_TO_FP = {"vcvtsi2ss": ("float", "f32"), "vcvtsi2sd": ("double", "f64")}
WIDEN_DWORDS = {"vpmovzxbd": (1, "u"), "vpmovzxwd": (2, "u"),
                "vpmovsxbd": (1, "s"), "vpmovsxwd": (2, "s")}


def register_index(insn, operand, width):
    if operand.type == X86_OP_REG and operand.size == width:
        return VECTOR_REGS.get(insn.reg_name(operand.reg))
    return None


def read_xmm(insn, operand, name, memory_bytes):
    if (reg := register_index(insn, operand, 16)) is not None:
        return [f"Lane128 {name} = s->xmm[{reg}];"]
    if operand.type == X86_OP_MEM and operand.size == memory_bytes and (addr := memory_address(insn, operand)):
        return [f"Lane128 {name}{{}};",
                f"std::memcpy(&{name}, reinterpret_cast<void*>({addr}), {memory_bytes});"]
    return None


def memory_address(insn, operand):
    mem = operand.mem
    if mem.segment:
        return None
    terms = [f"{mem.disp & ((1 << 64) - 1)}ull"]
    for reg, scale in ((mem.base, 1), (mem.index, mem.scale)):
        if reg:
            name = insn.reg_name(reg)
            if name == "rip":
                terms.append(f"{insn.address + insn.size}ull")
            elif name in GPRS:
                terms.append(f"s->gpr[{GPRS.index(name)}] * {scale}ull")
            else:
                return None
    return " + ".join(terms)


def comparison_mask(predicate, left, right, bits, scalar):
    mask = f"UINT{bits}_MAX" if scalar else f"vdupq_n_u{bits}(UINT{bits}_MAX)"
    zero = "0" if scalar else f"vdupq_n_u{bits}(0)"

    def test(relation, a, b):
        if scalar:
            operator = {"eq": "==", "lt": "<", "le": "<=", "ge": ">=", "gt": ">"}[relation]
            return f"({a} {operator} {b} ? {mask} : uint{bits}_t{{}})"
        return f"vc{relation}q_f{bits}({a}, {b})"

    eq = test("eq", left, right)
    lt = test("lt", left, right)
    le = test("le", left, right)
    ge = test("ge", left, right)
    gt = test("gt", left, right)
    ordered = f"({test('eq', left, left)} & {test('eq', right, right)})"
    return [
        eq, lt, le, f"~{ordered}", f"~{eq}", f"~{lt}", f"~{le}", ordered,
        f"({eq} | ~{ordered})", f"~{ge}", f"~{gt}", zero, f"~({eq} | ~{ordered})",
        ge, gt, mask,
    ][predicate & 15]


def lower_vector(insn):
    if insn.bytes[0] not in (0xC4, 0xC5) or insn.addr_size != 8:
        from aot_vex_generic import lower_generic
        from aot_x87 import is_x87
        return lower_generic(insn) if is_x87(insn) or insn.mnemonic in (
            "crc32", "pause", "ud2", "int3", "hlt", "int", "extrq", "insertq",
            "cvtss2si", "cvtsd2si", "cvttss2si", "cvttsd2si", "cmpxchg16b", "lock cmpxchg16b", "xgetbv", "pcmpistri", "pcmpestri", "pcmpistrm", "pcmpestrm") else None
    op = insn.mnemonic
    operands = insn.operands
    comparison = op.startswith("vcmp") and op[-2:] in ("ps", "pd", "ss", "sd") and insn.imm_size == 1
    lines = []
    if op in ("vzeroupper", "vzeroall"):
        if op == "vzeroall":
            lines.append("s->xmm = {};")
        lines.append("s->ymm_high = {};")
    elif op in ("vmovss", "vmovsd") and len(operands) == 3:
        # The first source supplies the rest of the low 128-bit lane.
        regs = [VECTOR_REGS.get(insn.reg_name(v.reg)) if v.type == X86_OP_REG else None
                for v in operands]
        if None in regs or any(v.size != 16 for v in operands):
            return None
        dst, upper, scalar = regs
        width = 4 if op == "vmovss" else 8
        lines += [f"auto merged = s->xmm[{upper}];",
                  f"std::memcpy(&merged, &s->xmm[{scalar}], {width});",
                  f"s->xmm[{dst}] = merged;", f"s->ymm_high[{dst}] = {{}};"]
    elif op in ("vmovd", "vmovq", "vmovss", "vmovsd"):
        dst, src = operands
        width = 4 if op in ("vmovd", "vmovss") else 8
        lines.append("uint64_t value{};")
        for load, operand in ((True,src), (False,dst)):
            if operand.type == X86_OP_MEM and operand.size == width and (addr := memory_address(insn,operand)):
                mem = f"reinterpret_cast<void*>({addr})"
                args = f"&value,{mem}" if load else f"{mem},&value"
                lines.append(f"std::memcpy({args},{width});")
            elif operand.type == X86_OP_REG:
                name = insn.reg_name(operand.reg)
                if name in GPR_WIDTHS and operand.size == width:
                    gpr = f"s->gpr[{GPR_WIDTHS[name]}]"
                    if load:
                        lines.append(f"value = static_cast<uint{width*8}_t>({gpr});")
                    else:
                        lines.append(f"{gpr} = value;")
                elif name.startswith("xmm") and name in VECTOR_REGS:
                    reg = VECTOR_REGS[name]
                    if load:
                        lines.append(f"std::memcpy(&value,&s->xmm[{reg}],{width});")
                    else:
                        lines += [f"s->xmm[{reg}] = {{}};",f"s->ymm_high[{reg}] = {{}};",
                                  f"std::memcpy(&s->xmm[{reg}],&value,{width});"]
                else:
                    return None
            else:
                return None
    elif op in INT_TO_FP:
        dst, copy_high, src = operands
        if dst.type != X86_OP_REG or copy_high.type != X86_OP_REG or src.size not in (4, 8):
            return None
        dest_reg = VECTOR_REGS.get(insn.reg_name(dst.reg))
        copy_reg = VECTOR_REGS.get(insn.reg_name(copy_high.reg))
        if dest_reg is None or copy_reg is None or dst.size != 16 or copy_high.size != 16:
            return None
        integer = f"int{src.size * 8}_t"
        if src.type == X86_OP_REG and (src_reg := GPR_WIDTHS.get(insn.reg_name(src.reg))) is not None:
            lines.append(f"auto value = static_cast<{integer}>(s->gpr[{src_reg}]);")
        elif src.type == X86_OP_MEM and (addr := memory_address(insn, src)):
            lines += [f"{integer} value;", f"std::memcpy(&value, reinterpret_cast<void*>({addr}), sizeof(value));"]
        else:
            return None
        fp_type, lane = INT_TO_FP[op]
        lines += [f"auto preserve = vreinterpretq_{lane}_u32(s->xmm[{copy_reg}]);",
                  f"auto converted = vsetq_lane_{lane}(static_cast<{fp_type}>(value), preserve, 0);",
                  f's->xmm[{dest_reg}] = vreinterpretq_u32_{lane}(converted);',
                  f"s->ymm_high[{dest_reg}] = {{}};"]
    elif op in ("vcvtss2sd", "vcvtsd2ss"):
        dst, upper, src = operands
        dest_reg = register_index(insn, dst, 16)
        upper_reg = register_index(insn, upper, 16)
        source_is_single = op == "vcvtss2sd"
        source = read_xmm(insn, src, "input", 4 if source_is_single else 8)
        if dest_reg is None or upper_reg is None or not source:
            return None
        source_lane, dest_lane, dest_type = ("f32", "f64", "double") if source_is_single else ("f64", "f32", "float")
        lines += source
        lines += [f"auto value = vgetq_lane_{source_lane}(vreinterpretq_{source_lane}_u32(input), 0);",
                  f"auto upper = vreinterpretq_{dest_lane}_u32(s->xmm[{upper_reg}]);",
                  f"auto converted = vsetq_lane_{dest_lane}(static_cast<{dest_type}>(value), upper, 0);",
                  f"s->xmm[{dest_reg}] = vreinterpretq_u32_{dest_lane}(converted);",
                  f"s->ymm_high[{dest_reg}] = {{}};"]
    elif op in ("vcvttss2si", "vcvttsd2si"):
        dst, src = operands
        if dst.type != X86_OP_REG or dst.size not in (4, 8):
            return None
        dest_reg = GPR_WIDTHS.get(insn.reg_name(dst.reg))
        single = op == "vcvttss2si"
        source_lane, source_size = ("f32", 4) if single else ("f64", 8)
        source = read_xmm(insn, src, "input", source_size)
        if dest_reg is None or not source:
            return None
        integer_bits = dst.size * 8
        integer = f"int{integer_bits}_t"
        limit = f"0x1p{integer_bits - 1}{'f' if single else ''}"
        lines += source
        lines += [f"auto value = vgetq_lane_{source_lane}(vreinterpretq_{source_lane}_u32(input), 0);",
                  f"auto result = value >= -{limit} && value < {limit} ? static_cast<{integer}>(value) : INT{integer_bits}_MIN;",
                  f"s->gpr[{dest_reg}] = static_cast<uint{integer_bits}_t>(result);"]
    elif op in WIDEN_DWORDS:
        dst, src = operands
        if dst.size not in (16, 32) or (reg := register_index(insn, dst, dst.size)) is None:
            return None
        element_bytes, sign = WIDEN_DWORDS[op]
        source = read_xmm(insn, src, "input", dst.size // 4 * element_bytes)
        if not source:
            return None
        lines += source
        if element_bytes == 1:
            lines.append(f"auto halfwords = vmovl_{sign}8(vget_low_{sign}8(vreinterpretq_{sign}8_u32(input)));")
        else:
            lines.append(f"auto halfwords = vreinterpretq_{sign}16_u32(input);")
        low = f"vmovl_{sign}16(vget_low_{sign}16(halfwords))"
        high = f"vmovl_high_{sign}16(halfwords)"
        if sign == "s":
            low = f"vreinterpretq_u32_s32({low})"
            high = f"vreinterpretq_u32_s32({high})"
        if dst.size == 16:
            high = "Lane128{}"
        lines += [f"s->xmm[{reg}] = {low};",
                  f"s->ymm_high[{reg}] = {high};"]
    elif op in ("vmovmskps", "vmovmskpd"):
        dst, src = operands
        if dst.type != X86_OP_REG or dst.size != 4 or src.size not in (16, 32):
            return None
        dest_reg = GPR_WIDTHS.get(insn.reg_name(dst.reg))
        source_reg = register_index(insn, src, src.size)
        if dest_reg is None or source_reg is None:
            return None
        element_bits = 32 if op == "vmovmskps" else 64
        elements_per_half = 128 // element_bits
        contributions = []
        for half, register_file in enumerate(("xmm", "ymm_high")[:src.size // 16]):
            operand = f"s->{register_file}[{source_reg}]"
            if element_bits == 64:
                operand = f"vreinterpretq_u64_u32({operand})"
            for lane in range(elements_per_half):
                result_bit = half * elements_per_half + lane
                contributions.append(f"(vgetq_lane_u{element_bits}({operand}, {lane}) >> {element_bits - 1}) << {result_bit}")
        lines.append(f"s->gpr[{dest_reg}] = " + " | ".join(contributions) + ";")
    elif op == "vmovlps" and len(operands) == 2:
        dst, src = operands
        if dst.type != X86_OP_MEM or dst.size != 8 or not (addr := memory_address(insn, dst)):
            return None
        if (reg := register_index(insn, src, 16)) is None:
            return None
        lines.append(f"std::memcpy(reinterpret_cast<void*>({addr}), &s->xmm[{reg}], 8);")
    elif op in ("vmovlps", "vmovlhps", "vshufps", "vshufpd", "vinsertps"):
        dst, left, right = operands[:3]
        width = dst.size
        shuffle = op in ("vshufps", "vshufpd")
        if width != 16 and (not shuffle or width != 32):
            return None
        dest_reg = register_index(insn, dst, width)
        left_reg = register_index(insn, left, width)
        if dest_reg is None or left_reg is None:
            return None
        lines.append(f"Lane128 a = s->xmm[{left_reg}];")
        if width == 16:
            memory_bytes = 4 if op == "vinsertps" else 16 if shuffle else 8
            source = read_xmm(insn, right, "b", memory_bytes)
            if not source:
                return None
            lines += source
        else:
            right_reg = register_index(insn, right, width)
            if right_reg is None and (right.type != X86_OP_MEM or not (addr := memory_address(insn, right)) or right.size != width):
                return None
            if right_reg is None:
                lines += ["Vector256 source;", f"std::memcpy(&source, reinterpret_cast<void*>({addr}), 32);",
                          "Lane128 b = source.low;", "Lane128 b_high = source.high;"]
            else:
                lines += [f"Lane128 b = s->xmm[{right_reg}];", f"Lane128 b_high = s->ymm_high[{right_reg}];"]
            lines.append(f"Lane128 a_high = s->ymm_high[{left_reg}];")
        high = "Lane128{}"
        if op == "vmovlps":
            lines.append("Lane128 result = __builtin_shufflevector(b, a, 0, 1, 6, 7);")
        elif op == "vmovlhps":
            lines.append("Lane128 result = __builtin_shufflevector(a, b, 0, 1, 4, 5);")
        else:
            if len(operands) != 4 or operands[3].type != X86_OP_IMM:
                return None
            control = operands[3].imm & 0xff
            if op == "vshufps":
                indices = ", ".join(str(((control >> (2 * i)) & 3) + (4 if i >= 2 else 0))
                                    for i in range(4))
                lines.append(f"Lane128 result = __builtin_shufflevector(a, b, {indices});")
                if width == 32:
                    high = f"__builtin_shufflevector(a_high, b_high, {indices})"
            elif op == "vshufpd":
                left = (control & 1) * 2
                right = ((control >> 1) & 1) * 2 + 4
                lines.append(f"Lane128 result = __builtin_shufflevector(a, b, {left}, {left+1}, {right}, {right+1});")
                if width == 32:
                    left = ((control >> 2) & 1) * 2
                    right = ((control >> 3) & 1) * 2 + 4
                    high = f"__builtin_shufflevector(a_high, b_high, {left}, {left+1}, {right}, {right+1})"
            else:
                src_lane = control >> 6 if right.type == X86_OP_REG else 0
                dest_lane = (control >> 4) & 3
                lines.append(f"Lane128 result = vsetq_lane_u32(vgetq_lane_u32(b, {src_lane}), a, {dest_lane});")
                for lane in range(4):
                    if control & (1 << lane):
                        lines.append(f"result = vsetq_lane_u32(0, result, {lane});")
        lines += [f"s->xmm[{dest_reg}] = result;", f"s->ymm_high[{dest_reg}] = {high};"]
    elif (op in MOVES or op in LOGICAL or op in BROADCAST or op in LANE_OPS
          or op in FP_ARITHMETIC or (op in IMMEDIATE_LANE_OPS and operands[-1].type == X86_OP_IMM) or comparison):
        dst = operands[0]
        width = dst.size
        if width not in (16,32):
            return None
        fp = FP_ARITHMETIC.get(op)
        if comparison:
            fp = ("compare", "32" if op.endswith("s") else "64", op[-2] == "s")
            predicate = insn.bytes[insn.imm_offset]
            if operands[-1].type == X86_OP_IMM:
                operands = operands[:-1]
        if fp:
            count = 2 if fp[0] == "sqrt" and not fp[2] else 3
            if len(operands) != count or dst.type != X86_OP_REG or (count == 3 and operands[1].type != X86_OP_REG):
                return None
            if fp[2] and width != 16:
                return None
        sources = operands[1:]
        if op in ("vblendvps", "vblendvpd") and (dst.type != X86_OP_REG or len(sources) != 3
                                                or sources[0].type != X86_OP_REG or sources[2].type != X86_OP_REG):
            return None
        if op in IMMEDIATE_LANE_OPS:
            if dst.type != X86_OP_REG or len(sources) != (2 if op == "vpsrld" else 3) or sources[-1].type != X86_OP_IMM:
                return None
            immediate = sources[-1].imm & 0xff
            sources = sources[:-1]
        lines.append("Vector256 result{};")
        for index, src in enumerate(sources):
            name = f"arg{index}"
            if src.type == X86_OP_REG:
                reg = VECTOR_REGS.get(insn.reg_name(src.reg))
                if reg is None or src.size != width or op in BROADCAST:
                    return None
                lines.append(f"Vector256 {name}{{s->xmm[{reg}], s->ymm_high[{reg}]}};")
            elif src.type == X86_OP_MEM and (addr := memory_address(insn, src)):
                expected = int(fp[1]) // 8 if fp and fp[2] else BROADCAST.get(op, width)
                if op == "vmovddup" and width == 16:
                    expected = 8
                if src.size != expected:
                    return None
                lines.append(f"Vector256 {name}{{}};")
                lines.append(f"auto addr = {addr};")
                if op in ("vmovaps","vmovapd","vmovdqa"):
                    lines.append(f"if (addr % {width}) std::abort();")
                lines.append(f"std::memcpy(&{name}, reinterpret_cast<void*>(addr), {expected});")
            else:
                return None
        if op in LOGICAL:
            for field in ("low", "high") if width == 32 else ("low",):
                lines.append(f"result.{field} = arg0.{field} {LOGICAL[op]} arg1.{field};")
        elif op in LANE_OPS or op in IMMEDIATE_LANE_OPS:
            if op == "vpblendw":
                mask = ", ".join("0xffff" if immediate & (1 << i) else "0" for i in range(8))
                lines.append(f"const uint16x8_t mask = {{{mask}}};")
            elif op == "vdpps":
                product_mask = ", ".join("0xffffffffu" if immediate & (1 << (i + 4)) else "0" for i in range(4))
                lane_mask = ", ".join("0xffffffffu" if immediate & (1 << i) else "0" for i in range(4))
                lines.extend([f"const Lane128 product_mask = {{{product_mask}}};",
                              f"const Lane128 lane_mask = {{{lane_mask}}};"])
            for lane in ("low","high") if width == 32 else ("low",):
                a, b = f"arg0.{lane}", f"arg1.{lane}"
                if op == "vphaddd":
                    result = f"vpaddq_u32({a},{b})"
                elif op == "vpshufb":
                    # Bits 4..6 are ignored; bit 7 zeroes the result byte.
                    result = f"vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32({a}),vandq_u8(vreinterpretq_u8_u32({b}),vdupq_n_u8(0x8f))))"
                elif op == "vpcmpeqb":
                    result = f"vreinterpretq_u32_u8(vceqq_u8(vreinterpretq_u8_u32({a}),vreinterpretq_u8_u32({b})))"
                elif op == "vpmulld":
                    result = f"vmulq_u32({a}, {b})"
                elif op == "vcvtdq2ps":
                    result = f"vreinterpretq_u32_f32(vcvtq_f32_s32(vreinterpretq_s32_u32({a})))"
                elif op == "vcvttps2dq":
                    lines += [f"auto float_{lane} = vreinterpretq_f32_u32({a});",
                              f"auto valid_{lane} = vcgeq_f32(float_{lane}, vdupq_n_f32(-0x1p31f)) "
                              f"& vcltq_f32(float_{lane}, vdupq_n_f32(0x1p31f));"]
                    result = f"vreinterpretq_u32_s32(vbslq_s32(valid_{lane}, vcvtq_s32_f32(float_{lane}), vdupq_n_s32(INT32_MIN)))"
                elif op == "vmovddup":
                    result = f"__builtin_shufflevector({a}, {a}, 0, 1, 0, 1)"
                elif op in ("vmovsldup", "vmovshdup"):
                    first = 1 if op == "vmovshdup" else 0
                    result = f"__builtin_shufflevector({a}, {a}, {first}, {first}, {first+2}, {first+2})"
                elif op in ("vhaddps", "vhaddpd"):
                    suffix = "f32" if op == "vhaddps" else "f64"
                    result = f"vreinterpretq_u32_{suffix}(vpaddq_{suffix}(vreinterpretq_{suffix}_u32({a}), vreinterpretq_{suffix}_u32({b})))"
                elif op == "vpsrld":
                    if immediate == 0:
                        result = a
                    elif immediate >= 32:
                        result = "Lane128{}"
                    else:
                        result = f"vshrq_n_u32({a}, {immediate})"
                elif op == "vpblendw":
                    result = f"vreinterpretq_u32_u16(vbslq_u16(mask, vreinterpretq_u16_u32({b}), vreinterpretq_u16_u32({a})))"
                elif op == "vblendps":
                    offset = 4 if lane == "high" else 0
                    select = ", ".join(str(i + (4 if immediate & (1 << (offset + i)) else 0)) for i in range(4))
                    result = f"__builtin_shufflevector({a}, {b}, {select})"
                elif op in ("vblendvps", "vblendvpd"):
                    bits = 32 if op == "vblendvps" else 64
                    mask = f"vreinterpretq_s{bits}_u32(arg2.{lane})"
                    select = f"vreinterpretq_u32_s{bits}(vshrq_n_s{bits}({mask}, {bits-1}))"
                    result = f"vbslq_u32({select}, {b}, {a})"
                elif op == "vdpps":
                    lines += [f"auto product_{lane} = vmulq_f32(vreinterpretq_f32_u32({a} & product_mask), "
                              f"vreinterpretq_f32_u32({b} & product_mask));",
                              f"auto pair_{lane} = vpaddq_f32(product_{lane}, product_{lane});"]
                    result = f"vreinterpretq_u32_f32(vpaddq_f32(pair_{lane}, pair_{lane})) & lane_mask"
                else:
                    result = f"{a} {'+' if op == 'vpaddd' else '-'} {b}"
                lines.append(f"result.{lane} = {result};")
        elif op in BROADCAST:
            size = BROADCAST[op]
            lines.append(f"for (size_t i=0; i<{width}; i+={size}) "
                         f"std::memcpy(reinterpret_cast<char*>(&result)+i, &arg0, {size});")
        elif fp:
            operation, bits, scalar = fp
            float_lane = f"f{bits}"
            to_float = f"vreinterpretq_{float_lane}_u32"
            to_bits = f"vreinterpretq_u32_{float_lane}"
            if scalar:
                get_lane = f"vgetq_lane_{float_lane}"
                set_lane = f"vsetq_lane_{float_lane}"
                lines += [f"auto a = {to_float}(arg0.low);",
                          f"auto b = {to_float}(arg1.low);"]
                left, right = f"{get_lane}(a, 0)", f"{get_lane}(b, 0)"
                if operation == "compare":
                    value = comparison_mask(predicate, left, right, bits, True)
                    if bits == "32":
                        lines.append(f"result.low = vsetq_lane_u32({value}, arg0.low, 0);")
                    else:
                        lines.append(f"result.low = vreinterpretq_u32_u64(vsetq_lane_u64({value}, vreinterpretq_u64_u32(arg0.low), 0));")
                    value = None
                elif operation == "sqrt":
                    value = f"__builtin_sqrt{'f' if bits == '32' else ''}({right})"
                elif operation in ("min", "max"):
                    # An unordered comparison or a tie returns the second operand.
                    relation = "<" if operation == "min" else ">"
                    value = f"{left} {relation} {right} ? {left} : {right}"
                else:
                    symbol = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[operation]
                    value = f"{left} {symbol} {right}"
                if value is not None:
                    lines.append(f"result.low = {to_bits}({set_lane}({value}, a, 0));")
            else:
                for lane in ("low", "high") if width == 32 else ("low",):
                    a, b = f"{to_float}(arg0.{lane})", f"{to_float}(arg1.{lane})"
                    if operation == "compare":
                        value = comparison_mask(predicate, a, b, bits, False)
                        if bits == "64":
                            value = f"vreinterpretq_u32_u64({value})"
                        lines.append(f"result.{lane} = {value};")
                        continue
                    if operation in ("min", "max"):
                        compare = "clt" if operation == "min" else "cgt"
                        value = f"vbslq_f{bits}(v{compare}q_{float_lane}({a}, {b}), {a}, {b})"
                    else:
                        arguments = a if operation == "sqrt" else f"{a}, {b}"
                        value = f"v{operation}q_{float_lane}({arguments})"
                    lines.append(f"result.{lane} = {to_bits}({value});")
        else:
            lines.append("result = arg0;")
        if dst.type == X86_OP_REG:
            reg = VECTOR_REGS.get(insn.reg_name(dst.reg))
            if reg is None:
                return None
            high = "result.high" if width == 32 else "Lane128{}"
            lines += [f"s->xmm[{reg}] = result.low;", f"s->ymm_high[{reg}] = {high};"]
        elif dst.type == X86_OP_MEM and (addr := memory_address(insn, dst)):
            lines.append(f"auto addr = {addr};")
            if op in ("vmovaps","vmovapd","vmovdqa"):
                lines.append(f"if (addr % {width}) std::abort();")
            lines.append(f"std::memcpy(reinterpret_cast<void*>(addr), &result, {width});")
        else:
            return None
    else:
        from aot_vex_generic import lower_generic
        return lower_generic(insn)
    lines.append(f"s->pc = {insn.address + insn.size}ull;")
    return (f'extern "C" void armgt_guest_{insn.address:x}(ThreadState* s) {{\n'
            + "\n".join(lines) + "\n}\n")

_CHAIN_TAIL = __import__("re").compile(r"s->pc = (\d+)ull;\n\}\n$")


def chain_lowered(code, targets):
    """Make a lowered instruction tail-call its continuation when that is a compiled target.

    Each lowered instruction is a native function that sets s->pc and returns to Runtime::run,
    which then dispatches the next block. Chaining skips that round trip (consecutive lowered
    instructions chain straight through). The body goes in an inner block so RAII helpers such
    as X87Rounding are destroyed before the tail call.
    """
    m = _CHAIN_TAIL.search(code)
    if not m:
        return code, False
    nxt = int(m.group(1))
    if nxt not in targets:
        return code, False
    open_brace = code.index(") {\n") + len(") {\n")
    return (f'extern "C" void armgt_guest_{nxt:x}(ThreadState* s);\n' + code[:open_brace] + "{\n"
            + code[open_brace:m.start()]
            + f"}}\ns->pc = {nxt}ull;\n[[clang::musttail]] return armgt_guest_{nxt:x}(s);\n}}\n"), True
