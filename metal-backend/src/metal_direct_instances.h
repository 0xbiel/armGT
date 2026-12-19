#pragma once

#include "metal_direct_visibility.h"

#include <armgt/direct/decode.hpp>
#include <armgt/direct/vector.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace armgt::metal::instances {

using U = std::uint32_t;
using Text = std::string;
using Op = direct::Instruction;
using F = direct::Format;
using Slot = visibility::Slot;

enum class Pass { None, Populate, Expand, ExpandTextured };

// Bounded, nested read and write tables. Offsets refer to the private
// SRT snapshot, never to offsets in a guest buffer.
struct Layout {
    Pass pass = Pass::None;
    bool Producer() const { return pass == Pass::Populate; }
    U RootWords() const { return Producer() ? 28 : 20; }
    U Inputs() const { return 16 + RootWords(); }
    U Sources() const { return Producer() ? 5 : 6; }
    U Output() const { return Inputs() + Sources() * 4; }
    U Textures() const { return Output() + 4; }
    U ImageCount() const { return Producer() ? 3 : pass == Pass::ExpandTextured ? 2 : 0; }
    U Records() const { return Producer() ? 11 : ImageCount(); }
    U Samplers() const { return Textures() + Records() * 8; }
    U SamplerCount() const { return Records(); }
    U Words() const { return Samplers() + SamplerCount() * 4; }

    std::array<Slot, 7> Slots() const {
        const U base = Inputs();
        if (Producer()) return {{{base, 32}, {base + 4, 192}, {base + 8, 64}, {base + 12, 4},
                                {base + 16, 64}, {Output(), 80, true}, {16 + 24, 0, true}}};
        return {{{base, 608}, {base + 4, 80}, {base + 8, 4}, {base + 12, 4},
                 {base + 16, 4}, {base + 20, 4}, {Output(), 0, true}}};
    }

    bool Valid(std::span<const U> u) const {
        if (u.size() != Words()) return false;
        const auto slots = Slots();
        const auto n = [&](unsigned i) { return u[slots[i].offset + 2]; };
        if (Producer())
            return n(0) == 1 && n(1) == 1 && n(2) == 7168 && n(3) == 7168 &&
                   n(4) && n(4) <= 1u << 20 && n(5) == 98304 && n(6) == 384;
        return n(0) == 1 && n(1) == 98304 && n(2) == 97 && n(3) == 96 &&
               n(4) && n(4) <= 96 && n(5) == 7168 && n(6) && n(6) <= (64u << 20) && !(n(6) & 3u);
    }
};

// One 32-thread group is the low half of one guest wave. Scalar predicates
// and masks are uniform across Metal lanes. Inactive lanes still participate
// in the vote, but contribute zero and preserve their own VGPRs.
class Emitter {
    static constexpr U invalid = ~0u;
    static constexpr U dynamicTexture = 0x10000u;
    static constexpr U vcc = 106, exec = 126;
    Layout layout;
    std::array<Slot, 7> slots;
    using Origins = std::array<U, 128>;
    Origins origin;
    struct Region {
        U end;
        Origins entry;
        bool alternate;
    };
    std::vector<Region> regions;
    Text out;
    bool compared = false;
    unsigned stores = 0, atomic = 0, samples = 0;

    static Text Num(U n) { return std::to_string(n) + "u"; }
    static Text S(U n) { return "s[" + Num(n) + "]"; }
    static Text V(U n) { return "v[" + Num(n) + "]"; }
    static bool ScalarReg(U r) { return r < 104 || r == vcc || r == vcc + 1; }
    static Text Source(U r, U literal) {
        if (ScalarReg(r) || r == exec || r == exec + 1) return S(r);
        if (r >= 128 && r <= 192) return Num(r - 128);
        if (r >= 193 && r <= 208) return Num(192u - r);
        if (r >= 240 && r <= 247) {
            constexpr U positive[] = {0x3f000000u, 0x3f800000u, 0x40000000u, 0x40800000u};
            return Num(positive[(r - 240) / 2] | ((r & 1u) << 31));
        }
        if (r == 255) return Num(literal);
        if (r >= 256 && r < 320) return V(r - 256);
        return {};
    }
    void Put(const Text& line) { out += "    " + line + "\n"; }
    void Assign(U dst, const Text& expression) {
        origin[dst] = invalid;
        Put(S(dst) + " = " + expression + ";");
    }
    bool Pair(U dst, const Text& lo, const Text& hi = "0u") {
        if ((dst & 1) || (!ScalarReg(dst) && dst != exec)) return false;
        // The high half of EXEC must stay zero for this workgroup size.
        Put("{ uint a = " + lo + "; uint b = " + hi + ";");
        Assign(dst, "a");
        Assign(dst + 1, dst == exec ? "0u" : "b");
        Put("}");
        return true;
    }

    bool Scalar(const Op& i) {
        const U op = i.opcode, dst = (i.lo >> 16) & 127u;
        if (i.format == F::Sopk) {
            if (op != 0 || !ScalarReg(dst)) return false;
            Assign(dst, Num(static_cast<U>(static_cast<std::int16_t>(i.lo))));
            return true;
        }
        const U x = i.lo & 255, y = (i.lo >> 8) & 255;
        const auto a = Source(x, i.hi), b = Source(y, i.hi);
        if (a.empty()) return false;
        if (i.format == F::Sopc) {
            if (b.empty()) return false;
            const char* cmp = op == 0 ? "==" : op == 1 ? "!=" : op == 3 ? ">=" : op == 4 ? "<" : nullptr;
            if (!cmp) return false;
            Put("condition = as_type<int>(" + a + ") " + cmp + " as_type<int>(" + b + ");");
            compared = true;
            return true;
        }
        if (!ScalarReg(dst) && dst != exec) return false;
        auto pair = [](U r) { return !(r & 1) && (ScalarReg(r) || r == exec); };
        if (i.format == F::Sop1) {
            if (op == 3 && dst != exec) { Assign(dst, a); return true; }
            if (!pair(x)) return false;
            if (op == 4) return Pair(dst, a, S(x + 1));
            if (op == 36 && dst != exec && pair(dst)) {
                Put("{ uint oldExec = s[126]; uint next = oldExec & " + a + ";");
                if (!Pair(dst, "oldExec")) return false;
                Assign(exec, "next");
                Put("}");
                compared = false;
                return true;
            }
            if (dst == exec) return false;
            if (op == 16) { Assign(dst, "popcount(" + a + ") + popcount(" + S(x + 1) + ")"); return true; }
            if (op == 20 && x == exec) { Assign(dst, "(s[126] ? ctz(s[126]) : ~0u)"); return true; }
            return false;
        }
        if (b.empty()) return false;
        if (op == 11 && x == exec && y == 128 && compared)
            return Pair(dst, "condition ? s[126] : 0u");
        compared = false;
        if (op == 15 || op == 17 || op == 21 || op == 23 || op == 25) {
            if (!pair(x) || !pair(y)) return false;
            auto bits = [&](U k) {
                const Text c = S(x + k), d = S(y + k);
                if (op == 25) return "~(" + c + " & " + d + ")";
                return c + (op == 15 ? " & " : op == 17 ? " | " : op == 21 ? " & ~" : " | ~") + d;
            };
            return Pair(dst, bits(0), bits(1));
        }
        if (dst == exec) return false;
        if (op == 2 || op == 3) Assign(dst, a + (op == 2 ? " + " : " - ") + b);
        else if (op == 30) Assign(dst, a + " << (" + b + " & 31u)");
        else if (op == 31 && x == 129 && y == vcc && dst == vcc)
            return Pair(dst, "1u << (s[106] & 31u)");
        else if (op == 36)
            Assign(dst, "((1u << (" + a + " & 31u)) - 1u) << (" + b + " & 31u)");
        else return false;
        return true;
    }
    // A buffer descriptor must still consist of four contiguous unmodified
    // words. The symbolic tag cannot be fabricated by arithmetic or loaded
    // from a mutable resource. A join keeps only tags common to both paths.
    U Tag(U base, U count) const {
        if (base + count > 104 || origin[base] == invalid) return invalid;
        for (U j = 1; j < count; ++j)
            if (origin[base + j] != origin[base] + j) return invalid;
        return origin[base];
    }
    U Binding(U tag) const {
        for (U index = 0; index < slots.size(); ++index)
            if (slots[index].offset == tag) return index;
        return invalid;
    }

    bool Load(const Op& i) {
        const U op = i.opcode, dst = (i.lo >> 15) & 127, base = ((i.lo >> 9) & 63) * 2;
        const U offset = i.lo & 255, n = 1u << (op & 7);
        const bool fixed = i.lo & 256;
        if ((op > 4 && op < 8) || op > 12 || dst + n > 104 || dst % std::min(n, 4u)) return false;
        U start = invalid;
        if (op < 8) {
            if (Tag(base, 2) != 2 || !fixed || offset + n > layout.RootWords()) return false;
            start = 16 + offset;
        } else {
            const U tag = Tag(base, 4);
            if (tag == invalid) return false;
            if (tag == 28 || tag == 32) {
                if (!fixed || offset + n > (tag == 28 ? 4 * layout.Sources() : 4)) return false;
                start = (tag == 28 ? layout.Inputs() : layout.Output()) + offset;
            } else if (tag == 16 || tag == 20) {
                if (fixed) {
                    const U length = tag == 16 ? layout.ImageCount() * 8 : layout.SamplerCount() * 4;
                    if (offset + n > length) return false;
                    start = (tag == 16 ? layout.Textures() : layout.Samplers()) + offset;
                } else {
                    // The optional image bank follows the three bound images
                    // and contains only constant-zero component selectors.
                    if (!layout.Producer() || tag != 16 || n != 8 || offset != dst)
                        return false;
                    Put("bank = " + S(offset) + " >> 5u;");
                    for (U j = 0; j < n; ++j) {
                        Assign(dst + j, "bank < 11u ? u[" + Num(layout.Textures() + j) + " + 8u * bank] : 0u");
                        origin[dst + j] = dynamicTexture + j;
                    }
                    return true;
                }
            } else {
                const U b = Binding(tag);
                if (b == invalid || slots[b].writable) return false;
                const Text name = std::to_string(b + 1);
                const Text index = fixed ? Num(offset) : S(offset) + " >> 2u";
                if (!fixed && (!ScalarReg(offset) || n != 1)) return false;
                Put("{ uint q = " + index + ";");
                for (U j = 0; j < n; ++j) {
                    const Text k = "(q + " + Num(j) + ")";
                    Assign(dst + j, k + " < (bytes[" + name + "] >> 2u) ? b" + name + "[" + k + "] : 0u");
                }
                Put("}");
                return true;
            }
        }
        for (U j = 0; j < n; ++j) {
            Assign(dst + j, "u[" + Num(start + j) + "]");
            origin[dst + j] = start + j;
        }
        return true;
    }

    bool Vector(const Op& i) {
        const auto v = direct::DecodeVector(i);
        if (!v) return false;
        using Form = direct::VectorForm;
        std::array<Text, 3> src{};
        for (U j = 0; j < v->count; ++j) {
            src[j] = Source(v->src[j], i.hi);
            if (src[j].empty()) return false;
        }
        if (v->form == Form::ReadFirstLane) {
            if (!ScalarReg(v->dst)) return false;
            Assign(v->dst, "simd_or((bit & (s[126] & (0u - s[126]))) ? " + src[0] + " : 0u)");
            return true;
        }
        const bool value = v->dst != 0xffff, test = v->mask_dst != 0xffff;
        if (value && (v->dst < 256 || v->dst >= 320)) return false;
        if (test && (!ScalarReg(v->mask_dst) || (v->mask_dst & 1))) return false;
        Text cond;
        if (v->mask_src != 0xffff) {
            if (!ScalarReg(v->mask_src) || (v->mask_src & 1)) return false;
            cond = "((" + S(v->mask_src) + " & bit) != 0u)";
        }
        direct::VectorExpr expr;
        if (v->form == Form::Normal) expr = direct::EmitVector(i, src, cond);
        else if (v->form == Form::MaskCountLow)
            expr.value = "popcount(" + src[0] + " & (bit - 1u)) + " + src[1];
        else if (v->form == Form::MaskCountHigh) expr.value = src[1];
        else return false;
        if (value == expr.value.empty() || test == expr.mask.empty() || (!value && !test)) return false;
        // Compute both results before updating either target. VCC may also
        // supply the carry or one of the source operands.
        Put("{");
        if (value) Put("uint result = " + expr.value + ";");
        if (test) Put("uint ballot = simd_or((s[126] & bit) && (" + expr.mask + ") ? bit : 0u);");
        if (value) Put("if (s[126] & bit) " + V(v->dst - 256) + " = result;");
        if (test && !Pair(v->mask_dst, "ballot")) return false;
        if (v->writes_exec) {
            if (!test) return false;
            Assign(exec, "ballot");
        }
        Put("}");
        return true;
    }

    bool Buffer(const Op& i) {
        const U op = i.opcode, addr = i.hi & 255, data = (i.hi >> 8) & 255;
        const U base = ((i.hi >> 16) & 31) * 4, off = i.lo & 4095u;
        const U b = Binding(Tag(base, 4));
        if (b == invalid || addr >= 64 || (off & 3) || i.hi >> 24 != 128 ||
            (i.hi & 0x00e00000u) || (i.lo & 0x02038000u)) return false;
        const auto& slot = slots[b];
        const bool add = op == 50, write = op >= 28 && op <= 31;
        if ((write || add) != slot.writable || (!write && !add && (op < 12 || op > 15))) return false;
        const U mode = (i.lo >> 12) & 3u;
        // A byte-addressed load in the per-dispatch constants may address
        // a single record directly, without an IDXEN operand.
        if (add != bool(i.lo & 0x4000u) || (mode != (slot.stride ? 2u : 1u) &&
                                            !(b == 0 && !write && !add && mode == 1))) return false;
        const U widths[] = {1, 2, 4, 3};
        const U count = add ? 1 : widths[op & 3];
        if (data + count > 64 || (slot.stride && off + 4 * count > slot.stride) ||
            (layout.Producer() && (b == 6) != add)) return false;
        const Text name = std::to_string(b + 1), bytes = "bytes[" + name + "]";
        Put("if (s[126] & bit) {");
        Put("uint index = " + V(addr) + ";");
        if (mode == 2) {
            Put("bool valid = index < " + bytes + " / " + Num(slot.stride) + ";");
            Put("uint q = index * " + Num(slot.stride / 4) + " + " + Num(off / 4) + ";");
        } else {
            const Text end = Num(off + count * 4);
            Put("bool valid = !(index & 3u) && " + bytes + " >= " + end + " && index <= " + bytes + " - " + end + ";");
            Put("uint q = (index >> 2u) + " + Num(off / 4) + ";");
        }
        for (U j = 0; j < count; ++j) {
            const auto word = "b" + name + "[q + " + Num(j) + "]";
            const auto reg = V(data + j);
            if (add) Put(reg + " = valid ? atomic_fetch_add_explicit(&" + word + ", " + reg + ", memory_order_relaxed) : 0u;");
            else if (write) Put("if (valid) " + word + " = " + reg + ";");
            else Put(reg + " = valid ? " + word + " : 0u;");
        }
        if (add) ++atomic;
        if (write) ++stores;
        Put("}");
        return true;
    }
    bool Image(const Op& i) {
        const U op = i.opcode, mask = (i.lo >> 8) & 15, addr = i.hi & 255, data = (i.hi >> 8) & 255;
        const U t = Tag(((i.hi >> 16) & 31) * 4, 8), s = Tag(((i.hi >> 21) & 31) * 4, 4);
        const bool offset = op == 55, dynamic = t == dynamicTexture;
        if ((op != 39 && !offset) || !mask || i.lo != (0xf0000000u | (op << 18) | (mask << 8)) ||
            i.hi >> 26 || s < layout.Samplers() || s >= layout.Words() ||
            ((s - layout.Samplers()) & 3u) || data + std::popcount(mask) > 64) return false;
        U image = (t - layout.Textures()) / 8, sampler = (s - layout.Samplers()) / 4;
        if (dynamic) {
            if (!layout.Producer() || sampler != 3 || offset || mask != 8) return false;
        } else if (t < layout.Textures() || image >= layout.ImageCount() ||
                   t != layout.Textures() + image * 8 || sampler != image) return false;
        const bool volume = !layout.Producer() && image == 1;
        if ((offset && (!layout.Producer() || image != 1)) || addr + 2 + offset + volume > 64) return false;
        const U first = addr + offset;
        Text coords = volume ? "float3(" : "float2(";
        for (U j = 0; j < 2u + volume; ++j) {
            if (j) coords += ", ";
            coords += "as_type<float>(" + V(first + j) + ")";
        }
        Put("if (s[126] & bit) {");
        Put("auto uv = " + coords + ");");
        if (offset) {
            // IMAGE_SAMPLE_LZ_O packs signed six-bit texel displacements
            // in the bottom six bits of each byte. Metal's integer-offset
            // overload requires a compile-time constant; this one is dynamic.
            Put("uint packedOffset = " + V(addr) + ";");
            Put("int2 delta = int2(as_type<int>(packedOffset << 26u) >> 26, as_type<int>(packedOffset << 18u) >> 26);");
            Put("uv += float2(delta) / float2(tex1.get_width(), tex1.get_height());");
        }
        const auto sample = [&](U index) {
            return "as_type<uint4>(tex" + std::to_string(index) +
                   ".sample(samp" + std::to_string(sampler) + ", uv, level(0.0f)))";
        };
        if (dynamic) {
            Put("uint4 pixel = 0u;");
            for (U j = 0; j < layout.ImageCount(); ++j)
                Put("if (bank == " + Num(j) + ") pixel = " + sample(j) + ";");
        } else {
            Put("uint4 pixel = " + sample(image) + ";");
        }
        U written = 0;
        for (U j = 0; j < 4; ++j)
            if (mask & (1u << j)) Put(V(data + written++) + " = pixel[" + Num(j) + "];");
        Put("}");
        ++samples;
        return true;
    }

    bool Branch(const Op& i, U end) {
        const U op = i.opcode;
        if (op == 0 || op == 12) return true;
        const U next = i.pc + 1, target = next + (i.lo & 65535);
        if (target <= next || target > end) return false;
        if (op == 8 && target == end) {
            Put("if (!s[126]) return;");
            return true;
        }
        if (op == 2) {
            if (regions.empty() || regions.back().alternate || regions.back().end != next ||
                (regions.size() > 1 && target > regions[regions.size() - 2].end)) return false;
            auto& scope = regions.back();
            scope = {target, std::exchange(origin, scope.entry), true};
            Put("} else {");
            return true;
        }
        if (regions.size() >= 16 || (!regions.empty() && regions.back().end < target)) return false;
        if (op == 4 && compared) Put("if (condition) {");
        else if (op == 6) Put("if (s[106] | s[107]) {");
        else if (op == 7) Put("if (!(s[106] | s[107])) {");
        else if (op == 8) Put("if (s[126]) {");
        else return false;
        regions.push_back({target, origin, false});
        return true;
    }

    bool Emit(const Op& i, U end) {
        switch (i.format) {
        case F::Sopp: return Branch(i, end);
        case F::Sopc: case F::Sopk: case F::Sop1: case F::Sop2: return Scalar(i);
        case F::Vop1: case F::Vop2: case F::Vop3: case F::Vopc: return Vector(i);
        case F::Smrd: return Load(i);
        case F::Mubuf: return Buffer(i);
        case F::Mimg: return Image(i);
        default: return false;
        }
    }

public:
    explicit Emitter(Layout l) : layout(l), slots(l.Slots()) {}

    bool Build(std::span<const U> code, Text& body, Text& error) {
        if (code.size() < 3 || code.size() > 1200 || code.back() != 0xbf810000u) return false;
        const auto first = direct::Decode(code, 0);
        if (!first || !visibility::Header(*first)) return false;
        origin.fill(invalid);
        origin[2] = 2;
        origin[3] = 3;
        Put("if (width != 32u || lid.x >= 32u) return;");
        Put("uint s[128] = {}, v[64] = {};");
        Put("bool condition = false;");
        Put("const uint bit = 1u << lid.x;");
        Put("s[126]=~0u; s[4]=group.x; s[5]=group.y; v[0]=lid.x;");
        if (layout.Producer()) {
            Put("uint bank = ~0u;");
            Put("constexpr sampler samp0(coord::normalized, address::clamp_to_border, border_color::opaque_white, filter::linear);");
            Put("constexpr sampler samp1(coord::normalized, address::clamp_to_border, border_color::transparent_black, filter::linear);");
            Put("constexpr sampler samp2(coord::normalized, address::repeat, filter::nearest);");
            Put("constexpr sampler samp3(coord::normalized, address::repeat, filter::linear);");
        } else if (layout.ImageCount()) {
            for (U j = 0; j < 2; ++j)
                Put("constexpr sampler samp" + std::to_string(j) + "(coord::normalized, s_address::mirrored_repeat, "
                    "t_address::mirrored_repeat, r_address::repeat, filter::linear);");
        }
        // Only forward control edges. A return from an empty EXEC mask
        // inside a nested branch may target END directly; no direct jump
        // to an arbitrary instruction or an immediate literal is allowed.
        const U end = static_cast<U>(code.size() - 1);
        U pc = first->words;
        for (; pc <= end;) {
            while (!regions.empty() && regions.back().end == pc) {
                for (U j = 0; j < origin.size(); ++j)
                    if (origin[j] != regions.back().entry[j]) origin[j] = invalid;
                regions.pop_back();
                Put("}");
            }
            if (!regions.empty() && regions.back().end < pc) return false;
            if (pc == end) break;
            auto inst = direct::Decode(code, pc);
            if (!inst || !Emit(*inst, end)) {
                error = "Direct instance operation unsupported at word " + std::to_string(pc);
                return false;
            }
            pc += inst->words;
        }
        if (pc != end || !regions.empty() || !stores || atomic != U(layout.Producer()) ||
            bool(samples) != bool(layout.ImageCount())) return false;
        body = std::move(out);
        return true;
    }
};

} // namespace armgt::metal::instances
