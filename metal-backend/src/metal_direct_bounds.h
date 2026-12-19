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

namespace armgt::metal::bounds {
using U = std::uint32_t;
using Text = std::string;
using Op = direct::Instruction;
using F = direct::Format;

struct Binding {
    U offset, stride, control;
    bool writable{}, atomic{};
};

enum class Pass { Objects, Refine, BaseDepth, ReduceDepth, Triangles, Clipped, Coarse, Middle, Fine };

// Two descriptor tables. Screen bins and counters live for the whole frame;
// transforms, packed indices and clipped output belong to one occluder mesh.
inline constexpr U screenWords = 32, meshWords = 35, meshStart = 16 + screenWords;
inline constexpr std::array<Binding, 11> triangleBuffers{{
    {16, 48, 0x18027204u, true},
    {20, 16, 0x18027204u, true},
    {24, 16, 0x18027204u, true},
    {28, 16, 0x18027204u, true},
    {32,  0, 0x1800c004u, true, true},
    {36,  0, 0x1800c004u, true, true},
    {40,  0, 0x1800c004u, true, true},
    {meshStart + 16, 4, 0x20027204u},
    {meshStart + 20, 12, 0x20027204u},
    {meshStart + 24, 16, 0x18027204u, true},
    {meshStart + 28, 0, 0x1800c004u, true, true}
}};
// Partially visible triangles are copied into an auxiliary list by the
// first pass. Each indirect group clips one triangle against the five
// frustum planes before sharing the original screen-space bins and counters.
inline constexpr std::array<Binding, 8> clippedBuffers{{
    triangleBuffers[0], triangleBuffers[1], triangleBuffers[2], triangleBuffers[3],
    triangleBuffers[4], triangleBuffers[5], triangleBuffers[6], {meshStart,4,0x20027204u}
}};
inline bool ValidClip(std::span<const U> words) {
    if (words.size()!=meshStart+4 || words[44]!=512 || words[45]!=256 ||
        words[46]!=1 || words[47]>(65536-52)/4 || words[meshStart+2]!=3600) return false;
    constexpr U counts[] = {10000,1000,10000,40000,16,16,16};
    for (U i=0; i<std::size(counts); ++i) if (words[clippedBuffers[i].offset+2]!=counts[i]) return false;
    return true;
}
inline bool ValidTriangles(std::span<const U> words) {
    if (words.size()!=meshStart+meshWords || words[44]!=512 || words[45]!=256 ||
        words[46]!=1 || words[47]>(65536-52)/4) return false;
    const auto count = [&](U k){ return words[triangleBuffers[k].offset+2]; };
    constexpr U queue[] = {10000,1000,10000,40000,16,16,16};
    for (U i=0; i<std::size(queue); ++i) if (count(i)!=queue[i]) return false;
    const U triangles=words[meshStart+32];
    return triangles && triangles<=65536 && count(7)==(3*triangles+1)/2 &&
           count(8) && count(8)<=65536 && count(9)==900 && count(10)==16 &&
           !words[meshStart+33] && words[meshStart+34]<=2;
}
// The three indirect bin readers run from coarse queues to individual
// pixels. The intermediate depth is atomic on the middle pass, read-only on
// the fine pass. The bottom level aliases the first 512x256 depth image.
inline constexpr std::array<Binding, 4> coarseBins{{
    {16, 16, 0x20027204u},
    {20, 48, 0x20027204u},
    {24, 0, 0x1800c004u, true, true},
    {28, 16, 0x18027204u, true}
}};
inline constexpr std::array<Binding, 5> middleBins{{
    {16, 16, 0x20027204u},
    {20, 4, 0x18027204u, true, true},
    {24, 48, 0x20027204u},
    {28, 0, 0x1800c004u, true, true},
    {32, 16, 0x18027204u, true}
}};
inline constexpr std::array<Binding, 4> fineBins{{
    {16, 16, 0x20027204u},
    {20, 4, 0x18027204u, true, true},
    {24, 4, 0x20027204u},
    {28, 48, 0x20027204u}
}};
inline constexpr std::span<const Binding> BinSlots(Pass pass) {
    switch (pass) {
        case Pass::Coarse: return coarseBins;
        case Pass::Middle: return middleBins;
        case Pass::Fine: return fineBins;
        default: return {};
    }
}
inline constexpr U InputCapacity(Pass pass) {
    switch (pass) {
        case Pass::Coarse: return 1000;
        case Pass::Middle: return 10000;
        case Pass::Fine: return 40000;
        default: return 0;
    }
}
inline bool ValidBins(std::span<const U> words, Pass pass) {
    auto slots = BinSlots(pass);
    if (slots.empty() || words.size() != 16 + slots.size()*4 + 3) return false;
    const auto count = [&](U k) {return words[slots[k].offset+2];};
    if (count(0)!=InputCapacity(pass) || words.back() > (65536-52)/4) return false;
    const auto dim = words.last(3);
    if (pass==Pass::Fine) {
        if (dim[0]!=512 || dim[1]>(65536-52)/4 || dim[2]) return false;
    } else if (dim[0]!=64 || dim[1]!=32) return false;
    if (pass==Pass::Coarse) return count(1)==10000 && count(2)==16 && count(3)==10000;
    if (pass==Pass::Middle) return count(1)==2048 && count(2)==10000 && count(3)==16 && count(4)==40000;
    return count(1)==218880 && count(2)==2048 && count(3)==10000;
}
inline constexpr std::array<Binding, 4> refinement{{
    {16, 4, 0x20027204u},       // packed depth hierarchy
    {20, 16, 0x20027204u},      // unresolved rectangles from the previous pass
    {24, 16, 0x18027204u, true}, // next queue
    {28, 4, 0x18027204u, true}   // object flags
}};
inline bool ValidRefinement(std::span<const U> words) {
    if (words.size() != 36 || words[18] != 437760 || words[32] != 512 ||
        words[33] > (65536 - 28) / 4 || words[34] != 10 || words[35] > 1) return false;
    return words[22] > 0 && words[22] <= 65536 && words[26] >= words[22] && words[26] <= 65536 &&
           words[30] && words[30] <= 65536;
}
inline constexpr U rootWords = 54;
inline constexpr std::array<Binding, 1> baseDepth{{{20, 4, 0x18027204u, true}}};
inline constexpr std::array<Binding, 1> reduceDepth{{{16, 4, 0x18027204u, true}}};
inline constexpr std::array<Binding, 7> objectBuffers{{
    {32, 64, 0x20027204u},            // object transforms
    {36, 4, 0x20027204u},             // transform indices
    {40, 12, 0x20027204u},            // eight corners per object
    {44, 4, 0x20027204u},             // depth pyramid and its previous frame
    {48, 16, 0x18027204u, true},      // packed bounds needing further testing
    {52, 0, 0x1800c004u, true, true}, // indirect arguments
    {56, 4, 0x18027204u, true}        // per-object classifications
}};

// Pyramids are packed in a single allocation, in dwords. Reject shifted
// levels: an address clamped to the whole allocation would still be able
// to overwrite a base-level sample before a neighboring group reads it.
inline bool DepthLevels(std::span<const U> table, bool base) {
    constexpr U start = 512 * 256, pitch = 43904;
    if (base) {
        if (table.size() != 21) return false;
        U k = start;
        for (U i=0; i<4; ++i) {
            if (table[i+8] != k || table[i+12] != k+pitch || table[i+16] != (512u >> i)) return false;
            k += start >> (2*(i+1));
        }
        return table[20] == 32;
    }
    if (table.size() != 14 || (table[4] != 174080u && table[4] != 174080u+pitch)) return false;
    U k = table[4];
    for (U i=0;i<5;++i) {
        // Each tiny mip occupies at least 64 dwords. Its rows are padded,
        // not tightly packed, even though only the first 2-8 pixels count.
        const U row = std::max(32u >> i, 64u >> (4-i));
        if (table[i+4] != k || table[i+9] != row) return false;
        k += std::max(64u,512u >> (2*i));
    }
    return true;
}

inline bool Valid(std::span<const U> words) {
    if (words.size() != 16 + rootWords) return false;
    const auto count = [&](U k) { return words[objectBuffers[k].offset + 2]; };
    const U objects = words[16 + 47], width = words[16 + 45], height = words[16 + 46];
    return count(0) > 0 && count(0) <= 65536 && objects <= 65536 && count(1) >= objects && count(1) <= 65536 &&
           count(2) >= objects * 8 && count(2) <= 65536 * 8 && count(3) > 0 && count(3) <= (1u << 23) &&
           count(4) >= objects && count(4) <= 65536 && count(5) == 16 && count(6) >= objects &&
           count(6) <= 65536 && width > 0 && height > 0 && width <= 4096 && height <= 4096 &&
           words[16 + 48] <= (65536 - 24) / 4;
}

// Each lane owns guest threads i and i+32. No cross-SIMD barrier or
// inactive hardware lane contributes to the guest ballots. This lowering is
// for one complete 64-thread wave, with uniform scalar control flow only.
class Emitter {
    static constexpr U invalid = ~0u, vcc = 106, exec = 126;
    using Tags = std::array<U, 128>;
    struct Region {
        U end;
        Tags entry;
        bool alternate = false;
    };
    Tags origin;
    std::vector<Region> stack;
    std::span<const Binding> slots;
    U words, seen{}, gdsReads{}, gdsWrites{};
    Pass pass;
    U pairLoads{}, depthLoads{}, depthStores{}, sharedWrites{}, sharedReads{};
    Text out;
    bool compared = false;
    bool record = false, mipOpened = false, mipLoop = false;
    bool Binning() const { return pass == Pass::Triangles; }
    bool Raster() const { return !BinSlots(pass).empty(); }
    bool Clip() const { return pass == Pass::Clipped; }
    bool Queue() const { return Raster() || Binning() || Clip(); }
    bool IsDepth() const { return pass == Pass::BaseDepth || pass == Pass::ReduceDepth; }
    static Text Num(U n) { return std::to_string(n) + "u"; }
    static Text S(U n) { return "s[" + Num(n) + "]"; }
    static Text V(U n, U half) { return "v[" + Num(half) + "][" + Num(n) + "]"; }
    static bool Reg(U r) { return r < 104 || r == vcc || r == vcc + 1; }
    static bool Pair(U r) { return !(r & 1) && (Reg(r) || r == exec); }
    static Text Src(U r, U literal, U h = 0) {
        if (Reg(r) || r == exec || r == exec + 1) return S(r);
        if (r >= 128 && r <= 192) return Num(r - 128);
        if (r >= 193 && r <= 208) return Num(192u - r);
        if (r >= 240 && r <= 247) {
            constexpr U value[] = {0x3f000000u, 0x3f800000u, 0x40000000u, 0x40800000u};
            return Num(value[(r - 240) / 2] | ((r & 1u) << 31));
        }
        if (r == 255) return Num(literal);
        if (r >= 256 && r < 288) return V(r - 256, h);
        return {};
    }
    void Put(const Text &t) { out += "    " + t + "\n"; }
    void Set(U r, const Text &x) {
        origin[r] = invalid;
        Put(S(r) + " = " + x + ";");
    }
    void SetPair(U r, const Text &low, const Text &high) {
        Put("{ uint l = " + low + ", h = " + high + ";");
        Set(r, "l");
        Set(r + 1, "h");
        Put("}");
    }
    U Tag(U r, U n) const {
        if (r + n > 104 || origin[r] == invalid) return invalid;
        for (U j = 1; j < n; ++j)
            if (origin[r + j] != origin[r] + j) return invalid;
        return origin[r];
    }
    bool Load(const Op &i) {
        const U dst = (i.lo >> 15) & 127u, base = ((i.lo >> 9) & 63u) * 2, offset = i.lo & 255u;
        if (pass == Pass::Refine && i.opcode == 10 && !(i.lo & 256u) && offset == 3 &&
            dst == 4 && base == 4 && Tag(base, 4) == 20 && !record && i.pc == 5) {
            // S_BUFFER_LOAD_DWORDX4 uses a byte offset. One rectangle per
            // group means all virtual lanes read the same four words.
            Put("if ((s[3]&15u) || s[3]/16u>=bytes[2]/16u) return;");
            for (U j=0; j<4; ++j)
                Set(dst+j, "b2[(s[3]>>2u)+" + Num(j) + "]");
            seen |= 2;
            record = true;
            return true;
        }
        if (Raster() && i.opcode >= 8 && i.opcode <= 11 && !(i.lo & 256u) && Reg(offset)) {
            // Uniform S_BUFFER_LOAD: byte-relative queue, triangle or
            // coarse depth read. Snapshot the byte offset for overlapping
            // SGPR destinations before consuming any of the source words.
            const U width = 1u << (i.opcode - 8);
            if (dst + width > 104 || dst % std::min(width, 4u)) return false;
            U k = 0;
            while (k < slots.size() && slots[k].offset != Tag(base, 4)) ++k;
            if (k == slots.size() || slots[k].writable || width*4 > slots[k].stride) return false;
            const auto name = std::to_string(k+1);
            Put("{uint offset=" + S(offset) + ", limit=bytes[" + name + "];");
            Put("if ((offset&3u) || limit<" + Num(width*4) + " || offset>limit-" + Num(width*4) + ") return;");
            for (U j=0; j<width; ++j) Set(dst+j, "b" + name + "[(offset>>2u)+" + Num(j) + "]");
            Put("}");
            seen |= 1u << k;
            return true;
        }
        if (i.opcode > 4 || !(i.lo & 256u)) return false;
        const U n = 1u << i.opcode;
        const bool mesh = (Binning() || Clip()) && Tag(base, 2) == 2;
        if (!mesh && Tag(base, 2) != 0) return false;
        if (offset+n > (mesh ? (Clip() ? 4u : meshWords) : words) || dst+n>104 || dst%std::min(n,4u)) return false;
        const U first = (mesh ? meshStart : 16u) + offset;
        for (U j = 0; j < n; ++j) {
            origin[dst + j] = first + j;
            Put(S(dst + j) + " = u[" + Num(first + j) + "];");
        }
        return true;
    }
    bool Scalar(const Op &i) {
        const U dst = (i.lo >> 16) & 127u, op = i.opcode, x = i.lo & 255u, y = (i.lo >> 8) & 255u;
        const auto a = Src(x, i.hi), b = Src(y, i.hi);
        if (a.empty()) return false;
        if (i.format == F::Sopc) {
            if (b.empty()) return false;
            if (((Binning() || Clip()) && op == 0) || (Clip() && op == 6))
                Put("cond = " + a + " == " + b + ";");
            else if (op == 1 || ((pass == Pass::Refine || Raster() || Clip()) && op == 7))
                Put("cond = " + a + " != " + b + ";");
            else if (Clip() && op==10) Put("cond = " + a + " < " + b + ";");
            else if (pass == Pass::Refine && op == 2)
                Put("cond = int(" + a + ") > int(" + b + ");");
            else if (pass == Pass::Refine && op == 8)
                Put("cond = " + a + " > " + b + ";");
            else return false;
            compared = true;
            return true;
        }
        if (i.format == F::Sop1) {
            if (op == 3 && (Reg(dst) || dst == 124)) {
                Set(dst, a);
                return true;
            }
            if (!Pair(x)) return false;
            if (op == 4 && Pair(dst)) {
                SetPair(dst, a, S(x + 1));
                return true;
            }
            if (!Reg(dst)) return false;
            const auto hi = S(x + 1);
            if (pass == Pass::Refine && op == 40 && x == exec && Pair(dst)) {
                SetPair(dst, S(exec), S(exec+1));
                SetPair(exec, "~0u", "~0u");
                compared = false;
            } else if (op == 36 && Pair(dst)) {
                Put("{uint lo=" + a + " & s[126],hi=" + hi + " & s[127];");
                SetPair(dst, S(exec), S(exec + 1));
                SetPair(exec, "lo", "hi");
                Put("}");
                compared = false;
            } else if (op == 16)
                Set(dst, "popcount(" + a + ") + popcount(" + hi + ")");
            else if (op == 20)
                Set(dst, a + " ? ctz(" + a + ") : (" + hi + " ? 32u+ctz(" + hi + ") : ~0u)");
            else
                return false;
            return true;
        }
        if (Queue() && !b.empty()) {
            if (Clip() && op==18 && Reg(dst)) {
                Set(dst, a+"^"+b);
                compared=false;
                return true;
            }
            if (Raster() && op==39 && Reg(dst) && y==255 && i.hi==0x80008u) {
                Set(dst, "("+a+">>8u)&255u");
                compared=false;
                return true;
            }
            if (Raster() && op==27 && Pair(dst) && Pair(x) && Pair(y)) {
                SetPair(dst, "~("+a+"|"+b+")", "~("+S(x+1)+"|"+S(y+1)+")");
                compared=false;
                return true;
            }
            if ((op==15 || op==17 || op==21 || op==23) && Pair(dst) && Pair(x) && Pair(y)) {
                const auto logic = [op](Text l, Text r) {
                    if (op == 21 || op == 23) r="~"+r;
                    return l + (op == 15 || op == 21 ? " & " : " | ") + r;
                };
                SetPair(dst,logic(a,b),logic(S(x+1),S(y+1)));
                compared=false;
                return true;
            }
            if (op==16 && Reg(dst)) {
                Set(dst,a+" | "+b);
                Put("cond=("+S(dst)+"!=0u);");
                compared=true;
                return true;
            }
            if (op==36 && x==136 && y==150 && Reg(dst)) {
                Set(dst,"255u<<22u");
                compared=false;
                return true;
            }
        }
        if ((pass == Pass::Refine || Queue()) && !b.empty() && Reg(dst)) {
            if (op == 10 && compared) {
                Set(dst, "cond ? " + a + " : " + b);
                return true;
            }
            if (op == 11 && compared && Pair(dst) && Pair(x) && y == 128) {
                SetPair(dst, "cond ? " + a + " : 0u", "cond ? " + S(x+1) + " : 0u");
                return true;
            }
            if (op == 17 && Pair(dst) && Pair(x) && Pair(y)) {
                SetPair(dst, a+"|"+b, S(x+1)+"|"+S(y+1));
                compared=false;
                return true;
            }
            if (op == 3 || op == 14 || op == 32) {
                if (op == 3) Set(dst, a+"-"+b);
                if (op == 14) Set(dst, a+"&"+b);
                if (op == 32) Set(dst, a+">>("+b+"&31u)");
                if (op == 14) Put("cond=("+S(dst)+"!=0u);");
                compared = op == 14;
                return true;
            }
        }
        if (pass != Pass::Objects && !b.empty()) {
            if (op == 15 && Pair(x) && Pair(y) && Pair(dst) && dst != exec) {
                SetPair(dst, a + "&" + b, S(x+1) + "&" + S(y+1));
                compared = false;
                return true;
            }
            // S_BFM_B32 defining M0 for a single LDS wave.
            if (op == 36 && dst == 124 && x == 129 && y == 144) {
                Set(dst, "65536u");
                compared = false;
                return true;
            }
        }
        if (b.empty() || !Reg(dst)) return false;
        compared = false;
        if (op == 2)
            Set(dst, a + "+" + b);
        else if (op == 30)
            Set(dst, a + " << (" + b + " & 31u)");
        else if (op == 38)
            Set(dst, a + "*" + b);
        else if (op == 31 && x == 129 && y == vcc && dst == vcc) {
            Put("{uint pos=s[106]&63u;");
            SetPair(dst, "pos<32 ? (1u<<(pos&31)) : 0u", "pos>=32 ? (1u<<(pos&31)) : 0u");
            Put("}");
        } else
            return false;
        return true;
    }
    bool Vector(const Op &i) {
        if (pass == Pass::Refine && i.format == F::Vop1 && i.opcode == 43) {
            // V_RCP_IFLAG_F32: reciprocal seed for corrected integer division.
            const U dst = (i.lo >> 17) & 255u;
            if (dst >= 32) return false;
            for (U h=0; h<2; ++h) {
                const auto a = Src(i.lo&511u, i.hi, h);
                if (a.empty()) return false;
                Put("if ("+S(exec+h)+"&bit) "+V(dst,h)+"=as_type<uint>(1.0f/dvF("+a+"));");
            }
            return true;
        }
        if (pass == Pass::Refine && i.format == F::Vop3 && (i.opcode == 374 || i.opcode == 296)) {
            const U dst = i.lo & 255, flags = (i.lo >> 8) & 127;
            const U x = i.hi & 511, y = (i.hi >> 9) & 511, z = (i.hi >> 18) & 511;
            const bool wide = i.opcode == 374;
            if (dst >= (wide ? 31u : 32u) || !Pair(flags) || flags == exec || (i.lo & 0x8000u) ||
                (i.hi >> 27) || (wide ? z != 128 : !Pair(z))) return false;
            Put("{");
            for (U h=0; h<2; ++h) {
                const auto a = Src(x,i.hi,h), b = Src(y,i.hi,h);
                if (a.empty() || b.empty()) return false;
                const auto id = std::to_string(h);
                if (wide) {
                    // The supported unsigned 64-bit MAD has a zero addend.
                    Put("uint lo"+id+"="+a+"*"+b+", hi"+id+"=dvMulHi("+a+","+b+");");
                    Put("uint flags"+id+"=0u;");
                } else {
                    Put("bool carry"+id+"=("+S(z+h)+"&bit)!=0u;");
                    Put("uint lo"+id+"="+a+"+"+b+"+uint(carry"+id+");");
                    Put("uint flags"+id+"=simd_or(("+S(exec+h)+"&bit) && ("+a+">~"+b+
                        " || (carry"+id+" && "+a+"==~"+b+")) ? bit : 0u);");
                }
            }
            for (U h=0; h<2; ++h) {
                const auto id=std::to_string(h);
                Put("if ("+S(exec+h)+"&bit) {"+V(dst,h)+"=lo"+id+";");
                if(wide)Put(V(dst+1,h)+"=hi"+id+";");
                Put("}");
            }
            SetPair(flags,"flags0","flags1");
            Put("}");
            return true;
        }
        // V_CVT_FLR_I32_F32: integer pixel minima, not floating-point truncation.
        if (i.format == F::Vop1 && i.opcode == 13) {
            const U dst = (i.lo >> 17) & 255u;
            for (U h = 0; h < 2; ++h) {
                auto x = Src(i.lo & 511u, i.hi, h);
                if (dst >= 32 || x.empty()) return false;
                Put("if (" + S(exec + h) + " & bit) " + V(dst, h) + "=dvInt(floor(dvF(" + x + ")));");
            }
            return true;
        }
        if (pass == Pass::Refine && i.format == F::Vop2 && i.opcode == 1) {
            // V_READLANE_B32 can address the VCC pair for the final sum.
            const U dst=(i.lo>>17)&255, source=i.lo&511, select=(i.lo>>9)&255;
            if (!Reg(dst) || source<256 || source>=288 || select<128 || select>=192) return false;
            const U lane=select-128;
            Set(dst,"simd_shuffle("+V(source-256,lane/32)+",ushort("+Num(lane%32)+"))");
            return true;
        }
        const auto v = direct::DecodeVector(i);
        if (!v) return false;
        using Form = direct::VectorForm;
        if (v->form == Form::ReadLane && (pass == Pass::ReduceDepth || pass == Pass::Refine)) {
            if (!Reg(v->dst) || v->src[0] < 256 || v->src[0] >= 288 ||
                v->src[1] < 128 || v->src[1] >= 192) return false;
            const U lane = v->src[1] - 128;
            Set(v->dst, "simd_shuffle(" + V(v->src[0]-256, lane/32) +
                        ",ushort(" + Num(lane%32) + "))");
            return true;
        }
        if (v->form == Form::ReadFirstLane) {
            if (!Reg(v->dst) || v->src[0] < 256 || v->src[0] >= 288) return false;
            Put("{uint m=s[126]?s[126]:s[127];");
            Set(v->dst, "simd_or((bit & (m & (0u-m))) ? (s[126] ? " + V(v->src[0] - 256, 0) + " : " +
                            V(v->src[0] - 256, 1) + ") : 0u)");
            Put("}");
            return true;
        }
        const bool value = v->dst != 0xffff, test = v->mask_dst != 0xffff;
        if (value && (v->dst < 256 || v->dst >= 288)) return false;
        if (test && (!Pair(v->mask_dst) || v->mask_dst == exec)) return false;
        if (v->writes_exec && !test) return false;
        Put("{");
        for (U h = 0; h < 2; ++h) {
            std::array<Text, 3> src{};
            for (U j = 0; j < v->count; ++j) {
                src[j] = Src(v->src[j], i.hi, h);
                if (src[j].empty()) return false;
            }
            Text mask;
            if (v->mask_src != 0xffff) {
                if (!Pair(v->mask_src)) return false;
                mask = "((" + S(v->mask_src + h) + " & bit) != 0u)";
            }
            direct::VectorExpr expr;
            if (v->form == Form::Normal)
                expr = direct::EmitVector(i, src, mask);
            else if (v->form == Form::MaskCountLow)
                expr.value = "popcount(" + src[0] + (h ? ")" : " & (bit-1u))") + " + " + src[1];
            else if (v->form == Form::MaskCountHigh)
                expr.value = h ? "popcount(" + src[0] + " & (bit-1u)) + " + src[1] : src[1];
            else
                return false;
            if (value == expr.value.empty() || test == expr.mask.empty() || (!value && !test)) return false;
            auto suffix = std::to_string(h);
            if (value) Put("uint result" + suffix + " = " + expr.value + ";");
            if (test)
                Put("uint mask" + suffix + " = simd_or((" + S(exec + h) + " & bit) && (" + expr.mask +
                    ") ? bit : 0u);");
        }
        if (value)
            for (U h = 0; h < 2; ++h)
                Put("if (" + S(exec + h) + " & bit) " + V(v->dst - 256, h) + " = result" + std::to_string(h) +
                    ";");
        if (test) SetPair(v->mask_dst, "mask0", "mask1");
        if (v->writes_exec) SetPair(exec, "mask0", "mask1");
        Put("}");
        return true;
    }
    bool Share(const Op &i) {
        const U off = i.lo & 65535u, a = i.hi & 255u, b = (i.hi >> 8) & 255u, d = i.hi >> 24;
        if (a >= 32 || b >= 32 || d >= 32 || ((i.hi & 0xff0000u) && i.opcode != 14) ||
            (i.lo & 0x10000u)) return false;
        const bool global = i.lo & 0x20000u;
        if (i.opcode == 53 && !global && !b && (off & 0x83ffu) == 31u) {
            for (U h = 0; h < 2; ++h) {
                Put("{uint x=simd_shuffle_xor(" + V(a, h) + ", ushort(" + Num(off >> 10) + "));");
                Put("if (" + S(exec + h) + " & bit) " + V(d, h) + "=x;}");
            }
            return true;
        }
        if (Clip() && !global) {
            // The two ping-pong halves of LDS each hold eight float4s.
            // All 32 hardware lanes must complete the previous access
            // before a different lane can reuse its slot.
            const bool store = i.opcode==13;
            if ((off&3u) || off>12 || (store ? d!=0 : i.opcode!=54 || b || !sharedWrites)) return false;
            if (store) ++sharedWrites;
            else ++sharedReads;
            Put("if (s[126]&bit) {uint a="+V(a,0)+";bool ok=!(a&3u) && a<"+Num(256-off)+";");
            const auto place="lds[(a+"+Num(off)+")>>2u]";
            if (store) Put("if (ok) "+place+"="+V(b,0)+";");
            else Put(V(d,0)+"=ok ? "+place+" : 0u;");
            Put("} simdgroup_barrier(mem_flags::mem_threadgroup);");
            return true;
        }
        if (pass == Pass::BaseDepth && !global) {
            const U c = (i.hi >> 16) & 255u;
            const bool store = i.opcode == 14;
            if (store) {
                if (sharedWrites || sharedReads || d || off != 0x4000 || c >= 32 || b >= 32) return false;
                ++sharedWrites;
            } else {
                if (i.opcode != 55 || !sharedWrites || b || c || d >= 31 ||
                    (off != 0x0100 && off != 0x4140)) return false;
                ++sharedReads;
            }
            for (U h=0; h<2; ++h) {
                Put("if (" + S(exec+h) + " & bit) {uint a=" + V(a,h) + ";");
                if (!store) Put("uint p=0u, q=0u;");
                for (U j=0; j<2; ++j) {
                    const U o = (off >> (8*j)) & 255u;
                    const auto word = "lds[(a>>2u)+" + Num(o) + "]";
                    const auto action = store ? word + "=" + V(j ? c : b,h)
                                              : Text(j ? "q=" : "p=") + word;
                    Put("if (!(a&3u) && a<" + Num(4*(128-o)) + ") " + action + ";");
                }
                if (!store) Put(V(d,h) + "=p;" + V(d+1,h) + "=q;");
                Put("}");
            }
            if (store) Put("simdgroup_barrier(mem_flags::mem_threadgroup);");
            return true;
        }
        if (IsDepth() || !global || (off & 3u)) return false;
        if (i.opcode == 54 && !b)
            ++gdsReads;
        else if (i.opcode == 32 || (Queue() && i.opcode==0 && !d))
            ++gdsWrites;
        else
            return false;
        for (U h = 0; h < 2; ++h) {
            Put("if (" + S(exec + h) + " & bit) {uint a=" + V(a, h) + ";");
            const auto place = "&gds[(a+" + Num(off) + ")>>2u]";
            const auto expr = i.opcode == 54 ? "atomic_load_explicit(" + place + ",memory_order_relaxed)"
                                             : "atomic_fetch_add_explicit(" + place + ", " + V(b, h) +
                                                   ",memory_order_relaxed)";
            const auto valid = "!(a&3u) && a<" + Num(65536u - off);
            if (i.opcode==0) Put("if (" + valid + ") (void)" + expr + ";}");
            else Put(V(d, h) + " = " + valid + " ? " + expr + " : 0u;}");
        }
        return true;
    }
    bool Buffer(const Op &i) {
        const U op = i.opcode, base = ((i.hi >> 16) & 31u) * 4, addr = i.hi & 255u, data = (i.hi >> 8) & 255u,
                off = i.lo & 4095u;
        const bool add = op == 50, write = op >= 28 && op <= 31;
        const bool maximum = Raster() && op == 64;
        if ((!add && !maximum && !write && (op < 12 || op > 15)) || (off & 3u) || addr >= 32 || (i.hi >> 21) != 1024 ||
            (i.lo & 0x02038000u))
            return false;
        const U reg = Tag(base, 4);
        // The packed float2 base and float scalar mips are two views of
        // the same guest allocation. Use one Metal resource, not two
        // writable aliases. Keep the input's own stride and extent.
        const bool pair = pass == Pass::BaseDepth && reg == 16;
        if (pair && (op != 13 || off || depthStores)) return false;
        if (IsDepth() && !pair) {
            if (off || (op != 28 && (op != 12 || pass == Pass::BaseDepth))) return false;
            if (write) ++depthStores;
            else if (depthStores) return false;
            else ++depthLoads;
        }
        if (pair) ++pairLoads;
        U k = 0;
        while (k < slots.size() && !pair && slots[k].offset != reg)
            ++k;
        if (k == slots.size()) return false;
        auto slot = slots[k];
        if (pair) {slot.stride = 8;slot.writable=false;}
        const bool reduceRead = pass == Pass::ReduceDepth && op == 12;
        const bool depthAtomic = k == 1 && (pass == Pass::Middle || pass == Pass::Fine);
        if (depthAtomic) {
            if (off || (!maximum && (op != 12 || pass != Pass::Middle)) ||
                bool(i.lo & 0x4000u) != (maximum && pass == Pass::Middle)) return false;
        } else if (maximum || add != slot.atomic || ((write || add) != slot.writable && !reduceRead) ||
                   (i.lo & 0x4000u)) return false;
        const U mode = (i.lo >> 12) & 3;
        if (mode != (slot.stride ? 2u : 0u)) return false;
        constexpr U widths[] = {1, 2, 4, 3};
        const U n = add ? 1 : widths[op & 3];
        if (data + n > 32 || (slot.stride && off + n * 4 > slot.stride)) return false;
        const auto name = std::to_string(k + 1), bytes = "bytes[" + name + "]";
        seen |= 1u << k;
        for (U h = 0; h < 2; ++h) {
            Put("if (" + S(exec + h) + " & bit) {");
            if (mode == 2) {
                Put("uint idx=" + V(addr, h) + ";");
                Put("bool ok=idx<" + bytes + "/" + Num(slot.stride) +
                    (pair ? " && idx<65536u" : "") + ";");
                Put("uint q=idx*" + Num(slot.stride / 4) + "+" + Num(off / 4) + ";");
            } else {
                Put("bool ok=" + bytes + ">=" + Num(off + 4 * n) + ";");
                Put("uint q=" + Num(off / 4) + ";");
            }
            for (U j = 0; j < n; ++j) {
                const auto target = "b" + name + "[q+" + Num(j) + "]", r = V(data + j, h);
                if (depthAtomic) {
                    // BUFFER_ATOMIC_FMAX compares floating values, not the
                    // bit representations. GLC requests the old depth.
                    Put("{uint old=0u; if (ok) {");
                    Put("old=atomic_load_explicit(&"+target+",memory_order_relaxed);");
                    if (maximum) {
                        Put("do {uint value=as_type<uint>(fmax(as_type<float>(old),as_type<float>("+r+")));");
                        Put("if (atomic_compare_exchange_weak_explicit(&"+target+", &old, value, "
                            "memory_order_relaxed, memory_order_relaxed)) break;} while (true);");
                    }
                    Put("}");
                    if (!maximum || (i.lo & 0x4000u)) Put(r+"=old;");
                    Put("}");
                } else if (add)
                    Put("if(ok) atomic_fetch_add_explicit(&" + target + ", " + r + ", memory_order_relaxed);");
                else if (write)
                    Put("if(ok) " + target + "=" + r + ";");
                else
                    Put(r + "=ok ? " + target + " : 0u;");
            }
            Put("}");
        }
        return true;
    }
    // The rectangle fits one wave when (x1-x0+1)*(y1-y0+1)<=64.
    // Check the actual decoded induction, packed-corner extraction and
    // comparison before admitting the only backwards branch in this pass.
    static bool MipRecurrence(std::span<const U> code) {
        const auto matches = [&](U pc, F form, U op, U dst, U x, U y) {
            const auto i = direct::Decode(code, pc);
            return i && i->format == form && i->opcode == op &&
                   ((i->lo >> 16) & 127u) == dst && (i->lo & 255u) == x &&
                   (form == F::Sop1 || ((i->lo >> 8) & 255u) == y);
        };
        const auto alu = [&](U pc, U op, U dst, U x, U y) {return matches(pc, F::Sop2, op, dst, x, y);};
        const auto cmp = direct::Decode(code,24);
        const auto exit = direct::Decode(code,25);
        const auto back = direct::Decode(code,27);
        return alu(3,30,3,3,132) && matches(6,F::Sop1,3,16,128,0) &&
               alu(8,14,3,4,255) && code[9] == 65535 && alu(10,32,10,4,144) &&
               alu(11,14,11,5,255) && code[12] == 65535 && alu(13,32,12,5,144) &&
               alu(14,32,vcc,11,16) && alu(15,32,13,3,16) && alu(16,3,14,vcc,13) &&
               alu(17,32,vcc,12,16) && alu(18,32,15,10,16) && alu(19,3,8,vcc,15) &&
               alu(20,2,9,16,129) && alu(21,2,vcc+1,8,129) &&
               alu(22,38,vcc,14,vcc+1) && (alu(23,2,vcc,vcc,vcc+1) || alu(23,2,vcc,vcc+1,vcc)) &&
               cmp && cmp->format==F::Sopc && cmp->opcode==8 && (cmp->lo&255u)==vcc &&
               ((cmp->lo>>8)&255u)==128u+64u &&
               exit && exit->format==F::Sopp && exit->opcode==4 && (exit->lo&65535u)==2 &&
               matches(26,F::Sop1,3,16,9,0) && back && back->format==F::Sopp &&
               back->opcode==2 && std::int16_t(back->lo & 65535u)==-14;
    }
    // Two nested loops over the screen bins. Each backedge advances its
    // own induction register. Break destinations are the respective merge
    // points, even when a wave exits before reaching any store.
    bool BinRecurrence(std::span<const U> code) const {
        const U shift=Clip() ? 342 : 0;
        for (U k=0; k<2; ++k) {
            const U r=Clip() ? (k ? 23u : 5u) : 26+k;
            const U start=(k ? 744 : 730)-shift, cmp=(k ? 747 : 735)-shift;
            const auto init=direct::Decode(code,(k ? 743 : 727)-shift);
            const auto test=direct::Decode(code,cmp);
            const auto step=direct::Decode(code,(k ? 796 : 803)-shift);
            const U edge=(k ? 798 : 804)-shift;
            const auto back=direct::Decode(code,edge);
            if (!init || init->format!=F::Sop1 || init->opcode!=3 ||
                ((init->lo>>16)&127u)!=r || (init->lo&255u)!=128 ||
                !test || test->format!=F::Vopc || test->opcode!=129 ||
                (test->lo&511u)!=r || ((test->lo>>9)&255u)!=(Clip()?17u:19u)-k ||
                !step || step->format!=F::Sop2 || step->opcode!=2 ||
                ((step->lo>>16)&127u)!=r || (step->lo&255u)!=r || ((step->lo>>8)&255u)!=192 ||
                !back || back->format!=F::Sopp || back->opcode!=2 ||
                std::int16_t(back->lo&65535u)!=int(start)-int(edge+1)) return false;
        }
        return true;
    }
    static bool ClipRecurrence(std::span<const U> code) {
        // The clipper branches to a physically trailing loop body. Its
        // three unconditional branches must return, skip the loop when
        // done, and advance through exactly five planes respectively.
        const auto instruction=[&](U pc, F format, U op, U value) {
            const auto i=direct::Decode(code,pc);
            return i && i->format==format && i->opcode==op && i->words==1 &&
                   (i->lo&0xffffu)==value;
        };
        return code.size()==687 && instruction(26,F::Sop1,3,(3u<<8)|128u) &&
               ((code[26]>>16)&127u)==19 && instruction(30,F::Sopc,10,(133u<<8)|19u) &&
               instruction(31,F::Sopp,5,503-32) && instruction(502,F::Sopp,2,686-503) &&
               instruction(591,F::Sopp,4,686-592) && instruction(683,F::Sop2,2,(129u<<8)|19u) &&
               ((code[683]>>16)&127u)==19 && instruction(685,F::Sopp,2,U(30-686)&65535u);
    }
    U rowDepth{}, columnDepth{}, binExits{};
    bool Branch(const Op &i, U end) {
        const U op = i.opcode;
        if (op == 0 || op == 12) return true;
        const U next = i.pc + 1, target = next + (i.lo & 65535);
        if (pass == Pass::Refine && mipOpened && i.pc == 25 && op == 4 && target == 28 && compared && stack.empty()) {
            Put("if (!cond) break;");
            return true;
        }
        if (pass == Pass::Refine && mipOpened && i.pc == 27 && op == 2 && std::int16_t(i.lo&65535u)==-14 && stack.empty()) {
            Put("}");
            mipLoop = true;
            return true;
        }
        if (Clip() && i.pc==591 && op==4 && target==end && compared) {
            Put("if (!cond) return;");
            return true;
        }
        const U adjustment = Clip() ? 342 : 0;
        const U logical = i.pc + adjustment;
        if ((Binning() || Clip()) && logical>=730 && logical<=804) {
            const bool column=logical>=744 && logical<799;
            const U depth=column ? columnDepth : rowDepth;
            if (op==2) {
                if (stack.size()!=depth || logical!=(column ? 798u : 804u)) return false;
                Put("}");
                return true;
            }
            if (op==8 && target+adjustment==(column ? 799u : 805u)) {
                if (stack.size()!=depth) return false;
                ++binExits;
                Put("if (!(s[126] | s[127])) break;");
                return true;
            }
            if (target+adjustment>(column ? 798u : 804u)) return false;
        }
        if (target <= next || target > end) return false;
        if ((Raster() || Clip()) && op == 5 && target == end && compared && i.pc == 3) {
            Put("if (cond) return;");
            return true;
        }
        if (op == 8 && target == end) {
            Put("if (!(s[126] | s[127])) return;");
            return true;
        }
        if (op == 2) {
            if (stack.empty() || stack.back().alternate || stack.back().end != next ||
                (stack.size() > 1 && target > stack[stack.size() - 2].end))
                return false;
            auto &scope = stack.back();
            scope = {target, std::exchange(origin, scope.entry), true};
            Put("} else {");
            return true;
        }
        if (stack.size() >= 16 || (!stack.empty() && stack.back().end < target)) return false;
        if (op == 4 && compared)
            Put("if (cond) {");
        else if (op == 6)
            Put("if (s[106] | s[107]) {");
        else if (op == 7)
            Put("if (!(s[106] | s[107])) {");
        else if (op == 8)
            Put("if (s[126] | s[127]) {");
        else
            return false;
        stack.push_back({target, origin, false});
        return true;
    }

    bool Emit(const Op &i, U end) {
        switch (i.format) {
        case F::Sopp:
            return Branch(i, end);
        case F::Sopk:
            if (Clip() && i.opcode==12 && i.pc==2 && ((i.lo>>16)&127u)==5 && (i.lo&65535u)==300) {
                Put("cond = s[5] >= 300u;");
                compared=true;
                return true;
            }
            if (Raster() && i.opcode==12 && i.pc==2 && ((i.lo>>16)&127u)==3 &&
                (i.lo&65535u)==InputCapacity(pass)) {
                Put("cond = s[3] >= "+Num(InputCapacity(pass))+";");
                compared=true;
                return true;
            }
            if (Queue() && i.opcode==0 && Reg((i.lo>>16)&127u)) {
                Set((i.lo>>16)&127u,Num(U(std::int16_t(i.lo&65535u))));
                return true;
            }
            if (pass != Pass::Refine || i.opcode != 14 || !Reg((i.lo >> 16) & 127u)) return false;
            Put("cond = "+S((i.lo>>16)&127u)+" <= "+Num(i.lo&65535u)+";");
            compared = true;
            return true;
        case F::Sopc:
        case F::Sop1:
        case F::Sop2:
            return Scalar(i);
        case F::Vop1:
        case F::Vop2:
        case F::Vop3:
        case F::Vopc:
            return Vector(i);
        case F::Smrd:
            return Load(i);
        case F::Mubuf:
            return Buffer(i);
        case F::Ds:
            return Share(i);
        default:
            return false;
        }
    }

  public:
    Emitter(std::span<const Binding> layout, U table, Pass kind = Pass::Objects)
        : slots(layout), words(table), pass(kind) {}
    bool Build(std::span<const U> code, Text &body, Text &error) {
        if (code.size() < 3 || (Binning() ? code.size()!=863 || slots.size()!=triangleBuffers.size()
                                          : Clip() ? !ClipRecurrence(code) || slots.size()!=clippedBuffers.size()
                                          : code.size()>600 || slots.empty() || slots.size()>8) ||
            code.back() != 0xbf810000u)
            return false;
        const auto first = direct::Decode(code, 0);
        if (!first || !visibility::Header(*first)) return false;
        origin.fill(invalid);
        origin[0] = 0;
        origin[1] = 1;
        if (pass == Pass::BaseDepth) Put("threadgroup uint lds[128];");
        Put((pass == Pass::ReduceDepth || Raster()) ? "const uint lane=lid.x + 8u*lid.y;" : "const uint lane=lid.x;");
        Put("if (width!=32u || lane>=32u) return;");
        Put("uint s[128]={}, v[2][32]={};");
        Put("bool cond=false;");
        Put("const uint bit=1u << lane;");
        Put("s[126]=~0u;s[127]=~0u; s[0]=u[0];s[1]=u[1];");
        if (Clip()) {
            Put("threadgroup uint lds[64];");
            Put("if (group.y || group.z || group.x>=300u) return;");
            Put("lds[lane]=lds[lane+32u]=0u; simdgroup_barrier(mem_flags::mem_threadgroup);");
            Put("s[127]=0u;");
        }
        if (Binning() || Clip()) {
            origin[2]=2; origin[3]=3;
            Put("s[2]=u[2]; s[3]=u[3]; s[4]=u[4]; s[5]=group.x;");
        } else Put(!IsDepth() ? "s[2]=u[2];s[3]=group.x;" : "s[2]=group.x;s[3]=group.y;");
        if (pass == Pass::Refine) {
            if (code.size()!=343) return false;
            // The count of groups is a GPU-written argument. Guard it in
            // the shader before using it as a queue offset.
            Put("if (group.y || group.z || group.x>=bytes[2]/16u) return;");
        }
        if (Raster()) Put("if (group.y || group.z || group.x>=bytes[1]/16u) return;");
        if (pass == Pass::ReduceDepth || Raster())
            Put("v[0][0]=v[1][0]=lid.x; v[0][1]=lid.y;v[1][1]=lid.y+4u;");
        else
            Put("v[0][0]=lane; v[1][0]=lane+32u;");
        Set(107, Num(first->hi));
        const U end = static_cast<U>(code.size() - 1);
        U pc = first->words;
        U clipStage=0;
        for (; pc <= end;) {
            while (!stack.empty() && stack.back().end == pc) {
                for (U j = 0; j < origin.size(); ++j)
                    if (origin[j] != stack.back().entry[j]) origin[j] = invalid;
                stack.pop_back();
                Put("}");
            }
            if (!stack.empty() && stack.back().end < pc) return false;
            if (pc == end) break;
            if (Clip()) {
                if (pc==30) {
                    if (!stack.empty()) return false;
                    Put("for (uint plane=0; ; ++plane) { if (plane>5u) return;");
                } else if (pc==31) {
                    if (clipStage || !compared || !stack.empty()) return false;
                    clipStage=1;
                    Put("if (!cond) break;");
                    pc=503;
                    continue;
                } else if (pc==685) {
                    if (clipStage!=1 || !stack.empty()) return false;
                    clipStage=2;
                    Put("}");
                    pc=32;
                    continue;
                } else if (pc==502) {
                    if (clipStage!=2 || !stack.empty()) return false;
                    clipStage=3;
                    pc=end;
                    continue;
                }
            }
            if ((Binning() && pc==730) || (Clip() && pc==388)) {
                if (!BinRecurrence(code)) return false;
                rowDepth=U(stack.size());
                Put("for (uint row=0u; ; ++row) { if (row>32u) return;");
            }
            if ((Binning() && pc==744) || (Clip() && pc==402)) {
                columnDepth=U(stack.size());
                Put("for (uint col=0u; ; ++col) { if (col>64u) return;");
            }
            if (pass == Pass::Refine && pc == 14) {
                // Four packed 16-bit corners converge after at most 16 shifts.
                // Prove an unmodified lod recurrence before lowering the backedge.
                if (!record || !stack.empty() || !MipRecurrence(code)) return false;
                mipOpened = true;
                Put("for(uint mipStep=0u; ; ++mipStep){ if(mipStep>16u) return;");
            }
            auto inst = direct::Decode(code, pc);
            if (!inst || !Emit(*inst, end)) {
                error = "Direct object bounds rejected at word " + std::to_string(pc);
                return false;
            }
            pc += inst->words;
        }
        if (pc != end || !stack.empty() || seen != (1u << slots.size()) - 1u) return false;
        if (Binning()) {
            if (gdsReads || gdsWrites!=10 || binExits!=6 || !rowDepth || !columnDepth) return false;
        } else if (Clip()) {
            if (clipStage!=3 || gdsReads || gdsWrites!=6 || sharedWrites!=4 || sharedReads!=18 ||
                binExits!=6 || !rowDepth || !columnDepth) return false;
        } else if (Raster()) {
            if (pass==Pass::Middle ? gdsReads!=1 || gdsWrites!=3 : gdsReads || gdsWrites!=1) return false;
        } else if (!IsDepth() && (!gdsReads || gdsWrites != 1)) return false;
        if (pass == Pass::Refine && (!record || !mipLoop)) return false;
        if (pass == Pass::BaseDepth && (pairLoads != 2 || depthStores != 8 ||
            sharedReads != 4 || sharedWrites != 1)) return false;
        if (pass == Pass::ReduceDepth && (depthLoads != 4 || depthStores != 4)) return false;
        body = std::move(out);
        return true;
    }
};
} // namespace armgt::metal::bounds
