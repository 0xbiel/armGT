#pragma once

#include "metal_direct_compute.h"
#include "metal_direct_packed_filter.h"

#include <armgt/direct/decode.hpp>
#include <armgt/direct/vector.hpp>
#include <armgt/guest_memory_map.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace armgt::metal {
namespace mip_tail {

using U = std::uint32_t;
using direct::Format;
using direct::Instruction;
static constexpr U kCount = 256;
static constexpr U kReg = 28;
static constexpr U kScalar = 40;
enum class Kind : std::uint8_t { Undefined, Constant, Root, Descriptor, Pixel, Exec };
struct Value {
    U n = 0;
    std::uint8_t partial = 0;
    Kind kind = Kind::Undefined;
    std::uint8_t level = 0, component = 0;
    static constexpr Value Const(U n) { return {n, 0, Kind::Constant}; }
    static constexpr Value Label(U x, U y, U level, U c) {
        return {x | (y << 8), 0, Kind::Pixel, std::uint8_t(level), std::uint8_t(c)};
    }
    bool IsConstant() const { return kind == Kind::Constant; }
    bool operator==(const Value&) const = default;
};
// Do not match on hash or code length alone. Symbolically run all 256
// local IDs and track provenance through the guest LDS and EXEC masks.
// A result is accepted only if every mip texel is a proven reduction
// of the previous level before storage rounding, written exactly once.
class Proof {
public:
    static bool Matches(std::span<const U> code) { return Proof{}.Check(code); }

private:
    using Mask = std::bitset<kCount>;
    std::array<Value, kScalar> scalar{};
    std::array<Value, 2> vcc{};
    std::vector<std::array<Value, kReg>> lane{kCount};
    std::array<Value, 1024> lds{};
    std::bitset<1024> modified;
    std::array<std::bitset<1024>, 6> written;

    Mask active, pred, prev;
    U saved = 0, restore_at = 0, cycles = 0;
    bool compared = false, m0 = false;
    bool expect_branch = false;
    struct Counter {
        U issued{}, ready{};
        void Wait(U count) {
            if (issued > count) ready = std::max(ready, issued - count);
        }
    } vm, lgkm;
    // Block reads or rewrites of in-flight destinations. A WAITCNT
    // permits at most the specified number of newer requests.
    std::array<U, kReg> vm_read{}, lds_read{};
    std::array<U, kScalar> s_read{};
    U last_store{};
    bool Available(U r) const { return r < kReg && vm_read[r] <= vm.ready && lds_read[r] <= lgkm.ready; }
    Value Literal(U src, U extra) const {
        if (src < kScalar) return s_read[src] <= lgkm.ready ? scalar[src] : Value{};
        if (src == 106 || src == 107) return vcc[src - 106];
        if (src >= 128 && src <= 192) return Value::Const(src - 128);
        if (src >= 193 && src <= 208) return Value::Const(192u - src);
        if (src == 255) return Value::Const(extra);
        return {};
    }
    bool Scalar(Instruction i) {
        const U op = i.opcode, dst = (i.lo >> 16) & 127u, a = i.lo & 255u, b = (i.lo >> 8) & 255u;
        // Only direct dwordx8/16 image descriptor loads from the two user SGPRs.
        if (i.format == Format::Smrd) {
            const U to = (i.lo >> 15) & 127u;
            if ((op != 3 && op != 4) || (i.lo & 0x7f00u) != 0x100u || a + (1u << op) > 56 ||
                to + (1u << op) > kScalar || (a & 7u) || scalar[0].kind != Kind::Root || scalar[1].kind != Kind::Root)
                return false;
            ++lgkm.issued;
            for (U j = 0; j < (1u << op); ++j) {
                if (s_read[to + j] > lgkm.ready) return false;
                scalar[to + j] = {a + j, 0, Kind::Descriptor};
                s_read[to + j] = lgkm.issued;
            }
            return true;
        }
        if (i.format == Format::Sop1 && op == 36) {
            if (saved || a != 106 || !compared || dst != 106) return false;
            vcc[0] = vcc[1] = {0, 0, Kind::Exec};
            prev = active;
            active &= pred;
            saved = dst;
            compared = false;
            expect_branch = true;
            return true;
        }
        if (i.format == Format::Sop1 && op == 4) {
            if (!saved || a != saved || dst != 126 || restore_at != i.pc || vcc[0].kind != Kind::Exec ||
                vcc[1].kind != Kind::Exec)
                return false;
            active = prev;
            saved = restore_at = 0;
            compared = false;
            return true;
        }
        Value r{};
        if (i.format == Format::Sopk && op == 0) r = Value::Const(static_cast<U>(static_cast<std::int16_t>(i.lo)));
        if (i.format == Format::Sop1 && op == 3) r = Literal(a, i.hi);
        if (i.format == Format::Sop2) {
            Value x = Literal(a, i.hi), y = Literal(b, i.hi);
            if (!x.IsConstant() || !y.IsConstant()) return false;
            if (op == 30) r = Value::Const(x.n << (y.n & 31));
            if (op == 36) r = Value::Const(((1u << (x.n & 31)) - 1) << (y.n & 31));
        }
        if (!r.IsConstant()) return false;
        if (dst == 106 || dst == 107) {
            vcc[dst - 106] = r;
            compared = false;
            return true;
        }
        if (dst >= kScalar && dst != 124) return false;
        if (dst == 124) {
            m0 = (r.n == 65536);
            return m0;
        }
        if (s_read[dst] > lgkm.ready) return false;
        scalar[dst] = r;
        return true;
    }
    // Recognize only S_WAITCNT, S_BARRIER, S_CBRANCH_EXECZ and ENDPGM.
    bool Control(Instruction i, U words) {
        if (i.opcode == 1) return i.lo == 0xbf810000u && i.pc + 1 == words && !saved;
        if (i.opcode == 12) {
            if (i.lo & 0xf080u) return false;
            vm.Wait(i.lo & 15);
            lgkm.Wait((i.lo >> 8) & 15);
            return true;
        }
        if (i.opcode == 10) {
            if (i.lo != 0xbf8a0000u || saved || cycles >= 4 || last_store > lgkm.ready ||
                modified.count() != (512u >> (2 * cycles)) || written[cycles + 1].count() != (256u >> (2 * cycles)))
                return false;
            ++cycles;
            modified.reset();
            return true;
        }
        if (i.opcode != 8 || !expect_branch || active.none()) return false;
        expect_branch = false;
        // The first conditional ends the other three waves. Later masks
        // only narrow this one wave, with a matching EXEC restore or end.
        if (cycles == 1 && !saved) {
            if (active.count() != 64) return false;
            for (U j = 0; j < 64; ++j)
                if (!active[j]) return false;
        } else if (cycles == 4 && !saved) {
            if (active.count() != 1) return false;
        } else if (!saved || cycles < 2 || cycles > 3 || active.count() != (256u >> (2 * cycles))) return false;
        U target = i.pc + 1 + (i.lo & 65535u);
        if (target >= words) return false;
        if (saved) {
            if (restore_at) return false;
            restore_at = target;
        } else if (target != words - 1) return false;
        return true;
    }
    // The guest reduces each 2x2 quad in raster order as (((A+B)+C)+D).
    // Keep the packed top-left coordinate until the final multiply by 1/4.
    bool Combine(Value a, Value b, Value& out) {
        constexpr std::array<U, 3> delta{1, 256, 257};
        if (a.kind != Kind::Pixel || b.kind != Kind::Pixel || a.component != b.component || a.level != b.level ||
            a.level >= 6 || (a.n & 257) || b.partial || a.partial >= delta.size() || a.n + delta[a.partial] != b.n)
            return false;
        ++a.partial;
        out = a;
        return true;
    }
    bool Scale(Value a, Value b, Value& out) {
        if (a != Value::Const(std::bit_cast<U>(0.25f)) || b.kind != Kind::Pixel || b.partial != 3) return false;
        b.partial = 0;
        b.n >>= 1; // Both coordinates were even.
        ++b.level;
        out = b;
        return true;
    }
    bool Vector(Instruction i) {
        const U op = i.opcode;
        const bool mad = i.format == Format::Vop3;
        const bool cmp = i.format == Format::Vopc;
        auto v = direct::DecodeVector(i);
        if (mad) {
            // V_MAD_U32_U24, without input or result modifiers.
            if (op != 323 || i.lo & 0x1ff00u || i.hi >> 27) return false;
            v.emplace();
            v->dst = 256 + (i.lo & 255);
            v->count = 3;
            for (U j = 0; j < 3; j++) v->src[j] = (i.hi >> (9 * j)) & 511;
        }
        if (!v || (!cmp && (v->dst < 256 || v->dst >= 256 + kReg)) ||
            (cmp && (v->mask_dst != 106 || (op != 196 && op != 210 && op != 212))))
            return false;
        if (!cmp && !Available(v->dst - 256)) return false;
        for (U j = 0; j < v->count; ++j)
            if (v->src[j] >= 256 && !Available(v->src[j] - 256)) return false;
        if (cmp) pred.reset();
        for (U t = 0; t < kCount; ++t)
            if (active[t]) {
                auto& reg = lane[t];
                auto read = [&](U s) { return s >= 256 && s < 256 + kReg ? reg[s - 256] : Literal(s, i.hi); };
                Value a = read(v->src[0]), b = read(v->src[1]), r{};
                if (!mad && i.format == Format::Vop2 && (op == 3 || op == 8)) {
                    if (!(op == 3 ? Combine(a, b, r) : Scale(a, b, r))) return false;
                } else {
                    if (!a.IsConstant() || (v->count >= 2 && !b.IsConstant())) return false;
                    if (cmp) {
                        pred[t] = (op == 210 ? a.n == b.n : a.n > b.n);
                        continue;
                    }
                    if (mad) {
                        const Value c = read(v->src[2]);
                        if (!c.IsConstant()) return false;
                        r = Value::Const((a.n & 0xffffffu) * (b.n & 0xffffffu) + c.n);
                    } else if (i.format == Format::Vop1) {
                        if (op == 1) r = a;
                        if (op == 6 && a.n < 65536) r = Value::Const(std::bit_cast<U>(float(a.n)));
                    } else if (i.format == Format::Vop2) {
                        if (op == 20) r = Value::Const(std::max(a.n, b.n));
                        if (op == 22) r = Value::Const(b.n >> (a.n & 31));
                        if (op == 26) r = Value::Const(b.n << (a.n & 31));
                        if (op == 27) r = Value::Const(a.n & b.n);
                    }
                }
                if (r.kind == Kind::Undefined) return false;
                reg[v->dst - 256] = r;
            }
        if (cmp) {
            compared = !v->writes_exec;
            vcc = {};
            if (v->writes_exec) {
                active &= pred;
                expect_branch = true;
            }
        }
        return true;
    }
    bool Image(Instruction i) {
        const bool sample = i.opcode == 39;
        if ((!sample && i.opcode != 8) || i.lo != (0xf0000f00u | (U(i.opcode) << 18)) || i.hi >> (sample ? 26 : 21))
            return false;
        const U base = (i.hi >> 16 & 31) * 4, data = (i.hi >> 8) & 255, addr = i.hi & 255;
        if (base + 7 >= kScalar || data + 3 >= kReg || addr + 1 >= kReg) return false;
        if (!Available(addr) || !Available(addr + 1)) return false;
        ++vm.issued;
        for (U j = 0; j < 4; ++j) {
            if (!Available(data + j)) return false;
            if (sample) vm_read[data + j] = vm.issued;
        }
        U index = scalar[base].n / 8;
        if (sample ? (index != 6 || cycles) : (index >= 6 || (index > 1 ? cycles != index - 1 : cycles != 0)))
            return false;
        for (U j = 0; j < 8; ++j)
            if (s_read[base + j] > lgkm.ready || scalar[base + j] != Value{index * 8 + j, 0, Kind::Descriptor})
                return false;
        if (sample) {
            const U sampler = (i.hi >> 21 & 31) * 4;
            constexpr std::array<U, 4> expected{0x8036, 0xfff000, 0x2500000, 0};
            if (sampler + 3 >= kScalar) return false;
            for (U j = 0; j < 4; ++j)
                if (scalar[sampler + j] != Value::Const(expected[j])) return false;
        }
        for (U t = 0; t < kCount; ++t)
            if (active[t]) {
                auto& reg = lane[t];
                Value x = reg[addr], y = reg[addr + 1];
                if (!x.IsConstant() || !y.IsConstant()) return false;
                if (sample) {
                    float px = std::bit_cast<float>(x.n), py = std::bit_cast<float>(y.n);
                    if (!(px >= 1 && px < 64 && py >= 1 && py < 64) || px != float(U(px) | 1u) ||
                        py != float(U(py) | 1u))
                        return false;
                    for (U j = 0; j < 4; ++j) reg[data + j] = Value::Label(U(px) / 2, U(py) / 2, 1, j);
                } else {
                    U size = 32u >> index;
                    if (x.n >= size || y.n >= size || written[index].test(y.n * size + x.n)) return false;
                    written[index].set(y.n * size + x.n);
                    for (U j = 0; j < 4; ++j)
                        if (reg[data + j] != Value::Label(x.n, y.n, index + 1, j)) return false;
                }
            }
        return true;
    }
    // DS_WRITE2_B64 and DS_READ2_B64 share a 4 KiB scratch area.
    // Reject overlapping writes and reads before the publish barrier.
    bool Local(Instruction i) {
        const bool load = i.opcode == 119;
        if (!m0 || (cycles == 4 && !load) || (cycles && active.count() > 64) || (load && !cycles) ||
            (!load && i.opcode != 78) || (i.lo & 0x30000u) || (load ? (i.hi & 0xffff00u) : (i.hi >> 24)))
            return false;
        const U addr = i.hi & 255;
        if (!Available(addr)) return false;
        ++lgkm.issued;
        if (!load) last_store = lgkm.issued;
        for (U j = 0; j < 2; ++j) {
            U first = load ? (i.hi >> 24) + j * 2 : ((i.hi >> (8 + 8 * j)) & 255);
            if (!Available(first) || !Available(first + 1)) return false;
            if (load) lds_read[first] = lds_read[first + 1] = lgkm.issued;
        }
        for (U t = 0; t < kCount; ++t)
            if (active[t]) {
                auto& reg = lane[t];
                const auto v = reg[addr];
                if (!v.IsConstant() || v.n >= 4096 || (v.n & 7u)) return false;
                for (U j = 0; j < 2; ++j) {
                    U off = (i.lo >> (8 * j)) & 255,
                      first = load ? (i.hi >> 24) + j * 2 : ((i.hi >> (8 + 8 * j)) & 255);
                    U w = v.n / 4 + off * 2;
                    if (w + 1 >= 1024 || first + 1 >= kReg || modified[w]) return false;
                    for (U k = 0; k < 2; ++k) {
                        Value& source = load ? lds[w + k] : reg[first + k];
                        if (source.kind != Kind::Pixel || source.partial) return false;
                        (load ? reg[first + k] : lds[w + k]) = source;
                    }
                    if (!load) modified.set(w);
                }
            }
        return true;
    }
    bool Check(std::span<const U> code) {
        if (code.size() != 269) return false;
        for (U t = 0; t < kCount; ++t) {
            lane[t][0] = Value::Const(t % 8);
            lane[t][1] = Value::Const(t / 8 % 8);
            lane[t][2] = Value::Const(t / 64);
        }
        scalar[0].kind = scalar[1].kind = Kind::Root;
        active.set();
        for (U pc = 0; pc < code.size();) {
            auto ins = direct::Decode(code, pc);
            if (!ins || (pc + ins->words == code.size() && ins->lo != 0xbf810000u) ||
                (restore_at && pc > restore_at) ||
                (expect_branch && (ins->format != Format::Sopp || ins->opcode != 8)))
                return false;
            bool ok = false;
            switch (ins->format) {
            case Format::Vop1:
            case Format::Vop2:
            case Format::Vop3:
            case Format::Vopc:
                ok = Vector(*ins);
                break;
            case Format::Ds:
                ok = Local(*ins);
                break;
            case Format::Mimg:
                ok = Image(*ins);
                break;
            case Format::Sopp:
                ok = Control(*ins, code.size());
                break;
            case Format::Smrd:
            case Format::Sop1:
            case Format::Sop2:
            case Format::Sopk:
                ok = Scalar(*ins);
                break;
            default:
                return false;
            }
            if (!ok) return false;
            pc += ins->words;
        }
        if (code.back() != 0xbf810000u || cycles != 4 || saved || expect_branch) return false;
        for (U j = 0; j < 6; ++j)
            if (written[j].count() != (1024u >> (2 * j))) return false;
        return true;
    }
};

// The only supported sampler produces integer midpoints of in-bounds
// 2x2 quads. Retain the float4 result in LDS until the final store to
// each level, without a packed-image round trip between reductions.
constexpr const char* kMipTailShader = R"MSL(
inline float4 firstQuad(texture2d<float, access::read> src, uint2 p) {
    float4 top = src.read(p) + src.read(p + uint2(1,0));
    float4 bottom = src.read(p + uint2(0,1)) + src.read(p + uint2(1));
    return (top + bottom) * 0.25f;
}
inline float4 reduce(float4 a, float4 b, float4 c, float4 d) {
    return (((a + b) + c) + d) * 0.25f;
}
kernel void armgt_direct_mip_tail(
    uint lane [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]],
    texture2d<float, access::write> dst32 [[texture(0)]],
    texture2d<float, access::write> dst16 [[texture(1)]],
    texture2d<float, access::write> dst8 [[texture(2)]],
    texture2d<float, access::write> dst4 [[texture(3)]],
    texture2d<float, access::write> dst2 [[texture(4)]],
    texture2d<float, access::write> dst1 [[texture(5)]],
    texture2d<float, access::read> src [[texture(6)]]) {
    // The guest ABI has no group IDs. Extra groups on cache hits would
    // write the same values. Only one group has to publish the outputs.
    if (any(group != uint3(0u))) return;
    threadgroup float4 scratch[340];
    uint2 xy = uint2(lane & 15u, lane >> 4u);
    uint2 p = xy * 4u;
    float4 a = firstQuad(src, p);
    float4 b = firstQuad(src, p + uint2(2, 0));
    float4 c = firstQuad(src, p + uint2(0, 2));
    float4 d = firstQuad(src, p + uint2(2));
    dst32.write(csFilteredPixel(a), xy * 2u);
    dst32.write(csFilteredPixel(b), xy * 2u + uint2(1, 0));
    dst32.write(csFilteredPixel(c), xy * 2u + uint2(0, 1));
    dst32.write(csFilteredPixel(d), xy * 2u + uint2(1));
    float4 sum = reduce(a, b, c, d);
    dst16.write(csFilteredPixel(sum), xy);
    scratch[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 64u) {
        uint2 q = uint2(lane & 7u, lane >> 3u);
        uint i = 2u * (q.y * 16u + q.x);
        sum = reduce(scratch[i], scratch[i + 1], scratch[i + 16], scratch[i + 17]);
        dst8.write(csFilteredPixel(sum), q);
        scratch[256 + lane] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 16u) {
        uint2 q = uint2(lane & 3u, lane >> 2u);
        uint i = 256u + 2u * (q.y * 8u + q.x);
        sum = reduce(scratch[i], scratch[i + 1], scratch[i + 8], scratch[i + 9]);
        dst4.write(csFilteredPixel(sum), q);
        scratch[320 + lane] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 4u) {
        uint2 q = uint2(lane & 1u, lane >> 1u);
        uint i = 320u + 2u * (q.y * 4u + q.x);
        sum = reduce(scratch[i], scratch[i + 1], scratch[i + 4], scratch[i + 5]);
        dst2.write(csFilteredPixel(sum), q);
        scratch[336 + lane] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        sum = reduce(scratch[336], scratch[337], scratch[338], scratch[339]);
        dst1.write(csFilteredPixel(sum), uint2(0));
    }
}
)MSL";

using TextureFormat = MetalGuestTextureFormat;
constexpr U kUserWords = 16;
constexpr U kImageWords = 8;
constexpr U kImageBinding = 16;
constexpr auto kImageType = MetalGuestTextureType::Texture2D;

constexpr U kWords = kUserWords + 7 * kImageWords;

// Keep signed RG values through filtering. Convert to half exactly once per output.
constexpr const char* kRg16FilterWrite = R"MSL(
inline float4 csFilteredPixel(float4 v) {
    return float4(float2(half2(v.xy)), 0.0f, 0.0f);
}
)MSL";

// The proved filter addresses only relative level zero in each view. These seven
// descriptors share a single 256x256 allocation. Narrow the local table to the
// selected plane, preserving its original base and the decoder's tiled offset.
inline bool SelectRg16Level(std::span<const U, kImageWords> first, std::span<U, kImageWords> d, U j) {
    const U level = j == 6 ? 2 : 3 + j;
    const U pitch = (d[4] >> 13) & 0x3fffu;
    // Type 9, Thin2D, last level 8, RG00. Padding and memory type
    // are not constants, but must agree across the seven views.
    if ((d[2] & 0xfffffffu) != (255u | (255u << 14)) || (pitch && pitch != 255) ||
        (d[4] & 0x1fffu) || (d[5] & 0x3ffffffu) ||
        (d[3] & 0xf1ffffffu) != (0x90e8002cu | (level << 12)) ||
        ((first[3] ^ d[3]) & ~0xff000u) ||
        !std::ranges::equal(first.first<3>(), d.first<3>()) ||
        !std::ranges::equal(first.last<4>(), d.last<4>()))
        return false;
    d[3] = (d[3] & ~0xf0000u) | (level << 16);
    return true;
}

template <class Read>
std::optional<TextureFormat> Bind(std::span<const U, kUserWords> regs, std::span<U> words, Read read,
                                  const GuestMemoryMap* map = nullptr) {
    if (words.size() != kWords) return {};
    const auto address = regs[0] | (std::uint64_t{regs[1]} << 32);
    auto bytes = std::as_writable_bytes(words.subspan(kUserWords));
    if (!address || (address & 3u) || address > (1ull << 40) - bytes.size() || !read(address, bytes)) return {};
    std::ranges::copy(regs, words.begin());
    std::array<GuestMemoryRange, 8> ranges{};
    ranges[0] = {address, bytes.size()};
    const auto first = words.subspan(kUserWords).first<kImageWords>();
    const U data = (first[1] >> 20) & 63u;
    if (data != 5 && data != 6 && data != 7) return {};
    const auto format = data == 5 ? TextureFormat::Rg16Float : TextureFormat::Rg11b10Float;
    // The guest detiler normalizes the reversed 10:11:11 layout to
    // RG11B10Float. Require the matching selector order on every view.
    const bool reversed = data == 7;
    const U selectors = reversed ? 0x32eu : 0x3acu;
    for (U j = 0; j < 7; ++j) {
        auto d = words.subspan(kUserWords + kImageWords * j, kImageWords).first<kImageWords>();
        if ((d[1] & 0xfff00u) || ((d[1] >> 20) & 63u) != data || ((d[1] >> 26) & 15u) != 7)
            return {};
        if (format == TextureFormat::Rg16Float) {
            if (!SelectRg16Level(first, d, j)) return {};
        } else if ((d[3] >> 28) != 9 || ((d[3] >> 20) & 31u) != 13 || (d[3] & 0xfffffu) != selectors) {
            return {};
        }
        bool oversized = false;
        const auto* t = DecodeMetalGuestTextureCached(d, format, kImageType, &oversized);
        if (!t || oversized || t->guest_first_layer || t->layers != 1 || t->mips.size() != 1 ||
            t->repack_11_11_10 != reversed || t->sample_count != 1 || IsSparsePrtLayout(t->layout))
            return {};
        const auto& mip = t->mips.front();
        const auto dim = j == 6 ? 64u : 32u >> j;
        if (mip.width != dim || mip.height != dim) return {};
        if (format == TextureFormat::Rg16Float &&
            (t->layout != MetalGuestTextureLayout::Thin2D ||
             t->MipLayout(mip) != MetalGuestTextureLayout::Thin1D || !mip.guest_offset))
            return {};
        const GuestMemoryRange r{t->address + mip.guest_offset, t->GuestLayerBytes(mip)};
        const bool aliases = map && map->RangeMayFileAlias(r.address, r.size);
        for (U k = 0; k <= j; ++k) {
            const auto& prior = ranges[k];
            if ((r.address < prior.address + prior.size && prior.address < r.address + r.size) ||
                (aliases && map->MayAlias(prior, r)))
                return {};
        }
        ranges[j + 1] = r;
    }
    return format;
}
inline bool Refresh(const MetalShaderInputMemory& mem, std::span<const U, kUserWords> regs,
                    std::span<U> out, TextureFormat expected) {
    return Bind(regs, out, [&](auto a, auto data) { return mem.Read(a, data); }, &mem.map) == expected;
}

inline std::optional<MetalVerifiedComputeProgram> Compile(const MetalGuestComputeDispatch& d,
                                                          const MetalGuestShader& shader,
                                                          MetalTessellationMslStage& msl,
                                                          const MetalShaderInputReader& read, std::string& error,
                                                          std::optional<MetalDirectComputeOverwrite>* overwrite) {
    if (!read || d.workgroup_size != std::array<U, 3>{8, 8, 4} || d.group_count != std::array<U, 3>{1, 1, 1} ||
        d.partial_workgroup_size != std::array<U, 3>{} || d.group_start != std::array<U, 3>{} ||
        d.indirect_args_address || !Proof::Matches(shader.code)) {
        error = "Direct compute cannot prove the six-level filter";
        return {};
    }
    std::array<U, kWords> snapshot{};
    const auto format = Bind(d.user_data, snapshot, read);
    if (!format) {
        error = "Direct compute requires disjoint mip tail views";
        return {};
    }
    MetalVerifiedComputeProgram out{};
    out.workgroup_size = d.workgroup_size;
    out.pgm_rsrc1 = d.pgm_rsrc1;
    out.pgm_rsrc2 = d.pgm_rsrc2;
    auto& program = out.stage.program;
    program.gcn = shader.code;
    program.resources1 = d.pgm_rsrc1;
    program.resources2 = d.pgm_rsrc2;
    program.orb_hash = shader.hash;
    msl.shader.entry_point = "armgt_direct_mip_tail";
    msl.shader.source = "#include <metal_stdlib>\nusing namespace metal;\n";
    msl.shader.source += *format == TextureFormat::Rg16Float ? kRg16FilterWrite : kPackedFilterWrite;
    msl.shader.source += kMipTailShader;
    for (U j = 0; j < 7; ++j) {
        msl.resources.push_back(
            {MetalTessellationResourceKind::StorageTexture, 0, kImageBinding + j, j, {}, 1, false, j != 6});
        out.stage.images.push_back(
            {0, kImageBinding + j, kUserWords + j * kImageWords, *format, kImageType, {}, false, j != 6});
    }
    if (overwrite) {
        // Each workgroup's four Z planes collectively write 32x32,
        // 16x16, ..., 1x1. Claims apply to the single complete group only.
        auto& proof = overwrite->emplace();
        proof.additional.reserve(5);
        for (U j = 0; j < 6; ++j) {
            const U binding = kImageBinding + j;
            const U dim = 32u >> j;
            const U texels = std::max(1u, dim / 8u);
            const U divisor = std::max(1u, 8u / dim);
            const MetalComputeImageLod lod{0, binding, 0, false, true, {}};
            const MetalComputeImageCoverage coverage{
                .descriptor_set = 0, .descriptor_binding = binding, .group_size = d.workgroup_size,
                .texels_per_thread = {texels, texels, 1}, .group_divisor = {divisor, divisor, 1},
                .single_workgroup_only = true};
            if (j == 0) {
                proof.lod = lod;
                proof.coverage = coverage;
            } else {
                proof.additional.emplace_back(lod, coverage);
            }
        }
    }
    auto& srt = out.stage.srt.emplace();
    srt.dword_count = kWords;
    srt.refresh = [expected = *format](const auto& mem, auto regs, auto flat, auto& err) {
        if (Refresh(mem, regs, flat, expected)) return true;
        err = "Direct compute mip tail table changed";
        return false;
    };
    program.matches_specialization = [expected = *format](const auto& mem, const auto& prog) {
        std::array<U, kWords> words{};
        return Refresh(mem, prog.UserData(), words, expected);
    };
    return out;
}

} // namespace mip_tail
} // namespace armgt::metal
