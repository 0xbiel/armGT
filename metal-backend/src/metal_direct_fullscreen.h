#pragma once

#include "metal_compute_image_lod.h"

#include <armgt/direct/decode.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace armgt::metal {

inline bool DirectFullscreenProofEnabled() noexcept {
    static const bool enabled = [] {
        const auto* v = std::getenv("ARMGT_DIRECT_FULLSCREEN_PROOF");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

struct DirectFullscreenVertexProgram {
    std::vector<direct::Instruction> main;
    std::vector<direct::Instruction> fetch;
    bool uses_dynamic = false;
};

namespace detail {

inline float HalfToFloat(std::uint16_t h) noexcept {
    const std::uint32_t sign = (std::uint32_t{h} & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1fu;
    const std::uint32_t mant = h & 0x3ffu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        float val = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -val : val;
    }
    if (exp == 31) return std::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline std::optional<std::uint32_t> InlineConst(std::uint32_t sel, std::uint32_t literal) noexcept {
    if (sel >= 128 && sel <= 192) return sel - 128u;
    if (sel >= 193 && sel <= 208) return static_cast<std::uint32_t>(-static_cast<std::int32_t>(sel - 192u));
    switch (sel) {
    case 240: return std::bit_cast<std::uint32_t>(0.5f);
    case 241: return std::bit_cast<std::uint32_t>(-0.5f);
    case 242: return std::bit_cast<std::uint32_t>(1.0f);
    case 243: return std::bit_cast<std::uint32_t>(-1.0f);
    case 244: return std::bit_cast<std::uint32_t>(2.0f);
    case 245: return std::bit_cast<std::uint32_t>(-2.0f);
    case 246: return std::bit_cast<std::uint32_t>(4.0f);
    case 247: return std::bit_cast<std::uint32_t>(-4.0f);
    case 255: return literal;
    default: return std::nullopt;
    }
}

inline bool AnalyzeStraightLineGcn(std::span<const std::uint32_t> words,
                                   std::vector<direct::Instruction>& out,
                                   bool& uses_dynamic, bool is_fetch) {
    if (words.empty() || words.size() > 96) return false;
    out.clear();
    for (std::uint32_t pc = 0; pc < words.size();) {
        const auto ins = direct::Decode(words, pc);
        if (!ins || !ins->words) return false;
        out.push_back(*ins);
        pc += ins->words;
    }
    if (out.empty()) return false;
    bool has_pos0 = false;
    for (const auto& ins : out) {
        using F = direct::Format;
        switch (ins.format) {
        case F::Sopp:
            if (ins.opcode == 1 || ins.opcode == 12 || ins.opcode == 0) break; // S_ENDPGM, S_WAITCNT, S_NOP
            return false; // Reject any branch or barrier
        case F::Sop1:
            if (ins.opcode == 3 || ins.opcode == 31 || ins.opcode == 33 ||
                (is_fetch && ins.opcode == 32)) { // S_MOV_B32, S_GETPC_B64, S_SWAPPC_B64, S_SETPC_B64
                if (ins.opcode == 33) uses_dynamic = true;
                break;
            }
            return false;
        case F::Sop2:
            if (ins.opcode == 0 || ins.opcode == 4) break; // S_ADD_U32, S_ADDC_U32
            return false;
        case F::Smrd:
            if (ins.opcode <= 4 || (ins.opcode >= 8 && ins.opcode <= 12)) {
                uses_dynamic = true;
                break;
            }
            return false;
        case F::Vop1:
            if (ins.opcode == 1 || ins.opcode == 5 || ins.opcode == 6 ||
                ins.opcode == 7 || ins.opcode == 8 || ins.opcode == 42)
                break;
            return false;
        case F::Vop2:
            if (ins.opcode == 3 || ins.opcode == 4 || ins.opcode == 5 ||
                ins.opcode == 7 || ins.opcode == 8 || ins.opcode == 21 ||
                ins.opcode == 22 || ins.opcode == 25 || ins.opcode == 26 ||
                ins.opcode == 27 || ins.opcode == 28 || ins.opcode == 29 ||
                ins.opcode == 31 || ins.opcode == 32 || ins.opcode == 33 ||
                ins.opcode == 37 || ins.opcode == 38 || ins.opcode == 39)
                break;
            return false;
        case F::Vop3: {
            const std::uint32_t op = ins.opcode;
            if (op == 321 || op == 367 || op == 256 + 3 || op == 256 + 4 ||
                op == 256 + 5 || op == 256 + 7 || op == 256 + 8 || op == 256 + 21 ||
                op == 256 + 22 || op == 256 + 25 || op == 256 + 26 || op == 256 + 27 ||
                op == 256 + 28 || op == 256 + 29 || op == 256 + 37 || op == 256 + 38 ||
                op == 256 + 39 || op == 384 + 1 || op == 384 + 5 ||
                op == 384 + 6 || op == 384 + 7 || op == 384 + 8 || op == 384 + 42)
                break;
            return false;
        }
        case F::Mubuf:
            if (ins.opcode <= 3 || (ins.opcode >= 12 && ins.opcode <= 15)) {
                uses_dynamic = true;
                break;
            }
            return false;
        case F::Mtbuf:
            if (ins.opcode <= 3) {
                uses_dynamic = true;
                break;
            }
            return false;
        case F::Exp: {
            const std::uint32_t tgt = (ins.lo >> 4) & 63u;
            if (tgt == 12) {
                if ((ins.lo & 15u) != 15u || (ins.lo & (1u << 10))) return false;
                has_pos0 = true;
            }
            break;
        }
        default:
            return false;
        }
    }
    return is_fetch ? true : has_pos0;
}

template <class ReadMem>
inline std::optional<std::array<float, 4>> EvalDirectFullscreenVertex(
    const DirectFullscreenVertexProgram& prog,
    std::span<const std::uint32_t> user_data,
    std::uint64_t shader_address,
    std::uint32_t vertex_id,
    ReadMem&& read_mem) {
    using U = std::uint32_t;
    std::array<U, 128> s{};
    std::array<bool, 128> s_known{};
    std::array<U, 64> v{};
    std::array<bool, 64> v_known{};
    bool scc = false;

    const std::size_t ucount = std::min<std::size_t>(user_data.size(), 16);
    for (std::size_t i = 0; i < ucount; ++i) {
        s[i] = user_data[i];
        s_known[i] = true;
    }
    v[0] = vertex_id;
    v_known[0] = true;
    v[3] = 0;
    v_known[3] = true;

    const auto read_s = [&](U sel, U lit) -> std::optional<U> {
        if (sel < 128) return s_known[sel] ? std::optional{s[sel]} : std::nullopt;
        return InlineConst(sel, lit);
    };
    const auto read_v = [&](U sel, U lit) -> std::optional<U> {
        if (sel >= 256) {
            const U idx = sel - 256u;
            return (idx < v.size() && v_known[idx]) ? std::optional{v[idx]} : std::nullopt;
        }
        return read_s(sel, lit);
    };
    const auto set_s = [&](U dst, U val) -> bool {
        if (dst >= s.size()) return false;
        s[dst] = val;
        s_known[dst] = true;
        return true;
    };
    const auto set_v = [&](U dst, U val) -> bool {
        if (dst >= v.size()) return false;
        v[dst] = val;
        v_known[dst] = true;
        return true;
    };
    const auto clear_v = [&](U dst) {
        if (dst < v.size()) v_known[dst] = false;
    };

    std::optional<std::array<float, 4>> pos0;

    auto exec_seq = [&](auto&& self, const std::vector<direct::Instruction>& seq,
                        bool is_fetch) -> bool {
        for (const auto& ins : seq) {
            using F = direct::Format;
            switch (ins.format) {
            case F::Sopp:
                if (ins.opcode == 1) return true; // S_ENDPGM
                break;
            case F::Sop1: {
                const U dst = (ins.lo >> 16) & 127u;
                const U src = ins.lo & 255u;
                if (ins.opcode == 3) { // S_MOV_B32
                    const auto val = read_s(src, ins.hi);
                    if (!val || !set_s(dst, *val)) return false;
                } else if (ins.opcode == 31) { // S_GETPC_B64
                    const std::uint64_t pc = shader_address + std::uint64_t{ins.pc + ins.words} * 4u;
                    if (!set_s(dst, static_cast<U>(pc)) || !set_s(dst + 1, static_cast<U>(pc >> 32)))
                        return false;
                } else if (ins.opcode == 33) { // S_SWAPPC_B64
                    if (is_fetch || prog.fetch.empty()) return false;
                    if (!self(self, prog.fetch, true)) return false;
                } else if (is_fetch && ins.opcode == 32) { // S_SETPC_B64 (return from fetch)
                    return true;
                } else {
                    return false;
                }
                break;
            }
            case F::Sop2: {
                const U dst = (ins.lo >> 16) & 127u;
                const auto a = read_s(ins.lo & 255u, ins.hi);
                const auto b = read_s((ins.lo >> 8) & 255u, ins.hi);
                if (!a || !b) return false;
                if (ins.opcode == 0) {
                    const std::uint64_t sum = std::uint64_t{*a} + std::uint64_t{*b};
                    scc = (sum >> 32) != 0;
                    if (!set_s(dst, static_cast<U>(sum))) return false;
                } else if (ins.opcode == 4) {
                    const std::uint64_t sum = std::uint64_t{*a} + std::uint64_t{*b} + (scc ? 1u : 0u);
                    scc = (sum >> 32) != 0;
                    if (!set_s(dst, static_cast<U>(sum))) return false;
                } else {
                    return false;
                }
                break;
            }
            case F::Smrd: {
                const U dst = (ins.lo >> 15) & 127u;
                const U base = ((ins.lo >> 9) & 63u) * 2u;
                const bool imm = (ins.lo & 0x100u) != 0;
                std::uint64_t off_bytes = 0;
                if (imm) {
                    off_bytes = std::uint64_t{ins.lo & 255u} * 4u;
                } else {
                    const auto o = read_s(ins.lo & 255u, 0);
                    if (!o) return false;
                    off_bytes = *o & ~3u;
                }
                const U count = 1u << (ins.opcode & 7u);
                if (count > 16 || dst + count > s.size()) return false;
                std::uint64_t addr = 0;
                std::uint64_t limit = std::uint64_t{count} * 4u;
                if (ins.opcode <= 4) { // S_LOAD_DWORD*
                    if (base + 1 >= s.size() || !s_known[base] || !s_known[base + 1]) return false;
                    addr = (std::uint64_t{s[base]} | (std::uint64_t{s[base + 1]} << 32)) + off_bytes;
                } else { // S_BUFFER_LOAD_DWORD*
                    if (base + 3 >= s.size() || !s_known[base] || !s_known[base + 1] ||
                        !s_known[base + 2] || !s_known[base + 3]) return false;
                    if ((s[base + 1] & 0xc0000000u) || (s[base + 3] & 0xc7800000u)) return false;
                    const std::uint64_t baddr = std::uint64_t{s[base]} | (std::uint64_t{s[base + 1] & 0xffu} << 32);
                    const U stride = (s[base + 1] >> 16) & 0x3fffu;
                    const std::uint64_t total = std::uint64_t{s[base + 2]} * std::max<U>(1u, stride);
                    if (off_bytes + limit > total) return false;
                    addr = baddr + off_bytes;
                }
                if (!addr || (addr & 3u)) return false;
                std::array<U, 16> tmp{};
                if (!read_mem(addr, tmp.data(), static_cast<std::size_t>(limit))) return false;
                for (U j = 0; j < count; ++j) {
                    if (!set_s(dst + j, tmp[j])) return false;
                }
                break;
            }
            case F::Mubuf:
            case F::Mtbuf: {
                const bool is_mtbuf = ins.format == F::Mtbuf;
                const U op = ins.opcode;
                const bool fmt_load = is_mtbuf || op <= 3;
                const bool idxen = (ins.lo & 0x2000u) != 0;
                const bool offen = (ins.lo & 0x1000u) != 0;
                const U imm_off = ins.lo & 4095u;
                const U vaddr = ins.hi & 255u;
                const U vdata = (ins.hi >> 8) & 255u;
                const U srsrc = ((ins.hi >> 16) & 31u) * 4u;
                const U soff_sel = ins.hi >> 24;
                if (srsrc + 3 >= s.size() || !s_known[srsrc] || !s_known[srsrc + 1] ||
                    !s_known[srsrc + 2] || !s_known[srsrc + 3]) return false;
                if ((s[srsrc + 1] & 0xc0000000u) || (s[srsrc + 3] & 0xc7800000u)) return false;
                const auto soff = read_s(soff_sel, 0);
                if (!soff) return false;
                U idx = 0, voff = 0;
                if (idxen) {
                    if (vaddr >= v.size() || !v_known[vaddr]) return false;
                    idx = v[vaddr];
                }
                if (offen) {
                    const U ov = vaddr + (idxen ? 1u : 0u);
                    if (ov >= v.size() || !v_known[ov]) return false;
                    voff = v[ov];
                }
                const std::uint64_t baddr = std::uint64_t{s[srsrc]} | (std::uint64_t{s[srsrc + 1] & 0xffu} << 32);
                const U stride = (s[srsrc + 1] >> 16) & 0x3fffu;
                const U num_records = s[srsrc + 2];
                const U ctrl = s[srsrc + 3];
                const std::uint64_t byte_off = std::uint64_t{idx} * stride + *soff + imm_off + voff;
                if (!baddr) return false;
                if (fmt_load) {
                    const U count = op + 1u;
                    if (vdata + count > v.size()) return false;
                    const auto mark_unknown = [&] {
                        for (U c = 0; c < count; ++c) clear_v(vdata + c);
                    };
                    const U dfmt = is_mtbuf ? ((ins.lo >> 19) & 15u) : ((ctrl >> 15) & 15u);
                    const U nfmt = is_mtbuf ? ((ins.lo >> 23) & 7u) : ((ctrl >> 12) & 7u);
                    U comp_bits = 0, comps = 0;
                    switch (dfmt) {
                    case 2: comp_bits = 16; comps = 1; break;
                    case 4: comp_bits = 32; comps = 1; break;
                    case 5: comp_bits = 16; comps = 2; break;
                    case 11: comp_bits = 32; comps = 2; break;
                    case 12: comp_bits = 16; comps = 4; break;
                    case 13: comp_bits = 32; comps = 3; break;
                    case 14: comp_bits = 32; comps = 4; break;
                    default: mark_unknown(); break;
                    }
                    if (!comp_bits) break;
                    const U elem_bytes = (comp_bits * comps) / 8u;
                    const bool in_bounds = stride ? (idx < num_records)
                                                  : (byte_off + elem_bytes <= num_records);
                    if (!in_bounds) { mark_unknown(); break; }
                    std::array<std::uint8_t, 16> raw{};
                    if (!read_mem(baddr + byte_off, raw.data(), elem_bytes)) { mark_unknown(); break; }
                    std::array<float, 4> decoded{};
                    bool fmt_ok = true;
                    for (U c = 0; c < comps; ++c) {
                        if (comp_bits == 32) {
                            if (nfmt != 7) { fmt_ok = false; break; }
                            std::memcpy(&decoded[c], raw.data() + c * 4u, 4u);
                        } else {
                            std::uint16_t h = 0;
                            std::memcpy(&h, raw.data() + c * 2u, 2u);
                            if (nfmt == 7) decoded[c] = HalfToFloat(h);
                            else if (nfmt == 0) decoded[c] = static_cast<float>(h) / 65535.0f;
                            else if (nfmt == 1) decoded[c] = std::max(-1.0f, static_cast<float>(static_cast<std::int16_t>(h)) / 32767.0f);
                            else if (nfmt == 2) decoded[c] = static_cast<float>(h);
                            else if (nfmt == 3) decoded[c] = static_cast<float>(static_cast<std::int16_t>(h));
                            else { fmt_ok = false; break; }
                        }
                    }
                    if (!fmt_ok) { mark_unknown(); break; }
                    for (U c = 0; c < count; ++c) {
                        const U sel = is_mtbuf ? (4u + c) : ((ctrl >> (3u * c)) & 7u);
                        float out_f = 0.0f;
                        if (sel == 0) out_f = 0.0f;
                        else if (sel == 1) out_f = 1.0f;
                        else if (sel >= 4 && sel - 4 < comps) out_f = decoded[sel - 4];
                        else { clear_v(vdata + c); continue; }
                        if (!set_v(vdata + c, std::bit_cast<U>(out_f))) return false;
                    }
                } else {
                    constexpr std::array<U, 4> kLanes{1, 2, 4, 3};
                    const U count = kLanes[op - 12u];
                    if (vdata + count > v.size()) return false;
                    const U elem_bytes = count * 4u;
                    const bool in_bounds = stride ? (idx < num_records)
                                                  : (byte_off + elem_bytes <= num_records);
                    if (!in_bounds) {
                        for (U c = 0; c < count; ++c) clear_v(vdata + c);
                        break;
                    }
                    std::array<U, 4> tmp{};
                    if (!read_mem(baddr + byte_off, tmp.data(), elem_bytes)) {
                        for (U c = 0; c < count; ++c) clear_v(vdata + c);
                        break;
                    }
                    for (U c = 0; c < count; ++c) {
                        if (!set_v(vdata + c, tmp[c])) return false;
                    }
                }
                break;
            }
            case F::Vop1: {
                const U dst = (ins.lo >> 17) & 255u;
                const auto a = read_v(ins.lo & 511u, ins.hi);
                if (!a) { clear_v(dst); break; }
                U r = 0;
                switch (ins.opcode) {
                case 1: r = *a; break;
                case 5: r = std::bit_cast<U>(static_cast<float>(static_cast<std::int32_t>(*a))); break;
                case 6: r = std::bit_cast<U>(static_cast<float>(*a)); break;
                case 7: {
                    const float f = std::bit_cast<float>(*a);
                    r = (f <= 0.0f || std::isnan(f)) ? 0u : static_cast<U>(f);
                    break;
                }
                case 8: {
                    const float f = std::bit_cast<float>(*a);
                    r = std::isnan(f) ? 0u : static_cast<U>(static_cast<std::int32_t>(f));
                    break;
                }
                case 42: r = std::bit_cast<U>(1.0f / std::bit_cast<float>(*a)); break;
                default: return false;
                }
                if (!set_v(dst, r)) return false;
                break;
            }
            case F::Vop2: {
                const U dst = (ins.lo >> 17) & 255u;
                const auto a = read_v(ins.lo & 511u, ins.hi);
                const auto b = read_v(256u + ((ins.lo >> 9) & 255u), 0);
                if (!a || !b) { clear_v(dst); break; }
                const float fa = std::bit_cast<float>(*a);
                const float fb = std::bit_cast<float>(*b);
                U r = 0;
                switch (ins.opcode) {
                case 3: r = std::bit_cast<U>(fa + fb); break;
                case 4: r = std::bit_cast<U>(fa - fb); break;
                case 5: r = std::bit_cast<U>(fb - fa); break;
                case 7: r = std::bit_cast<U>((fa == 0.0f || fb == 0.0f) ? 0.0f : (fa * fb)); break;
                case 8: r = std::bit_cast<U>(fa * fb); break;
                case 21: r = *a >> (*b & 31u); break;
                case 22: r = *b >> (*a & 31u); break;
                case 25: r = *a << (*b & 31u); break;
                case 26: r = *b << (*a & 31u); break;
                case 27: r = *a & *b; break;
                case 28: r = *a | *b; break;
                case 29: r = *a ^ *b; break;
                case 31: { // V_MAC_F32
                    if (dst >= v.size() || !v_known[dst]) { clear_v(dst); break; }
                    r = std::bit_cast<U>(fa * fb + std::bit_cast<float>(v[dst]));
                    break;
                }
                case 32: { // V_MADMK_F32
                    r = std::bit_cast<U>(fa * std::bit_cast<float>(ins.hi) + fb);
                    break;
                }
                case 33: { // V_MADAK_F32
                    r = std::bit_cast<U>(fa * fb + std::bit_cast<float>(ins.hi));
                    break;
                }
                case 37: r = *a + *b; break;
                case 38: r = *a - *b; break;
                case 39: r = *b - *a; break;
                default: return false;
                }
                if (ins.opcode == 31 && (dst >= v.size() || !v_known[dst])) break;
                if (!set_v(dst, r)) return false;
                break;
            }
            case F::Vop3: {
                const U op = ins.opcode;
                const U dst = ins.lo & 255u;
                const U abs_m = (ins.lo >> 8) & 7u;
                const bool clamp = (ins.lo & 0x800u) != 0;
                const U neg_m = (ins.hi >> 29) & 7u;
                const U omod = (ins.hi >> 27) & 3u;
                const auto apply_mod = [&](U val, U idx) -> U {
                    if (abs_m & (1u << idx)) val &= 0x7fffffffu;
                    if (neg_m & (1u << idx)) val ^= 0x80000000u;
                    return val;
                };
                const auto apply_out = [&](float f) -> U {
                    if (omod == 1) f *= 2.0f;
                    else if (omod == 2) f *= 4.0f;
                    else if (omod == 3) f *= 0.5f;
                    if (clamp) f = std::clamp(f, 0.0f, 1.0f);
                    return std::bit_cast<U>(f);
                };
                const auto a0 = read_v(ins.hi & 511u, 0);
                if (!a0) { clear_v(dst); break; }
                U r = 0;
                if (op == 321 || op == 367) { // V_MAD_F32 / V_FMA_F32
                    const auto b0 = read_v((ins.hi >> 9) & 511u, 0);
                    const auto c0 = read_v((ins.hi >> 18) & 511u, 0);
                    if (!b0 || !c0) { clear_v(dst); break; }
                    const float fa = std::bit_cast<float>(apply_mod(*a0, 0));
                    const float fb = std::bit_cast<float>(apply_mod(*b0, 1));
                    const float fc = std::bit_cast<float>(apply_mod(*c0, 2));
                    r = apply_out(op == 367 ? std::fma(fa, fb, fc) : (fa * fb + fc));
                } else if (op >= 256 && op < 320) {
                    const auto b0 = read_v((ins.hi >> 9) & 511u, 0);
                    if (!b0) { clear_v(dst); break; }
                    const U a = apply_mod(*a0, 0), b = apply_mod(*b0, 1);
                    const float fa = std::bit_cast<float>(a), fb = std::bit_cast<float>(b);
                    switch (op - 256) {
                    case 3: r = apply_out(fa + fb); break;
                    case 4: r = apply_out(fa - fb); break;
                    case 5: r = apply_out(fb - fa); break;
                    case 7: r = apply_out((fa == 0.0f || fb == 0.0f) ? 0.0f : (fa * fb)); break;
                    case 8: r = apply_out(fa * fb); break;
                    case 21: if (abs_m || neg_m || omod || clamp) return false; r = *a0 >> (*b0 & 31u); break;
                    case 22: if (abs_m || neg_m || omod || clamp) return false; r = *b0 >> (*a0 & 31u); break;
                    case 25: if (abs_m || neg_m || omod || clamp) return false; r = *a0 << (*b0 & 31u); break;
                    case 26: if (abs_m || neg_m || omod || clamp) return false; r = *b0 << (*a0 & 31u); break;
                    case 27: if (abs_m || neg_m || omod || clamp) return false; r = *a0 & *b0; break;
                    case 28: if (abs_m || neg_m || omod || clamp) return false; r = *a0 | *b0; break;
                    case 29: if (abs_m || neg_m || omod || clamp) return false; r = *a0 ^ *b0; break;
                    case 37: if (abs_m || neg_m || omod || clamp) return false; r = *a0 + *b0; break;
                    case 38: if (abs_m || neg_m || omod || clamp) return false; r = *a0 - *b0; break;
                    case 39: if (abs_m || neg_m || omod || clamp) return false; r = *b0 - *a0; break;
                    default: return false;
                    }
                } else if (op >= 384 && op < 448) {
                    const U a = apply_mod(*a0, 0);
                    switch (op - 384) {
                    case 1: r = (omod || clamp) ? apply_out(std::bit_cast<float>(a)) : a; break;
                    case 5: r = apply_out(static_cast<float>(static_cast<std::int32_t>(*a0))); break;
                    case 6: r = apply_out(static_cast<float>(*a0)); break;
                    case 7: {
                        const float f = std::bit_cast<float>(a);
                        r = (f <= 0.0f || std::isnan(f)) ? 0u : static_cast<U>(f);
                        break;
                    }
                    case 8: {
                        const float f = std::bit_cast<float>(a);
                        r = std::isnan(f) ? 0u : static_cast<U>(static_cast<std::int32_t>(f));
                        break;
                    }
                    case 42: r = apply_out(1.0f / std::bit_cast<float>(a)); break;
                    default: return false;
                    }
                } else {
                    return false;
                }
                if (!set_v(dst, r)) return false;
                break;
            }
            case F::Exp: {
                const U tgt = (ins.lo >> 4) & 63u;
                if (tgt == 12) {
                    const U v0i = ins.hi & 255u;
                    const U v1i = (ins.hi >> 8) & 255u;
                    const U v2i = (ins.hi >> 16) & 255u;
                    const U v3i = (ins.hi >> 24) & 255u;
                    if (v0i >= v.size() || v1i >= v.size() || v2i >= v.size() || v3i >= v.size() ||
                        !v_known[v0i] || !v_known[v1i] || !v_known[v2i] || !v_known[v3i])
                        return false;
                    pos0 = std::array<float, 4>{
                        std::bit_cast<float>(v[v0i]),
                        std::bit_cast<float>(v[v1i]),
                        std::bit_cast<float>(v[v2i]),
                        std::bit_cast<float>(v[v3i]),
                    };
                }
                break;
            }
            default:
                return false;
            }
        }
        return true;
    };

    if (!exec_seq(exec_seq, prog.main, false)) return std::nullopt;
    return pos0;
}

inline void ClassifyFullscreenVerts(
    const std::array<std::optional<std::array<float, 4>>, 4>& verts,
    MetalRasterFullscreenProof& out) noexcept {
    out.debug_verts = verts;
    const auto to_ndc = [](const std::array<float, 4>& p) -> std::optional<std::array<float, 2>> {
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
            !std::isfinite(p[3]) || p[3] <= 0.0f) {
            return std::nullopt;
        }
        const float z = p[2] / p[3];
        if (z < -1e-4f || z > 1.0001f) return std::nullopt;
        return std::array<float, 2>{p[0] / p[3], p[1] / p[3]};
    };
    const auto cross2 = [](std::array<float, 2> a, std::array<float, 2> b, std::array<float, 2> c) {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    const auto tri_contains = [&](std::array<float, 2> a, std::array<float, 2> b,
                                  std::array<float, 2> c, std::array<float, 2> p) {
        const float area = cross2(a, b, c);
        if (std::abs(area) < 1e-4f) return false;
        const float s = area > 0.0f ? 1.0f : -1.0f;
        return cross2(a, b, p) * s >= -1e-4f && cross2(b, c, p) * s >= -1e-4f &&
               cross2(c, a, p) * s >= -1e-4f;
    };
    constexpr std::array<std::array<float, 2>, 4> kCorners{
        {{-1.f, -1.f}, {1.f, -1.f}, {-1.f, 1.f}, {1.f, 1.f}}};
    if (!verts[0] || !verts[1] || !verts[2]) return;
    const auto p0 = to_ndc(*verts[0]), p1 = to_ndc(*verts[1]), p2 = to_ndc(*verts[2]);
    if (!p0 || !p1 || !p2) return;
    const float area = cross2(*p0, *p1, *p2);
    if (std::abs(area) >= 3.99f &&
        std::ranges::all_of(kCorners, [&](auto c) { return tri_contains(*p0, *p1, *p2, c); })) {
        out.covers_triangle3 = true;
        out.triangle3_ccw = area > 0.0f;
    }
    if (!verts[3]) return;
    const auto p3 = to_ndc(*verts[3]);
    if (!p3) return;
    const float a1 = cross2(*p0, *p1, *p2);
    const float a2 = cross2(*p2, *p1, *p3);
    if (a1 * a2 > 0.0f && std::abs(a1) + std::abs(a2) >= 3.99f &&
        std::ranges::all_of(kCorners, [&](auto c) {
            return tri_contains(*p0, *p1, *p2, c) || tri_contains(*p2, *p1, *p3, c);
        })) {
        out.covers_strip4 = true;
        out.strip4_ccw = a1 > 0.0f;
    }
    const float f2 = cross2(*p0, *p2, *p3);
    if (a1 * f2 > 0.0f && std::abs(a1) + std::abs(f2) >= 3.99f &&
        std::ranges::all_of(kCorners, [&](auto c) {
            return tri_contains(*p0, *p1, *p2, c) || tri_contains(*p0, *p2, *p3, c);
        })) {
        out.covers_fan4 = true;
        out.fan4_ccw = a1 > 0.0f;
    }
}

} // namespace detail

inline MetalRasterFullscreenProof AnalyzeDirectFullscreenProgram(
    std::span<const std::uint32_t> vertex_gcn,
    std::span<const std::uint32_t> fetch_gcn,
    bool fragment_may_discard,
    std::uint32_t fragment_outputs) {
    MetalRasterFullscreenProof out{};
    out.fragment_has_discard = fragment_may_discard;
    out.fragment_written_locations = fragment_outputs;
    if (!DirectFullscreenProofEnabled()) return out;

    auto parsed = std::make_shared<DirectFullscreenVertexProgram>();
    bool uses_dynamic = false;
    if (!detail::AnalyzeStraightLineGcn(vertex_gcn, parsed->main, uses_dynamic, false)) {
        return out;
    }
    if (!fetch_gcn.empty() &&
        !detail::AnalyzeStraightLineGcn(fetch_gcn, parsed->fetch, uses_dynamic, true)) {
        return out;
    }
    parsed->uses_dynamic = uses_dynamic;
    if (uses_dynamic) {
        out.uses_dynamic_buffers = true;
        out.cached_vertex_program = std::move(parsed);
        return out;
    }
    const auto no_mem = [](std::uint64_t, void*, std::size_t) { return false; };
    std::array<std::optional<std::array<float, 4>>, 4> verts{};
    for (std::uint32_t i = 0; i < 4; ++i) {
        verts[i] = detail::EvalDirectFullscreenVertex(*parsed, {}, 0, i, no_mem);
    }
    detail::ClassifyFullscreenVerts(verts, out);
    return out;
}

template <class ReadMem>
inline MetalRasterFullscreenProof EvaluateDirectFullscreenDynamic(
    const MetalRasterFullscreenProof& base_proof,
    std::span<const std::uint32_t> user_data,
    std::uint64_t shader_address,
    std::uint32_t first_vertex,
    ReadMem&& read_mem) {
    MetalRasterFullscreenProof out{};
    out.fragment_has_discard = base_proof.fragment_has_discard;
    out.fragment_written_locations = base_proof.fragment_written_locations;
    const auto* parsed = static_cast<const DirectFullscreenVertexProgram*>(base_proof.cached_vertex_program.get());
    if (!parsed) return out;
    std::array<std::optional<std::array<float, 4>>, 4> verts{};
    for (std::uint32_t i = 0; i < 4; ++i) {
        verts[i] = detail::EvalDirectFullscreenVertex(*parsed, user_data, shader_address,
                                                      first_vertex + i, read_mem);
    }
    detail::ClassifyFullscreenVerts(verts, out);
    return out;
}

} // namespace armgt::metal
