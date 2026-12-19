#include <armgt/direct/quad.hpp>
#include <armgt/direct/vector.hpp>
#include "lower.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <map>
#include <utility>
#include <cstdint>
#include <optional>
#include <vector>

namespace armgt::direct {
namespace {
using U = std::uint32_t;
using Wide = std::uint64_t;
// For local memory prove the byte address for *all* 64 possible patch
// indices, not just for the lane used by a debugger. Lose the fact if any
// intermediate would overflow, use an unknown source or mask off a bit.
struct Affine {
    U base{}, step{};
    bool operator==(const Affine&) const = default;
};
using Value = std::optional<Affine>;
using File = std::array<Value, 512>;

Value Const(U n) {
    return Affine{n, 0};
}
Wide Max(Affine v) {
    return v.base + Wide(v.step) * 63;
}
Value Multiply(Value a, Value b) {
    if (!a || !b || (a->step && b->step) || Max(*a) * Max(*b) > UINT32_MAX) return {};
    return Affine{a->base * b->base, a->step * b->base + b->step * a->base};
}
Value Plus(Value a, Value b) {
    if (!a || !b || Max(*a) + Max(*b) > UINT32_MAX) return {};
    return Affine{a->base + b->base, a->step + b->step};
}
bool Below(Value a, U limit) {
    return a && Max(*a) < limit;
}
Value Source(const File& regs, U selector, U hi) {
    if (selector >= regs.size()) return {};
    if (selector == 255) return Const(hi);
    if (selector >= 128 && selector <= 192) return Const(selector - 128);
    if (selector >= 128 && selector < 256) return {};
    return regs[selector];
}

Value VectorAddress(const Instruction& op, const VectorOp& v, const File& regs) {
    if (v.form != VectorForm::Normal) return {};
    auto x = Source(regs, v.src[0], op.hi);
    auto y = Source(regs, v.src[1], op.hi);
    auto z = Source(regs, v.src[2], op.hi);
    if (op.format == Format::Vop1 && op.opcode == 1) return x;
    if (op.format == Format::Vop2) {
        if (op.opcode == 11 && Below(x, 1 << 24) && Below(y, 1 << 24)) return Multiply(x, y);
        if (op.opcode == 37) return Plus(x, y);
    }
    if (op.format != Format::Vop3 || (op.hi & 0xf8000000u) || (op.lo & 0x1ff00u)) return {};
    switch (op.opcode) {
    case 328:
        if (y == Const(0) && z == Const(8) && Below(x, 256)) return x;
        break;
    case 349:
        if (y == Const(0)) return Plus(x, z);
        break;
    case 363: return Multiply(x, y);
    case 323:
        if (Below(x, 1 << 24) && Below(y, 1 << 24)) return Plus(Multiply(x, y), z);
        break;
    }
    return {};
}

struct Facts {
    File r{};
    std::bitset<128> original{};
    std::bitset<64> full{}; // SGPR pair that still holds the full incoming EXEC mask
    std::bitset<512> partial{};
    // Registers still holding the data committed to each packed factor.
    std::array<int, 6> factors{-1, -1, -1, -1, -1, -1};
    bool table{};

    void Set(U dst, Value value = {}) {
        if (dst < 128) {
            original.reset(dst);
            full.reset(dst / 2);
            if (dst < 4) table = false;
        }
        if (dst >= 256) {
            for (auto& f : factors)
                if (f == int(dst - 256)) f = -1;
            partial.set(dst, !full[63]);
        }
        r[dst] = value;
    }
    // A write under partial EXEC is only a fact for the same lanes.
    // Once EXEC changes it can expose a different value in that VGPR.
    void ResetMask() {
        for (U i = 256; i < 512; ++i)
            if (partial[i]) r[i].reset();
        partial.reset();
    }
    void Merge(const Facts& in) {
        full &= in.full;
        original &= in.original;
        partial |= in.partial;
        table &= in.table;
        for (U i = 0; i < 512; ++i)
            if (r[i] != in.r[i]) r[i].reset();
        for (U i = 0; i < 6; ++i)
            if (factors[i] != in.factors[i]) factors[i] = -1;
    }
};
} // namespace

std::optional<QuadAccess> PlanQuadAccess(std::span<const U> code, QuadStage stage,
                                         const QuadGroups::Group& group, std::string& error, U ls_hs_config) {
    auto p = AnalyzeFlow(code);
    const bool hull = stage == QuadStage::Hull;
    const bool indexed = stage == QuadStage::IndexedDomain;
    U pc = 0;
    const auto fail = [&](const char* reason) -> std::optional<QuadAccess> {
        error = std::to_string(pc) + " " + reason;
        return {};
    };
    if ((!hull && !indexed && stage != QuadStage::Domain) || !p || p.loops || !group.capacity ||
        group.capacity > 64 || !group.active_patches || group.active_patches > group.capacity)
        return fail("quad setup");
    // The indexed layout starts at an unaligned s[6:9] quartet. The
    // prologue makes two aligned copies, then consumes them at distinct
    // offsets. Do not infer descriptor values from the stage alone.
    constexpr std::array<U,7> setup{0x084602f2,0xbe8c0406,0xbe8e0408,0xc2a40d03,
                                     0xbe8a0408,0xbe880406,0xc2030901};
    const auto mesh = indexed ? IndexedMesh::ForDomain(ls_hs_config,code) : std::nullopt;
    if (mesh) {
        // These domain programs use three scalar layout loads through
        // s[4:7]. Register allocation varies. Check the root, load widths
        // and offsets here and prove descriptor liveness at the use below.
        if (group.capacity != mesh->capacity || code.size() < 6 || code[0] != 0xbeeb03ff ||
            (code[3] & 0xffc07fff) != 0xc2000506 || (code[4] & 0xffc07fff) != 0xc2000503 ||
            (code[5] & 0xffc07fff) != 0xc2000501) return fail("mesh layout loads");
    } else if (indexed && (ls_hs_config != IndexedQuad::config ||
                           group.capacity != IndexedQuad::capacity || code.size() < 9 ||
                           code[0] != 0xbeeb03ff || !std::ranges::equal(code.subspan(2,7), setup)))
        return fail("indexed layout loads");
    const std::array<Value, 7> layout = mesh ?
        std::array<Value,7>{Const(mesh->local_stride), Const(mesh->row_bytes), Const(mesh->capacity),
                            Const(mesh->InputBytes()), {}, {}, Const(mesh->PatchBytes())} : indexed ?
        std::array<Value,7>{Const(IndexedQuad::local_stride), Const(IndexedQuad::row_bytes),
                            Const(group.capacity), Const(IndexedQuad::input_bytes),
                            Const(IndexedQuad::mirror_bytes), Const(IndexedQuad::mirror_base),
                            Const(IndexedQuad::control_bytes)} :
        std::array<Value,7>{Const(36), Const(36), Const(group.capacity), Const(0), {}, {}, Const(144)};
    Facts f;
    f.original.set();
    f.full.set(63);
    // Single invocation per patch: HS v1 contains the packed control
    // point/patch index with zero high bits, DS v2 is the local patch.
    f.r[hull ? 257 : 258] = Affine{0, 1};
    std::map<U, Facts> joins;
    std::vector<QuadTransfer> words;
    U packed = 0, mirrored = 0, loads = 0, last_branch = 0, mesh_loads = 0;
    for (U i = 0; i < p.instructions.size(); ++i) {
        const auto& d = p.instructions[i];
        const auto [fmt, op, start, lo, hi, width] = d;
        pc = start;
        if (auto t = joins.find(i); t != joins.end()) {
            f.Merge(t->second);
            joins.erase(t);
        }
        const auto& c = p.control[i];
        if (c.action == FlowAction::End) {
            if (i + 1 != p.instructions.size() || !f.full[63]) return fail("exit");
            continue;
        }
        if (c.action != FlowAction::Execute) {
            if (c.action != FlowAction::SkipIf || c.target <= i || c.target >= p.instructions.size())
                return fail("branch");
            if (packed) return fail("conditional stores");
            last_branch = std::max(c.target, last_branch);
            auto [it, inserted] = joins.try_emplace(c.target, f);
            if (!inserted) it->second.Merge(f);
            continue;
        }
        switch (fmt) {
        case Format::Sop1:
        case Format::Sop2:
        case Format::Sopk:
        case Format::Sopp:
        case Format::Sopc: {
            lower::Operation effects;
            if (!lower::Scalar(d, effects)) return fail("scalar");
            const auto dst = (lo >> 16) & 127, lhs = lo & 255;
            const auto x = Source(f.r, lhs, hi), y = Source(f.r, (lo >> 8) & 255, hi);
            Value v;
            if (fmt == Format::Sopk && op == 0 && !(lo & 0x8000)) v = Const(lo & 65535);
            if (fmt == Format::Sop1 && op == 3) v = x;
            if (fmt == Format::Sop2 && op == 30 && y && !y->step)
                v = Multiply(x, Const(1u << (y->base & 31)));
            if (fmt == Format::Sop2 && op == 38) v = Multiply(x, y);
            if (fmt == Format::Sop1 && op == 10) return fail("whole-quad mask");
            const auto before = f.full;
            for (const auto& w : effects.writes) {
                if (w.dst == 126 || w.dst == 127) f.ResetMask();
                f.Set(w.dst, w.dst == dst ? v : Value{});
            }
            if (fmt == Format::Sop1 && op == 36 && before[63]) f.full.set(dst / 2);
            if (fmt == Format::Sop1 && op == 4 && lhs < 128 && !(lhs & 1) && before[lhs / 2])
                f.full.set(dst / 2);
            break;
        }
        case Format::Smrd: {
            U dst = (lo >> 15) & 127, n = 1u << (op & 7), offset = lo & 255;
            if (dst + n > 104 || op > 12 || (op & 7) > 4) return fail("scalar load");
            // Dynamic layout addresses are never treated as patch constants.
            // s[2:5] must still be the original verified layout quartet.
            const bool input = mesh ? (pc >= 3 && pc <= 5 && op == 8 &&
                               f.original[4] && f.original[5] && f.original[6] && f.original[7]) :
                               indexed ? (pc == 5 || pc == 8) :
                               op == 8 && ((lo >> 8) & 127) == 5 && offset < 7 && f.original[2] &&
                               f.original[3] && f.original[4] && f.original[5];
            if (mesh && pc >= 3 && pc <= 5) {
                if (!input) return fail("mesh descriptor overwritten");
                mesh_loads |= 1u << (pc - 3);
            }
            if (input && offset + n > layout.size()) return fail("layout load range");
            // The external factor V# is a four-word table load from
            // s[8:9], word 36. s10 supplies the hardware byte bias.
            const bool table = lo == 0xc0800924u && f.original[8] && f.original[9] && i >= last_branch;
            for (U j = 0; j < n; ++j)
                f.Set(dst + j, input ? layout[offset+j] : Value{});
            if (table) f.table = true;
            break;
        }
        case Format::Vop1:
        case Format::Vop2:
        case Format::Vop3:
        case Format::Vopc: {
            auto v = DecodeVector(d);
            if (!v || v->form != VectorForm::Normal || (v->writes_exec && !indexed)) return fail("ALU");
            if (v->writes_exec) {
                f.ResetMask();
                f.Set(126);
                f.Set(127);
            }
            if (v->dst != 0xffff) f.Set(v->dst, VectorAddress(d, *v, f.r));
            if (v->mask_dst != 0xffff) {
                f.Set(v->mask_dst);
                f.Set(v->mask_dst + 1);
            }
            break;
        }
        case Format::Mubuf: {
            if (indexed && (op == 1 || op == 14)) {
                const U dst = (hi >> 8) & 255, n = op == 1 ? 2 : 4;
                if (dst + n > 256 || (hi & 0x00800000u) || (lo & 0x10000u)) return fail("buffer load");
                for (U j = 0; j < n; ++j) f.Set(256 + dst + j);
                break;
            }
            const bool outer = op == 30;
            const U first = outer ? 0 : 4, n = outer ? 4 : 2;
            if (!hull || (op != 29 && !outer) || !f.full[63] || i < last_branch || !f.table ||
                !f.original[10] || (hi & 0xffff0000u) != 0x0a000000u ||
                (lo & 0x3ffff) != 0x5000 + first * 4 || (packed != (outer ? 0 : 15)) ||
                f.r[256 + (hi & 255)] != Affine{0, 24})
                return fail("factor store");
            const U vg = (hi >> 8) & 255;
            if (vg + n > 256) return fail("factor range");
            for (U j = 0; j < n; ++j) {
                f.factors[first + j] = int(vg + j);
                words.push_back({QuadOp::FactorWrite, i, (first + j) * 4, vg + j});
                packed |= 1u << (first + j);
            }
            break;
        }
        case Format::Ds: {
            const auto addr = f.r[256 + (hi & 255)];
            if (!addr || (lo & 0x30000)) return fail("local address");
            if (op == 54 || op == 55) {
                const U n = op == 54 ? 1 : 2, dst = hi >> 24;
                if ((hi & 0xffff00) || dst + n > 256) return fail("row read");
                for (U j = 0; j < n; ++j) {
                    Wide off = Wide(addr->base) + (n == 1 ? (lo & 65535) : 4 * ((lo >> (8 * j)) & 255));
                    if (off & 3) return fail("unaligned row read");
                    if (!indexed) {
                        if (addr->step != QuadGroups::patch_bytes || off >= QuadGroups::patch_bytes)
                            return fail("row range");
                    } else if (mesh) {
                        if (addr->step != mesh->PatchBytes() || off < mesh->InputBytes() ||
                            off >= mesh->InputBytes() + mesh->PatchBytes()) return fail("cross-patch mesh read");
                        off -= mesh->InputBytes();
                    } else if (addr->step == IndexedQuad::control_bytes && off >= IndexedQuad::input_bytes &&
                               off < IndexedQuad::input_bytes + IndexedQuad::control_bytes) {
                        off -= IndexedQuad::input_bytes;
                    } else if (addr->step == IndexedQuad::mirror_bytes && off == IndexedQuad::mirror_base + 96) {
                        off = IndexedQuad::control_bytes;
                    } else return fail("cross-patch indexed read");
                    words.push_back({QuadOp::RowLoad, i, U(off), dst + j});
                    f.Set(256 + dst + j);
                    ++loads;
                }
            } else if (hull && op == 14 && packed == 63 && f.full[63] && addr->step == 96 &&
                       addr->base == group.LocalBytes() && !(hi >> 24)) {
                for (U j = 0; j < 2; ++j) {
                    const U off = 4 * ((lo >> (8 * j)) & 255), vg = (hi >> (8 + 8 * j)) & 255;
                    // The LDS record puts its two inner factors first. The external
                    // buffer starts with the four outer factors instead.
                    U idx = off / 16;
                    if (off % 16 || idx >= 6 || (mirrored >> idx & 1) || f.factors[(idx + 4) % 6] != int(vg))
                        return fail("factor mirror");
                    mirrored |= 1 << idx;
                    words.push_back({QuadOp::FactorMirror, i, off, vg});
                }
            } else
                return fail("local transfer");
            break;
        }
        case Format::Exp:
            if (hull) return fail("hull export");
            break;
        default: return fail("unknown operation");
        }
    }
    if (mesh && mesh_loads != 7) return fail("missing mesh layout load");
    if (!joins.empty() || !loads || (hull && (packed != 63 || mirrored != 63))) return fail("incomplete");
    error.clear();
    return QuadAccess{std::move(p), std::move(words)};
}
} // namespace armgt::direct
