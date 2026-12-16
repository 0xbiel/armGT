#include <armgt/direct/sky.hpp>
#include <armgt/direct/vector.hpp>

#include "full_exec.hpp"
#include "lower.hpp"

#include <algorithm>
#include <bit>
#include <memory>
#include <utility>

namespace armgt::direct {
namespace {
using namespace lower;
using F = Format;
using A = FlowAction;

// Track the meaning of raw words independently of the emitted expressions.
// A descriptor, coordinate, mask or uniform face index must agree on every
// incoming edge. A conflict at an if/else join invalidates the corresponding
// proof.
enum Tag {
    Unknown, User, Group, Lane, Base, Coord, Immediate, Parameter, GroupFloat, FaceFloat, Layer, CubeFace, Fraction,
    Image, Sampler, Kind, ArrayKind, Cubes, Layers, LastLayer, LastMasked, Pitch, ArrayPitch,
    PcLow, PcHigh, PcCarry, TableLow, TableHigh, Row, ExecFull, Outside, Inside
};
struct Word {
    Tag tag = Unknown;
    U index = 0;
    bool Is(Tag t, U n = 0) const { return tag == t && index == n; }
    bool operator==(const Word&) const = default;
};
template <U kVectorCount>
struct SkyFacts {
    std::array<Word, 129> s{};
    std::array<Word, kVectorCount> v{};
    bool covered = false;
    Word Read(U r, U literal = 0) const {
        if (r < 128) return s[r];
        if (r <= 192) return {Immediate, r - 128};
        if (r <= 208) return {Immediate, 192u - r};
        if (r == 255) return {Immediate, literal};
        if (r >= vgpr && r < vgpr + v.size()) return v[r - vgpr];
        return {};
    }
    bool Pair(U r, Tag tag, U idx = 0) const {
        return r < 128 && !(r & 1u) && s[r].Is(tag, idx * 2) && s[r + 1].Is(tag, idx * 2 + 1);
    }
    void SetPair(U r, Tag tag, U idx = 0) {
        if (r < 128 && !(r & 1u)) {
            s[r] = {tag, idx * 2};
            s[r + 1] = {tag, idx * 2 + 1};
        }
    }
    std::pair<Tag, U> PairTag(U r) const {
        if (Pair(r, ExecFull)) return {ExecFull, 0};
        if (Pair(r, Inside)) return {Inside, 0};
        if (Pair(r, Outside, 0)) return {Outside, 0};
        if (Pair(r, Outside, 1)) return {Outside, 1};
        return {Unknown, 0};
    }
    void Kill(const Operation& op) {
        for (const auto& w : op.writes) {
            // A lane joining EXEC need not have run a masked coordinate producer.
            if (w.dst == exec || w.dst == exec + 1) {
                for (auto& word : v)
                    if (word.tag == Fraction || word.tag == CubeFace) word = {};
            }
            if (w.dst < s.size()) s[w.dst] = {};
            if (w.dst >= vgpr && w.dst < vgpr + v.size()) v[w.dst - vgpr] = {};
        }
    }
    bool Block(U r, U n, Tag tag, U off) const {
        if (r >= 128 || n > 128 - r) return false;
        for (U j = 0; j < n; ++j)
            if (!s[r + j].Is(tag, off + j)) return false;
        return true;
    }
    void Join(const SkyFacts& b) {
        for (U j = 0; j < s.size(); ++j)
            if (s[j] != b.s[j]) s[j] = {};
        for (U j = 0; j < v.size(); ++j)
            if (v[j] != b.v[j]) v[j] = {};
        covered = covered && b.covered;
    }
};

Text CheckPair(U r) { return "((" + Name(r) + "|" + Name(r + 1) + ")!=0u)"; }

template <bool Weather>
class Sky {
    using SkyKernel = SkyProgram<Weather>;
    using SkyImages = typename SkyKernel::Images;
    using SkySamplerSaturate = typename SkyKernel::Saturate;
    static constexpr U kVectorCount = Weather ? 44 : 28;
    static constexpr U kScalarCount = Weather ? 80 : 52;
    using Facts = SkyFacts<kVectorCount>;
    static bool ScalarTarget(U r) { return r < kScalarCount || r == vcc || r == vcc + 1; }

    const SkyImages& images;
    SkySamplerSaturate saturate_axes{};
    Program program;
    std::vector<Operation> ops;
    std::vector<std::pair<U, U>> unused;
    Facts state;
    U image_mask = 0, sampler_mask = 0, anchor = 0, address = 0, stores = 0, rows = 0;
    U broadcasts = 0, samples = 0;
    U current = 0;
    bool full_coverage = false;
    const bool inactive_cube;

    bool Flow(std::span<const U> code) {
        if (code.empty() || (Weather ? code.size() != 3295 : code.size() > 1198)) return false;
        std::vector<U> checked(code.begin(), code.end());
        std::optional<Instruction> first;
        for (U pc = 0; pc < code.size();) {
            const auto i = Decode(code, pc);
            if (!i) return false;
            if (i->format == F::Sop1 && i->opcode == 31) {
                // S_GETPC_B64 only forms the address of the embedded face
                // table. It cannot change control flow. Validate it as a
                // data producer after the structured walk validates targets.
                if (first || i->words != 1 || (i->lo & 255u)) return false;
                first = *i;
                checked[pc] = 0xbf800000u;
            }
            pc += i->words;
        }
        if (!first) return false;
        program = AnalyzeFlow(checked);
        if (!program || program.loops) return false;
        const auto it = std::ranges::find(program.instructions, first->pc, &Instruction::pc);
        if (it == program.instructions.end()) return false;
        *it = *first;
        return true;
    }

    bool Load(const Instruction& i, Operation& op) {
        const U code = i.opcode, dst = i.lo >> 15 & 127, root = (i.lo >> 9 & 63) * 2;
        // S_BUFFER_LOAD also encodes a literal dword offset in the next word.
        const bool literal = Weather && (i.lo & 511u) == 255u && i.words == 2;
        const U off = literal ? i.hi : (i.lo & 255);
        const U n = 1u << (code & 7);
        const bool fixed = i.lo & 256;
        if (dst + n > kScalarCount || dst % std::min(n, 4u)) return false;
        Tag tag = Unknown;
        U start = 0;
        if (code == 3 && fixed && !(off % 8) && off + n <= 8 * images.size() &&
            state.Block(root, 2, User, 12)) {
            tag = Image;
            start = SkyKernel::images + off;
        } else if (code == 2 && fixed && !(off % 4) && off + n <= 4 * SkyKernel::sampler_count &&
                   state.Block(root, 2, User, 14)) {
            tag = Sampler;
            start = SkyKernel::samplers + off;
        } else if (code >= 8 && code <= 11 && (fixed || literal) && off <= SkyKernel::params_words - n &&
                   state.Block(root, 4, User, 0)) {
            tag = Parameter;
            start = SkyKernel::params + off;
        } else if (code == 10 && !fixed && !literal && !rows && state.Read(off).Is(Row) &&
                   root + 4 <= kScalarCount && address && state.s[root].Is(TableLow, address) &&
                   state.s[root + 1].Is(TableHigh) && state.s[root + 2].Is(Immediate, 72) &&
                   state.s[root + 3].tag == Immediate) {
            const U control = state.s[root + 3].index;
            if ((control & 0xc7800000u) || ((control >> 12) & 7) != 4 || ((control >> 15) & 15) != 1)
                return false;
            // Each record has three words. The fourth destination of the
            // wide load must be provably dead on every successor path.
            for (U j = 0; j < 3; ++j)
                op.Write(dst + j, "flat[" + Literal(SkyKernel::faces + j) + "+3u*skyFace]");
            op.Write(dst + 3, "0u");
            unused.emplace_back(current, dst + 3);
            state.Kill(op);
            ++rows;
            return true;
        } else {
            return false;
        }
        for (U j = 0; j < n; ++j) {
            state.s[dst + j] = {tag, off + j};
            op.Write(dst + j, "flat[" + Literal(start + j) + "]");
        }
        return true;
    }

    bool ScalarOp(const Instruction& i, Operation& op) {
        const U code = i.opcode, dst = i.lo >> 16 & 127, x = i.lo & 255, y = i.lo >> 8 & 255;
        const Word a = state.Read(x, i.hi), b = state.Read(y, i.hi);
        if (i.format == F::Sop1 && code == 31) {
            if (anchor || dst >= kScalarCount || dst % 2) return false;
            anchor = (i.pc + 1) * sizeof(U);
            state.s[dst] = {PcLow};
            state.s[dst + 1] = {PcHigh};
            for (U j = 0; j < 2; ++j) {
                op.Write(dst + j, "0u");
                unused.emplace_back(current, dst + j);
            }
            return true;
        }
        if (i.format == F::Sop2 && code == 4) {
            if (!state.s[scc].Is(PcCarry) || !a.Is(Immediate, 0) || b.tag != PcHigh || dst >= kScalarCount)
                return false;
            state.s[dst] = {TableHigh};
            state.s[scc] = {};
            op.Write(dst, "0u");
            op.Write(scc, "false");
            unused.emplace_back(current, dst);
            unused.emplace_back(current, scc);
            return true;
        }
        if (i.format == F::Sop2 && code == 39) {
            if (!a.Is(User, 8) || !b.Is(Immediate, 13u << 16) || !ScalarTarget(dst)) return false;
            op.Write(dst, "(" + Name(x) + "&8191u)");
            op.Write(scc, "((" + Name(x) + "&8191u)!=0u)");
            state.s[dst] = {Cubes};
            state.s[scc] = {};
            return true;
        }
        const auto [px_tag, px_idx] = state.PairTag(x);
        const auto [py_tag, py_idx] = state.PairTag(y);
        const auto [pe_tag, pe_idx] = state.PairTag(exec);
        if (!Scalar(i, op)) return false;
        if (i.format == F::Sop1 && (code == 3 || code == 4) && x == dst) {
            op.writes.clear();
            return true;
        }
        state.Kill(op);
        if (i.format == F::Sop1) {
            if (code == 3) state.s[dst] = a;
            if (Weather && code == 11 && a.Is(Immediate, 1)) state.s[dst] = {Immediate, 0x80000000u};
            if (code == 4 && px_tag != Unknown) state.SetPair(dst, px_tag, px_idx);
            if (code == 36) {
                if (pe_tag != Unknown) state.SetPair(dst, pe_tag, pe_idx);
                if ((pe_tag == ExecFull && px_tag == Inside) ||
                    (pe_tag == Inside && (px_tag == ExecFull || px_tag == Inside))) {
                    state.SetPair(exec, Inside);
                } else if (pe_tag == ExecFull && px_tag == ExecFull) {
                    state.SetPair(exec, ExecFull);
                }
            }
            return true;
        }
        if (i.format == F::Sopk && code == 0) state.s[dst] = {Immediate, U(std::int16_t(i.lo))};
        if (i.format != F::Sop2) return true;
        if (code == 27 && px_tag == Outside && py_tag == Outside && px_idx != py_idx) {
            state.SetPair(dst, Inside);
            return true;
        }
        if (code == 15) {
            if ((px_tag == Inside && (py_tag == ExecFull || py_tag == Inside)) ||
                (py_tag == Inside && px_tag == ExecFull)) {
                state.SetPair(dst, Inside);
            } else if (px_tag == ExecFull && py_tag == ExecFull) {
                state.SetPair(dst, ExecFull);
            }
            return true;
        }
        Word value{};
        if (Weather && a.tag == Immediate && b.tag == Immediate) {
            if (code == 30) value = {Immediate, a.index << (b.index & 31u)};
            if (code == 36) value = {Immediate, ((1u << (a.index & 31u)) - 1u) << (b.index & 31u)};
        }
        if (code == 0 && a.tag == Immediate && b.tag == PcLow) {
            if (address || a.index > 16384u || anchor + a.index > 16384u || a.index % 4) return false;
            address = anchor + a.index;
            value = {TableLow, address};
            state.s[scc] = {PcCarry};
        }
        if (code == 30 && a.tag == Group && a.index <= 1 && b.Is(Immediate, 3)) value = {Base, a.index};
        if (code == 38 && a.tag == Layer && b.Is(Immediate, 12)) value = {Row};
        if (code == 38 && a.tag == Cubes && b.Is(Immediate, 6)) value = {Layers};
        if (code == 2 && a.tag == Layers && b.Is(Immediate, 5)) value = {LastLayer};
        if (code == 14 && ((a.Is(Immediate, 8191) && b.tag == LastLayer) ||
                           (b.Is(Immediate, 8191) && a.tag == LastLayer))) value = {LastMasked};
        if (code == 14 && ((a.Is(User, 7) && b.Is(Immediate, 0x0fffffffu)) ||
                           (b.Is(User, 7) && a.Is(Immediate, 0x0fffffffu)))) value = {Kind};
        if (code == 14 && ((a.Is(User, 8) && b.Is(Immediate, 0xffffe000u)) ||
                           (b.Is(User, 8) && a.Is(Immediate, 0xffffe000u)))) value = {Pitch};
        if (code == 16 && ((a.Is(Immediate, 0xd0000000u) && b.tag == Kind) ||
                           (b.Is(Immediate, 0xd0000000u) && a.tag == Kind))) value = {ArrayKind};
        if (code == 16 && ((a.tag == LastMasked && b.tag == Pitch) ||
                           (b.tag == LastMasked && a.tag == Pitch))) value = {ArrayPitch};
        if (value.tag != Unknown) state.s[dst] = value;
        return true;
    }

    // The reference folds the squared radius in the ray/sphere test before
    // multiplying by direction². Rounding (R * direction) twice instead can
    // flip the horizon comparison. Match the complete straight-line idiom,
    // including the opposite radius and the actual R² comparison literal.
    Text HorizonSquare(const VectorOp& square) const {
        if (square.src[0] != square.src[1] || current < 2 || current + 3 >= program.instructions.size()) return {};
        const auto* ins = program.instructions.data() + current - 2;
        for (U j = 0; j < 6; ++j) {
            const auto& c = program.control[current - 2 + j];
            if (c.action != A::Execute || (j && c.close)) return {};
        }
        if (ins[0].format != F::Vop2 || ins[0].opcode != 8 || ins[1].format != F::Vop1 || ins[1].opcode != 1 ||
            ins[3].format != F::Vop2 || ins[3].opcode != 3 || ins[4].format != F::Vop2 || ins[4].opcode != 31 ||
            ins[5].format != F::Vopc || ins[5].opcode != 3) return {};
        const auto scale = DecodeVector(ins[0]), height = DecodeVector(ins[1]), add = DecodeVector(ins[3]),
                   mac = DecodeVector(ins[4]), cmp = DecodeVector(ins[5]);
        if (!scale || !height || !add || !mac || !cmp || scale->src[0] != 255 || scale->dst != square.src[0] ||
            scale->src[1] == scale->dst || height->dst == scale->src[1] || height->dst == scale->dst ||
            height->dst == square.dst || add->src[0] != 255 || add->src[1] != height->dst || add->dst != height->dst ||
            mac->src[0] != add->dst || mac->src[1] != add->dst || mac->dst != square.dst ||
            cmp->src[0] != 255 || cmp->src[1] != square.dst) return {};
        const float radius = std::bit_cast<float>(ins[3].hi);
        if (ins[0].hi != (ins[3].hi ^ 0x80000000u) || !(radius > 1.0f) || ins[5].hi >= 0x7f800000u ||
            std::bit_cast<U>(radius * radius) != ins[5].hi) return {};
        const Text direction = "dvF(" + Name(scale->src[1]) + ")";
        return "dvU(dvF(" + Literal(ins[5].hi) + ")*(" + direction + "*" + direction + "))";
    }

    bool Vector(const Instruction& i, Operation& op) {
        const auto d = DecodeVector(i);
        if (!d) return false;
        const Word a = state.Read(d->src[0], i.hi), b = state.Read(d->src[1], i.hi),
                   c = state.Read(d->src[2], i.hi);
        if (d->form == VectorForm::ReadFirstLane) {
            // All surviving lanes belong to a single face and agree on the
            // converted index, including partially covered border tiles.
            if (a.tag != Layer || !ScalarTarget(d->dst)) return false;
            op.Write(d->dst, "skyFace");
            state.s[d->dst] = {Layer};
            ++broadcasts;
            return true;
        }
        if (d->form != VectorForm::Normal || (d->dst != 0xffff && (d->dst < vgpr ||
            d->dst >= vgpr + kVectorCount))) return false;
        std::array<Text, 3> expr;
        for (U j = 0; j < d->count; ++j) {
            expr[j] = Source(d->src[j], i.hi);
            if (expr[j].empty() || (d->src[j] >= vgpr + kVectorCount)) return false;
        }
        auto out = EmitVector(i, expr, d->mask_src == 0xffff ? Text{} : CheckPair(d->mask_src),
                              MultiplyAdd::Contract);
        if (out.value.empty() != (d->dst == 0xffff) || out.mask.empty() != (d->mask_dst == 0xffff)) return false;
        if (!out.value.empty()) {
            if constexpr (Weather) {
                if (i.format == F::Vop2 && i.opcode == 8) {
                    auto square = HorizonSquare(*d);
                    if (!square.empty()) out.value = std::move(square);
                }
                // A fractional turn needs no second range reduction.
                if (a.tag == Fraction && i.format == F::Vop1 && (i.opcode == 53 || i.opcode == 54)) {
                    const Text trig = i.opcode == 53 ? "sin" : "cos";
                    out.value = "dvU(" + trig + "(dvF(" + expr[0] + ")*6.283185307179586f))";
                }
            }
            op.masked = true;
            op.Write(d->dst, std::move(out.value));
        }
        if (!out.mask.empty()) {
            const U pair = d->mask_dst;
            if ((pair & 1u) || (pair >= kScalarCount && pair != vcc)) return false;
            op.mask_test = d->dst == 0xffff;
            if (op.mask_test) out.mask = CheckPair(exec) + "&&(" + out.mask + ")";
            op.setup = "[[maybe_unused]] const uint pred=0u-uint(" + out.mask + ");\n";
            op.Write(pair, "pred");
            op.Write(pair + 1, "pred");
            if (d->writes_exec) {
                op.Write(exec, "pred");
                op.Write(exec + 1, "pred");
            }
        }
        const bool full_exec = state.Pair(exec, ExecFull);
        state.Kill(op);
        const bool plain = i.format != F::Vop3 || !((i.lo & 0xf00u) || (i.hi & 0xf8000000u));
        if (!plain) return true;
        const U code = i.opcode + (i.format == F::Vop1 ? 384u : i.format == F::Vop2 ? 256u : 0u);
        if (!out.mask.empty() && d->dst == 0xffff && !d->writes_exec && full_exec) {
            if (code == 193 && b.tag == Coord && b.index < 2 && a.Is(Parameter, SkyKernel::bounds + b.index))
                state.SetPair(d->mask_dst, Outside, b.index);
            if (code == 196 && a.tag == Coord && a.index < 2 && b.Is(Parameter, SkyKernel::bounds + a.index))
                state.SetPair(d->mask_dst, Outside, a.index);
        }
        if (d->dst == 0xffff) return true;
        auto& dst = state.v[d->dst - vgpr];
        if (Weather && code == 416) dst = {Fraction};
        if (code == 324) dst = {CubeFace}; // V_CUBEID_F32
        if (code == 385) dst = a;
        if (code == 389 && a.Is(Group, 2)) dst = {GroupFloat};
        if (code == 259 && a.Is(Parameter, SkyKernel::face_base) && b.tag == GroupFloat) dst = {FaceFloat};
        if (code == 392 && a.tag == FaceFloat) dst = {Layer};
        if (code == 293 && a.tag == Base && b.Is(Lane, a.index)) dst = {Coord, a.index};
        if (code == 349 && a.tag == Base && b.Is(Immediate, 0) && c.Is(Lane, a.index)) dst = {Coord, a.index};
        return true;
    }

    ImageKind ViewKind(U index) const {
        return images[index] == ImageKind::Cube ? ImageKind::D2Array : images[index];
    }

    // The last cube sample must be dominated by the completed mode load
    // and the mode switch. Its final VCCNZ skips the sample when any active
    // lane sees mode != 2. Empty EXEC cannot issue a sample or widen on the way.
    bool GuardedCubeSample() const {
        const auto& ins = program.instructions;
        const auto& flow = program.control;
        U body = current;
        while (body && flow[body - 1].action == A::Execute) {
            --body;
            for (const auto& w : ops[body].writes)
                if (w.dst == exec || w.dst == exec + 1) return false;
        }
        if (body < 10) return false;
        const U first = body - 10;
        // Forward edges may join at the load, never inside this proof.
        for (U j = 0; j < first; ++j)
            if (flow[j].target > first && flow[j].target <= current) return false;
        const auto skip = [&](U n, U opcode) {
            return ins[n].format == F::Sopp && ins[n].opcode == opcode &&
                   flow[n].action == A::SkipIf && flow[n].target > current;
        };
        // Load() already verified the s[0:3] origin of S_BUFFER_LOAD_DWORD.
        return ins[first].lo == (0xc2090100u | SkyKernel::cube_mode) &&
               ins[first + 1].lo == 0xbf8c007fu && // lgkmcnt(0)
               ins[first + 2].lo == 0xd01a006au && ins[first + 2].hi == 0x2480u && // 0 != s18
               ins[first + 3].lo == 0xd01a0010u && ins[first + 3].hi == 0x24f2u && // 1 != s18
               ins[first + 4].lo == 0xd01a0012u && ins[first + 4].hi == 0x24f4u && // 2 != s18
               skip(first + 5, 6) && ins[first + 6].lo == 0x87ea107eu && // vcc = exec & s[16:17]
               skip(first + 7, 6) && ins[first + 8].lo == 0x87ea127eu && // vcc = exec & s[18:19]
               skip(first + 9, 7);
    }

    std::optional<std::pair<U, U>> ResolveSampler(U base) const {
        const U off = state.Read(base).index;
        if (!(off & 3) && off / 4 < SkyKernel::sampler_count && state.Block(base, 4, Sampler, off))
            return std::pair{off / 4, U{saturate_axes[off / 4]}};
        if constexpr (Weather) {
            for (U i = 0; i < kWeatherSamplers.size(); ++i) {
                const auto& words = kWeatherSamplers[i];
                bool match = true;
                for (U j = 0; j < 4; ++j) match &= state.s[base + j].Is(Immediate, words[j]);
                if (!match) continue;
                U sat = 0;
                for (U j = 0; j < 3; ++j)
                    if (((words[0] >> (3 * j)) & 7u) == 4) sat |= 1u << j;
                return std::pair{SkyKernel::sampler_count + i, sat};
            }
        }
        return {};
    }

    bool Sample(const Instruction& i, Operation& op) {
        auto d = DecodeImage(i);
        if (!d || (d->opcode != 39 && !(Weather && d->opcode == 36)) || !d->needs_sampler ||
            d->unorm || d->r128 || d->tfe || d->lwe) return false;
        const U t = state.Read(d->srsrc).index;
        if ((t & 7) || t / 8 >= images.size() || !state.Block(d->srsrc, 8, Image, t)) return false;
        const auto sampler = ResolveSampler(d->ssamp);
        if (!sampler) return false;
        const auto [sampler_idx, sat] = *sampler;
        const bool cube = images[t / 8] == ImageKind::Cube;
        const bool environment = SkyKernel::Environment(t / 8);
        if (Weather && ((sampler_idx == 0) != environment || (d->opcode == 36 && !environment))) return false;
        if (images[SkyKernel::cube_image] == ImageKind::Cube &&
            (sampler_idx == SkyKernel::cube_sampler) != (cube && !environment)) return false;
        if (cube) {
            // Even DA=0 carries a third address register for a plain cube.
            if (d->da || d->vaddr + 2u >= kVectorCount ||
                !state.v[d->vaddr + 2].Is(CubeFace)) return false;
            d->da = true;
        }
        const auto kind = ViewKind(t / 8);
        if (!d->da && kind == ImageKind::D2Array) return false;
        // Only the inline volume samplers carry a proven W address mode.
        if (kind == ImageKind::D3 && sampler_idx < SkyKernel::sampler_count) return false;
        const U dim = kind == ImageKind::D3 ? 3u : 2u;
        const U operands = dim + d->da + (d->opcode == 36);
        if (operands > 4 || (kind == ImageKind::D3 && d->da)) return false;
        std::array<Text, 4> coords{};
        for (U j = 0; j < operands; ++j) {
            if (d->vaddr + j >= kVectorCount) return false;
            coords[j] = Name(vgpr + d->vaddr + j);
            // SI cube UVs are biased to [1,2]. Undo that bias before filtering;
            // never saturate these registers or the face as ordinary 2D UVs.
            if (cube && j < 2u)
                coords[j] = "as_type<uint>(as_type<float>(" + coords[j] + ")-1.0f)";
            else if (j < dim && (sat & (1u << j)))
                coords[j] = "as_type<uint>(clamp(as_type<float>(" + coords[j] + "),0.0f,1.0f))";
        }
        const ImageBinding binding{"img" + std::to_string(t / 8), "smp" + std::to_string(sampler_idx), kind};
        const auto result = EmitImage(*d, binding, coords);
        if (!result || result->is_uint || result->zero_status || result->sparse_status ||
            result->result_count + d->vdata > kVectorCount) return false;
        op.masked = true;
        op.setup = "const uint4 color=as_type<uint4>(" + result->expression + ");\n";
        for (U j = 0; j < result->result_count; ++j)
            op.Write(vgpr + d->vdata + j, "color[" + Literal(result->lanes[j]) + "]");
        image_mask |= 1u << (t / 8);
        sampler_mask |= 1u << sampler_idx;
        ++samples;
        state.Kill(op);
        if (cube && !environment && inactive_cube) {
            if (!GuardedCubeSample()) return false;
            op = {}; // No sample, no writes, and no placeholder texture.
        }
        return true;
    }

    bool Store(const Instruction& i, Operation& op) {
        if (stores || i.lo != (0xf0004f00u | (8u << 18)) || (i.hi >> 21)) return false;
        const U base = (i.hi >> 16 & 31) * 4, addr = i.hi & 255, data = (i.hi >> 8) & 255;
        if (base + 8 > kScalarCount || data + 4 > kVectorCount || addr + 3 > kVectorCount) return false;
        if (!state.Block(base, 3, User, 4) || !state.s[base + 3].Is(ArrayKind) ||
            !state.s[base + 4].Is(ArrayPitch) || !state.Block(base + 5, 3, User, 9)) return false;
        if (!state.v[addr].Is(Coord, 0) || !state.v[addr + 1].Is(Coord, 1) || !state.v[addr + 2].Is(Layer))
            return false;
        op.masked = true;
        Text values;
        for (U j = 0; j < 4; ++j) values += (j ? "," : "") + Name(vgpr + data + j);
        op.effect = "dst.write(as_type<float4>(uint4(" + values + ")),group.xy*8u+lane.xy,group.z);\n";
        if (state.Pair(exec, Inside)) state.covered = true;
        ++stores;
        return true;
    }

    bool Step(const Instruction& i, Operation& op) {
        switch (i.format) {
        case F::Smrd: return Load(i, op);
        case F::Mimg: return i.opcode == 8 ? Store(i, op) : Sample(i, op);
        case F::Vop1: case F::Vop2: case F::Vop3: case F::Vopc: return Vector(i, op);
        case F::Sop1: case F::Sop2: case F::Sopc: case F::Sopp: case F::Sopk: return ScalarOp(i, op);
        default: return false;
        }
    }

    bool Lower() {
        for (U i = 0; i < 16; ++i) state.s[i] = {User, i};
        for (U i = 0; i < 3; ++i) state.s[16 + i] = {Group, i};
        for (U i = 0; i < 2; ++i) state.v[i] = {Lane, i};
        state.SetPair(exec, ExecFull);
        state.covered = false;
        const auto n = program.instructions.size();
        ops.resize(n);
        std::vector<std::unique_ptr<Facts>> joins(n);
        bool fall = true;
        for (current = 0; current < n; ++current) {
            const auto& c = program.control[current];
            const auto& i = program.instructions[current];
            if (joins[current]) {
                if (fall) state.Join(*joins[current]);
                else state = *joins[current];
                joins[current].reset();
            } else if (!fall) return false;
            if (c.loop || c.target <= current) return false;
            if (c.action == A::Execute) {
                if (!Step(i, ops[current])) return false;
            } else if (c.action == A::End) {
                if (current + 1 != n || i.lo != 0xbf810000u) return false;
                full_coverage = state.covered;
                break;
            } else if (c.action != A::SkipIf && c.action != A::Else && c.action != A::Pass) return false;
            fall = c.action != A::Else && !(i.format == F::Sopp && i.opcode == 2);
            if (!fall || c.target != current + 1) {
                if (c.target >= n) return false;
                Facts taken = state;
                if (c.action == A::SkipIf && i.format == F::Sopp && i.opcode == 8 && state.Pair(exec, Inside))
                    taken.covered = true;
                if (joins[c.target]) joins[c.target]->Join(taken);
                else joins[c.target] = std::make_unique<Facts>(taken);
            }
        }
        return stores == 1 && rows == 1 && broadcasts == 2 && samples == (Weather ? 45u : 8u) &&
               image_mask == (1u << images.size()) - 1 && sampler_mask == (1u << SkyKernel::total_samplers) - 1;
    }

    Text SourceText(const Analysis& analysis) const {
        Text source = "#include <metal_stdlib>\nusing namespace metal;\n";
        source += VectorHelpers();
        source += ImageHelpers();
        source += R"MSL(
kernel void armgt_direct_sky(
    uint3 group [[threadgroup_position_in_grid]],
    uint3 lane [[thread_position_in_threadgroup]],
    const device uint* flat [[buffer(0)]],
    texture2d_array<float, access::write> dst [[texture(0)]])MSL";
        for (U i = 0; i < images.size() - unsigned(inactive_cube); ++i)
            source += ",\n    " + TextureType({"", "", ViewKind(i)}) + " img" + std::to_string(i) +
                      " [[texture(" + std::to_string(i + 1) + ")]]";
        for (U i = 0; i < SkyKernel::total_samplers; ++i) {
            if (inactive_cube && i == SkyKernel::cube_sampler) continue;
            source += ",\n    sampler smp" + std::to_string(i) + " [[sampler(" + std::to_string(i) + ")]]";
        }
        source += Weather ? "){\nif(any(group >= uint3(32u,32u,6u)))return;\n"
                          : "){\nif(any(group >= uint3(8u,8u,6u)))return;\n";
        // For a projected single layer the output index remains relative
        // to the view, while table loads and lane broadcasts use the guest face.
        source += "const uint skyFace=group.z+uint(as_type<float>(flat[" +
                  Literal(SkyKernel::params + SkyKernel::face_base) + "]));\nif(skyFace>=6u)return;\n";
        for (U r = 0; r < slots; ++r) {
            if (!analysis.registers[r]) continue;
            const auto name = Name(r);
            if (name.empty()) return {};
            Text value = r == scc ? "false" : "0u";
            if (analysis.pc.front().needed[r]) {
                if (r < 16) value = "flat[" + Literal(r) + "]";
                else if (r < 19) value = Text("group.") + "xyz"[r - 16];
                else if (r == exec || r == exec + 1) value = "0xffffffffu";
                else if (r == vgpr || r == vgpr + 1) value = Text("lane.") + "xy"[r - vgpr];
            }
            source += (r == scc ? "bool " : "uint ") + name + "=" + value + ";\n";
        }
        return source + Emit(program, ops, analysis, false) + "}\n";
    }

public:
    Sky(const SkyImages& views, const SkySamplerSaturate& sat, bool inactive)
        : images(views), saturate_axes(sat), inactive_cube(inactive) {}
    std::optional<SkyKernel> Run(std::span<const U> code) {
        if (inactive_cube && images[SkyKernel::cube_image] != ImageKind::Cube) return {};
        for (U j = 0; j < images.size(); ++j)
            if (!SkyKernel::Accepts(j, images[j])) return {};
        for (const auto mask : saturate_axes)
            if (mask & ~3u) return {};
        if (!Flow(code) || !Lower() || address < code.size_bytes()) return {};
        RefineExec(program, ops, kVectorCount);
        const auto analysis = Analyze(program, ops);
        for (const auto& [pc, slot] : unused)
            if (analysis.pc[pc].live[slot]) return {};
        auto source = SourceText(analysis);
        if (source.empty() || source.size() > (Weather ? 192u : 128u) << 10) return {};
        return SkyKernel{address, full_coverage, std::move(source)};
    }
};
} // namespace

template <bool Weather>
std::optional<SkyProgram<Weather>> CompileSky(std::span<const std::uint32_t> code,
    const typename SkyProgram<Weather>::Images& images, const typename SkyProgram<Weather>::Saturate& saturate_axes,
    bool inactive_cube) {
    return Sky<Weather>(images, saturate_axes, inactive_cube).Run(code);
}
template std::optional<SkyKernel> CompileSky<false>(std::span<const std::uint32_t>, const SkyImages&,
                                                    const SkySamplerSaturate&, bool);
template std::optional<WeatherSkyKernel> CompileSky<true>(std::span<const std::uint32_t>,
    const WeatherSkyKernel::Images&, const WeatherSkyKernel::Saturate&, bool);
} // namespace armgt::direct
