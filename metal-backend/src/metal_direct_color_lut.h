#pragma once

#include "metal_direct_volume_seed.h"

#include <bit>
#include <bitset>
#include <optional>
#include <vector>

namespace armgt::metal::volume::lut {

// Lower the forward-only, pointwise color transform. The scalar table
// selects the curve, so a change of exposure or curve needs no new PSO.
// The only memory operations are bounded reads of V#8 and a single write
// to the invoking thread's XYZ position in T#0.
constexpr unsigned kWords = 44;
constexpr unsigned kFlatWords = 16 + kWords;
constexpr unsigned kProgramWords = 2469;
constexpr unsigned kVcc = 106;

inline bool Grid(const MetalGuestComputeDispatch& d) {
    return d.shader_address && d.pgm_rsrc1 == 0x2c00c4 && d.pgm_rsrc2 == 0x1398 &&
           d.workgroup_size == Group{4,4,4} && d.group_count == Group{16,16,16} &&
           d.group_start == Group{} && d.partial_workgroup_size == Group{} && !d.indirect_args_address;
}

inline std::optional<GuestMemoryRange> Destination(RegisterWords r) {
    using T = MetalGuestTextureType;
    using Fmt = MetalGuestTextureFormat;
    // The high nibble of T#2 is a performance hint, not part of the extent.
    if ((r[1] & ~255u) != 0x1cc00000u || (r[2] & 0x0fffffffu) != 0x000fc03fu ||
        r[3] != 0xa1300977u || r[5] || r[6] || r[7]) return {};
    bool oversized = false;
    const auto* t = DecodeMetalGuestTextureCached(r.first<8>(), Fmt::Rgba16Float, T::Texture3D, &oversized);
    if (!t || oversized || t->layout != MetalGuestTextureLayout::Thick1D ||
        t->layers != 1 || t->guest_first_layer || t->sample_count != 1 || t->mips.size() != 1 ||
        t->GuestReadBytes() != 64 * 64 * 64 * 8) return {};
    const auto& m = t->mips.front();
    if (m.width != 64 || m.height != 64 || m.depth != 64 || m.pitch_blocks != 64 ||
        m.guest_offset || m.guest_slice_bytes != 64 * 64 * 8) return {};
    GuestMemoryRange result{t->address, t->GuestReadBytes()};
    if (!InputRange(result)) return {};
    return result;
}

template<class Read, class ResolveBuffer>
bool Resolve(RegisterWords r, std::span<U> flat, Read read, const GuestMemoryMap* map,
             ResolveBuffer buffer) {
    if (flat.size() != kFlatWords) return false;
    const auto image = Destination(r);
    const auto address = buffer(r);
    if (!image || !address) return false;
    const GuestMemoryRange table{address, kWords * 4};
    if (!InputRange(table) || Overlap(map, table, *image)) return false;
    std::ranges::copy(r, flat.begin());
    auto values = flat.subspan(16);
    if (!read(address, std::as_writable_bytes(values))) return false;
    // Mode >= 15 or unordered takes the exit with no store. Such a kernel
    // must not claim full coverage, including on a cached dispatch.
    return std::bit_cast<float>(values[9]) < 15.0f;
}

class Kernel {
    enum class Value : unsigned char {
        Missing, Lane, Uniform, Mode, Limit, Always,
        GroupX, GroupY, GroupZ, LocalX, LocalY, LocalZ, BaseX, BaseY, BaseZ, X, Y, Z
    };
    static bool Uniform(Value v) {
        return v == Value::Uniform || v == Value::Mode || v == Value::Limit || v == Value::Always;
    }

    struct State {
        std::array<Value,108> scalar{}, mask{};
        std::array<Value,20> vgpr{};
        std::bitset<108> pending;
        bool table = true;
        bool exits = false;
        bool stored = false;
        bool false_scc = false;

        void Clobber(U reg) {
            scalar[reg] = Value::Missing;
            mask[reg & ~1u] = Value::Missing;
            if (reg >= 8 && reg <= 11) table = false;
        }
        void SetMask(U reg, Value info) {
            Clobber(reg);
            Clobber(reg + 1);
            mask[reg] = info;
        }

        // Only values defined on every reaching path survive a join.
        static Value Common(Value a, Value b) {
            if (a == b) return a;
            if (a == Value::Missing || b == Value::Missing) return Value::Missing;
            return Uniform(a) && Uniform(b) ? Value::Uniform : Value::Lane;
        }
        bool Merge(const State& other) {
            if (other.exits) return true;
            if (exits) { *this = other; return true; }
            if (stored != other.stored) return false;
            for (U j = 0; j < vgpr.size(); ++j) vgpr[j] = Common(vgpr[j], other.vgpr[j]);
            for (U j = 0; j < scalar.size(); ++j) {
                scalar[j] = Common(scalar[j], other.scalar[j]);
                mask[j] = Common(mask[j], other.mask[j]);
            }
            pending |= other.pending;
            table &= other.table;
            false_scc &= other.false_scc;
            return true;
        }
    } state;

    struct Scope {
        U end;
        State alternate;
        bool covered = false;
        bool has_else = false;
    };
    std::vector<Scope> stack;
    Text body;
    U saved = 0, restore = 0, stores = 0, error_pc = 0;
    bool expect_exec_branch = false;
    std::bitset<108> used_s, used_m;
    std::bitset<20> used_v;

    static Text V(U n) { return "v" + std::to_string(n); }
    static Text S(U n) { return "s" + std::to_string(n); }
    static Text M(U n) { return "p" + std::to_string(n); }
    void Line(const Text& line) {
        body.append(4 * (stack.size() + 1), ' ');
        body += line + "\n";
    }

    bool Close(U pc) {
        while (!stack.empty() && stack.back().end == pc) {
            const auto closed = stack.back();
            stack.pop_back();
            Line("}");
            if (!closed.covered && !state.Merge(closed.alternate)) return false;
        }
        return stack.empty() || stack.back().end > pc;
    }

    bool Branch(const Op& i) {
        const U pc = i.pc, dest = pc + 1 + (i.lo & 0xffffu);
        if (i.opcode == 12) {
            if (i.lo != 0xbf8c007fu) return false;
            state.pending.reset();
            return true;
        }
        if (i.opcode == 1) return pc == kProgramWords-1 && i.lo == 0xbf810000u;
        if (dest <= pc + 1 || dest >= kProgramWords) return false;
        if (i.opcode == 2) {
            if (saved || stack.empty() || stack.back().end != pc + 1) return false;
            if (dest == kProgramWords - 1) {
                if (!state.stored) return false;
                state.exits = true;
                Line("return;");
                return true;
            }
            auto& scope = stack.back();
            if (scope.has_else || scope.covered || (stack.size() > 1 && dest > stack[stack.size()-2].end))
                return false;
            std::swap(scope.alternate, state);
            scope.end = dest;
            scope.has_else = true;
            Line("} else {");
            return true;
        }
        if (stack.size() >= 16 || (!stack.empty() && dest > stack.back().end)) return false;
        const auto condition = state.mask[kVcc];
        if (i.opcode == 6) {
            // A wave VCCZ may only become a scalar branch for a comparison
            // of uniform values while EXEC is full.
            if (saved || !Uniform(condition)) return false;
        } else if (i.opcode == 8) {
            if (!saved || !expect_exec_branch || (restore && restore != dest)) return false;
            restore = dest;
            expect_exec_branch = false;
        } else return false;
        if (condition == Value::Missing) return false;
        Line("if (" + M(kVcc) + ") {");
        stack.push_back({dest,state,condition == Value::Always});
        if (saved && state.mask[saved] != Value::Always) {
            state.SetMask(saved,Value::Always);
            stack.back().alternate.SetMask(saved,Value::Always);
        }
        return true;
    }

    bool Load(const Op& i) {
        const U dst = i.lo >> 15 & 127u, offset = i.lo & 255u;
        if (saved || !state.table || (i.lo >> 9 & 63u) != 4 || !(i.lo & 256u) ||
            i.opcode < 8 || i.opcode > 11 || dst < 8) return false;
        const U count = 1u << (i.opcode - 8);
        if (offset + count > kWords || dst + count > 32) return false;
        for (U j = 0; j < count; ++j) {
            const U r = dst + j;
            if (state.pending[r]) return false;
            state.Clobber(r);
            state.pending.set(r);
            state.scalar[r] = offset + j == 9 ? Value::Mode : Value::Uniform;
            used_s.set(r);
            Line(S(r) + " = u[" + std::to_string(offset+j) + "];");
        }
        return true;
    }

    bool Scalar(const Op& i) {
        const U a = i.lo & 255u, b = i.lo >> 8 & 255u, dst = i.lo >> 16 & 127u;
        if (i.format == F::Sop1 && i.opcode == 4) {
            if (dst != 126 || i.pc != restore || !saved || a != saved ||
                state.mask[saved] != Value::Always) return false;
            used_m.set(saved);
            Line(M(saved) + " = true;");
            saved = restore = 0;
            return true;
        }
        if (saved) return false;
        if (i.format == F::Sopc) {
            if (i.opcode != 7 || a != 128 || b != 128) return false;
            state.false_scc = true;
            return true;
        }
        if (dst < 8 || (dst > 31 && dst != kVcc) || state.pending[dst]) return false;
        if (i.format == F::Sop1 && i.opcode == 3 && a == 255) {
            state.Clobber(dst);
            state.scalar[dst] = i.hi == 0x41700000u ? Value::Limit : Value::Uniform;
            used_s.set(dst);
            Line(S(dst) + " = " + std::to_string(i.hi) + "u;");
            return true;
        }
        if (i.format == F::Sop2 && i.opcode == 30 && a >= 12 && a <= 14 && b == 130) {
            if (state.scalar[a] != Value(unsigned(Value::GroupX) + a - 12)) return false;
            state.Clobber(dst);
            state.scalar[dst] = Value(unsigned(Value::BaseX) + a - 12);
            used_s.set(dst);
            Line(S(dst) + " = id." + Text(1,"xyz"[a-12]) + " & ~3u;");
            state.false_scc = false;
            return true;
        }
        if ((dst & 1u) || state.pending[dst+1]) return false;
        if (i.format == F::Sop1 && i.opcode == 36 && a == kVcc) {
            if (state.mask[kVcc] == Value::Missing) return false;
            saved = dst;
            expect_exec_branch = true;
            state.false_scc = false;
            return true;
        }
        if (dst != kVcc) return false;
        Text expr;
        Value tag = Value::Lane;
        if (i.format == F::Sop1 && i.opcode == 8 && a < 32 && state.mask[a] != Value::Missing) {
            expr = "!" + M(a);
        } else if (i.format == F::Sop2 && i.opcode == 15 && a == 126 && b < 32 &&
                   state.mask[b] != Value::Missing) {
            expr = M(b);
            tag = state.mask[b];
        } else if (i.format == F::Sop2 && i.opcode == 27 && a <= kVcc && b <= kVcc &&
                   state.mask[a] != Value::Missing && state.mask[b] != Value::Missing) {
            expr = "!(" + M(a) + " || " + M(b) + ")";
        } else if (i.format == F::Sop2 && i.opcode == 11 && state.false_scc && b == 128) {
            expr = "false";
            tag = Value::Uniform;
        } else return false;
        used_m.set(dst);
        state.SetMask(dst,tag);
        state.false_scc = false;
        Line(M(dst) + " = " + expr + ";");
        return true;
    }

    bool Vector(const Op& ins) {
        const auto d = direct::DecodeVector(ins);
        if (!d || d->form != direct::VectorForm::Normal || d->count > 3) return false;
        std::array<Text,3> args;
        std::array<Value,3> types{};
        for (U j = 0; j < d->count; ++j) {
            const U r = d->src[j];
            if (r >= 256 && r < 256 + state.vgpr.size()) {
                args[j] = V(r-256);
                types[j] = state.vgpr[r-256];
            } else if (r < state.scalar.size()) {
                if (state.pending[r]) return false;
                args[j] = S(r);
                types[j] = state.scalar[r];
                if (types[j] == Value::GroupX || types[j] == Value::GroupY ||
                    types[j] == Value::GroupZ) return false;
            } else {
                args[j] = Literal(r,ins.hi);
                types[j] = Value::Uniform;
            }
            if (types[j] == Value::Missing || args[j].empty()) return false;
        }
        Text predicate;
        if (d->mask_src != 0xffff) {
            if (d->mask_src >= state.mask.size() || state.mask[d->mask_src] == Value::Missing ||
                d->mask_src == saved) return false;
            predicate = M(d->mask_src);
        }
        const auto expr = direct::EmitVector(ins,args,predicate,direct::MultiplyAdd::Contract);
        if (expr.value.empty() != (d->dst == 0xffff) || expr.mask.empty() != (d->mask_dst == 0xffff))
            return false;
        if (!expr.value.empty()) {
            if (d->dst < 256 || d->dst >= 256 + state.vgpr.size()) return false;
            const U reg = d->dst - 256;
            auto tag = Value::Lane;
            if (ins.format == F::Vop1 && ins.opcode == 1 && !saved && Uniform(types[0]))
                tag = types[0];
            if (ins.format == F::Vop2 && ins.opcode == 37 && !saved) {
                for (U j = 0; j < 3; ++j) {
                    if (types[0] == Value(unsigned(Value::BaseX) + j) &&
                        types[1] == Value(unsigned(Value::LocalX) + j))
                        tag = Value(unsigned(Value::X) + j);
                }
            }
            state.vgpr[reg] = tag;
            used_v.set(reg);
        }
        // V_ADD_I32 reads its old operands for both the sum and carry.
        // Materialize the predicate first, before replacing the destination.
        if (!expr.mask.empty()) {
            const U reg = d->mask_dst;
            if ((reg & 1u) || reg < 8 || (reg >= 32 && reg != kVcc) ||
                reg == saved || state.pending[reg] || state.pending[reg+1]) return false;
            auto tag = Value::Lane;
            if (!saved && d->count == 2 && Uniform(types[0]) && Uniform(types[1]) &&
                expr.value.empty() && predicate.empty()) {
                tag = Value::Uniform;
                // Unmodified V_CMP_LT_F32 against the checked mode limit.
                if (ins.format == F::Vop3 && ins.opcode == 1 && !(ins.lo & 0x1ff00u) &&
                    !(ins.hi & 0xfffc0000u) && types[0] == Value::Mode && types[1] == Value::Limit)
                    tag = Value::Always;
            }
            state.SetMask(reg,tag);
            used_m.set(reg);
            Line(M(reg) + " = " + expr.mask + ";");
        }
        if (!expr.value.empty()) Line(V(d->dst-256) + " = " + expr.value + ";");
        if (d->writes_exec) {
            if (!saved || d->mask_dst != kVcc) return false;
            expect_exec_branch = true;
        }
        return true;
    }

    bool Step(const Op& ins) {
        if (expect_exec_branch && !(ins.format == F::Sopp && ins.opcode == 8)) return false;
        if (restore == ins.pc && !(ins.format == F::Sop1 && ins.opcode == 4)) return false;
        switch (ins.format) {
        case F::Smrd: return Load(ins);
        case F::Sop1: case F::Sop2: case F::Sopc: return Scalar(ins);
        case F::Sopp: return Branch(ins);
        case F::Vop1: case F::Vop2: case F::Vop3: case F::Vopc: return Vector(ins);
        case F::Mimg:
            if (saved || state.stored || ins.lo != 0xf0200f00u || ins.hi != 4 ||
                state.vgpr[4] != Value::X || state.vgpr[5] != Value::Y || state.vgpr[6] != Value::Z ||
                std::find(state.vgpr.begin(),state.vgpr.begin()+4,Value::Missing) != state.vgpr.begin()+4)
                return false;
            ++stores;
            state.stored = true;
            Line("dst.write(as_type<float4>(uint4(v3, v2, v1, v0)), id);");
            return true;
        default: return false;
        }
    }

public:
    bool Lower(std::span<const U> code) {
        // The metadata pointer and trace marker have no data users. Do not
        // discard arbitrary scalar instructions ahead of the first load.
        if (code.size() != kProgramWords || code[0] != 0xbeeb03ffu ||
            code[1] < (kProgramWords-1)/2 || code[1] > (kProgramWords-1)/2+3 ||
            code[2] != 0xbefc03ffu ||
            code[4] != 0xbf960000u || code.back() != 0xbf810000u) return false;
        for (U j = 0; j < 3; ++j) {
            state.scalar[12+j] = Value(unsigned(Value::GroupX) + j);
            state.vgpr[j] = Value(unsigned(Value::LocalX) + j);
            used_v.set(j);
            Line(V(j) + " = id." + Text(1,"xyz"[j]) + " & 3u;");
        }
        for (U pc = 5; pc < code.size();) {
            error_pc = pc;
            const auto ins = direct::Decode(code,pc);
            if (!ins || !ins->words || !Close(pc) || state.exits || !Step(*ins)) return false;
            pc += ins->words;
        }
        return stack.empty() && !saved && state.stored && stores == 6;
    }
    U ErrorPc() const { return error_pc; }

    Text Source() const {
        Text declarations;
        for (U j = 0; j < used_v.size(); ++j)
            if (used_v[j]) declarations += "    uint " + V(j) + ";\n";
        for (U j = 0; j < used_s.size(); ++j) {
            if (used_s[j]) declarations += "    uint " + S(j) + ";\n";
            if (used_m[j]) declarations += "    bool " + M(j) + ";\n";
        }
        return "#include <metal_stdlib>\nusing namespace metal;\n" + direct::VectorHelpers() + R"MSL(
kernel void armgt_direct_compute(uint3 id [[thread_position_in_grid]],
                                const device uint* flat [[buffer(0)]],
                                texture3d<float, access::write> dst [[texture(0)]]) {
    const device uint* u = flat + 16;
)MSL" + declarations + body + "}\n";
    }
};

template<class ResolveBuffer>
std::optional<MetalVerifiedComputeProgram> Compile(
        const MetalGuestComputeDispatch& dispatch, const MetalGuestShader& shader,
        MetalTessellationMslStage& msl, Text& error, const MetalShaderInputReader& read,
        std::optional<MetalDirectComputeOverwrite>* overwrite, ResolveBuffer buffer) {
    Kernel kernel;
    if (!Grid(dispatch) || !kernel.Lower(shader.code)) {
        error = "Direct compute unproven color transform at word " + std::to_string(kernel.ErrorPc());
        return {};
    }
    std::array<U,kFlatWords> flat{};
    if (!read || !Resolve(dispatch.user_data,flat,read,nullptr,buffer)) {
        error = "Direct compute invalid color transform inputs";
        return {};
    }
    auto refresh = [buffer](const MetalShaderInputMemory& mem, RegisterWords regs, std::span<U> words) {
        return Resolve(regs,words,[&](auto a,auto b){return mem.Read(a,b);},&mem.map,buffer);
    };
    MetalVerifiedComputeProgram result{};
    result.workgroup_size = dispatch.workgroup_size;
    result.pgm_rsrc1 = dispatch.pgm_rsrc1;
    result.pgm_rsrc2 = dispatch.pgm_rsrc2;
    auto& stage = result.stage;
    stage.program.gcn = shader.code;
    stage.program.orb_hash = shader.hash;
    stage.program.resources1 = dispatch.pgm_rsrc1;
    stage.program.resources2 = dispatch.pgm_rsrc2;
    stage.program.matches_specialization = [refresh](const auto& mem,const auto& program) {
        std::array<U,kFlatWords> current{};
        return refresh(mem,program.UserData(),current);
    };
    MetalVerifiedShaderSrt srt{};
    srt.flat_buffer = MetalVerifiedShaderSrt::Binding{0,0,{}};
    srt.dword_count = kFlatWords;
    srt.refresh = [refresh](const auto& mem, auto regs, auto words, auto& message) {
        if (refresh(mem,regs,words)) return true;
        message = "Direct compute color transform parameters or layout changed";
        return false;
    };
    stage.srt = std::move(srt);
    stage.images.push_back({0,16,0,MetalGuestTextureFormat::Rgba16Float,MetalGuestTextureType::Texture3D,
                            {},false,true});
    msl.resources.push_back({Resource::StorageBuffer,0,0,0,{},1});
    msl.resources.push_back({Resource::StorageTexture,0,16,0,{},1,false,true});
    msl.shader.entry_point = "armgt_direct_compute";
    msl.shader.source = kernel.Source();
    if (overwrite) {
        *overwrite = MetalDirectComputeOverwrite{
            .lod = {0,16,0,false,true,{}},
            .coverage = {.descriptor_set=0, .descriptor_binding=16, .group_size={4,4,4}, .dimensions=3},
            .matches_grid = Grid
        };
    }
    return result;
}

} // namespace armgt::metal::volume::lut
