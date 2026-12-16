#include "air_program.hpp"
#include "spills.hpp"

#include <armgt/direct/air_buffer.hpp>
#include <armgt/direct/air_image.hpp>
#include <armgt/direct/air_scalar.hpp>
#include <armgt/direct/air_vector.hpp>
#include <armgt/direct/buffer.hpp>
#include <armgt/direct/vector.hpp>
#include <algorithm>
#include <array>
#include <utility>
#include <vector>

namespace armgt::direct::air {
namespace {

using Text = std::string;
using U = std::uint32_t;
using State = std::array<Text, lower::slots>;
using lower::Registers;
using lower::scc;
using lower::exec;
using lower::vcc;
using lower::vgpr;

Text Num(U n) { return std::to_string(n); }
Text Label(U n) { return "b" + Num(n); }
Text Type(U r) { return r == scc ? "i1" : "i32"; }
Text Memory(U slot) { return "%mem" + Num(slot); }

Text Select(Builder& b, const Text& cond, const Text& yes, const Text& no) {
    if (yes == no || cond == "true") return yes;
    if (cond == "false") return no;
    return b.Assign("select i1 " + cond + ", i32 " + yes + ", i32 " + no);
}
Text Mask(Builder& b, const State& regs, U pair) {
    const auto& a = regs[pair];
    const auto& h = regs[pair+1];
    if (a == "-1" || h == "-1") return "true";
    if (a == "0" && h == "0") return "false";
    const auto bits = a == h || h == "0" ? a :
                      a == "0" ? h : b.Assign("or i32 " + a + ", " + h);
    return b.Assign("icmp ne i32 " + bits + ", 0");
}

struct Phi {
    U reg;
    Text name;
};
struct Block {
    U begin{}, end{}; // instruction range [begin,end)
    std::vector<U> predecessors;
    std::vector<Phi> joins;
    State regs;
    Text code;
};

struct Function {
    Builder& b;
    const lower::Frontend& ir;
    const FragmentState& state;
    Entry& entry;
    const Program& program;
    std::vector<Block> blocks;
    std::vector<U> owner;
    IoValues io;
    std::array<Text,kBufferSlots> bytes, stride;
    Text result_type;
    bool discard{};

    Function(Builder& b, const lower::Frontend& ir, const FragmentState& state, Entry& entry)
        : b(b), ir(ir), state(state), entry(entry), program(ir.program) {}

    bool Graph() {
        const U count = static_cast<U>(program.instructions.size());
        std::vector<bool> start(count+1);
        start[0] = true;
        for (U i=0; i<count; ++i) {
            const auto& ctrl = program.control[i];
            if (ctrl.action == FlowAction::Execute || ctrl.action == FlowAction::Pass) continue;
            start[i+1] = true;
            start[ctrl.target] = true;
        }
        const auto size = std::count(start.begin(),start.end(),true);
        if (size > 1025) return false;
        // Block zero holds unconditionally available arguments and loads.
        // It also gives a loop at instruction zero a real predecessor.
        blocks.reserve(size+1);
        blocks.emplace_back();
        owner.resize(count);
        for (U i=0; i<count; ++i) {
            if (start[i]) blocks.emplace_back().begin=i;
            owner[i] = static_cast<U>(blocks.size()-1);
            blocks.back().end=i+1;
        }
        blocks[1].predecessors.push_back(0);
        for (U id=1; id<blocks.size(); ++id) {
            const U i=blocks[id].end-1;
            const auto& step = program.control[i];
            if (step.action == FlowAction::End) continue;
            const auto& ins = program.instructions[i];
            const U target = owner[step.target];
            blocks[target].predecessors.push_back(id);
            if (step.target!=i+1 && ins.opcode!=2) blocks[id+1].predecessors.push_back(id);
        }
        return true;
    }

    Text Parameter(U field, U slot) {
        const auto ptr=b.Assign("getelementptr inbounds %struct.DirectParameters, "
            "%struct.DirectParameters addrspace(2)* %args, i32 0, i32 "+Num(field)+", i32 "+Num(slot));
        return b.Assign("load i32, i32 addrspace(2)* "+ptr+", align 4");
    }

    bool Prologue(Interface& signature) {
        b.Label(Label(0));
        auto inputs = BuildIO(b,state.io,program.instructions,ir.io);
        if (!inputs) return false;
        io = std::move(*inputs);
        signature.arguments = std::move(io.arguments);
        auto& regs=blocks[0].regs;
        for (U r=0; r<lower::slots; ++r) {
            if (!ir.analysis.pc[0].needed[r]) continue;
            if (r<state.user_sgprs) regs[r]=Parameter(0,r);
            else if (r==exec || r==exec+1) regs[r]="-1";
            else if (r>=vgpr && !io.initial[r-vgpr].empty()) regs[r]=io.initial[r-vgpr];
            else regs[r]=r==scc?"false":"0";
        }
        for (const auto& x : entry.bindings) {
            if (x.resource.kind == ResourceKind::Buffer && ir.layout.loads) {
                bytes[x.slot] = Parameter(1,x.slot);
                stride[x.slot] = Parameter(2,x.slot);
            } else if ((x.resource.kind == ResourceKind::RootMemory || x.resource.kind == ResourceKind::Buffer) &&
                       x.resource.dynamic) {
                // A dynamic S_BUFFER_LOAD needs the checked length even in
                // fragments with no vector buffer instructions.
                bytes[x.slot] = Parameter(1,x.slot);
            }
        }
        for (U k=0; k<8; ++k) {
            if ((entry.outputs & (1u<<k))==0) continue;
            const U fmt = state.io.spi_color_format >> (4*k) & 15;
            if (state.io.targets[k]!=IoTarget::Float || (fmt!=4 && fmt!=9 && fmt!=1 && fmt!=2))
                return false;
            if (!result_type.empty()) result_type+=", ";
            result_type+="<4 x float>";
            if (entry.abgr_source_alpha || entry.abgr_source_factors) result_type+=", <4 x float>";
        }
        if (entry.writes_depth) {
            if (!result_type.empty()) result_type+=", ";
            result_type+="float";
        }
        signature.result = result_type = result_type.empty() ? "void" : "<{ "+result_type+" }>";
        b.Emit("br label %b1");
        blocks[0].code=b.TakeBody();
        return true;
    }

    bool Incoming(U id) {
        auto& block = blocks[id];
        const auto& needs = ir.analysis.pc[block.begin].needed;
        if (block.predecessors.empty()) return false;
        // Only create loop phis for values written inside that loop. A fixed
        // resource or an invariant vector never needs a loop-carried copy.
        Registers loop_writes;
        for (U pred : block.predecessors) {
            if (pred<id) continue;
            for (U i=block.begin; i<blocks[pred].end; ++i) loop_writes |= ir.analysis.pc[i].live;
        }
        for (U r=0; r<lower::slots; ++r) {
            if (!needs[r]) continue;
            Text value;
            bool join = loop_writes[r];
            for (U pred : block.predecessors) {
                if (pred>=id) continue;
                const auto& v = blocks[pred].regs[r];
                if (v.empty()) return false;
                if (value.empty()) value=v;
                else if (value!=v) join=true;
            }
            if (value.empty()) return false;
            if (join) {
                value=b.Name();
                block.joins.push_back({r,value});
            }
            block.regs[r]=std::move(value);
        }
        return true;
    }

    bool ScalarRead(const Instruction& ins, const ResourceUse& use,
                    const Registers& live, State& regs) {
        const U dst = ins.lo>>15 & 127;
        const auto& binding=entry.bindings[use.resource];
        const auto slot=binding.slot;
        Text base, ok;
        if (use.dynamic) {
            if (use.offset_sgpr>=104 || bytes[slot].empty() ||
                binding.resource.min_bytes<use.width_bytes) return false;
            const auto addr=b.Assign("and i32 "+regs[use.offset_sgpr]+", -4");
            // The host checked the static minimum, including this read's
            // width. Select a safe address before forming any pointer.
            const auto limit=b.Assign("sub i32 "+bytes[slot]+", "+Num(use.width_bytes));
            ok=b.Assign("icmp ule i32 "+addr+", "+limit);
            base=b.Assign("lshr i32 "+Select(b,ok,addr,"0")+", 2");
        }
        for (U j=0; j<use.width_bytes/4; ++j) {
            if (!live[dst+j]) continue;
            Text offset;
            if (!use.dynamic) offset=Num(use.offset_bytes/4+j);
            else {
                const auto at=j ? b.Assign("add i32 "+base+", "+Num(j)) : base;
                offset=b.Assign("zext i32 "+at+" to i64");
            }
            const auto ptr=b.Assign("getelementptr inbounds i32, i32 addrspace(1)* "+
                                    Memory(slot)+", i64 "+offset);
            const auto value=b.Assign("load i32, i32 addrspace(1)* "+ptr+", align 4");
            regs[dst+j]=use.dynamic ? Select(b,ok,value,"0") : value;
        }
        return true;
    }

    template<std::size_t N>
    bool Store(State& regs, const Registers& live, U first, const std::array<Text,N>& words,
               bool masked) {
        const auto gate=masked ? Mask(b,regs,exec) : "true";
        for (U j=0; j<N; ++j) {
            const U r=first+j;
            if (r>=lower::slots || !live[r]) continue;
            if (words[j].empty()) return false;
            regs[r]=Select(b,gate,words[j],regs[r]);
        }
        return true;
    }

    bool ReadBuffer(const Instruction& ins, const ResourceUse& use, const Registers& live,
                    State& regs, bool masked) {
        const auto load=DecodeBufferLoad(ins,use);
        if (!load) return false;
        const U slot=entry.bindings[use.resource].slot;
        const U addr=vgpr+load->vaddr;
        const auto packed=BuildBuffer(b,ins,use,Memory(slot),bytes[slot],stride[slot],
            load->indexed?regs[addr]:Text{},load->offset?regs[addr+load->indexed]:Text{},
            use.offset_sgpr==kNoSgpr?Text{}:regs[use.offset_sgpr]);
        return packed && Store(regs,live,vgpr+load->vdata,*packed,masked);
    }

    bool ReadImage(U index, const ResourceUse& use, const Registers& live,
                   State& regs, bool masked) {
        const auto image=DecodeImage(program,index);
        if (!image) return false;
        const auto& binding=entry.bindings[use.resource];
        const auto& view=*binding.image;
        if (binding.metadata_only) {
            const U count=InactiveResultCount(*image,view);
            for (U j=0; j<count; ++j)
                if (!Store(regs,live,vgpr+image->vdata+j,std::array<Text,1>{"0"},masked)) return false;
            return count != 0;
        }
        ImageBinding names{"%tex"+Num(binding.slot),{},view.kind,view.scalar,
                           view.known_zero_status,view.sparse_depth_status};
        if (image->needs_sampler) names.sampler="%samp"+Num(entry.bindings[use.sampler].slot);
        const auto args=std::span<const Text>(regs).subspan(vgpr+image->vaddr);
        const auto native=ir.ops[index].base_level_sample ? lower::BaseLevelForm(*image) : *image;
        auto packed=BuildImage(b,native,names,args,entry.repeat_pixels);
        return packed && Store(regs,live,vgpr+image->vdata,*packed,masked);
    }

    bool Arithmetic(U i, const Registers& live, State& regs, bool active_only=false) {
        const auto& ins=program.instructions[i];
        const auto& op=ir.ops[i];
        if (ins.format==Format::Vop1 && ins.opcode==2) {
            for (const auto& group : ir.relative) {
                if (group.begin!=i) continue;
                const auto cond=b.Assign("icmp eq i32 "+regs[vgpr+group.index]+", 0");
                std::array<Text,3> values;
                for (U k=0; k<3; ++k) {
                    if (!live[vgpr+group.dst[k]]) continue;
                    const U base=vgpr+group.base[k];
                    values[k]=Select(b,cond,regs[base],regs[base+3]);
                }
                const auto gate=op.masked?Mask(b,regs,exec):"true";
                for (U k=0; k<3; ++k) {
                    const U r=vgpr+group.dst[k];
                    if (live[r]) regs[r]=Select(b,gate,values[k],regs[r]);
                }
                return true;
            }
            // Prepare proved a nonempty EXEC and a uniform VGPR source.
            const U dst=(ins.lo>>17)&255u, src=ins.lo&511u;
            if (op.masked || op.writes.size()!=1 || op.writes[0].dst!=dst ||
                src<vgpr || regs[src].empty()) return false;
            if (live[dst]) regs[dst]=regs[src];
            return true;
        }
        const auto v=DecodeVector(ins);
        if (!v) return false;
        std::array<Text,3> inputs;
        for (U j=0; j<v->count; ++j)
            inputs[j]=air::Source(b,regs,v->src[j],ins.hi);
        const auto m=v->mask_src==0xffff?Text{}:Mask(b,regs,v->mask_src);
        auto result=BuildVector(b,ins,inputs,m);
        if (!result) return false;
        if (v->dst!=0xffff && live[v->dst]) {
            const auto gate=(op.masked && !active_only)?Mask(b,regs,exec):"true";
            regs[v->dst]=Select(b,gate,result->value,regs[v->dst]);
        }
        if (!result->mask.empty() && (v->writes_exec || live[v->mask_dst] || live[v->mask_dst+1])) {
            auto flag=result->mask;
            if (op.mask_test) flag=b.Assign("and i1 "+flag+", "+Mask(b,regs,exec));
            const auto bits=b.Assign("sext i1 "+flag+" to i32");
            regs[v->mask_dst]=regs[v->mask_dst+1]=bits;
            if (v->writes_exec) regs[exec]=regs[exec+1]=bits;
        }
        return true;
    }

    bool InstructionAt(U i, State& regs) {
        const auto& live=ir.analysis.pc[i].live;
        if (live.none()) return true;
        const auto& ins=program.instructions[i];
        const auto& op=ir.ops[i];
        const auto& use=ir.resources.uses[i];
        if (ins.format==Format::Vop2 && (ins.opcode==1 || ins.opcode==2)) {
            if (op.masked || op.writes.size()!=1 || op.spill_source>=lower::slots) return false;
            return Store(regs,live,op.writes[0].dst,std::array<Text,1>{regs[op.spill_source]},false);
        }
        switch (ins.format) {
        case Format::Vop1: case Format::Vop2: case Format::Vop3: case Format::Vopc:
            return Arithmetic(i,live,regs);
        case Format::Vintrp: {
            const auto r=ir.io.steps[i].dst;
            if (r>=256 || io.values[i].empty()) return false;
            const auto gate=op.masked?Mask(b,regs,exec):"true";
            regs[vgpr+r]=Select(b,gate,io.values[i],regs[vgpr+r]);
            return true;
        }
        case Format::Ds:
            if (IsQuadBroadcast(ins)) {
                const auto& src=regs[vgpr+(ins.hi&255)];
                if (src.empty()) return false;
                const auto gate=op.masked?Mask(b,regs,exec):"true";
                const auto input=Select(b,gate,src,"0");
                b.Declare("declare i32 @air.quad_broadcast.u.i32(i32, i16) convergent");
                const auto moved=b.Assign("call i32 @air.quad_broadcast.u.i32(i32 "+
                    input+", i16 "+Num(ins.lo&3)+") convergent");
                auto& dst=regs[vgpr+(ins.hi>>24)];
                dst=Select(b,gate,moved,dst);
                return true;
            }
            if (op.writes.size()!=1 || op.spill_source>=lower::slots) return false;
            return Store(regs,live,op.writes[0].dst,
                         std::array<Text,1>{regs[op.spill_source]},op.masked);
        case Format::Smrd: return ScalarRead(ins,use,live,regs);
        case Format::Mubuf: return ReadBuffer(ins,use,live,regs,op.masked);
        case Format::Mimg: return ReadImage(i,use,live,regs,op.masked);
        case Format::Sop1: case Format::Sop2: case Format::Sopk: case Format::Sopc: {
            // Only the proven material branch expands EXEC itself. Standalone
            // scalar lowering has no proof of a preceding quad-wide vote.
            if (op.whole_quad && ins.lo==0xbefe0a7eu) {
                if (!i || program.instructions[i-1].lo!=0xbeea047eu || op.quad_vote || op.masked)
                    return false;
                regs[exec]=regs[exec+1]="-1";
                regs[scc]="true";
                return true;
            }
            auto values=BuildScalar(b,ins,regs,live,op.quad_vote,op.whole_quad);
            if (!values) return false;
            for (auto& v:*values) regs[v.dst]=std::move(v.value);
            return true;
        }
        default: return false;
        }
    }

    bool Return(U i, const State& regs) {
        const auto& code=program.instructions;
        if (i==0 || code[i-1].format!=Format::Exp) return false;
        const bool empty=!(code[i-1].lo&15);
        if (!ir.ops[i].effect.empty() || empty) {
            discard=true;
            if (empty) {
                b.Emit("br label %drop");
                return true;
            }
            const auto label="write"+Num(i);
            const auto alive=Mask(b,regs,exec);
            b.Emit("br i1 "+alive+", label %"+label+", label %drop");
            b.Label(label);
        }
        std::array<Text,8> colors;
        Text depth;
        while (i && code[i-1].format==Format::Exp) {
            const auto& exp=code[--i];
            const U target=(exp.lo>>4)&63;
            if (target==8) {
                const auto& bits=regs[vgpr+(exp.hi&255u)];
                if (!entry.writes_depth || !depth.empty() || bits.empty()) return false;
                depth=b.Assign("bitcast i32 "+bits+" to float");
                continue;
            }
            if (target>=8 || !(entry.outputs & (1u<<target))) continue;
            const bool packed=bool(exp.lo&1024u);
            const U write=(state.io.target_mask>>(4*target))&15;
            Text color="zeroinitializer";
            for (U c=0; c<4; ++c) {
                if (!(write & (1u<<c))) continue;
                const U r=vgpr+((exp.hi>>(8*(packed?c/2:c)))&255u);
                if (regs[r].empty()) return false;
                Text f;
                if (packed) {
                    const auto pair=b.Assign("bitcast i32 "+regs[r]+" to <2 x half>");
                    const auto h=b.Assign("extractelement <2 x half> "+pair+", i32 "+Num(c&1));
                    f=b.Assign("fpext half "+h+" to float");
                } else f=b.Assign("bitcast i32 "+regs[r]+" to float");
                const U lane=(entry.reversed_float_targets & (1u<<target)) || entry.order==ColorOrder::Abgr ||
                             entry.abgr_source_alpha || entry.abgr_source_factors ? 3-c :
                             entry.order==ColorOrder::Argb ? (c+1)&3 : c;
                color=b.Assign("insertelement <4 x float> "+color+", float "+f+", i32 "+Num(lane));
            }
            colors[target]=std::move(color);
        }
        U slot=0;
        Text joined="zeroinitializer";
        for (U target=0; target<8; ++target) {
            if (!(entry.outputs & (1u<<target))) continue;
            if (colors[target].empty()) return false;
            if (entry.abgr_source_factors) {
                // Physical ABGR lanes are (0:A, 1:B, 2:G, 3:R) with BLEND_CLAMP=1.
                // Metal computes 1 * color0 + (1 - color1) * dst per physical lane.
                b.Declare("declare float @air.fmax.f32(float, float)");
                b.Declare("declare float @air.fmin.f32(float, float)");
                std::array<Text, 4> ch{};
                for (U lane = 0; lane < 4; ++lane) {
                    const auto raw = b.Assign("extractelement <4 x float> " + colors[target] +
                                              ", i32 " + Num(lane));
                    const auto lo = b.Assign("call float @air.fmax.f32(float " + raw +
                                             ", float 0.000000e+00) nounwind readnone willreturn");
                    ch[lane] = b.Assign("call float @air.fmin.f32(float " + lo +
                                        ", float 1.000000e+00) nounwind readnone willreturn");
                }
                Text c0 = "undef";
                Text c1 = "undef";
                if (entry.order == ColorOrder::AbgrOver) {
                    // 0x65010504: RGB = src*a + (1-a)*dst, A = a + (1-a)*dst_a
                    c0 = b.Assign("insertelement <4 x float> " + c0 + ", float " + ch[0] + ", i32 0");
                    for (U lane = 1; lane < 4; ++lane) {
                        const auto scaled = b.Assign("fmul float " + ch[lane] + ", " + ch[0]);
                        c0 = b.Assign("insertelement <4 x float> " + c0 + ", float " + scaled +
                                      ", i32 " + Num(lane));
                    }
                    for (U lane = 0; lane < 4; ++lane) {
                        c1 = b.Assign("insertelement <4 x float> " + c1 + ", float " + ch[0] +
                                      ", i32 " + Num(lane));
                    }
                } else {
                    // 0x64000401: RGB = src + a*dst, A = a*dst_a => 1 - c1 = a => c1 = 1 - a
                    c0 = b.Assign("insertelement <4 x float> " + c0 + ", float 0.000000e+00, i32 0");
                    for (U lane = 1; lane < 4; ++lane) {
                        c0 = b.Assign("insertelement <4 x float> " + c0 + ", float " + ch[lane] +
                                      ", i32 " + Num(lane));
                    }
                    const auto oma = b.Assign("fsub float 1.000000e+00, " + ch[0]);
                    for (U lane = 0; lane < 4; ++lane) {
                        c1 = b.Assign("insertelement <4 x float> " + c1 + ", float " + oma +
                                      ", i32 " + Num(lane));
                    }
                }
                joined=b.Assign("insertvalue "+result_type+" "+joined+", <4 x float> "+
                                c0+", "+Num(slot++));
                joined=b.Assign("insertvalue "+result_type+" "+joined+", <4 x float> "+
                                c1+", "+Num(slot++));
            } else {
                joined=b.Assign("insertvalue "+result_type+" "+joined+", <4 x float> "+
                                colors[target]+", "+Num(slot++));
                if (entry.order==ColorOrder::AbgrSourceAlpha) {
                    // Stored ABGR. Zero the A source factor, and let BGR read logical A.
                    const auto factors=b.Assign("shufflevector <4 x float> "+colors[target]+
                        ", <4 x float> zeroinitializer, <4 x i32> <i32 4, i32 0, i32 0, i32 0>");
                    joined=b.Assign("insertvalue "+result_type+" "+joined+", <4 x float> "+
                                    factors+", "+Num(slot++));
                }
            }
        }
        if (entry.writes_depth) {
            if (depth.empty()) return false;
            joined=b.Assign("insertvalue "+result_type+" "+joined+", float "+depth+", "+Num(slot));
        }
        b.Emit(result_type=="void" ? "ret void" : "ret "+result_type+" "+joined);
        return true;
    }

    bool Exit(U id) {
        const auto& block=blocks[id];
        const auto& regs=block.regs;
        const U i=block.end-1;
        const auto& step=program.control[i];
        if (step.action==FlowAction::End) return Return(i,regs);
        const auto op=program.instructions[i].opcode;
        auto target=owner[step.target];
        if (step.target==i+1 || op==2) {
            b.Emit("br label %"+Label(target));
            return true;
        }
        U fallthrough=id+1;
        if (!(op&1)) std::swap(target,fallthrough);
        auto condition=op<=5 ? regs[scc] : Mask(b,regs,op<=7?vcc:exec);
        if (ir.ops[i].quad_vote) {
            if (op!=8 || condition.empty()) return false;
            b.Declare("declare i1 @air.quad_any(i1) convergent");
            condition=b.Assign("call i1 @air.quad_any(i1 "+condition+") convergent");
        }
        if (condition.empty()) return false;
        b.Emit("br i1 "+condition+", label %"+Label(target)+", label %"+Label(fallthrough));
        return true;
    }

    // Only pure, lane-local VGPR writes with one destination are candidates.
    // No mask, predicate, texture, memory, derivative or control effects.
    U Candidate(U i) const {
        const auto& op=ir.ops[i];
        const auto& step=ir.analysis.pc[i];
        if (!op.masked || op.mask_test || op.quad_vote || op.whole_quad ||
            !op.effect.empty() || op.writes.size()!=1 || step.live.none() ||
            program.control[i].action!=FlowAction::Execute) return lower::slots;
        const auto& ins=program.instructions[i];
        if (ins.format!=Format::Vop1 && ins.format!=Format::Vop2 &&
            ins.format!=Format::Vop3) return lower::slots;
        // Prepare admits normal forms and a separately proven lane loop.
        // The latter never takes part in this transformation.
        if (ins.format==Format::Vop1 && ins.opcode==2) return lower::slots;
        const U dst=op.writes[0].dst;
        return dst>=vgpr && dst<lower::slots && step.live[dst] ? dst : lower::slots;
    }

    std::array<Text,256> saved;
    std::array<U,256> changed;

    bool Body(Block& block) {
        // While EXEC is invariant, inactive writes are identity functions.
        // Evaluate the active arithmetic chain and select the original value
        // exactly once per live destination before any observer or block exit.
        auto& regs=block.regs;
        U count=0;
        Text gate;
        auto flush=[&](const Registers* needed) {
            if (!count) return;
            for (U j=0; j<count; ++j) {
                const auto r=changed[j];
                auto& old=saved[r-vgpr];
                if ((!needed || (*needed)[r]) && old!=regs[r]) {
                    if (gate.empty()) gate=Mask(b,regs,exec);
                    regs[r]=Select(b,gate,regs[r],old);
                }
                old.clear();
            }
            count=0;
        };
        for (U i=block.begin; i<block.end; ++i) {
            const auto& step=ir.analysis.pc[i];
            const auto fmt=program.instructions[i].format;
            if (program.control[i].action==FlowAction::Execute && fmt!=Format::Exp &&
                ir.ops[i].effect.empty()) {
                if (step.live.none()) continue;
                // Scalar operations cannot read a VGPR. Leave the chain
                // pending only when they keep both halves of EXEC intact.
                if ((fmt==Format::Sop1 || fmt==Format::Sop2 || fmt==Format::Sopk ||
                     fmt==Format::Sopc || fmt==Format::Smrd) &&
                    !step.written[exec] && !step.written[exec+1] &&
                    !ir.ops[i].whole_quad && !ir.ops[i].quad_vote) {
                    if (!InstructionAt(i,regs)) return false;
                    continue;
                }
            }
            const auto r=Candidate(i);
            if (r!=lower::slots) {
                auto& old=saved[r-vgpr];
                if (old.empty()) {
                    if (regs[r].empty()) return false;
                    old=regs[r];
                    changed[count++]=r;
                }
                if (Arithmetic(i,step.live,regs,true)) continue;
            } else {
                flush(&step.needed);
                if (step.written[exec] || step.written[exec+1]) gate.clear();
                if (InstructionAt(i,regs)) continue;
            }
            entry.error_pc=program.instructions[i].pc;
            return false;
        }
        flush(nullptr);
        return true;
    }

    bool Write(Interface& signature, Text& body) {
        if (!Graph() || !Prologue(signature)) return false;
        std::size_t size=blocks[0].code.size();
        for (U id=1; id<blocks.size(); ++id) {
            auto& block=blocks[id];
            entry.error_pc=program.instructions[block.begin].pc;
            if (!Incoming(id)) return false;
            if (state.deferred_merges) {
                if (!Body(block)) return false;
            } else {
                for (U i=block.begin; i<block.end; ++i) {
                    if (!InstructionAt(i,block.regs)) {
                        entry.error_pc=program.instructions[i].pc;
                        return false;
                    }
                }
            }
            if (!Exit(id)) return false;
            block.code=b.TakeBody();
            size+=block.code.size();
            if (size>8*1024*1024) return false;
        }
        // Back-edge values are now known. Resolve all phi inputs only
        // after the entire function has been lowered, with no undefined
        // forward labels or guessed loop values.
        body.reserve(size+size/8);
        body+=blocks[0].code;
        for (U id=1; id<blocks.size(); ++id) {
            const auto& block=blocks[id];
            body+=Label(id)+":\n";
            for (const auto& phi:block.joins) {
                body+="  "+phi.name+" = phi "+Type(phi.reg)+" ";
                bool first=true;
                for (U pred:block.predecessors) {
                    const auto& value=blocks[pred].regs[phi.reg];
                    if (value.empty()) return false;
                    if (!first) body+=", ";
                    first=false;
                    body+="[ "+value+", %"+Label(pred)+" ]";
                }
                body+='\n';
            }
            body+=block.code;
        }
        if (discard) {
            b.Declare("declare void @air.discard_fragment() nounwind");
            body+="drop:\n  call void @air.discard_fragment()\n  ret "+result_type+
                  (result_type=="void" ? "\n" : " zeroinitializer\n");
        }
        entry.error_pc=0;
        return true;
    }
};
} // namespace

bool WriteProgram(Builder& b, const lower::Frontend& ir, const FragmentState& state,
                  Entry& entry, Interface& signature, std::string& body) {
    Function fn(b,ir,state,entry);
    return fn.Write(signature,body);
}

} // namespace armgt::direct::air
