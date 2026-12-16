#include <armgt/direct/air_vertex.hpp>

#include <armgt/direct/air_buffer.hpp>
#include <armgt/direct/air_scalar.hpp>
#include <armgt/direct/air_vector.hpp>
#include <armgt/direct/air_vertex_fetch.hpp>
#include <armgt/direct/flow.hpp>
#include <armgt/direct/vector.hpp>
#include "vertex_guard.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <utility>

namespace armgt::direct::air {
namespace {
using U = std::uint32_t;
using Text = std::string;
using Registers = std::array<Text,512>;
constexpr U kV=256, kExec=126, kVcc=106, kScc=128;
constexpr U kNoCall=~U{0};

// This optional writer targets AIR 2.9 with the Metal 3.1 language. AIR
// 2.6 has a different texture-read signature even for the same MSL version.
// Keep this tuple in lockstep with the intrinsic and argument layouts.
constexpr std::string_view header =
    "source_filename = \"armGT-Direct\"\n"
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-"
    "f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-"
    "v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n"
    "target triple = \"air64_v29-apple-macosx27.2.0\"\n\n";

Text Num(std::size_t n) { return std::to_string(n); }
void Add(Text& list, const Text& item) {
    if (!list.empty()) list += ", ";
    list += item;
}

struct Metadata {
    Text data;
    U counter{};
    Text Node(const Text& values) {
        const auto ref = "!" + Num(counter++);
        data += ref + " = !{" + values + "}\n";
        return ref;
    }
    void Named(const Text& name, const Text& values) {
        data += "!" + name + " = !{" + values + "}\n";
    }
    void Finish() {
        Text flags;
        Add(flags,Node("i32 2, !\"SDK Version\", [2 x i32] [i32 27, i32 2]"));
        for (auto flag : {"i32 1, !\"wchar_size\", i32 4", "i32 7, !\"frame-pointer\", i32 2",
                          "i32 7, !\"air.max_device_buffers\", i32 31",
                          "i32 7, !\"air.max_constant_buffers\", i32 31",
                          "i32 7, !\"air.max_threadgroup_buffers\", i32 31",
                          "i32 7, !\"air.max_textures\", i32 128",
                          "i32 7, !\"air.max_read_write_textures\", i32 8",
                          "i32 7, !\"air.max_samplers\", i32 16"})
            Add(flags,Node(flag));
        Named("llvm.module.flags",flags);
        Text options;
        for (auto opt : {"denorms_disable","fast_math_disable","framebuffer_fetch_enable"})
            Add(options,Node("!\"air.compile." + Text(opt) + "\""));
        Named("air.compile_options",options);
        Named("air.version",Node("i32 2, i32 9, i32 0"));
        Named("air.language_version",Node("!\"Metal\", i32 3, i32 1, i32 0"));
        Named("air.source_file_name",Node("!\"armGT-Direct\""));
    }
};

Text Location(U slot) {
    return "!\"air.location_index\", i32 " + Num(slot) + ", i32 1, ";
}

Text Memory(U slot) { return "%mem"+Num(slot); }
Text Label(U block) { return "b"+Num(block); }

Text Signature(Metadata& metadata,const VertexEntry& entry) {
    Text args,params,types,outputs;
    U index=0;
    auto add=[&](const Text& type,const Text& name,const Text& fields) {
        Add(types,type);
        Add(params,type+" %"+name);
        Add(args,metadata.Node("i32 "+Num(index++)+", "+fields+
                              ", !\"air.arg_name\", !\""+name+"\""));
    };
    add("i32","vid","!\"air.vertex_id\", !\"air.arg_type_name\", !\"uint\"");
    add("i32","iid","!\"air.instance_id\", !\"air.arg_type_name\", !\"uint\"");
    if (entry.uses_parameters) {
        const auto layout=metadata.Node("i32 0, i32 4, i32 16, !\"uint\", !\"user\", "
            "i32 64, i32 4, i32 31, !\"uint\", !\"bytes\", "
            "i32 188, i32 4, i32 31, !\"uint\", !\"stride\"");
        add("%struct.DirectParameters addrspace(2)*","args",
            "!\"air.buffer\", !\"air.buffer_size\", i32 312, "+Location(0)+
            "!\"air.read\", !\"air.address_space\", i32 2, !\"air.struct_type_info\", "+layout+
            ", !\"air.arg_type_size\", i32 312, !\"air.arg_type_align_size\", i32 4, "
            "!\"air.arg_type_name\", !\"DirectParameters\"");
    }
    for (const auto& binding:entry.bindings) {
        add("i32 addrspace(1)*","mem"+Num(binding.slot),
            "!\"air.buffer\", "+Location(binding.slot)+
            "!\"air.read\", !\"air.address_space\", i32 1, "
            "!\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, "
            "!\"air.arg_type_name\", !\"uint\"");
    }
    for (const auto& value:entry.output.output_metas) Add(outputs,metadata.Node(value));
    const auto out=metadata.Node(outputs),in=metadata.Node(args);
    const auto& type=entry.output.result_type;
    metadata.Named("air.vertex",metadata.Node(type+" ("+types+")* @"+entry.name+", "+out+", "+in));
    return "define "+type+" @"+entry.name+"("+params+") convergent nounwind {\n";
}

Text ModuleText(Builder& b,VertexEntry& entry) {
    if (entry.uses_parameters)
        b.Declare("%struct.DirectParameters = type { [16 x i32], [31 x i32], [31 x i32] }");
    Metadata metadata;
    const auto signature=Signature(metadata,entry);
    metadata.Finish();
    Text result(header);
    result+=b.Declarations();
    result+='\n';
    result+=signature;
    result+=b.TakeBody();
    result+="}\n\n";
    auto& layout=entry.sections;
    layout.metadata=U(result.size());
    auto& ranges=layout.declarations;
    ranges.reserve(b.UniqueDeclarations().size());
    for (const auto& declaration:b.UniqueDeclarations()) {
        const auto at=b.Declarations().find(declaration);
        if (at==Text::npos || (at && b.Declarations()[at-1]!='\n') ||
            at+declaration.size()>=b.Declarations().size() ||
            b.Declarations()[at+declaration.size()]!='\n') {
            layout={};
            break;
        }
        ranges.push_back(U(header.size()+at+declaration.size()+1));
    }
    std::sort(ranges.begin(),ranges.end());
    result+=metadata.data;
    return result;
}

// A scalar descriptor may survive a long stretch of register pressure in
// fixed VGPR lanes. The ordinary descriptor pass correctly treats an
// arbitrary V_READLANE as dynamic. Only retry when a lane is a snapshot of
// one unconditional, immediate SMRD from an unchanged user pointer.
//
// For provenance analysis only, the restore is equivalent to loading that
// same root word. Preserve roots in otherwise unused analysis registers.
// All instruction widths and branch deltas are unchanged. No extra memory
// read is emitted. The writer independently verifies lane liveness and
// restores the saved SSA value, even after the pointer has been clobbered.
bool ResolveLaneDescriptors(std::span<const U> code,const Program& program,
                            U users,ResourcePlan& result) {
    struct Word { U root=kNoSgpr,offset{}; };
    struct Restore { U index,dest; Word word; };
    std::vector<Restore> restores;
    std::array<Word,104> loaded{};
    std::array<Word,64> saved{};
    std::bitset<104> occupied,written;
    U spill=kNoCall,through=0;
    const auto use=[&](U reg,U count=1) {
        for (U j=0;j<count && reg+j<104;++j) occupied.set(reg+j);
    };
    const auto write=[&](U reg,U count=1) {
        use(reg,count);
        for (U j=0;j<count && reg+j<104;++j) {
            written.set(reg+j);
            loaded[reg+j]={};
        }
    };
    use(0,users);
    for (U i=0;i<program.instructions.size();++i) {
        const auto& ins=program.instructions[i];
        const U x=ins.lo&255,y=(ins.lo>>8)&255,d=(ins.lo>>16)&127,op=ins.opcode;
        const bool mandatory=i>=through;
        through=std::max(through,program.control[i].target);
        switch (ins.format) {
        case Format::Sop1: case Format::Sop2: case Format::Sopk: case Format::Sopc: {
            const bool unary=ins.format==Format::Sop1;
            const bool pair=unary?(op==4 || op==8 || op==36):
                            ins.format==Format::Sop2 && (op==11 || (op>=15 && op<=29 && (op&1)));
            if (ins.format==Format::Sopk && op==7) {
                use(d); // S_CMPK_LT_I32 reads SDST and writes only SCC.
                break;
            }
            if (ins.format!=Format::Sopk) use(x,pair?2:1);
            if (!unary && ins.format!=Format::Sopk) use(y,pair?2:1);
            if (ins.format!=Format::Sopc) write(d,pair?2:1);
            break;
        }
        case Format::Smrd: {
            const U root=((ins.lo>>9)&63)*2,dst=(ins.lo>>15)&127,count=1u<<(op&7);
            if (dst+count>104) return false;
            use(root,op<8?2:4);
            if (!(ins.lo&256)) use(x);
            const bool eligible=mandatory && op<=4 && (ins.lo&256) && x+count<=256 &&
                                root+1<users && !written[root] && !written[root+1];
            write(dst,count);
            if (eligible) for (U j=0;j<count;++j) loaded[dst+j]={root,x+j};
            break;
        }
        case Format::Mubuf: {
            use(((ins.hi>>16)&31)*4,4);
            use(ins.hi>>24);
            const U dst=kV+((ins.hi>>8)&255);
            if (spill>=dst && spill<dst+4) saved.fill({});
            break;
        }
        case Format::Vop1: case Format::Vop2: case Format::Vop3: case Format::Vopc: {
            const auto v=DecodeVector(ins);
            if (!v) return false;
            const auto dst=v->dst;
            if (v->form==VectorForm::ReadLane || v->form==VectorForm::WriteLane) {
                const U src=v->src[0],lane=v->src[1]-128u;
                if (!mandatory || lane>=saved.size() || ins.words!=1) return false;
                if (v->form==VectorForm::WriteLane) {
                    if (src>=104 || loaded[src].root==kNoSgpr ||
                        (spill!=kNoCall && dst!=spill)) return false;
                    use(src);
                    spill=dst;
                    saved[lane]=loaded[src];
                } else {
                    if (src!=spill || saved[lane].root==kNoSgpr || dst>=104) return false;
                    write(dst);
                    restores.push_back({i,dst,saved[lane]});
                }
            } else {
                if (v->form!=VectorForm::Normal) return false;
                for (U j=0;j<v->count;++j) use(v->src[j]);
                use(v->mask_src,2);
                write(v->mask_dst,2);
                if (dst==spill) saved.fill({});
            }
            break;
        }
        case Format::Sopp: case Format::Exp: break;
        default: return false;
        }
    }
    if (restores.empty()) return false;

    std::array<U,16> copies{};
    std::vector<U> proof;
    for (const auto& r:restores) {
        U& copy=copies[r.word.root];
        if (copy) continue;
        copy=102;
        while (copy && (occupied[copy] || occupied[copy+1])) copy-=2;
        if (!copy) return false;
        use(copy,2);
        proof.push_back(0xbe800400u|(copy<<16)|r.word.root); // S_MOV_B64
    }
    const auto prefix=proof.size();
    if (prefix+code.size()>kMaxProgramWords) return false;
    proof.insert(proof.end(),code.begin(),code.end());
    for (const auto& r:restores) {
        const auto pc=program.instructions[r.index].pc;
        proof[prefix+pc]=0xc0000100u|(r.dest<<15)|(copies[r.word.root]<<8)|r.word.offset;
    }
    const auto flow=AnalyzeFlow(proof);
    if (!flow || flow.instructions.size()!=program.instructions.size()+prefix) return false;
    auto plan=AnalyzeResources(proof,flow.instructions,users);
    if (!plan) return false;
    plan.uses.erase(plan.uses.begin(),plan.uses.begin()+prefix);
    for (const auto& r:restores) plan.uses[r.index]=ResourceUse{.reachable=true};
    result=std::move(plan);
    return true;
}

struct Block {
    U start{},end{};
    std::vector<U> predecessors;
    Registers regs{};
    std::bitset<512> uniform;
    std::bitset<128> mask;
    U active_save{kNoCall}; // pair saved from a proven active lane just before EXECZ
    std::vector<Text> taken_vgprs; // only valid on the complementary EXECZ taken edge
    bool merge_inactive{};
    bool mandatory{}; // all paths to the exit visit this block
    bool active{}; // this edge proves EXEC is nonzero
};

// All accepted branches are forward. Each export must dominate the unique
// exit. A path without a register definition leaves it unavailable at join.
struct Writer {
    const VertexState& state;
    Builder b;
    VertexEntry entry;
    vertex::OutputValues values;
    Program program;
    ResourcePlan resources;
    std::vector<Block> blocks;
    std::vector<U> owner;
    std::array<Text,kBufferSlots> lengths{},strides{};
    std::array<U,kBufferSlots> controls{};
    // Only support explicit scalar spills into one VGPR, with constant
    // lane indices, unconditional writes and reads, and no aliasing.
    std::bitset<104> scalar_loads;
    std::vector<std::pair<Text,VertexEntry::LayerLoad>> layer_words;
    std::array<Text,64> lanes{};
    std::optional<vertex::PixelGuards> pixel_guards;
    std::array<U,2> guarded_branch{kNoCall,kNoCall};
    struct OptionalValue { U reg{},bit{}; Text value; };
    std::vector<OptionalValue> partial;
    U selector_branch=kNoCall;
    U spill=kNoCall;
    U call=kNoCall;
    U pc{};

    explicit Writer(const VertexState& state):state(state) {}

    bool Fail(Failure f,Text reason) {
        entry.failure=f;
        entry.error_pc=pc;
        entry.reason=std::move(reason);
        return false;
    }

    // Optional PARAM calculations follow a flag load from the very buffer
    // used for explicit float4 reads. Without a paired PS proof only the
    // all-defined specialization is allowed. Both paths must check the
    // flags in the private bytes actually bound to Metal.
    U GuardParameters() {
        if (!state.guarded_parameters || call==kNoCall || call+4>=program.instructions.size()) return 0;
        const auto& ins=program.instructions;
        const auto& load=ins[call+1];
        const auto& wait=ins[call+2];
        if (load.format!=Format::Smrd || load.opcode!=8 || (load.lo&511u)!=256u ||
            resources.uses[call+1].resource!=0 || resources.uses[call+1].offset_bytes ||
            wait.format!=Format::Sopp || wait.opcode!=12 || ((wait.lo>>8)&15)) return 0;
        const U flag=(load.lo>>15)&127;
        if (state.pixel_io && !state.pixel_code.empty())
            pixel_guards=vertex::ProvePixelGuards(state.pixel_code,state.pixel_users,*state.pixel_io);
        U result=0;
        for (U i=call+3;i+1<ins.size() && result!=3;) {
            const auto& test=ins[i];
            const auto& branch=ins[i+1];
            const U bit=(test.lo>>8)&255;
            if (test.format!=Format::Sopc || test.opcode!=13 || (test.lo&255)!=flag ||
                bit<128 || bit>129 || branch.format!=Format::Sopp || branch.opcode!=4 ||
                program.control[i+1].action!=FlowAction::SkipIf) break;
            const U next=program.control[i+1].target;
            if (next<=i+2 || next>=ins.size()) break;
            bool preserved=true;
            for (U k=i+2;k<next;++k) {
                const auto& op=ins[k];
                if (op.format==Format::Smrd && op.opcode>=8 && op.opcode<=12) {
                    const U dst=(op.lo>>15)&127;
                    if (dst<=flag && flag-dst<(1u<<(op.opcode&7))) preserved=false;
                } else if (op.format==Format::Sopp && op.opcode==12) {
                    continue;
                } else {
                    const auto v=DecodeVector(op);
                    if (!v || v->form!=VectorForm::Normal || v->dst<kV ||
                        v->mask_dst!=0xffff || v->writes_exec) return result;
                }
            }
            result|=1u<<(bit-128);
            if (pixel_guards) guarded_branch[bit-128]=i+1;
            else program.control[i+1]={i+2,FlowAction::Pass};
            if (!preserved) break;
            i=next;
        }
        return result;
    }

    // For -1 < y < 3 the complement of abs(y) < 1 has trunc(y) in
    // {1,2}. Inside the != 1 arm its == 2 EXECZ can never skip a lane.
    // Keep the actual comparison, mask save and restore (including SCC).
    void GuardSelector(std::span<const U> float4_reads) {
        if (!state.allow_selector_guard || !entry.fetch || entry.fetch->adjust ||
            entry.fetch->attributes.size()!=4 || float4_reads.size()!=2) return;
        for (U j=0;j<4;++j) {
            const auto& a=entry.fetch->attributes[j];
            if (a.destination!=4+4*j || a.count!=4 || a.table_sgpr!=2 || a.table_dword!=4*j) return;
        }
        const auto& ins=program.instructions;
        const auto execz=[&](U i) {
            return ins[i].format==Format::Sopp && ins[i].opcode==8 &&
                   program.control[i].action==FlowAction::SkipIf;
        };
        const U first=call+7;
        if (first>=ins.size() || ins[call+1].lo!=0xd002016au || ins[call+1].hi!=0x0001e50du ||
            ins[call+2].lo!=0x7e02110du || // v1 = trunc_i32(v13)
            ins[call+3].lo!=0xc2800520u || ins[call+4].lo!=0xbf8c007fu ||
            ins[call+5].lo!=0x101c0a01u || ins[call+6].lo!=0xbe90246au || !execz(first)) return;
        // Only lane-local writes and a scalar load below saved s[16:17].
        // Lanes taking the complement still have the original v1.
        const U other=program.control[first].target;
        for (U i=first+1;i<other;++i) {
            if (ins[i].lo==0xc2c40524u || ins[i].lo==0xbf8c007fu) continue;
            const auto v=DecodeVector(ins[i]);
            if (!v || v->form!=VectorForm::Normal || v->writes_exec || v->dst<kV ||
                (v->mask_dst!=0xffff && v->mask_dst!=kVcc)) return;
        }
        const U inner=other+10;
        if (inner>=ins.size() || ins[other].lo!=0x8afe7e10u || !execz(other+1) ||
            ins[other+2].lo!=0x7d0a0281u || // v1 != 1
            ins[other+3].lo!=0xbe88246au || !execz(other+4) ||
            ins[other+5].lo!=0x7d040282u || // v1 == 2
            ins[other+6].lo!=0x7e1e02f3u || ins[other+7].lo!=0x7e020280u ||
            ins[other+8].lo!=0x7e040280u || ins[other+9].lo!=0xbe8a246au || !execz(inner)) return;
        const U restore=program.control[inner].target;
        const U join=program.control[other+1].target;
        if (restore+2>=ins.size() || ins[restore].lo!=0xbefe040au ||
            program.control[other+4].target!=restore+1 || ins[restore+1].lo!=0x8afe7e08u ||
            !execz(restore+2) || program.control[restore+2].target!=join ||
            float4_reads[0]<=inner || float4_reads[0]>=restore ||
            float4_reads[1]<=restore+2 || float4_reads[1]>=join) return;
        for (U i:float4_reads)
            if (ins[i].lo!=0xe0382000u || ins[i].hi!=0x80011301u) return; // v[19:22]
        selector_branch=inner;
        program.control[inner]={inner+1,FlowAction::Pass};
        entry.requires_selector_guard=true;
    }

    bool Prepare(std::span<const U> input) {
        if (input.empty() || input.size()>kMaxProgramWords || !state.vgprs ||
            state.vgprs>256 || state.vgpr_comp_count>3 || state.sgprs>104 || state.user_sgprs>16 ||
            state.user_sgprs>state.sgprs)
            return Fail(Failure::State,"invalid vertex program or register count");
        std::vector<U> code(input.begin(),input.end());
        std::vector<U> float4_reads;
        // Lower exactly one verified ABI fetch call. Replacing the call by
        // an equal-width NOP keeps PC and branch offsets unchanged during
        // generic flow and descriptor analysis. The body emits the fetch.
        U index=0;
        for (pc=0;pc<code.size();++index) {
            const auto i=Decode(input,pc);
            if (!i) return Fail(Failure::Control,"invalid vertex instruction");
            if (i->format==Format::Mtbuf) {
                // Preserve the address register(s), SGPR group, destinations and PC.
                // The explicit float4 format is bit-preserving only for the
                // identity selectors, verified below and on every live draw.
                constexpr U load_both=(0x3au<<26)|(7u<<23)|(14u<<19)|(3u<<16)|0x3000u; // IDXEN=1, OFFEN=1
                constexpr U load_idx =(0x3au<<26)|(7u<<23)|(14u<<19)|(3u<<16)|0x2000u; // IDXEN=1, OFFEN=0
                const bool offen = i->lo == load_both;
                if (i->words!=2 || (!offen && i->lo!=load_idx) || (i->hi&0xffe00000u)!=0x80000000u ||
                    (i->hi&255u)+(offen ? 1u : 0u)>=state.vgprs || ((i->hi>>8)&255u)+4>state.vgprs)
                    return Fail(Failure::Buffer,"unsupported explicit vertex format or address");
                code[pc]=offen ? 0xe0383000u : 0xe0382000u; // BUFFER_LOAD_DWORDX4 IDXEN [OFFEN]
                float4_reads.push_back(index);
            }
            if (i->format==Format::Sop1 && i->opcode==33) {
                const auto prefix=Decode(input,0);
                if (call!=kNoCall || i->words!=1 || (i->lo&0x007f00ffu)!=0 ||
                    (pc && !(pc==2 && prefix && prefix->format==Format::Sop1 &&
                     prefix->opcode==3 && prefix->words==2 && ((prefix->lo>>16)&127)==107)))
                    return Fail(Failure::Control,"unverified vertex fetch call");
                code[pc]=0xbf800000u;
                call=index;
            }
            pc+=i->words;
        }
        pc=0;
        if ((call==kNoCall)!=state.fetch.words.empty())
            return Fail(Failure::Interface,"vertex fetch program mismatch");
        program=AnalyzeFlow(code);
        if (!program) {
            pc=program.error_pc;
            return Fail(Failure::Control,"unsupported control flow");
        }
        if (program.loops) return Fail(Failure::Control,"vertex backedge");
        entry.instruction_count=U(program.instructions.size());
        auto output=vertex::PlanOutput(program.instructions,state.output);
        if (!output) return Fail(Failure::Exports,"unsupported vertex exports");
        entry.output=std::move(*output);
        resources=AnalyzeResources(code,program.instructions,state.user_sgprs);
        if (!resources && !(resources.error==ResourceError::Unresolved &&
                            ResolveLaneDescriptors(code,program,state.user_sgprs,resources))) {
            pc=resources.error_pc;
            return Fail(Failure::Resource,"invalid vertex descriptor provenance");
        }
        if (resources.resources.size()>=kBufferSlots)
            return Fail(Failure::Limits,"vertex buffer slot limit");
        std::bitset<kBufferSlots> explicit_buffers;
        for (U i:float4_reads) {
            const auto id=resources.uses[i].resource;
            if (id>=resources.resources.size() || resources.resources[id].formatted)
                return Fail(Failure::Buffer,"mixed explicit and descriptor vertex formats");
            explicit_buffers.set(id);
        }
        for (U i=0;i<resources.resources.size();++i)
            if (explicit_buffers[i]) resources.resources[i].formatted=true;
        for (const auto& r:resources.resources) {
            if (r.kind!=ResourceKind::RootMemory && r.kind!=ResourceKind::Buffer)
                return Fail(Failure::Resource,"unsupported vertex resource");
            entry.bindings.push_back({r,U(entry.bindings.size()+1),std::nullopt});
        }
        entry.fetch_begin=U(entry.bindings.size());
        if (call!=kNoCall) {
            Text error;
            entry.fetch=vertex::PlanFetch(state.fetch,state.user_sgprs,state.vgprs,state.sgprs,
                                          entry.fetch_begin+1,error);
            if (!entry.fetch) return Fail(Failure::Interface,std::move(error));
            if (entry.fetch_begin+entry.fetch->bindings.size()>=kBufferSlots)
                return Fail(Failure::Limits,"vertex fetch slot limit");
            std::bitset<104> clobbered;
            clobbered.set(0).set(1);
            for (const auto& a:entry.fetch->attributes) {
                if (a.descriptor_sgpr>100 || a.destination>=state.vgprs ||
                    a.count>state.vgprs-a.destination)
                    return Fail(Failure::Register,"invalid fetch output");
                for (U j=0;j<4;++j) clobbered.set(a.descriptor_sgpr+j);
            }
            for (const auto& x:entry.bindings) {
                for (U j=0;j<x.resource.word_count;++j) {
                    const auto& w=x.resource.words[j];
                    if ((w.source==WordSource::UserSGPR && clobbered[w.value]) ||
                        (w.source==WordSource::RootWord &&
                         (clobbered[w.root_sgpr]||clobbered[w.root_sgpr+1])))
                        return Fail(Failure::Resource,"vertex fetch destroyed descriptor root");
                }
            }
            for (const auto& b:entry.fetch->bindings) {
                if (b.slot!=entry.bindings.size()+1 || b.resource.kind!=ResourceKind::Buffer)
                    return Fail(Failure::Resource,"inconsistent vertex fetch binding");
                entry.bindings.push_back(b);
            }
        }
        for (U i=0;i<entry.fetch_begin;++i) {
            const auto& binding=entry.bindings[i];
            if (!binding.resource.formatted) continue;
            if (!state.buffer_control) return Fail(Failure::Buffer,"unresolved formatted buffer");
            const auto bits=state.buffer_control(binding.resource);
            if (!bits) return Fail(Failure::Buffer,"missing formatted descriptor");
            if (explicit_buffers[i] && !vertex::ExplicitFloat4Control(*bits))
                return Fail(Failure::Buffer,"unsupported explicit vertex selectors");
            controls[binding.slot]=*bits;
            const U flags=explicit_buffers[i] && entry.fetch_begin==1?GuardParameters():0;
            entry.buffer_controls.push_back({i,*bits,explicit_buffers[i],pixel_guards?0:flags});
        }
        GuardSelector(float4_reads);
        entry.uses_parameters=state.user_sgprs || !entry.bindings.empty();
        return true;
    }

    bool Graph() {
        const U n=entry.instruction_count;
        std::vector<bool> head(n+1);
        std::vector<U> jump(n+1);
        head[0]=true;
        for (U i=0;i<n;++i) {
            const auto& c=program.control[i];
            pc=program.instructions[i].pc;
            if (c.action==FlowAction::End) {
                if (i+1!=n) return Fail(Failure::Control,"multiple vertex exits");
                continue;
            }
            if (c.target<=i || c.target>=n)
                return Fail(Failure::Control,"invalid vertex target");
            if (c.target!=i+1) {
                head[c.target]=head[i+1]=true;
                jump[i]=c.target;
            }
        }
        if (std::count(head.begin(),head.end(),true)>256)
            return Fail(Failure::Limits,"vertex control complexity");
        U through=0;
        blocks.emplace_back();
        owner.resize(n);
        for (U i=0;i<n;++i) {
            const auto& ins=program.instructions[i];
            if (ins.format==Format::Exp && through>i) {
                pc=ins.pc;
                return Fail(Failure::Exports,"conditional vertex export");
            }

            if (head[i]) {
                blocks.back().end=i;
                blocks.emplace_back().start=i;
                blocks.back().mandatory=through<=i;
            }
            through=std::max(through,jump[i]);
            owner[i]=U(blocks.size()-1);
        }
        blocks.back().end=n;
        blocks[1].predecessors.push_back(0);
        for (U id=1;id+1<blocks.size();++id) {
            const auto i=blocks[id].end-1, target=program.control[i].target;
            blocks[owner[target]].predecessors.push_back(id);
            if (target!=i+1 && program.instructions[i].opcode!=2)
                blocks[id+1].predecessors.push_back(id);
        }
        return true;
    }

    Text Parameter(U field,U slot) {
        const auto addr=b.Assign("getelementptr inbounds %struct.DirectParameters, "
            "%struct.DirectParameters addrspace(2)* %args, i32 0, i32 "+Num(field)+", i32 "+Num(slot));
        return b.Assign("load i32, i32 addrspace(2)* "+addr+", align 4");
    }

    void Prologue() {
        b.Label(Label(0));
        auto& regs=blocks[0].regs;
        for (U i=0;i<state.user_sgprs;++i) regs[i]=Parameter(0,i);
        for (U i=0;i<state.user_sgprs;++i) blocks[0].uniform.set(i);
        blocks[0].mask.set(kExec).set(kExec+1);
        blocks[0].uniform.set(kExec).set(kExec+1);
        regs[kExec]=regs[kExec+1]="-1";
        regs[kV]="%vid";
        if (state.vgprs>3 && state.vgpr_comp_count==3) regs[kV+3]="%iid";
        for (U i=0;i<entry.fetch_begin;++i) {
            const auto& x=entry.bindings[i];
            const auto slot=x.slot;
            if (x.resource.kind==ResourceKind::Buffer || x.resource.dynamic)
                lengths[slot]=Parameter(1,slot);
            if (x.resource.kind==ResourceKind::Buffer)
                strides[slot]=Parameter(2,slot);
        }
        blocks[0].active=true;
        b.Emit("br label %"+Label(1));
    }

    // A lane bypassing the first arm has EXEC=0 and saved EXEC!=0. At
    // ANDN2 EXEC,saved,EXEC it must enter the second arm. Thus only lanes
    // coming from the first body can take the second EXECZ. Keep this PHI
    // off the fallthrough edge: that arm must supply its own definition.
    void ComplementaryExec(U id) {
        auto& join=blocks[id];
        if (!join.merge_inactive || join.predecessors.size()!=2 || join.end!=join.start+2) return;
        const auto skip=join.predecessors[0],body=join.predecessors[1];
        const auto& first=blocks[skip];
        const auto& ins=program.instructions;
        const auto& other=ins[join.start];
        const auto& branch=ins[join.start+1];
        if (first.active_save==kNoCall || ins[first.end-1].opcode!=8 ||
            program.control[first.end-1].target!=join.start ||
            other.lo!=(0x8afe7e00u|first.active_save) || // S_ANDN2_B64 EXEC, saved, EXEC
            branch.format!=Format::Sopp || branch.opcode!=8 ||
            program.control[join.start+1].action!=FlowAction::SkipIf) return;
        for (U v=0;v<state.vgprs;++v) {
            const auto& value=blocks[body].regs[kV+v];
            if (!first.regs[kV+v].empty() || value.empty()) continue;
            if (join.taken_vgprs.empty()) join.taken_vgprs.resize(state.vgprs);
            join.taken_vgprs[v]=b.Assign("phi i32 [ undef, %"+Label(skip)+" ], [ "+
                                         value+", %"+Label(body)+" ]");
        }
    }

    bool Incoming(U id) {
        auto& block=blocks[id];
        const auto& parents=block.predecessors;
        if (parents.empty()) return Fail(Failure::Control,"unreachable vertex block");
        bool active=true;
        for (auto p:parents) {
            if (p>=id) return Fail(Failure::Control,"non-forward vertex edge");
            bool edge=blocks[p].active;
            if (p) {
                const auto i=blocks[p].end-1;
                const auto& ins=program.instructions[i];
                const auto target=program.control[i].target;
                if (target!=i+1 && (ins.opcode==8 || ins.opcode==9))
                    edge=(owner[target]==id)==(ins.opcode==9);
            }
            active&=edge;
        }
        // An optional value does not become a valid VGPR at this join. A
        // separate PHI can only be used by an export whose paired PS proves
        // the same flag for that channel. No arithmetic, position, address
        // or other output can silently consume the skipped path.
        if (pixel_guards && active && block.mandatory && parents.size()==2 &&
            parents[0] && parents[0]+2==id && parents[1]+1==id) {
            const auto& skip=blocks[parents[0]];
            const auto& body=blocks[parents[1]];
            for (U bit=0;bit<2;++bit) if (guarded_branch[bit]==skip.end-1) {
                for (U r=kV;r<kV+state.vgprs;++r) {
                    if (!skip.regs[r].empty() || body.regs[r].empty()) continue;
                    const auto value=b.Assign("phi i32 [ 0, %"+Label(parents[0])+" ], [ "+
                        body.regs[r]+", %"+Label(parents[1])+" ]");
                    partial.push_back({r,bit,value});
                }
            }
        }
        ComplementaryExec(id);
        const auto incoming=[&](U p,U r) -> const Text& {
            const auto& pred=blocks[p];
            if (r>=kV && r-kV<pred.taken_vgprs.size() && id!=p+1 &&
                !pred.taken_vgprs[r-kV].empty()) return pred.taken_vgprs[r-kV];
            return pred.regs[r];
        };
        for (U r=0;r<block.regs.size();++r) {
            const auto& value=incoming(parents.front(),r);
            if (value.empty()) continue;
            const bool mask=r<128 && blocks[parents.front()].mask[r];
            bool valid=true,join=false,same=true;
            for (auto p:parents) {
                const auto& v=incoming(p,r);
                if (v.empty() || (r<128 && mask!=blocks[p].mask[r])) {valid=false;break;}
                same&=blocks[p].uniform[r];
                join|=value!=v;
            }
            // An EXECZ branch skips work for this lane. Physical SALU
            // writes are wave-wide. A divergent region must not leak a
            // modified scalar into its continuation through a lane PHI.
            if (!valid || (join && block.merge_inactive && r<kV)) continue;
            if (r<128) block.mask.set(r,mask);
            block.uniform.set(r,same && !(join && block.merge_inactive));
            if (!join) block.regs[r]=value;
            else {
                Text args;
                for (auto p:parents) Add(args,"[ "+incoming(p,r)+", %"+Label(p)+" ]");
                block.regs[r]=b.Assign(Text("phi ")+(r==kScc?"i1 ":"i32 ")+args);
            }
        }
        block.active=active;
        return true;
    }

    // A true wave mask is represented by this invocation's replicated
    // predicate in both halves. Never expose these bits as scalar data.
    static bool IsMask(const Block& block,U r) {
        return r<127 && !(r&1) && block.mask[r] && block.mask[r+1];
    }
    static bool Data(const Block& block,U r) {
        if (r<128) return !block.mask[r];
        return r!=251 && r!=252 && (r!=253 || block.uniform[kScc]);
    }
    static bool Uniform(const Block& block,U r) {
        return (r>=128 && r<256) || (r<512 && block.uniform[r]);
    }

    Text Mask(const Registers& regs,U lo) {
        if (lo>=127) return {};
        const auto& a=regs[lo];
        const auto& h=regs[lo+1];
        if (a.empty() || h.empty()) return {};
        if (a=="-1" || h=="-1") return "true";
        if (a=="0" && h=="0") return "false";
        const auto bits=a==h || h=="0" ? a : a=="0" ? h : b.Assign("or i32 "+a+", "+h);
        return b.Assign("icmp ne i32 "+bits+", 0");
    }

    void ForgetPartial(U r) {
        if (!partial.empty()) std::erase_if(partial,[&](const auto& p){return p.reg==r;});
    }
    void Overwrite(U r) {
        ForgetPartial(r);
        if (r==spill) {
            spill=kNoCall;
            lanes.fill({});
        }
    }

    bool VectorWrite(Block& block,U r,const Text& value) {
        if (r<kV || r>=kV+state.vgprs || value.empty())
            return Fail(Failure::Register,"invalid vertex VGPR write");
        Overwrite(r);
        block.uniform.reset(r);
        auto& old=block.regs[r];
        if (block.active) old=value;
        else {
            const auto gate=Mask(block.regs,kExec);
            if (gate.empty()) return Fail(Failure::Register,"missing EXEC");
            // An unknown inactive value stays undefined until overwritten.
            if (gate=="true") old=value;
            else if (!old.empty() && gate!="false" && old!=value)
                old=b.Assign("select i1 "+gate+", i32 "+value+", i32 "+old);
        }
        return true;
    }

    bool Scalar(Block& block,const Instruction& ins) {
        auto& regs=block.regs;
        const U op=ins.opcode, x=ins.lo&255, y=(ins.lo>>8)&255;
        const U dst=(ins.lo>>16)&127;
        const bool unary=ins.format==Format::Sop1;
        const bool binary=ins.format==Format::Sop2;
        const bool compare=ins.format==Format::Sopc;
        const bool save=unary && op==36;
        const bool copy=unary && op==4;
        const bool logical=binary && (op==11 || (op>=15 && op<=29 && (op&1)));
        const bool pair=save || copy || logical || (unary && op==8);
        const bool mx=IsMask(block,x),my=IsMask(block,y);
        const bool as_mask=save || (copy && (mx || dst==kExec)) ||
                           (logical && (mx || my || dst==kExec));
        if (as_mask) {
            if (!(mx || x==128 || x==193) || (logical && !(my || y==128 || y==193)))
                return Fail(Failure::Scalar,"unproven scalar wave mask");
        } else if (unary || binary || compare) {
            if ((!compare && (dst==kExec || dst==kExec+1)) ||
                !Data(block,x) || (pair && x<128 && !Data(block,x+1)) ||
                (!unary && (!Data(block,y) || (pair && y<128 && !Data(block,y+1)))))
                return Fail(Failure::Scalar,"mask consumed as scalar data");
        } else if (ins.format==Format::Sopk && op==7) {
            if (dst>=state.sgprs || !Data(block,dst))
                return Fail(Failure::Scalar,"invalid immediate comparison source");
        } else if (ins.format==Format::Sopk && (dst==kExec || dst==kExec+1))
            return Fail(Failure::Scalar,"partial EXEC write");
        const bool same=!as_mask || (Uniform(block,x) && (!logical || Uniform(block,y)));
        const bool previous=block.uniform[kExec];
        const auto values=BuildScalar(b,ins,regs,std::bitset<512>().set());
        if (!values) return Fail(Failure::Scalar,"unsupported or undefined scalar input");
        bool exec=false;
        for (const auto& v:*values) {
            if ((v.dst<104 && v.dst>=state.sgprs) || v.dst>kScc || v.value.empty())
                return Fail(Failure::Register,"invalid scalar destination");
            if (v.dst<104) scalar_loads.reset(v.dst);
            if (v.dst<128) block.mask.set(v.dst,as_mask);
            const bool common=save?(v.dst==dst || v.dst==dst+1?previous:previous && same):same;
            block.uniform.set(v.dst,common);
            regs[v.dst]=v.value;
            if (as_mask && v.dst==kScc && !common) regs[v.dst].clear();
            exec|=v.dst==kExec || v.dst==kExec+1;
        }
        if (exec) block.active=regs[kExec]=="-1" || regs[kExec+1]=="-1";
        return true;
    }

    bool Lane(Block& block,const VectorOp& op) {
        const U selector=op.src[1];
        if (!block.mandatory || selector<128 || selector>=192)
            return Fail(Failure::Lane,"conditional or dynamic vertex spill");
        const U source=op.src[0],dest=op.dst;
        auto& slot=lanes[selector-128];
        auto& regs=block.regs;
        if (op.form==VectorForm::WriteLane) {
            if (source>=state.sgprs || !scalar_loads[source] || regs[source].empty() ||
                dest<kV || dest>=kV+state.vgprs || (spill!=kNoCall && spill!=dest))
                return Fail(Failure::Lane,"unsupported vertex spill source");
            ForgetPartial(dest);
            spill=dest;
            slot=regs[source];
            // An ordinary vector reader cannot see a value for this register
            // until it has been overwritten by a full vector instruction.
            regs[dest].clear();
        } else {
            if (source!=spill || dest>=state.sgprs || slot.empty())
                return Fail(Failure::Lane,"uninitialized vertex spill lane");
            regs[dest]=slot;
            block.mask.reset(dest);
            block.uniform.set(dest);
            scalar_loads.reset(dest);
        }
        return true;
    }

    bool Vector(Block& block,const Instruction& ins) {
        const auto v=DecodeVector(ins);
        if (v && (v->form==VectorForm::ReadLane || v->form==VectorForm::WriteLane))
            return Lane(block,*v);
        if (!v || v->form!=VectorForm::Normal)
            return Fail(Failure::Lane,"unsupported cross-lane operation");
        auto& regs=block.regs;
        bool same=block.active;
        std::array<Text,3> inputs;
        for (U j=0;j<v->count;++j) {
            if (!Data(block,v->src[j])) return Fail(Failure::Register,"mask as vertex data");
            same&=Uniform(block,v->src[j]);
            inputs[j]=Source(b,regs,v->src[j],ins.hi);
            if (inputs[j].empty()) return Fail(Failure::Register,"undefined vertex vector input");
        }
        Text predicate;
        if (v->mask_src!=0xffff) {
            if (!IsMask(block,v->mask_src)) return Fail(Failure::Register,"unproven vector mask");
            same&=Uniform(block,v->mask_src);
            predicate=Mask(regs,v->mask_src);
            if (predicate.empty()) return Fail(Failure::Register,"undefined vector mask");
        }
        const auto result=BuildVector(b,ins,inputs,predicate);
        if (!result) return Fail(Failure::Vector,"unsupported vertex vector operation");
        if (v->dst!=0xffff && !VectorWrite(block,v->dst,result->value)) return false;
        if (v->dst!=0xffff) block.uniform.set(v->dst,same);
        if (result->mask.empty()) return true;
        if (v->mask_dst>=kExec || v->mask_dst==124 ||
            (v->mask_dst<104 && v->mask_dst+1u>=state.sgprs))
            return Fail(Failure::Register,"invalid comparison pair");
        if (v->mask_dst<104) {
            scalar_loads.reset(v->mask_dst);
            scalar_loads.reset(v->mask_dst+1);
        }
        Text flag=result->mask;
        if (!block.active) {
            const auto gate=Mask(regs,kExec);
            if (gate.empty()) return Fail(Failure::Register,"undefined comparison EXEC");
            if (v->dst==0xffff) flag=b.Assign("and i1 "+flag+", "+gate);
            else return Fail(Failure::Vector,"masked carry output");
        }
        const auto bits=b.Assign("sext i1 "+flag+" to i32");
        regs[v->mask_dst]=regs[v->mask_dst+1]=bits;
        block.mask.set(v->mask_dst).set(v->mask_dst+1);
        block.uniform.set(v->mask_dst,same).set(v->mask_dst+1,same);
        if (v->writes_exec) {
            regs[kExec]=regs[kExec+1]=bits;
            block.uniform.set(kExec,same).set(kExec+1,same);
            block.active=false;
        }
        return true;
    }

    bool ScalarLoad(Block& block,const Instruction& ins,const ResourceUse& use) {
        auto& regs=block.regs;
        const auto dst=(ins.lo>>15)&127;
        const auto base=((ins.lo>>9)&63)*2;
        const U count=use.width_bytes/4;
        const U width=ins.opcode<8?2u:4u;
        if (base+width>state.sgprs || !count || count>16 || dst+count>state.sgprs ||
            (use.offset_bytes&3) || use.resource>=entry.fetch_begin)
            return Fail(Failure::Buffer,"invalid scalar load");
        for (U j=0;j<width;++j)
            if (regs[base+j].empty()) return Fail(Failure::Register,"uninitialized scalar base");
        const auto& binding=entry.bindings[use.resource];
        const auto slot=binding.slot;
        if (std::uint64_t(use.offset_bytes)+use.width_bytes>binding.resource.min_bytes)
            return Fail(Failure::Buffer,"scalar range exceeds minimum");
        Text ok,word;
        if (use.dynamic) {
            if (use.offset_sgpr>=state.sgprs || !Data(block,use.offset_sgpr) ||
                regs[use.offset_sgpr].empty() ||
                use.offset_bytes || lengths[slot].empty())
                return Fail(Failure::Buffer,"unbounded dynamic scalar load");
            const auto off=b.Assign("and i32 "+regs[use.offset_sgpr]+", -4");
            const auto limit=b.Assign("sub i32 "+lengths[slot]+", "+Num(use.width_bytes));
            ok=b.Assign("icmp ule i32 "+off+", "+limit);
            const auto checked=b.Assign("select i1 "+ok+", i32 "+off+", i32 0");
            word=b.Assign("lshr i32 "+checked+", 2");
        }
        for (U j=0;j<count;++j) {
            Text offset;
            if (!use.dynamic) offset=Num(use.offset_bytes/4+j);
            else {
                const auto index=j?b.Assign("add i32 "+word+", "+Num(j)):word;
                offset=b.Assign("zext i32 "+index+" to i64");
            }
            const auto ptr=b.Assign("getelementptr inbounds i32, i32 addrspace(1)* "+
                                    Memory(slot)+", i64 "+offset);
            auto value=b.Assign("load i32, i32 addrspace(1)* "+ptr+", align 4");
            if (entry.output.layer && block.mandatory && (ins.opcode==0 || ins.opcode==2) && !use.dynamic &&
                binding.resource.kind==ResourceKind::RootMemory)
                layer_words.emplace_back(value,VertexEntry::LayerLoad{use.resource,use.offset_bytes+4*j});
            scalar_loads.set(dst+j,block.mandatory && ins.opcode<8 && !use.dynamic);
            block.mask.reset(dst+j);
            block.uniform.set(dst+j);
            regs[dst+j]=use.dynamic?b.Assign("select i1 "+ok+", i32 "+value+", i32 0"):value;
        }
        return true;
    }

    bool ReadBuffer(Block& block,const Instruction& ins,const ResourceUse& use) {
        auto& regs=block.regs;
        if (use.resource>=entry.fetch_begin) return Fail(Failure::Resource,"missing vertex buffer");
        const auto& binding=entry.bindings[use.resource];
        const auto slot=binding.slot;
        const U base=((ins.hi>>16)&31)*4;
        if (base+4>state.sgprs || binding.resource.kind!=ResourceKind::Buffer)
            return Fail(Failure::Buffer,"invalid vertex buffer descriptor");
        for (U j=0;j<4;++j)
            if (regs[base+j].empty()) return Fail(Failure::Register,"uninitialized vertex buffer base");
        if (use.formatted) {
            const auto first=kV+((ins.hi>>8)&255);
            const auto count=U(ins.opcode)+1;
            if (count>4 || first+count>kV+state.vgprs)
                return Fail(Failure::Buffer,"invalid typed vertex load");
            for (U i=0;i<count;++i) {
                Overwrite(first+i);
                block.uniform.reset(first+i);
            }
            std::array<Text,4> old;
            for (U i=0;i<count;++i) old[i]=regs[first+i];
            Text error;
            if (!vertex::EmitFormatted(b,ins,slot,controls[slot],regs,error))
                return Fail(Failure::Buffer,std::move(error));
            if (!block.active) {
                for (U i=0;i<count;++i) {
                    Text value=std::move(regs[first+i]);
                    regs[first+i]=std::move(old[i]);
                    if (!VectorWrite(block,first+i,value)) return false;
                }
            }
            return true;
        }
        const auto load=DecodeBufferLoad(ins,use);
        if (!load) return Fail(Failure::Buffer,"unsupported raw vertex load");
        const U addr=kV+load->vaddr;
        if (use.offset_sgpr!=kNoSgpr &&
            (use.offset_sgpr>=state.sgprs || !Data(block,use.offset_sgpr)))
            return Fail(Failure::Register,"vertex scalar offset");
        auto values=BuildBuffer(b,ins,use,Memory(slot),lengths[slot],strides[slot],
            load->indexed?regs[addr]:Text{},load->offset?regs[addr+load->indexed]:Text{},
            use.offset_sgpr==kNoSgpr?Text{}:regs[use.offset_sgpr]);
        if (!values) return Fail(Failure::Buffer,"uninitialized raw vertex load");
        for (U j=0;j<load->lanes;++j)
            if (!VectorWrite(block,kV+load->vdata+j,(*values)[j])) return false;
        return true;
    }

    Text ExportWord(const Block& block,U r,U target,U channel) {
        const auto& plain=block.regs[r];
        if (!plain.empty() || target<32 || target>=64 || !pixel_guards ||
            entry.buffer_controls.size()!=1) return plain;
        const auto it=std::find_if(partial.begin(),partial.end(),[&](const auto& p){return p.reg==r;});
        if (it==partial.end()) return {};
        auto& control=entry.buffer_controls[0];
        const auto tag=(pixel_guards->masks[target-32][channel]>>it->bit)&0x55555555u;
        if (!std::has_single_bit(tag)) return {};
        const auto source=pixel_guards->sources[std::countr_zero(tag)/2];
        if (!source.Valid() || (control.pixel_flags!=kNoSgpr && control.PixelSource()!=source)) return {};
        control.pixel_flags=source.base;
        control.pixel_table_word=source.table_word;
        control.required_flags|=1u<<it->bit;
        return it->value;
    }

    bool InstructionAt(Block& block,U i) {
        const auto& ins=program.instructions[i];
        pc=ins.pc;
        if (i==call) {
            if (!entry.fetch || !block.active)
                return Fail(Failure::Interface,"unverified fetch execution");
            Text error;
            if (!vertex::EmitFetch(b,*entry.fetch,block.regs,error))
                return Fail(Failure::Interface,std::move(error));
            // The guest call writes its link pair and temporary descriptors.
            // Do not expose the stale incoming words as if they were live.
            if (entry.fetch->adjust) block.mask.set(kVcc).set(kVcc+1);
            block.regs[0].clear();
            block.regs[1].clear();
            for (const auto& a:entry.fetch->attributes)
                for (U j=0;j<4;++j) block.regs[a.descriptor_sgpr+j].clear();
            return true;
        }
        if (i==selector_branch) block.active=true; // proven EXECZ fallthrough
        if (program.control[i].action!=FlowAction::Execute) return true;
        switch (ins.format) {
        case Format::Sop1: case Format::Sop2: case Format::Sopk:
        case Format::Sopc: case Format::Sopp:
            if (block.active && i+2==block.end && ins.format==Format::Sop1 && ins.opcode==36)
                block.active_save=(ins.lo>>16)&127;
            return Scalar(block,ins);
        case Format::Vop1: case Format::Vop2: case Format::Vop3: case Format::Vopc:
            return Vector(block,ins);
        case Format::Smrd: return ScalarLoad(block,ins,resources.uses[i]);
        case Format::Mubuf: return ReadBuffer(block,ins,resources.uses[i]);
        case Format::Exp: {
            if (!block.active) return Fail(Failure::Exports,"masked vertex export");
            std::array<Text,4> words{};
            for (U j=0;j<4;++j)
                if (ins.lo&(1u<<j))
                    words[j]=ExportWord(block,kV+((ins.hi>>(8*j))&255),(ins.lo>>4)&63,j);
            if (!vertex::EmitOutput(b,entry.output,i,words,values))
                return Fail(Failure::Exports,"undefined vertex export");
            if (((ins.lo>>4)&63)==13) {
                // Moves preserve the exact SSA value. ALU operations,
                // selects and joins producing a different value cannot
                // inherit the load's immutable byte offset.
                for (const auto& [value,source]:layer_words)
                    if (value==words[2]) entry.layer_load=source;
            }
            return true;
        }
        default: return Fail(Failure::Unsupported,"unsupported vertex operation");
        }
    }

    bool Exit(U id) {
        const auto& block=blocks[id];
        const auto& regs=block.regs;
        const auto i=block.end-1;
        const auto& ins=program.instructions[i];
        const auto& ctrl=program.control[i];
        if (ctrl.action==FlowAction::End) {
            const auto result=vertex::FinishOutput(b,entry.output,values);
            if (!result) return Fail(Failure::Exports,"incomplete vertex result");
            b.Emit("ret "+entry.output.result_type+" "+*result);
            return true;
        }
        U yes=owner[ctrl.target];
        if (ctrl.target==i+1 || ins.opcode==2) {
            b.Emit("br label %"+Label(yes));
            return true;
        }
        if (ins.opcode==6 || ins.opcode==7) {
            if (!IsMask(block,kVcc) || !block.uniform[kVcc] || !block.uniform[kVcc+1])
                return Fail(Failure::Control,"wave-varying VCC branch");
        }
        if (ins.opcode>=8 && !block.uniform[kExec]) {
            // Only the usual skip-over-masked-work idiom is lane-local.
            // Every block in [id+1, yes) must stay strictly forward within
            // [id+1, yes], and no instruction inside the region may widen
            // EXEC beyond the lanes active at `id`.
            if (ins.opcode!=8 || yes<id+2)
                return Fail(Failure::Control,"unproven EXEC branch");
            // Track SGPR pairs proven on every path from id+1 to hold a subset of
            // EXEC at `id`. Flow-sensitive intersection guarantees no uninitialized
            // or outer saved mask can widen EXEC inside [id+1, yes).
            std::vector<std::bitset<128>> narrow_out(yes);
            for (U bid=id+1;bid<yes;++bid) {
                const auto& body=blocks[bid];
                const auto last_i=body.end-1;
                const auto& last_ctrl=program.control[last_i];
                if (last_ctrl.action==FlowAction::End)
                    return Fail(Failure::Control,"nonlocal EXEC branch");
                const U tgt=owner[last_ctrl.target];
                if (tgt<=bid || tgt>yes)
                    return Fail(Failure::Control,"nonlocal EXEC branch");
                std::bitset<128> narrow;
                if (bid>id+1) {
                    bool first_pred=true;
                    for (U p:body.predecessors) {
                        if (p<=id || p>=bid) return Fail(Failure::Control,"nonlocal EXEC branch");
                        if (first_pred) { narrow=narrow_out[p]; first_pred=false; }
                        else narrow&=narrow_out[p];
                    }
                }
                for (U j=body.start;j<body.end;++j) {
                    const auto& op=program.instructions[j];
                    const bool scalar=op.format==Format::Sop1 || op.format==Format::Sop2 ||
                                      op.format==Format::Sopk;
                    if (scalar) {
                        const U d=(op.lo>>16)&127;
                        const U sx=op.lo&255, sy=(op.lo>>8)&255;
                        const bool is_save=op.format==Format::Sop1 && op.opcode==36;
                        if (is_save) {
                            if (d>=126 || (d&1))
                                return Fail(Failure::Control,"nested EXEC write");
                            narrow.set(d);
                            narrow.set(d+1);
                        } else {
                            if (d<126) {
                                narrow.reset(d);
                                if ((op.format==Format::Sop1 || op.format==Format::Sop2) && d+1<126)
                                    narrow.reset(d+1);
                            }
                            if (d>=126) {
                                const auto is_narrow=[&](U r) {
                                    return r==kExec || (r<126 && !(r&1) && narrow[r] && narrow[r+1]);
                                };
                                const bool safe_mov=op.format==Format::Sop1 && op.opcode==4 &&
                                                    d==kExec && is_narrow(sx);
                                const bool safe_and=op.format==Format::Sop2 && op.opcode==15 &&
                                                    d==kExec && (is_narrow(sx) || is_narrow(sy));
                                const bool safe_andn2=op.format==Format::Sop2 && op.opcode==21 &&
                                                      d==kExec && is_narrow(sx);
                                if (!safe_mov && !safe_and && !safe_andn2)
                                    return Fail(Failure::Control,"nested EXEC write");
                            }
                        }
                    } else if (op.format==Format::Smrd) {
                        const U d=(op.lo>>15)&127;
                        for (U k=0;k<16 && d+k<126;++k) narrow.reset(d+k);
                    }
                    if (op.format==Format::Vop3 || op.format==Format::Vopc) {
                        const auto decoded=DecodeVector(op);
                        if (!decoded || decoded->writes_exec)
                            return Fail(Failure::Control,"nested EXEC comparison");
                        if (decoded->mask_dst<126) {
                            narrow.reset(decoded->mask_dst);
                            if (decoded->mask_dst+1<126) narrow.reset(decoded->mask_dst+1);
                        }
                    }
                }
                narrow_out[bid]=narrow;
            }
            blocks[yes].merge_inactive=true;
        }
        U no=id+1;
        if (!(ins.opcode&1)) std::swap(yes,no);
        const auto flag=ins.opcode<=5?regs[kScc]:Mask(regs,ins.opcode<=7?kVcc:kExec);
        if (flag.empty()) return Fail(Failure::Register,"undefined vertex branch");
        b.Emit("br i1 "+flag+", label %"+Label(yes)+", label %"+Label(no));
        return true;
    }

    bool Write() {
        Prologue();
        for (U id=1;id<blocks.size();++id) {
            b.Label(Label(id));
            if (!Incoming(id)) return false;
            for (U i=blocks[id].start;i<blocks[id].end;++i)
                if (!InstructionAt(blocks[id],i)) return false;
            if (!Exit(id)) return false;
            if (b.Body().size()>(8u<<20)) return Fail(Failure::Limits,"vertex AIR too large");
        }
        entry.name=kVertexEntry;
        entry.error_pc=0;
        return true;
    }
};
} // namespace

VertexModule BuildVertex(std::span<const std::uint32_t> input,const VertexState& state) {
    VertexModule result;
    try {
        Writer writer(state);
        if (!writer.Prepare(input) || !writer.Graph() || !writer.Write()) {
            if (writer.pixel_guards) {
                // Retain the stricter all-defined variant when a conditional
                // use cannot be linked to this exact paired shader.
                auto strict=state;
                strict.pixel_io=nullptr;
                strict.pixel_code={};
                return BuildVertex(input,strict);
            }
            result.entry.failure=writer.entry.failure;
            result.entry.error_pc=writer.entry.error_pc;
            result.entry.reason=std::move(writer.entry.reason);
            return result;
        }
        result.ir=ModuleText(writer.b,writer.entry);
        result.entry=std::move(writer.entry);
    } catch (...) {
        result={};
        result.entry.failure=Failure::Unsupported;
    }
    return result;
}

std::optional<std::string> CombineStages(std::string_view vs,const VertexEntry& entry,
                                          std::string_view ps) {
    // Inputs are the canonical single-entry modules from BuildVertex and
    // Build. Retain them for cache identity. Linkage, format and draw checks
    // remain with the caller. No arbitrary IR rewrite or source fixup.
    constexpr std::size_t maximum=8u<<20;
    constexpr U first=512;
    if (entry.failure!=Failure::None || entry.name!=kVertexEntry ||
        vs.size()>maximum || ps.size()>maximum-vs.size() ||
        !vs.starts_with(header) || !ps.starts_with(header) ||
        vs.find('\0')!=vs.npos || ps.find('\0')!=ps.npos)
        return {};
    try {
        const auto function_name=ps.find("@armgt_direct_fragment(");
        const auto nodes=ps.find("!0 = !{");
        if (function_name==ps.npos || nodes==ps.npos || function_name>=nodes) return {};
        const auto declarations=ps.substr(0,function_name);
        const auto metadata=ps.substr(nodes);
        if (metadata.find("!air.vertex = ")!=metadata.npos ||
            metadata.find("!air.fragment = ")==metadata.npos ||
            metadata.find("!"+Num(first)+" = ")!=metadata.npos) return {};
        const auto& layout=entry.sections;
        if (layout.metadata>=vs.size() || layout.metadata<=header.size()) return {};
        Metadata original;
        const auto signature=Signature(original,entry);
        original.Finish();
        if (vs.substr(layout.metadata)!=original.data) return {};

        // The generator numbers fragment metadata consecutively from zero.
        // A reserved, checked range lets the new stage keep its own metadata
        // graph. Globally named module flags appear once on the fragment.
        Metadata stage;
        stage.counter=first;
        if (Signature(stage,entry)!=signature) return {};
        Text merged;
        merged.reserve(vs.size()+ps.size());
        merged+=ps;
        merged+='\n';
        std::size_t start=header.size();
        for (const auto end:layout.declarations) {
            if (end<=start || end>=layout.metadata || vs[end-1]!='\n') return {};
            const auto declaration=vs.substr(start,end-start);
            const auto at=declarations.find(declaration);
            if (at==ps.npos) merged+=declaration;
            else if (!at || ps[at-1]!='\n') return {};
            start=end;
        }
        if (start>=layout.metadata || vs[start]!='\n') return {};
        const auto function=vs.substr(start+1,layout.metadata-start-1);
        if (!function.starts_with(signature) || !function.ends_with("}\n\n")) return {};
        merged+=function;
        merged+=stage.data;
        if (merged.size()>maximum) return {};
        return merged;
    } catch (...) {
        return {};
    }
}

} // namespace armgt::direct::air
