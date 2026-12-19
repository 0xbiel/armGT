#include <armgt/direct/air_vertex.hpp>
#include <armgt/direct/air_local.hpp>
#include <armgt/direct/air_quad.hpp>

#include <armgt/direct/air_buffer.hpp>
#include <armgt/direct/air_image.hpp>
#include <armgt/direct/air_scalar.hpp>
#include <armgt/direct/air_vector.hpp>
#include <armgt/direct/air_vertex_fetch.hpp>
#include <armgt/direct/flow.hpp>
#include <armgt/direct/vector.hpp>
#include "resource_lane.hpp"
#include "vertex_guard.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
        for (auto opt : {"denorms_disable", "fast_math_disable", "framebuffer_fetch_enable"})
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

enum class EntryKind { Vertex, Local, Hull, Domain };
Text Signature(Metadata& metadata,const VertexEntry& entry,EntryKind kind,Text* parameters=nullptr) {
    const bool kernel=kind==EntryKind::Local || kind==EntryKind::Hull;
    Text args,params,types,outputs;
    U index=0;
    auto add=[&](const Text& type,const Text& name,const Text& fields) {
        Add(types,type);
        const bool ro_ptr = fields.find("!\"air.buffer\"") != Text::npos &&
                            fields.find("!\"air.read\"") != Text::npos;
        Add(params,type+(ro_ptr ? " nocapture readonly %" : " %")+name);
        Add(args,metadata.Node("i32 "+Num(index++)+", "+fields+
                              ", !\"air.arg_name\", !\""+name+"\""));
    };
    if (kernel) {
        add("i32","vid","!\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\"");
    } else if (kind==EntryKind::Domain) {
        add("i32","vid","!\"air.patch_id\", !\"air.arg_type_name\", !\"uint\"");
        add("<2 x float>","uv","!\"air.position_in_patch\", !\"air.arg_type_name\", !\"float2\"");
    } else {
        add("i32","vid","!\"air.vertex_id\", !\"air.arg_type_name\", !\"uint\"");
        add("i32","iid","!\"air.instance_id\", !\"air.arg_type_name\", !\"uint\"");
    }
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
        if (binding.metadata_only) continue;
        if (binding.resource.kind==ResourceKind::Image) {
            const ImageBinding view{{},{},binding.image->kind,binding.image->scalar};
            auto name=TextureType(view);
            if (const auto n=name.find("access::");n!=Text::npos) name.erase(n,8);
            add(ImageType(view),"tex"+Num(binding.slot),
                "!\"air.texture\", "+Location(binding.slot)+
                "!\"air.sample\", !\"air.arg_type_name\", !\""+name+"\"");
            continue;
        }
        if (binding.resource.kind==ResourceKind::Sampler) {
            add(SamplerType(),"samp"+Num(binding.slot),
                "!\"air.sampler\", "+Location(binding.slot)+"!\"air.arg_type_name\", !\"sampler\"");
            continue;
        }
        add("i32 addrspace(1)*","mem"+Num(binding.slot),
            "!\"air.buffer\", "+Location(binding.slot)+
            "!\"air.read\", !\"air.address_space\", i32 1, "
            "!\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, "
            "!\"air.arg_type_name\", !\"uint\"");
    }
    if (kind!=EntryKind::Vertex) {
        const Text access=kind==EntryKind::Local ? "!\"air.read_write\"" : "!\"air.read\"";
        add("i32 addrspace(1)*","rows","!\"air.buffer\", "+Location(kQuadRows)+access+
            ", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, "
            "!\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\"");
    }
    if (kind==EntryKind::Hull)
        add("half addrspace(1)*","factors","!\"air.buffer\", "+Location(kQuadFactors)+
            "!\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 2, "
            "!\"air.arg_type_align_size\", i32 2, !\"air.arg_type_name\", !\"half\"");
    for (const auto& value:entry.output.output_metas) Add(outputs,metadata.Node(value));
    const auto out=metadata.Node(outputs),in=metadata.Node(args);
    const Text type=kernel ? "void" : entry.output.result_type;
    Text info=type+" ("+types+")* @"+entry.name+", "+out+", "+in;
    if (kind==EntryKind::Domain)
        Add(info,metadata.Node("!\"air.patch\", !\"quad\", !\"air.patch_control_point\", i32 4"));
    metadata.Named(kernel ? "air.kernel" : "air.vertex",metadata.Node(info));
    if(parameters)*parameters=params;
    return "define "+type+" @"+entry.name+"("+params+") convergent nounwind {\n";
}

// Read-only, direct, nonindexed lists only. The first invocation of each
// triangle is the provoking vertex. Re-evaluate two legal IDs in that same
// primitive so CIK MOV can read P0, P10 and P20 without screen gradients.
// Nonprovoking invocations must also stay in range at the end of the draw.
// Inlining lets the optimizer retain only the requested X on the copies.
Text ReplayBody(const VertexEntry& entry,const Text& parameters) {
    const auto& out=entry.output;
    const auto& ty=out.result_type;
    const auto field=Num(U(out.fields.size()-1));
    const auto index=parameters.find("%vid");
    const auto invoke=[&](const Text& id) {
        Text args=parameters;
        args.replace(index,4,id);
        return "call "+ty+" @direct_triangle_vertex("+args+")\n";
    };
    Text code="  %rem = urem i32 %vid, 3\n"
              "  %start = sub i32 %vid, %rem\n"
              "  %v1 = add i32 %start, 1\n"
              "  %v2 = add i32 %start, 2\n";
    for(U i=0;i<3;++i) {
        const auto lane=Num(i);
        code+="  %r"+lane+" = "+invoke(i ? "%v"+lane : "%vid");
        code+="  %p"+lane+" = extractvalue "+ty+" %r"+lane+", "+field+"\n";
        code+="  %x"+lane+" = extractelement <4 x float> %p"+lane+", i32 0\n";
        if(i)code+="  %d"+lane+" = fsub float %x"+lane+", %x0\n";
    }
    code+="  %a = insertelement <4 x float> %p0, float %d1, i32 1\n"
          "  %b = insertelement <4 x float> %a, float %d2, i32 2\n"
          "  %o = insertvalue "+ty+" %r0, <4 x float> %b, "+field+"\n"
          "  ret "+ty+" %o\n}\n\n";
    code+="define internal "+ty+" @direct_triangle_vertex("+parameters+") alwaysinline convergent nounwind {\n";
    return code;
}

Text ModuleText(Builder& b,VertexEntry& entry,EntryKind kind=EntryKind::Vertex) {
    if (entry.uses_parameters)
        b.Declare("%struct.DirectParameters = type { [16 x i32], [31 x i32], [31 x i32] }");
    Metadata metadata;
    Text parameters;
    const auto signature=Signature(metadata,entry,kind,&parameters);
    metadata.Finish();
    Text result(header);
    result+=b.Declarations();
    result+='\n';
    result+=signature;
    if(entry.output.state.replay_endpoints) {
        if(kind!=EntryKind::Vertex || !entry.output.state.first_vertex_param ||
           entry.output.fields.empty() || parameters.find("%vid")==Text::npos)return {};
        result+=ReplayBody(entry,parameters);
    }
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
// Propagate the original root directly through the resource analysis on
// the original CFG. This does not read memory again or require spare SGPRs.
// The writer independently checks liveness and restores the saved SSA value.
bool ResolveLaneDescriptors(std::span<const U> code,const Program& program,
                            U users,ResourcePlan& result) {
    using Word=detail::RestoredWord;
    std::vector<Word> restores(program.instructions.size());
    std::array<Word,104> loaded{};
    std::array<Word,64> saved{};
    std::bitset<104> written;
    U spill=kNoCall,through=0;
    bool restored=false;
    const auto write=[&](U reg,U count=1) {
        for (U j=0;j<count && reg+j<104;++j) {
            written.set(reg+j);
            loaded[reg+j]={};
        }
    };
    for (U i=0;i<program.instructions.size();++i) {
        const auto& ins=program.instructions[i];
        const U x=ins.lo&255,d=(ins.lo>>16)&127,op=ins.opcode;
        const bool mandatory=i>=through;
        through=std::max(through,program.control[i].target);
        switch (ins.format) {
        case Format::Sop1: case Format::Sop2: case Format::Sopk: case Format::Sopc: {
            if (ins.format==Format::Sopk && op==7) break; // S_CMPK_LT_I32 writes only SCC.
            const bool pair=ins.format==Format::Sop1?
                (op==4 || op==6 || op==8 || op==10 || op==12 || (op>=36 && op<=43) || op==45):
                ins.format==Format::Sop2 && (op==11 || (op>=15 && op<=37 && (op&1)) || op==41 || op==42);
            if (ins.format!=Format::Sopc) write(d,pair?2:1);
            break;
        }
        case Format::Smrd: {
            const U root=((ins.lo>>9)&63)*2,dst=(ins.lo>>15)&127,count=1u<<(op&7);
            if (dst+count>104) return false;
            const bool immediate=(ins.lo&256) || x==255;
            const U offset=(ins.lo&256) ? x : ins.hi;
            const bool eligible=mandatory && op<=4 && immediate && offset<=0x40000000u-count &&
                                root+1<users && !written[root] && !written[root+1];
            write(dst,count);
            if (eligible) for (U j=0;j<count;++j) loaded[dst+j]={root,offset+j};
            break;
        }
        case Format::Mimg: {
            const auto image=DecodeImage(ins);
            if (!image || (image->opcode!=39 && image->opcode!=47) || image->r128 || image->tfe || image->lwe) return false;
            const U dst=kV+image->vdata;
            if (spill>=dst && spill<dst+4) saved.fill({});
            break;
        }
        case Format::Mubuf: {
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
                    spill=dst;
                    saved[lane]=loaded[src];
                } else {
                    if (src!=spill || saved[lane].root==kNoSgpr || dst>=104) return false;
                    write(dst);
                    restores[i]=saved[lane];
                    restored=true;
                }
            } else {
                if (v->form!=VectorForm::Normal) return false;
                write(v->mask_dst,2);
                if (dst==spill) saved.fill({});
            }
            break;
        }
        case Format::Sopp: case Format::Exp: break;
        default: return false;
        }
    }
    if (!restored) return false;
    auto plan=detail::AnalyzeLaneResources(code,program.instructions,users,restores);
    if (!plan) return false;
    result=std::move(plan);
    return true;
}

struct Block {
    U start{},end{};
    std::vector<U> predecessors;
    Registers regs{};
    std::bitset<512> uniform;
    std::bitset<128> mask;
    // A nested SAVEEXEC can save a lane that is active by the incoming
    // branch, not by a literal -1. Only a complete, unchanged pair can
    // recover that fact after the inner EXECZ join.
    std::bitset<64> saved_active;
    void WriteMask(U reg,bool value) {
        saved_active.reset(reg/2);
        mask.set(reg,value);
    }
    // One fixed-lane scratch VGPR. Its raw vector value is never readable.
    std::bitset<104> scalar_loads;
    std::array<Text,64> lanes{};
    U spill=kNoCall;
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
    std::vector<ImageUse> image_uses;
    vertex::OutputValues values;
    Program program;
    ResourcePlan resources;
    std::vector<Block> blocks;
    std::vector<U> owner;
    std::array<Text,kBufferSlots> lengths{},strides{};
    std::array<U,kBufferSlots> controls{};
    std::vector<std::pair<Text,VertexEntry::LayerLoad>> layer_words;
    std::optional<vertex::PixelGuards> pixel_guards;
    std::array<U,2> guarded_branch{kNoCall,kNoCall};
    struct OptionalValue { U reg{},bit{}; Text value; };
    std::vector<OptionalValue> partial;
    U selector_branch=kNoCall;
    U call=kNoCall;
    U pc{};

    EntryKind kind=EntryKind::Vertex;
    QuadGroups::Group group{};
    bool indexed_domain{};
    U ls_hs_config{IndexedQuad::config};
    std::optional<IndexedMesh> domain_mesh;
    std::vector<QuadTransfer> transfers;
    std::size_t next_transfer{};
    Text row_base;
    std::array<Text,6> factors{};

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

    // An in-program triangle table: byte address = GETPC + a literal,
    // lane offset = vertex ID << 4. No other instruction may observe the
    // address registers or carry; the descriptor gets rebased at draw time.
    void LowerProgramTable(std::span<U> code) {
        const bool rooted=state.user_sgprs==2;
        if ((!rooted && state.user_sgprs) || !state.fetch.words.empty() || code.size()<12) return;
        const U prefix=code[0]==0xbeeb03ffu ? 2 : 0; // optional compiler header
        const U p=prefix+1;
        // A separate root pointer uses s[0:1], moving the vertex V# to s[4:7].
        const U base=rooted ? 4 : 0;
        const U dst=base<<16, pair=dst|(base<<8);
        if (code.size()<p+10 || code[prefix]!=0x34000084u || // V_LSHLREV_B32 v0,4,v0
            code[p]!=(0xbe801f00u|dst) || code[p+1]!=(0x800000ffu|pair) ||
            code[p+3]!=(0x82010180u|pair) || code[p+4]!=(0xbe8203b0u|dst) ||
            code[p+5]!=(0xbe8303ffu|dst) || code[p+6]!=0x2000c004u ||
            code[p+7]!=0xebf31000u || code[p+8]!=(0x80000000u|(base<<14))) return;
        const auto offset=std::uint64_t(p+1)*4+code[p+2];
        if ((offset&3) || offset<code.size_bytes() || offset>UINT32_MAX-48) return;

        U at=p+9;
        if (rooted) {
            // A static root read into s2, wait, CMP_LG_U32 and forward
            // CBRANCH_SCC1. The compare kills the carry from the old ADDC.
            if (at+4>=code.size() || (code[at]&~255u)!=0xc0010100u ||
                code[at+1]!=0xbf8c007fu || code[at+2]!=0xbf070280u ||
                (code[at+3]&0xffff8000u)!=0xbf850000u) return;
            at+=4;
        }
        for (;at<code.size();) {
            const auto op=Decode(code,at);
            if (!op) return;
            const auto source=op->lo&511;
            const bool constant=op->format==Format::Vop1 && op->opcode==1 &&
                ((source>=128 && source<=208) || (source>=240 && source<=248));
            const bool barrier=op->format==Format::Sopp && op->opcode==12;
            const bool end=op->lo==0xbf810000u && at+1==code.size();
            // Optional root scales: S_LOAD_DWORDX2 s[0:1] via s[0:1],
            // convert s0/s1, multiply VGPRs. None observes s[4:7].
            const bool scale=rooted && ((op->lo&~255u)==0xc0400100u ||
                (op->format==Format::Vop1 && op->opcode==6 && source<2) ||
                (op->format==Format::Vop2 && op->opcode==8 && source>=256));
            if (!(constant || barrier || end || op->format==Format::Exp || scale)) return;
            at+=op->words;
        }
        code[p]=0xbe8003ffu|dst; // S_MOV_B32 s[base], byte displacement
        code[p+1]=U(offset);
        code[p+2]=0xbe8103ffu|dst;
        code[p+3]=0;
        // MTBUF supplies identity FLOAT4 itself, independent of the raw V#.
        code[p+7]=0xe0381000u; // BUFFER_LOAD_DWORDX4 OFFEN
        entry.program_relative=true;
    }

    // A general in-program constant table: S_GETPC_B64 s[n:n+1]; S_ADD_U32 sn,
    // literal, sn; S_ADDC_U32 sn+1, 0, sn+1; S_MOV_B32 of constants into sn+2
    // and sn+3; then only typed or raw buffer loads through s[n:n+3]. Rewrite
    // the address into a constant byte displacement (same instruction width)
    // and each typed load into the bit-identical raw load. The runtime rebases
    // the all-constant V# onto the live program address for every draw.
    void LowerProgramConstants(std::span<U> code) {
        if (entry.program_relative) return;
        std::vector<Instruction> ins;
        for (U at=0;at<code.size();) {
            const auto op=Decode(code,at);
            if (!op || !op->words) return;
            ins.push_back(*op);
            at+=op->words;
        }
        std::size_t getpc=ins.size();
        for (std::size_t k=0;k<ins.size();++k)
            if (ins[k].format==Format::Sop1 && ins[k].opcode==31) {
                if (getpc!=ins.size()) return; // one table only
                getpc=k;
            }
        if (getpc+2>=ins.size()) return;
        const U n=(ins[getpc].lo>>16)&127u;
        if (n%4 || n+4>state.sgprs || (ins[getpc].lo&0xffu) ||
            ins[getpc+1].words!=2 || ins[getpc+1].lo!=(0x800000ffu|(n<<16)|(n<<8)) ||
            ins[getpc+2].lo!=(0x82000080u|((n+1)<<16)|((n+1)<<8))) return;
        const auto offset=std::uint64_t(ins[getpc].pc+1)*4+ins[getpc+1].hi;
        if ((offset&3) || offset<code.size_bytes() || offset>UINT32_MAX-4096) return;
        // Conservative SGPR footprint of one instruction against [n, n+3].
        const auto hits=[&](U r,U count) { return r<n+4 && r+count>n; };
        const auto scalar=[&](U field) { return field<104; };
        std::optional<U> records, control;
        std::size_t constants_at=0;
        std::vector<std::size_t> loads;
        // A later S_LOAD that fully redefines s[n:n+3] (without reading it)
        // ends the table's live range, provided no branch before it lands
        // after it. Everything from there on sees identical registers.
        std::size_t kill=ins.size();
        for (std::size_t k=getpc+3;k<ins.size();++k) {
            const auto& i=ins[k];
            if (i.format!=Format::Smrd) continue;
            const U count=1u<<std::min<U>(i.opcode&7u,4u), d=(i.lo>>15)&127u;
            const U base=((i.lo>>9)&63u)*2;
            if (d<=n && d+count>=n+4 && !hits(base,2) &&
                ((i.lo&0x100u) || !scalar(i.lo&255u) || !hits(i.lo&255u,1))) { kill=k; break; }
        }
        // Code before S_GETPC cannot observe the table: GETPC/ADD/ADDC and the
        // two later S_MOVs define all of s[n:n+3]. Only require that no early
        // branch skips the definition (a later backedge fails flow analysis).
        {
            std::vector<U> index_of(code.size()+1,U(-1));
            for (std::size_t k=0;k<ins.size();++k) index_of[ins[k].pc]=U(k);
            for (std::size_t k=0;k<getpc;++k) {
                const auto& i=ins[k];
                if (i.format!=Format::Sopp || !((i.opcode>=2 && i.opcode<=10) && i.opcode!=3)) continue;
                const auto target=std::int64_t(i.pc)+1+std::int16_t(i.lo&0xffffu);
                if (target<0 || target>std::int64_t(code.size()) || index_of[target]==U(-1) ||
                    index_of[target]>getpc) return;
            }
        }
        if (kill<ins.size()) {
            std::vector<U> index_of(code.size()+1,U(-1));
            for (std::size_t k=0;k<ins.size();++k) index_of[ins[k].pc]=U(k);
            for (std::size_t k=0;k<ins.size();++k) {
                const auto& i=ins[k];
                if (i.format==Format::Sop1 && (i.opcode==32 || i.opcode==33)) return; // setpc/swappc
                if (i.format!=Format::Sopp || k>=kill || !((i.opcode>=2 && i.opcode<=10) && i.opcode!=3)) continue;
                const auto target=std::int64_t(i.pc)+1+std::int16_t(i.lo&0xffffu);
                if (target<0 || target>std::int64_t(code.size()) || index_of[target]==U(-1) ||
                    index_of[target]>kill) return;
            }
        }
        for (std::size_t k=0;k<kill;++k) {
            if (k>=getpc && k<getpc+3) continue;
            const auto& i=ins[k];
            const U lo=i.lo, hi=i.hi;
            if (k<getpc) {
                // Pre-table reads and writes of s[n:n+3] are dead at GETPC.
                // A buffer access through s[n:n+3] here is a different V#.
                if ((i.format==Format::Mubuf || i.format==Format::Mtbuf) && ((hi>>16)&31u)*4==n) return;
                continue;
            }
            bool touched=false;
            switch (i.format) {
            case Format::Sop1:
                if (i.opcode==3 && ((lo>>16)&127u)>=n+2 && ((lo>>16)&127u)<n+4) {
                    // S_MOV_B32 sn+2/sn+3 from an inline or literal constant, once each.
                    const U src=lo&255u, d=(lo>>16)&127u;
                    std::optional<U> value;
                    if (src==255 && i.words==2) value=hi;
                    else if (src>=128 && src<=192) value=src-128;
                    auto& slot=d==n+2 ? records : control;
                    if (!value || slot || k<getpc) return;
                    slot=value;
                    constants_at=std::max(constants_at,k);
                    continue;
                }
                touched=hits((lo>>16)&127u,2) || (scalar(lo&255u) && hits(lo&255u,2));
                break;
            case Format::Sop2:
                touched=hits((lo>>16)&127u,2) || (scalar(lo&255u) && hits(lo&255u,2)) ||
                        (scalar((lo>>8)&255u) && hits((lo>>8)&255u,2));
                break;
            case Format::Sopk: touched=hits((lo>>16)&127u,2); break;
            case Format::Sopc:
                touched=(scalar(lo&255u) && hits(lo&255u,2)) || (scalar((lo>>8)&255u) && hits((lo>>8)&255u,2));
                break;
            case Format::Sopp: break;
            case Format::Smrd: {
                const U count=1u<<std::min<U>(i.opcode&7u,4u);
                touched=hits((lo>>15)&127u,count) || hits(((lo>>9)&63u)*2,2) ||
                        (!(lo&0x100u) && scalar(lo&255u) && hits(lo&255u,1));
                break;
            }
            case Format::Vop1: case Format::Vop2: case Format::Vopc: {
                // V_READFIRSTLANE_B32 / V_READLANE_B32 write an SGPR in VDST.
                const bool sdst=(i.format==Format::Vop1 && i.opcode==2) ||
                                (i.format==Format::Vop2 && i.opcode==1);
                touched=(scalar(lo&511u) && hits(lo&511u,2)) || (sdst && hits((lo>>17)&255u,1));
                break;
            }
            case Format::Vop3: {
                const bool compare=i.opcode<256;
                const bool carry=(i.opcode>=293 && i.opcode<=298) || i.opcode==365 || i.opcode==366;
                const bool lane=i.opcode==257 || i.opcode==386;
                touched=((compare || lane) && hits(lo&255u,2)) || (carry && hits((lo>>8)&127u,2)) ||
                        (scalar(hi&511u) && hits(hi&511u,2)) ||
                        (scalar((hi>>9)&511u) && hits((hi>>9)&511u,2)) ||
                        (scalar((hi>>18)&511u) && hits((hi>>18)&511u,2));
                break;
            }
            case Format::Mubuf: case Format::Mtbuf:
                if (((hi>>16)&31u)*4==n) {
                    if (k<getpc || (scalar(hi>>24) && hits(hi>>24,1))) return;
                    loads.push_back(k);
                    continue;
                }
                touched=hits(((hi>>16)&31u)*4,4) || (scalar(hi>>24) && hits(hi>>24,1));
                break;
            case Format::Mimg:
                touched=hits(((hi>>16)&31u)*4,8) || hits(((hi>>21)&31u)*4,4);
                break;
            case Format::Ds: case Format::Exp: case Format::Vintrp: break;
            }
            if (touched) return;
        }
        if (!records || !control || loads.empty() || !*records || *records>4096 ||
            (*control&0xc0000000u) || ((*control>>19)&0xffu)) return;
        // Every load must come after both constants and be a raw or typed
        // FLOAT load whose read channels use identity selectors.
        for (const auto k:loads) {
            const auto& i=ins[k];
            if (k<=constants_at) return;
            if ((i.lo&0xc000u) || (i.hi&0x00e00000u)) return; // GLC/ADDR64, SLC/TFE
            if (i.format==Format::Mubuf) {
                if (i.opcode<12 || i.opcode>15 || (i.lo&0x00010000u)) return; // raw only, no LDS
                continue;
            }
            const U op=(i.lo>>16)&7u, dfmt=(i.lo>>19)&15u, lanes=op+1u;
            constexpr std::array<U,4> formats{4u,11u,13u,14u};
            constexpr std::array<U,4> raw{12u,13u,15u,14u};
            if (op>3 || dfmt!=formats[op] || ((i.lo>>23)&7u)!=7u) return;
            const U select=(1u<<(3*lanes))-1u;
            if ((*control&select)!=(0xfacu&select)) return;
            code[i.pc]=0xe0000000u|(raw[op]<<18)|(i.lo&0x3fffu);
        }
        const auto& g=ins[getpc];
        code[g.pc]=0xbe8003ffu|(n<<16);     // S_MOV_B32 sn, displacement
        code[g.pc+1]=U(offset);
        code[g.pc+2]=0xbe800380u|((n+1)<<16); // S_MOV_B32 sn+1, 0
        code[g.pc+3]=0xbf800000u;             // S_NOP
        entry.program_relative=true;
        entry.program_table_bytes=*records;
    }

    bool Prepare(std::span<const U> input) {
        if (input.empty() || input.size()>kMaxProgramWords || !state.vgprs ||
            state.vgprs>256 || state.vgpr_comp_count>3 || state.sgprs>104 || state.user_sgprs>16 ||
            state.user_sgprs>state.sgprs)
            return Fail(Failure::State,"invalid vertex program or register count");
        std::vector<U> code(input.begin(),input.end());
        LowerProgramTable(code);
        LowerProgramConstants(code);
        std::vector<U> float4_reads;
        // Lower exactly one verified ABI fetch call. Replacing the call by
        // an equal-width NOP keeps PC and branch offsets unchanged during
        // generic flow and descriptor analysis. The body emits the fetch.
        U index=0;
        for (pc=0;pc<code.size();++index) {
            const auto i=Decode(code,pc);
            if (!i) return Fail(Failure::Control,"invalid vertex instruction");
            if (i->format==Format::Mtbuf) {
                // Preserve the address register(s), SGPR group, destinations and PC.
                // The explicit float4 format is bit-preserving only for the
                // identity selectors, verified below and on every live draw.
                // TBUFFER_LOAD_FORMAT_{X,XY,XYZ,XYZW} with FLOAT and the matching
                // 32-bit-per-channel DATA_FORMAT (4, 11, 13, 14) is a raw dword load
                // of the same width. Any IDXEN/OFFEN mode, no immediate offset.
                const U op=(i->lo>>16)&7u, dfmt=(i->lo>>19)&15u, lanes=op+1u;
                constexpr std::array<U,4> formats{4u,11u,13u,14u};
                constexpr std::array<U,4> raw{12u,13u,15u,14u}; // BUFFER_LOAD_DWORD{,X2,X3,X4}
                const bool idxen=i->lo&0x2000u, offen=i->lo&0x1000u;
                if (i->words!=2 || op>3 || dfmt!=formats[op] || ((i->lo>>23)&7u)!=7u ||
                    (i->lo&0xc000u) || (i->lo&0xfffu) || (!idxen && !offen) ||
                    (i->hi&0xffe00000u)!=0x80000000u ||
                    (i->hi&255u)+(idxen && offen ? 1u : 0u)>=state.vgprs ||
                    ((i->hi>>8)&255u)+lanes>state.vgprs)
                    return Fail(Failure::Buffer,"unsupported explicit vertex format or address");
                code[pc]=0xe0000000u|(raw[op]<<18)|(i->lo&0x3000u);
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
        if (kind==EntryKind::Vertex) {
            program=AnalyzeFlow(code);
        } else {
            if (code.size()!=input.size() || !std::equal(code.begin(),code.end(),input.begin()) ||
                call!=kNoCall || state.user_sgprs!=(kind==EntryKind::Hull || (indexed_domain && ls_hs_config==IndexedQuad::config) ? 10 : 8) ||
                state.vgprs<4 || state.pixel_io || state.guarded_parameters)
                return Fail(Failure::State,"unverified quad stage input");
            Text error;
            const auto stage=indexed_domain ? QuadStage::IndexedDomain :
                kind==EntryKind::Hull ? QuadStage::Hull : QuadStage::Domain;
            if (indexed_domain) domain_mesh=IndexedMesh::ForDomain(ls_hs_config,input);
            auto checked=PlanQuadAccess(input,stage,group,error,ls_hs_config);
            if (!checked) return Fail(Failure::Control,std::move(error));
            program=std::move(checked->program);
            transfers=std::move(checked->words);
        }
        if (!program) {
            pc=program.error_pc;
            if (pc == 27 && code.size() > 35) {
                static std::atomic<unsigned> logged_pc27{0};
                if (logged_pc27.fetch_add(1, std::memory_order_relaxed) < 8) {
                    std::fprintf(stderr,
                        "[vs-pc27] size=%zu users=%u sgprs=%u fetch=%zu w[24..35]=%08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x\n",
                        code.size(), state.user_sgprs, state.sgprs, state.fetch.words.size(),
                        code[24], code[25], code[26], code[27], code[28], code[29],
                        code[30], code[31], code[32], code[33], code[34], code[35]);
                }
            }
            return Fail(Failure::Control,"unsupported control flow");
        }
        if (program.loops) return Fail(Failure::Control,"vertex backedge");
        entry.instruction_count=U(program.instructions.size());
        if (kind!=EntryKind::Hull) {
            auto output=vertex::PlanOutput(program.instructions,state.output);
            if (!output) return Fail(Failure::Exports,"unsupported vertex exports");
            entry.output=std::move(*output);
        }
        resources=detail::AnalyzeLaneResources(code,program.instructions,state.user_sgprs,{},
                                                kind==EntryKind::Hull);
        if (!resources && !(resources.error==ResourceError::Unresolved &&
                            ResolveLaneDescriptors(code,program,state.user_sgprs,resources))) {
            pc=resources.error_pc;
            return Fail(Failure::Resource,"invalid vertex descriptor provenance");
        }
        if (resources.resources.size()>=kBufferSlots ||
            (kind!=EntryKind::Vertex && resources.resources.size()>=kQuadRows))
            return Fail(Failure::Limits,"vertex buffer slot limit");
        std::bitset<kBufferSlots> explicit_buffers;
        std::array<U,kBufferSlots> explicit_bytes{};
        for (U i:float4_reads) {
            const auto id=resources.uses[i].resource;
            if (id>=resources.resources.size() || resources.resources[id].formatted)
                return Fail(Failure::Buffer,"mixed explicit and descriptor vertex formats");
            explicit_buffers.set(id);
            explicit_bytes[id]=std::max(explicit_bytes[id],resources.uses[i].width_bytes);
        }
        for (U i=0;i<resources.resources.size();++i)
            if (explicit_buffers[i]) resources.resources[i].formatted=true;
        // A depth comparison changes both the AIR texture type and coordinate
        // count. Resolve for the actual use rather than guessing from T# alone.
        std::bitset<kBufferSlots> depth_samples;
        for (U j=0;j<program.instructions.size();++j) {
            const auto& ins=program.instructions[j];
            if (ins.format==Format::Mimg && ins.opcode==47 && resources.uses[j].reachable) {
                const U binding=resources.uses[j].resource;
                if (binding>=resources.resources.size()) return Fail(Failure::Image,"invalid depth sample");
                depth_samples.set(binding);
            }
        }
        U images=0,samplers=0;
        for (const auto& r:resources.resources) {
            if (r.kind==ResourceKind::Image) {
                if (r.word_count!=8) return Fail(Failure::Image,"invalid vertex texture");
                const bool comparison=depth_samples[entry.bindings.size()];
                const auto view=state.image_view ? state.image_view(r,comparison) : std::nullopt;
                const bool inactive=view && view->IsInactive();
                const bool empty=state.allow_empty_image && !comparison && view &&
                    view->kind==ImageKind::D2 && view->inactive==InactiveImage::EmptyDescriptor &&
                    !view->null_depth_comparison && !view->known_zero_status;
                if (!view || (inactive && !empty) || view->sparse_depth_status ||
                    view->scalar!=(comparison?ImageScalar::Depth:ImageScalar::Float) ||
                    (view->kind!=ImageKind::D2 && (comparison || (view->kind!=ImageKind::D2Array &&
                     view->kind!=ImageKind::Cube && view->kind!=ImageKind::CubeArray))))
                    return Fail(Failure::Image,"invalid vertex texture shape");
                entry.bindings.push_back({r,images++,view,empty});
            } else if (r.kind==ResourceKind::Sampler) {
                if (samplers>=16) return Fail(Failure::Limits,"vertex sampler slot limit");
                entry.bindings.push_back({r,samplers++,std::nullopt});
            } else if (r.kind==ResourceKind::RootMemory || r.kind==ResourceKind::Buffer) {
                entry.bindings.push_back({r,U(entry.bindings.size()+1),std::nullopt});
            } else return Fail(Failure::Resource,"unsupported vertex resource");
        }
        entry.fetch_begin=U(entry.bindings.size());
        if (state.allow_empty_image) {
            std::bitset<kBufferSlots> inactive,live;
            for (U i=0;i<program.instructions.size();++i) {
                const auto& ins=program.instructions[i];
                const auto& use=resources.uses[i];
                if (ins.format!=Format::Mimg || !use.reachable || use.sampler==kNoResource) continue;
                if (use.resource>=entry.fetch_begin || use.sampler>=entry.fetch_begin ||
                    entry.bindings[use.sampler].resource.kind!=ResourceKind::Sampler)
                    return Fail(Failure::Image,"invalid vertex sampler");
                (entry.bindings[use.resource].metadata_only?inactive:live).set(use.sampler);
            }
            for (U j=0;j<entry.fetch_begin;++j)
                if (inactive[j] && !live[j]) entry.bindings[j].metadata_only=true;
        }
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
            if (explicit_buffers[i]) entry.buffer_controls.back().explicit_bytes=explicit_bytes[i];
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
        if (kind==EntryKind::Vertex) {
            regs[kV]="%vid";
            if (state.vgprs>3 && state.vgpr_comp_count==3) regs[kV+3]="%iid";
        } else {
            // %vid names a patch, not a vertex. The input buffer is dense
            // across groups; the original address arithmetic sees a local ID.
            const auto pid=b.Assign("urem i32 %vid, "+Num(group.capacity));
            const auto index=b.Assign("zext i32 %vid to i64");
            const auto& mesh=domain_mesh;
            const auto stride=mesh ? mesh->PatchBytes() :
                              indexed_domain ? IndexedQuad::patch_bytes : QuadGroups::patch_bytes;
            row_base=b.Assign("mul i64 "+index+", "+Num(stride/4));
            if (kind==EntryKind::Hull) {
                regs[kV+1]=pid;
            } else {
                const auto uv=b.Assign("bitcast <2 x float> %uv to <2 x i32>");
                regs[kV]=b.Assign("extractelement <2 x i32> "+uv+", i32 0");
                regs[kV+1]=b.Assign("extractelement <2 x i32> "+uv+", i32 1");
                regs[kV+2]=pid;
                if (indexed_domain) regs[kV+3]="%vid"; // absolute primitive ID
            }
        }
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
        block.saved_active=blocks[parents.front()].saved_active;
        for (auto p:parents) block.saved_active&=blocks[p].saved_active;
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
        // A uniform branch may select two different constant sources for
        // a scalar spill. Like registers, slots must exist on every edge.
        // Never leak a wave-wide scalar through an inactive-lane PHI.
        const auto& first=blocks[parents.front()];
        block.scalar_loads=first.scalar_loads;
        block.spill=first.spill;
        for (auto p:parents) {
            block.scalar_loads&=blocks[p].scalar_loads;
            if (blocks[p].spill!=block.spill) block.spill=kNoCall;
        }
        if (block.spill!=kNoCall) for (U j=0;j<block.lanes.size();++j) {
            const auto& value=first.lanes[j];
            if (value.empty()) continue;
            bool valid=true,join=false;
            for (auto p:parents) {
                const auto& v=blocks[p].lanes[j];
                if (v.empty()) { valid=false; break; }
                join|=v!=value;
            }
            if (!valid || (join && block.merge_inactive)) continue;
            if (!join) block.lanes[j]=value;
            else {
                Text args;
                for (auto p:parents) Add(args,"[ "+blocks[p].lanes[j]+", %"+Label(p)+" ]");
                block.lanes[j]=b.Assign("phi i32 "+args);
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
    void Overwrite(Block& block,U r) {
        ForgetPartial(r);
        if (r==block.spill) {
            block.spill=kNoCall;
            block.lanes.fill({});
        }
    }

    bool VectorWrite(Block& block,U r,const Text& value) {
        if (r<kV || r>=kV+state.vgprs || value.empty())
            return Fail(Failure::Register,"invalid vertex VGPR write");
        Overwrite(block,r);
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
        // Complementing a proven wave mask still produces a mask. Its
        // varying SCC cannot be consumed by a scalar branch.
        const bool invert=unary && op==8 && mx && dst!=kExec;
        const bool as_mask=save || invert || (copy && (mx || dst==kExec)) ||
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
        const bool proven=(save && block.active) || (copy && mx && block.saved_active[x/2]);
        const auto values=BuildScalar(b,ins,regs,std::bitset<512>().set());
        if (!values) return Fail(Failure::Scalar,"unsupported or undefined scalar input");
        bool exec=false;
        for (const auto& v:*values) {
            if ((v.dst<104 && v.dst>=state.sgprs) || v.dst>kScc || v.value.empty())
                return Fail(Failure::Register,"invalid scalar destination");
            if (v.dst<104) block.scalar_loads.reset(v.dst);
            if (v.dst<128) block.WriteMask(v.dst,as_mask);
            const bool common=save?(v.dst==dst || v.dst==dst+1?previous:previous && same):same;
            block.uniform.set(v.dst,common);
            regs[v.dst]=v.value;
            if (as_mask && v.dst==kScc && !common) regs[v.dst].clear();
            exec|=v.dst==kExec || v.dst==kExec+1;
        }
        if (proven) block.saved_active.set(dst/2);
        if (exec) block.active=block.saved_active[kExec/2] || regs[kExec]=="-1" || regs[kExec+1]=="-1";
        return true;
    }

    bool Lane(Block& block,const VectorOp& op) {
        const U selector=op.src[1];
        if (selector<128 || selector>=192 ||
            (!block.mandatory && (!block.active || !block.uniform[kExec])))
            return Fail(Failure::Lane,"divergent or dynamic vertex spill");
        const U source=op.src[0],dest=op.dst;
        auto& slot=block.lanes[selector-128];
        auto& regs=block.regs;
        if (op.form==VectorForm::WriteLane) {
            if (source>=state.sgprs || !block.scalar_loads[source] || !block.uniform[source] ||
                regs[source].empty() || dest<kV || dest>=kV+state.vgprs ||
                (block.spill!=kNoCall && block.spill!=dest))
                return Fail(Failure::Lane,"unsupported vertex spill source");
            ForgetPartial(dest);
            block.spill=dest;
            slot=regs[source];
            // An ordinary vector reader cannot see a value for this register
            // until it has been overwritten by a full vector instruction.
            regs[dest].clear();
        } else {
            if (source!=block.spill || dest>=state.sgprs || slot.empty())
                return Fail(Failure::Lane,"uninitialized vertex spill lane");
            regs[dest]=slot;
            block.WriteMask(dest,false);
            block.uniform.set(dest);
            block.scalar_loads.reset(dest);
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
            block.scalar_loads.reset(v->mask_dst);
            block.scalar_loads.reset(v->mask_dst+1);
        }
        Text flag=result->mask;
        if (!block.active) {
            const auto gate=Mask(regs,kExec);
            if (gate.empty()) return Fail(Failure::Register,"undefined comparison EXEC");
            if (v->dst==0xffff) flag=b.Assign("and i1 "+flag+", "+gate);
            else {
                // A masked integer add may be used solely for addressing.
                // Keep its data result, but never invent the wave carry.
                // Both words remain unavailable until a subsequent write.
                for (U j=v->mask_dst;j<=v->mask_dst+1u;++j) {
                    regs[j].clear();
                    block.WriteMask(j,false);
                    block.uniform.reset(j);
                }
                return true;
            }
        }
        const auto bits=b.Assign("sext i1 "+flag+" to i32");
        regs[v->mask_dst]=regs[v->mask_dst+1]=bits;
        block.WriteMask(v->mask_dst,true);
        block.WriteMask(v->mask_dst+1,true);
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
            const auto& source=binding.resource;
            if (entry.output.layer && block.mandatory && !use.dynamic &&
                (((ins.opcode==0 || ins.opcode==2) && source.kind==ResourceKind::RootMemory) ||
                 (ins.opcode==8 && source.kind==ResourceKind::Buffer && !source.dynamic && !source.formatted)))
                layer_words.emplace_back(value,VertexEntry::LayerLoad{use.resource,use.offset_bytes+4*j});
            block.scalar_loads.set(dst+j,!use.dynamic);
            block.WriteMask(dst+j,false);
            block.uniform.set(dst+j);
            regs[dst+j]=use.dynamic?b.Assign("select i1 "+ok+", i32 "+value+", i32 0"):value;
        }
        return true;
    }

    bool SampleLevelZero(Block& block,const Instruction& ins,const ResourceUse& use) {
        const auto image=DecodeImage(ins);
        if (!image || (image->opcode!=39 && image->opcode!=47) || (ins.lo&0x02002000u) || !image->needs_sampler ||
            (image->comparison && image->dmask!=1) ||
            image->r128 || image->unorm || image->tfe || image->lwe || image->auxiliary_bit ||
            image->vdata+U(std::popcount(image->dmask))>state.vgprs ||
            use.resource>=entry.fetch_begin || use.sampler>=entry.fetch_begin)
            return Fail(Failure::Image,"unsupported vertex sample");
        const auto& tex=entry.bindings[use.resource];
        const auto& smp=entry.bindings[use.sampler];
        const bool plain=tex.image && tex.image->kind==ImageKind::D2;
        if (!tex.image || smp.resource.kind!=ResourceKind::Sampler ||
            image->comparison!=(tex.image->scalar==ImageScalar::Depth) ||
            (!(plain && state.allow_plain_array_address) && image->da!=(tex.image->kind==ImageKind::D2Array)))
            return Fail(Failure::Image,"invalid vertex sample binding");
        if (tex.metadata_only) {
            const auto count=InactiveResultCount(*image,*tex.image);
            if (!count || count!=U(std::popcount(image->dmask)))
                return Fail(Failure::Image,"unproven empty vertex image");
            image_uses.push_back({use.resource,use.sampler,*image});
            for (U j=0;j<count;++j)
                if (!VectorWrite(block,kV+image->vdata+j,"0")) return false;
            return true;
        }
        if (smp.metadata_only) return Fail(Failure::Image,"live vertex sampler missing");
        const ImageBinding names{"%tex"+Num(tex.slot),"%samp"+Num(smp.slot),tex.image->kind,tex.image->scalar};
        // The plain 2D descriptor ignores a supplied layer, but DA still
        // occupies its original position in the guest address registers.
        const U dimensions=plain ? 2u+unsigned(image->comparison)+unsigned(image->da) : 3u;
        if (image->vaddr+dimensions>state.vgprs)
            return Fail(Failure::Image,"invalid vertex sample coordinate range");
        const auto args=std::span<const Text>(block.regs).subspan(kV+image->vaddr,dimensions);
        const auto values=BuildImage(b,*image,names,args);
        if (!values) return Fail(Failure::Image,"invalid vertex sample coordinates");
        image_uses.push_back({use.resource,use.sampler,*image});
        for (U j=0;j<U(std::popcount(image->dmask));++j)
            if (!VectorWrite(block,kV+image->vdata+j,(*values)[j])) return false;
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
                Overwrite(block,first+i);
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

    bool PatchMemory(Block& block,U i) {
        if (next_transfer>=transfers.size() || transfers[next_transfer].instruction!=i)
            return Fail(Failure::Buffer,"unproved quad transfer");
        while (next_transfer<transfers.size() && transfers[next_transfer].instruction==i) {
            const auto& w=transfers[next_transfer++];
            if (w.vgpr>=state.vgprs) return Fail(Failure::Register,"quad transfer outside VGPR range");
            const auto reg=kV+w.vgpr;
            if (w.op==QuadOp::RowLoad) {
                const auto index=b.Assign("add i64 "+row_base+", "+Num(w.byte_offset/4));
                const auto p=b.Assign("getelementptr inbounds i32, i32 addrspace(1)* %rows, i64 "+index);
                const auto value=b.Assign("load i32, i32 addrspace(1)* "+p+", align 4");
                if (!VectorWrite(block,reg,value)) return false;
            } else if (w.op==QuadOp::FactorWrite) {
                if (kind!=EntryKind::Hull || !block.active || !block.mandatory || block.regs[reg].empty())
                    return Fail(Failure::Register,"undefined or conditional patch factor");
                factors[w.byte_offset/4]=block.regs[reg];
            }
            // FactorMirror was proved to contain the same six SSA words.
            // No DS read can address that region in a passthrough patch.
        }
        return true;
    }

    bool FinishHull() {
        const auto id=b.Assign("zext i32 %vid to i64");
        const auto base=b.Assign("mul i64 "+id+", 6");
        for (U j=0;j<factors.size();++j) {
            if (factors[j].empty()) return Fail(Failure::Exports,"missing patch factor");
            const auto f=b.Assign("bitcast i32 "+factors[j]+" to float");
            const auto h=b.Assign("fptrunc float "+f+" to half");
            const auto index=b.Assign("add i64 "+base+", "+Num(j));
            const auto p=b.Assign("getelementptr inbounds half, half addrspace(1)* %factors, i64 "+index);
            b.Emit("store half "+h+", half addrspace(1)* "+p+", align 2");
        }
        b.Emit("ret void");
        return true;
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
            if (entry.fetch->adjust) {
                block.WriteMask(kVcc,true);
                block.WriteMask(kVcc+1,true);
            }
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
        case Format::Ds: return PatchMemory(block,i);
        case Format::Mubuf:
            if (kind==EntryKind::Hull) return PatchMemory(block,i);
            return ReadBuffer(block,ins,resources.uses[i]);
        case Format::Mimg: return SampleLevelZero(block,ins,resources.uses[i]);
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
            if (next_transfer!=transfers.size()) return Fail(Failure::Buffer,"incomplete quad memory plan");
            if (kind==EntryKind::Hull) return FinishHull();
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
        if (!image_uses.empty()) {
            auto samples=std::make_shared<FragmentInfo>();
            samples->bindings=entry.bindings;
            samples->images=std::move(image_uses);
            entry.samples=std::move(samples);
        }
        entry.name=kind==EntryKind::Hull ? kQuadHullEntry : kVertexEntry;
        entry.quad_domain=kind==EntryKind::Domain;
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

VertexModule BuildQuadLocal(std::span<const U> code,U r1,U r2,const vertex::VertexFetchState& input) {
    VertexModule result;
    auto& entry=result.entry;
    try {
        Text error;
        auto local=PlanLocalRow(code,r1,r2,input,error);
        if (!local || local->stride!=QuadGroups::row_bytes || local->fetch.bindings.size()>=kQuadRows) {
            entry.failure=Failure::Interface;
            entry.reason=error.empty() ? "unsupported quad vertex row" : std::move(error);
            return result;
        }
        Builder b;
        b.Label("entry");
        const auto values=EmitLocalRow(b,*local,"%vid",error);
        if (values.size()!=QuadGroups::row_bytes/4) {
            entry.failure=Failure::Register;
            entry.reason=std::move(error);
            return result;
        }
        const auto id=b.Assign("zext i32 %vid to i64");
        const auto base=b.Assign("mul i64 "+id+", "+Num(values.size()));
        for (U j=0;j<values.size();++j) {
            const auto off=b.Assign("add i64 "+base+", "+Num(j));
            const auto p=b.Assign("getelementptr inbounds i32, i32 addrspace(1)* %rows, i64 "+off);
            b.Emit("store i32 "+values[j]+", i32 addrspace(1)* "+p+", align 4");
        }
        b.Emit("ret void");
        entry.fetch=std::move(local->fetch);
        entry.bindings=entry.fetch->bindings;
        entry.uses_parameters=true;
        entry.name=kQuadLocalEntry;
        // The fixed LS prologue contains a validated indirect fetch call,
        // which intentionally isn't a normal intraprocedural control-flow edge.
        // Four prologue operations, two-word DS stores, one S_ENDPGM.
        entry.instruction_count=U(5+(code.size()-6)/2);
        result.ir=ModuleText(b,entry,EntryKind::Local);
    } catch (...) {
        result={};
        result.entry.failure=Failure::Unsupported;
    }
    return result;
}

static VertexModule BuildPatch(std::span<const U> code,const VertexState& state,QuadStage stage,
                               std::optional<QuadGroups::Group> group,U config=IndexedQuad::config) {
    VertexModule result;
    try {
        Writer writer(state);
        writer.indexed_domain=stage==QuadStage::IndexedDomain;
        writer.ls_hs_config=config;
        if (!group || (!writer.indexed_domain && stage!=QuadStage::Hull && stage!=QuadStage::Domain)) {
            result.entry.failure=Failure::State;
            return result;
        }
        writer.kind=stage==QuadStage::Hull ? EntryKind::Hull : EntryKind::Domain;
        writer.group=*group;
        if (!writer.Prepare(code) || !writer.Graph() || !writer.Write()) {
            result.entry.failure=writer.entry.failure;
            result.entry.error_pc=writer.entry.error_pc;
            result.entry.reason=std::move(writer.entry.reason);
            return result;
        }
        result.ir=ModuleText(writer.b,writer.entry,writer.kind);
        result.entry=std::move(writer.entry);
    } catch (...) {
        result={};
        result.entry.failure=Failure::Unsupported;
    }
    return result;
}

VertexModule BuildQuadStage(std::span<const U> code,const VertexState& state,QuadStage stage,
                            const QuadGroups& groups) {
    return BuildPatch(code,state,stage,stage==QuadStage::IndexedDomain ? std::nullopt : groups.At(0));
}

VertexModule BuildIndexedDomain(std::span<const U> code,const VertexState& state,U config) {
    const auto mesh=IndexedMesh::ForDomain(config,code);
    const U capacity=mesh ? mesh->capacity : IndexedQuad::capacity;
    return BuildPatch(code,state,QuadStage::IndexedDomain,QuadGroups::Group{0,capacity,capacity},config);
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
        const auto kind=entry.quad_domain ? EntryKind::Domain : EntryKind::Vertex;
        const auto signature=Signature(original,entry,kind);
        original.Finish();
        if (vs.substr(layout.metadata)!=original.data) return {};

        // The generator numbers fragment metadata consecutively from zero.
        // A reserved, checked range lets the new stage keep its own metadata
        // graph. Globally named module flags appear once on the fragment.
        Metadata stage;
        stage.counter=first;
        if (Signature(stage,entry,kind)!=signature) return {};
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
