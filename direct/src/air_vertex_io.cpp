#include <armgt/direct/air_vertex_io.hpp>
#include <armgt/direct/triangle_link.hpp>

#include <algorithm>
#include <utility>

namespace armgt::direct::air::vertex {
namespace {
using U=std::uint32_t;
using Text=std::string;
constexpr U kLayer=1u<<18, kMisc=1u<<21, kSideBus=1u<<24;
constexpr U kDxDepth=1u<<19;
constexpr U kPosition=12,kLayerExport=13;
constexpr U kAbsoluteW=1u<<10;
constexpr U kPredivXY=1u<<8,kPredivZ=1u<<9;
constexpr const char* Type(U target) {return target==kLayerExport?"i32":"<4 x float>";}

bool Supported(const OutputState& state) {
    // CIK PA_CL_VS_OUT_CNTL, PA_CL_CLIP_CNTL and PA_CL_VTE_CNTL.
    // A paired Z override on a layered shader uses Metal's raster depth
    // clamp. A single disabled plane has no equivalent clip mode.
    if((state.vs_output_control&~(kLayer|kMisc|kSideBus)) ||
       ((state.clipper_control&~kDxDepth) &&
        (state.clipper_control!=kDepthClampControl || !(state.vs_output_control&kLayer))) ||
       (state.viewport_control&~(kAbsoluteW|kPredivXY|kPredivZ|63u)))return false;
    return !state.vs_output_control ||
           (state.vs_output_control&(kLayer|kMisc))==(kLayer|kMisc);
}

void AddField(OutputPlan& plan,std::size_t instruction,U target,U mask) {
    if(!plan.fields.empty())plan.result_type+=", ";
    plan.fields.push_back({instruction,std::uint8_t(target),std::uint8_t(mask)});
    plan.result_type+=Type(target);
    if(target==kPosition) {
        plan.output_metas.emplace_back("!\"air.position\", !\"air.invariant\", "
            "!\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"");
    } else if(target==kLayerExport) {
        plan.output_metas.emplace_back("!\"air.render_target_array_index\", "
            "!\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"layer\"");
    } else {
        const auto index=std::to_string(target-32);
        plan.output_metas.push_back("!\"air.vertex_output\", !\"user(locn"+index+")\", "
            "!\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"p"+index+"\"");
    }
}

// Metal expects homogeneous clip coordinates and divides by W. Reconstruct
// the guest homogeneous form first, then perform the sign/depth conversion.
// MTLViewport applies the actual scale and offsets exactly once.
void Position(Builder& b,const OutputState& state,std::array<Text,4>& p) {
    const auto ctl=state.viewport_control;
    if(!(ctl&kAbsoluteW))p[3]=b.Assign("fdiv float 1.000000e+00, "+p[3]);
    for(U c=0;c<3;++c) {
        if(ctl&(c<2?kPredivXY:kPredivZ))
            p[c]=b.Assign("fmul float "+p[c]+", "+p[3]);
    }
    if(state.flip_y)p[1]=b.Assign("fneg float "+p[1]);
    if(!(state.clipper_control&kDxDepth)) {
        const auto sum=b.Assign("fadd float "+p[2]+", "+p[3]);
        p[2]=b.Assign("fmul float "+sum+", 5.000000e-01");
    }
}
} // namespace

std::optional<OutputPlan> PlanOutput(std::span<const Instruction> code,const OutputState& state) {
    if(!Supported(state) || code.empty() || code.size()>65536)return {};
    OutputPlan plan{};
    plan.state=state;
    plan.layer=(state.vs_output_control&kLayer)!=0;
    std::array<std::size_t,64> index{};
    bool done=false;
    for(std::size_t k=0;k<code.size();++k) {
        const auto& i=code[k];
        if(i.format!=Format::Exp)continue;
        const U target=(i.lo>>4)&63, mask=i.lo&15;
        if(i.opcode || i.words!=2 || (i.lo>>26)!=62 || (i.lo&0x03fff400u) ||
           !mask || index[target])return {};
        index[target]=k+1;
        if(target>=32) {
            if(i.lo&2048)return {};
            plan.varying_masks[target-32]=std::uint8_t(mask);
        } else {
            if(done || !((target==kPosition && mask==15) ||
                         (target==kLayerExport && mask==4 && plan.layer)))return {};
            done=(i.lo&2048)!=0;
        }
    }
    if(!index[kPosition] || !done || bool(index[kLayerExport])!=plan.layer)return {};
    plan.result_type="<{ ";
    AddField(plan,index[kPosition]-1,kPosition,15);
    if(plan.layer)AddField(plan,index[kLayerExport]-1,kLayerExport,4);
    for(U p=0;p<32;++p)
        if(index[32+p])AddField(plan,index[32+p]-1,32+p,plan.varying_masks[p]);
    if(state.replay_endpoints && !state.first_vertex_param)return {};
    if(state.first_vertex_param) {
        const U p=*state.first_vertex_param;
        if(p>=32 || !index[32+p] || index[32+triangle::FirstVertexSlot])return {};
        if(state.replay_endpoints && plan.varying_masks[p]!=15)return {};
        AddField(plan,index[32+p]-1,32+triangle::FirstVertexSlot,plan.varying_masks[p]);
    }
    plan.result_type+=" }>";
    return plan;
}

bool EmitOutput(Builder& b,const OutputPlan& plan,std::size_t instruction,
                const std::array<Text,4>& words,OutputValues& output) {
    const auto& fields=plan.fields;
    if(fields.size()>output.values.size())return false;
    const auto field=std::find_if(fields.begin(),fields.end(),
        [instruction](const auto& f){return f.instruction==instruction;});
    if(field==fields.end() || !field->mask || field->mask>15)return false;
    auto& dst=output.values[std::size_t(field-fields.begin())];
    if(!dst.empty())return false;
    for(U c=0;c<4;++c)
        if((field->mask&(1u<<c)) && words[c].empty())return false;
    if(field->target==kLayerExport) {
        if(!plan.layer || field->mask!=4)return false;
        // POS1.Z is a packed integer, not a numeric float conversion.
        dst=b.Assign("and i32 "+words[2]+", 2047");
        return true;
    }
    if(field->target!=kPosition && (field->target<32 || field->target>=64))return false;
    std::array<Text,4> p{};
    for(U c=0;c<4;++c)
        if(field->mask&(1u<<c))p[c]=b.Assign("bitcast i32 "+words[c]+" to float");
    if(field->target==kPosition) {
        if(field->mask!=15)return false;
        Position(b,plan.state,p);
    }
    Text vec="zeroinitializer";
    for(U c=0;c<4;++c)
        if(!p[c].empty())vec=b.Assign("insertelement <4 x float> "+vec+", float "+p[c]+
                                      ", i64 "+std::to_string(c));
    // Reuse the exact same SSA value as the ordinary PARAM, including
    // disabled lanes. No second read or arithmetic at the end of the VS.
    if(plan.state.first_vertex_param && field->target==32+*plan.state.first_vertex_param) {
        const auto& copy=fields.back();
        if(copy.target!=32+triangle::FirstVertexSlot || copy.instruction!=instruction ||
           copy.mask!=field->mask || !output.values[fields.size()-1].empty())return false;
        output.values[fields.size()-1]=vec;
    }
    dst=std::move(vec);
    return true;
}

std::optional<Text> FinishOutput(Builder& b,const OutputPlan& plan,const OutputValues& output) {
    const auto n=plan.fields.size();
    if(!n || n>output.values.size() || plan.output_metas.size()!=n || plan.result_type.empty())return {};
    for(std::size_t i=0;i<n;++i)if(output.values[i].empty())return {};
    Text value="undef";
    for(std::size_t i=0;i<n;++i)
        value=b.Assign("insertvalue "+plan.result_type+" "+value+", "+Type(plan.fields[i].target)+
                       " "+output.values[i]+", "+std::to_string(i));
    return value;
}
} // namespace armgt::direct::air::vertex
