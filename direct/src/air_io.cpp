// armGT Direct fragment input lowering. Types and metadata follow the
// installed metal3.1 toolchain's output for the authored interface fixture.
#include <armgt/direct/air_io.hpp>
#include <armgt/direct/vector.hpp>
#include <armgt/direct/triangle_fetch.hpp>

#include <algorithm>
#include <bit>
#include <string_view>

namespace armgt::direct::air {
namespace {
using U = std::uint32_t;
using S = std::string;
using Code = std::span<const Instruction>;
enum class Mode : std::uint8_t { None, Flat, Center, Linear, Plane, Sample };

// Keep both index formats and vertexStart in one pipeline. Only the live
// branch can form a pointer to a 16- or 32-bit element. Prepare validates
// the source byte extent, immutable index range, base vertex and stride.
constexpr std::string_view kTriangleWord=R"AIR(define internal i32 @armgt_triangle_word(i32 %pid, i32 %corner, i8 addrspace(1)* nocapture readonly %ib, i32 addrspace(1)* nocapture readonly %vb, %struct.DirectTriangle addrspace(2)* nocapture readonly %cfg) alwaysinline argmemonly nounwind readonly willreturn {
entry:
  %nptr = getelementptr inbounds %struct.DirectTriangle, %struct.DirectTriangle addrspace(2)* %cfg, i32 0, i32 3
  %n = load i32, i32 addrspace(2)* %nptr, align 4
  %triangles = udiv i32 %n, 3
  %valid = icmp ult i32 %pid, %triangles
  br i1 %valid, label %start, label %zero
start:
  %fptr = getelementptr inbounds %struct.DirectTriangle, %struct.DirectTriangle addrspace(2)* %cfg, i32 0, i32 2
  %first = load i32, i32 addrspace(2)* %fptr, align 4
  %wptr = getelementptr inbounds %struct.DirectTriangle, %struct.DirectTriangle addrspace(2)* %cfg, i32 0, i32 4
  %width = load i32, i32 addrspace(2)* %wptr, align 4
  %tri = mul i32 %pid, 3
  %ordinal = add i32 %tri, %corner
  %element = add i32 %first, %ordinal
  %linear = icmp eq i32 %width, 0
  br i1 %linear, label %check, label %indexed
indexed:
  %idx = zext i32 %element to i64
  %small = icmp eq i32 %width, 2
  br i1 %small, label %narrow, label %other
narrow:
  %ib16 = bitcast i8 addrspace(1)* %ib to i16 addrspace(1)*
  %i16ptr = getelementptr i16, i16 addrspace(1)* %ib16, i64 %idx
  %i16 = load i16, i16 addrspace(1)* %i16ptr, align 2
  %smallword = zext i16 %i16 to i32
  br label %adjust
other:
  %large = icmp eq i32 %width, 4
  br i1 %large, label %wide, label %zero
wide:
  %ib32 = bitcast i8 addrspace(1)* %ib to i32 addrspace(1)*
  %i32ptr = getelementptr i32, i32 addrspace(1)* %ib32, i64 %idx
  %largeword = load i32, i32 addrspace(1)* %i32ptr, align 4
  br label %adjust
adjust:
  %raw = phi i32 [ %smallword, %narrow ], [ %largeword, %wide ]
  %bptr = getelementptr inbounds %struct.DirectTriangle, %struct.DirectTriangle addrspace(2)* %cfg, i32 0, i32 5
  %base = load i32, i32 addrspace(2)* %bptr, align 4
  %vertex = add i32 %raw, %base
  %neg = icmp slt i32 %base, 0
  %under = icmp ugt i32 %vertex, %raw
  %over = icmp ult i32 %vertex, %raw
  %wrap = select i1 %neg, i1 %under, i1 %over
  br i1 %wrap, label %zero, label %check
check:
  %v = phi i32 [ %element, %start ], [ %vertex, %adjust ]
  %cptr = getelementptr inbounds %struct.DirectTriangle, %struct.DirectTriangle addrspace(2)* %cfg, i32 0, i32 1
  %count = load i32, i32 addrspace(2)* %cptr, align 4
  %inrange = icmp ult i32 %v, %count
  br i1 %inrange, label %load, label %zero
load:
  %sptr = getelementptr inbounds %struct.DirectTriangle, %struct.DirectTriangle addrspace(2)* %cfg, i32 0, i32 0
  %stride = load i32, i32 addrspace(2)* %sptr, align 4
  %at = mul i32 %v, %stride
  %off = zext i32 %at to i64
  %ptr = getelementptr i32, i32 addrspace(1)* %vb, i64 %off
  %word = load i32, i32 addrspace(1)* %ptr, align 4
  ret i32 %word
zero:
  ret i32 0
})AIR";


struct Vin {
    U op, src, channel, attr, dst;
    explicit Vin(const Instruction& i) : op(i.opcode), src(i.lo&255),
        channel((i.lo>>8)&3), attr((i.lo>>10)&63), dst((i.lo>>18)&255) {}
};
struct Link {
    U slot{}, fill{};
    bool constant{}, flat{}, raw{};
    U round{};
    std::array<U,4> lane{3,3,3,3};
};
struct Shape {
    std::array<Link,32> links{};
    std::array<Mode,32> slots{};
    std::array<U,256> bary_component{}; // 1 or 2 for initial barycentric registers.
    Mode bary{};
    bool pos{}, front{}, coverage{}, plane{};
    std::vector<U> prior;
};

S Num(U n) {return std::to_string(n);}
S Quote(const S& text) {return "!\"" + text + "\"";}
S P(U slot) {return "p" + Num(slot);}
S ModeMetadata(Mode m) {
    if(m==Mode::Sample)return "!\"air.sample\", !\"air.perspective\"";
    if(m==Mode::Flat)return "!\"air.flat\"";
    return m==Mode::Center ? "!\"air.center\", !\"air.perspective\"" :
                             "!\"air.center\", !\"air.no_perspective\"";
}
void Arg(IoValues& out,const S& type,const S& name,const S& meta,const S& spelling) {
    out.arguments.push_back({type,"%" + name,meta + ", !\"air.arg_type_name\", " +
        Quote(spelling) + ", !\"air.arg_name\", " + Quote(name)});
}
void Arguments(IoValues& out,const Shape& shape) {
    for(U i=0;i<32;++i) {
        const auto mode=shape.slots[i];
        if(mode==Mode::None)continue;
        Arg(out,"<4 x float>",P(i),"!\"air.fragment_input\", !\"user(locn"+Num(i)+")\", "+
             ModeMetadata(mode),"float4");
    }
    if(shape.bary!=Mode::None || shape.plane)
        Arg(out,"<3 x float>","bc","!\"air.barycentric_coord\", "+
            ModeMetadata(shape.plane ? Mode::Linear : shape.bary),"float3");
    if(shape.pos)Arg(out,"<4 x float>","direct_pos","!\"air.position\", "+
                     ModeMetadata(Mode::Linear),"float4");
    if(shape.front)Arg(out,"i1","direct_front","!\"air.front_facing\"","bool");
    if(shape.coverage)Arg(out,"i32","direct_coverage","!\"air.sample_mask_in\"","uint");
}

// A manually interpolated P2 may use a data-dependent partial sum. Hoist
// only if its P1 reaches it without a write, join or lane-mask transition
// and each coordinate is the original hardware input.
bool ProvePlaneReads(Code code,const IoPlan& plan,Shape& shape) {
    U end=0;
    for(U k=0;k<code.size();++k)
        if(code[k].format==Format::Vintrp && !plan.steps[k].reads.empty())end=k+1;
    if(!end)return true;
    if(code.back().pc>=65536)return false;
    std::vector<bool> entry(code.back().pc+1);
    for(const auto& i:code) {
        if(i.pc>=entry.size())return false;
        if(i.format!=Format::Sopp || i.opcode<2 || i.opcode>9)continue;
        const auto target=static_cast<std::int32_t>(i.pc)+1+
            std::bit_cast<std::int16_t>(static_cast<std::uint16_t>(i.lo));
        if(target<0 || static_cast<U>(target)>=entry.size())return false;
        entry[static_cast<U>(target)]=true;
    }
    std::array<bool,256> changed{};
    std::array<U,256> partial{};
    shape.prior.resize(code.size());
    auto write=[&](U d,U n=1u){
        if(d>=256 || n>256-d)return false;
        for(U j=0;j<n;++j){changed[d+j]=true;partial[d+j]=0;}
        return true;
    };
    for(U k=0;k<end;++k) {
        const auto& ins=code[k];
        if(entry[ins.pc])partial.fill(0);
        switch(ins.format) {
        case Format::Vintrp: {
            const Vin v(ins);
            const auto& reads=plan.steps[k].reads;
            if(reads.empty()) {write(v.dst);break;}
            if(v.op>1 || reads.size()!=v.op+1 || reads[0]!=v.src ||
               changed[v.src] || shape.bary_component[v.src]==0)return false;
            if(v.op==1) {
                if(!partial[v.dst] || reads[1]!=v.dst)return false;
                const U prev=partial[v.dst]-1;
                const Vin p(code[prev]);
                if(p.op!=0 || p.attr!=v.attr || p.channel!=v.channel || p.dst!=v.dst)return false;
                shape.prior[k]=prev;
            }
            write(v.dst);
            if(!v.op)partial[v.dst]=k+1;
            break;
        }
        case Format::Sopp:
            if(ins.opcode!=0 && ins.opcode!=12)partial.fill(0);
            break;
        case Format::Sop1:
        case Format::Sop2:
        case Format::Sopk:
            if(((ins.lo>>16)&127)>=125 || (ins.format==Format::Sop1 && ins.opcode>=32))
                partial.fill(0);
            break;
        case Format::Smrd: case Format::Sopc: case Format::Exp: break;
        case Format::Vop1: case Format::Vop2: case Format::Vop3: case Format::Vopc: {
            const auto op=DecodeVector(ins);
            if(!op)return false;
            if(op->writes_exec)partial.fill(0);
            if(op->dst!=IoNoRegister && op->dst>=256 && !write(op->dst-256))return false;
            break;
        }
        case Format::Mimg: {
            const U d=(ins.hi>>8)&255;
            U n=std::popcount((ins.lo>>8)&15u)+((ins.lo>>16)&1);
            if(ins.opcode>=64 && ins.opcode<96)n=5;
            if(!n || !write(d,n))return false;
            break;
        }
        case Format::Mubuf: case Format::Mtbuf: {
            constexpr U width[]={1,2,4,3};
            const U op=ins.opcode;
            if(op>=16 || (op>=4 && op<8) || (op>=4 && ins.format==Format::Mtbuf))return false;
            const U n=op<4?op+1:op>=12?width[op-12]:1;
            if(!write((ins.hi>>8)&255,n+((ins.hi>>23)&1)))return false;
            break;
        }
        case Format::Ds:
            if(ins.opcode==54 || IsQuadBroadcast(ins))write(ins.hi>>24);
            else if(ins.opcode!=13)return false;
            break;
        }
    }
    return true;
}

// The integer guard is optional in earlier armGT Direct headers. The call
// site must supply the mask proven for this exact VS and PS combination.
template<class State>
U IntegerMask(const State& state,U param) {
    if constexpr(requires { state.experimental_integer_rounding; state.varyings[param].integer_mask; }) {
        if(state.experimental_integer_rounding)return state.varyings[param].integer_mask;
    }
    return 0;
}


bool Validate(const IoState& state,Code code,const IoPlan& plan,Shape& shape) {
    if(!plan || plan.steps.size()!=code.size() || code.empty() || code.size()>65536 ||
       !state.SupportedSampleRate() || state.input_ena!=state.input_addr || (state.input_addr&~0x7f77u) ||
       state.num_interp>32 || (state.baryc&~0x1131111u) || ((state.baryc>>16)&3)==3)return false;
    if(state.render_target_array_index &&
       (!(state.input_addr&(1u<<13)) || (state.ancillary&~3u)))return false;
    if(state.replay_endpoints && !state.first_vertex_param)return false;
    if(state.first_vertex_param && FirstVertexParam(state,code)!=state.first_vertex_param)return false;
    if(state.triplet && !triangle::CoversMoves(state,code))return false;
    if(plan.raw_barycentric_mask!=state.RawBarycentricMask(false) &&
       plan.raw_barycentric_mask!=state.RawBarycentricMask(true))return false;
    U reg=0;
    std::array<Mode,256> native{};
    for(U bit=0;bit<15;++bit) {
        if(!(state.input_addr & (1u<<bit)))continue;
        if(bit<7) {
            const Mode mode=state.samples==2 ? Mode::Sample : bit<3 ? Mode::Center : Mode::Linear;
            if(!state.barycentrics || !state.triangles)return false;
            native[reg]=native[reg+1]=mode;
            if(!(plan.raw_barycentric_mask & (1u<<bit))) {
                if(state.per_vertex || state.experimental_gradients)return false;
            } else {
                if(shape.bary!=Mode::None && shape.bary!=mode)return false;
                shape.bary=mode;
            }
            shape.bary_component[reg++]=1;
            shape.bary_component[reg++]=2;
        } else {
            if(bit<12)shape.pos=true;
            if(bit==12)shape.front=true;
            if(bit==13 && (state.ancillary&~0x07ff0003u))return false;
            if(bit==14)shape.coverage=true;
            ++reg;
        }
    }
    if(reg!=plan.input_vgprs)return false;
    for(U j=0;j<state.num_interp;++j) {
        const U ctl=state.input_cntl[j];
        if(ctl&~0x4073fu)return false;
        auto& l=shape.links[j];
        l.slot=state.varyings[ctl&31].slot;
        l.flat=ctl&0x400u;
        l.raw=l.flat && (ctl&32);
        l.constant=!l.flat && (ctl&32);
        l.fill=(ctl>>8)&3;
        l.round=IntegerMask(state,ctl&31);
        if(state.triplet) {
            for(U c=0;c<4;++c)l.lane[c]=state.triplet->Lane(ctl&31,c);
        }
    }
    for(U k=0;k<code.size();++k) {
        const auto& ins=code[k];
        const auto& step=plan.steps[k];
        if(ins.format!=Format::Vintrp)continue;
        const Vin v(ins);
        if(v.attr>=state.num_interp || v.op>2 || (v.op==2 && v.src>2) ||
           (step.dst!=IoNoRegister && step.dst!=v.dst))return false;
        const auto& link=shape.links[v.attr];
        if(link.constant)continue;
        if(link.slot>=32 || !(state.varyings[state.input_cntl[v.attr]&31].mask & (1u<<v.channel)))
            return false;
        if(v.op==2 && !link.flat && state.first_vertex_param) {
            shape.slots[triangle::FirstVertexSlot]=Mode::Flat;
            continue;
        }
        if(v.op==2 && link.lane[v.channel]<3)continue;
        auto& mode=shape.slots[link.slot];
        const bool plane=link.raw || (!link.flat && v.op==2);
        const Mode requested=plane?Mode::Plane:link.flat?Mode::Flat:native[v.src];
        if(requested==Mode::None)return false;
        if(mode!=Mode::None && mode!=requested) {
            if(mode==Mode::Flat || requested==Mode::Flat)return false;
            if(mode!=Mode::Plane && requested!=Mode::Plane)return false;
        }
        if(plane)shape.plane=true;
        if(mode!=Mode::Plane)mode=requested;
    }
    if(state.samples==2 && (shape.bary!=Mode::None || shape.plane ||
       shape.links[0].slot>=32 || shape.slots[shape.links[0].slot]!=Mode::Sample))return false;
    if(shape.plane!=plan.approximate)return false;
    if(shape.plane) {
        if(!state.experimental_gradients || state.per_vertex || !state.triangles ||
           !state.barycentrics || !ProvePlaneReads(code,plan,shape))return false;
        if(shape.bary==Mode::Center)shape.pos=true;
    }
    for(U k=0;k<code.size();++k) {
        if(code[k].format!=Format::Vintrp)continue;
        const Vin v(code[k]);
        const auto& step=plan.steps[k];
        const auto& link=shape.links[v.attr];
        const bool manual=!link.constant && shape.slots[link.slot]==Mode::Plane;
        if(step.dst!=(!manual && v.op==0?IoNoRegister:v.dst))return false;
        const U reads=manual && v.op!=2 ? v.op+1 : 0;
        if(step.reads.size()!=reads)return false;
    }
    return true;
}

struct Writer {
    Builder& b;
    const IoState& state;
    const Shape& shape;
    IoValues out{};
    std::array<std::array<S,4>,32> field{};
    std::array<S,4> pos{};
    std::array<S,3> bary{};
    std::array<S,3> bary_bits{};
    std::array<std::array<S,3>,3> triplet{};

    S Bits(const S& f) {return b.Assign("bitcast float "+f+" to i32");}
    S Element(U width,const S& name,U lane) {
        return b.Assign("extractelement <"+Num(width)+" x float> "+name+", i32 "+Num(lane));
    }
    S& Position(U c) {
        if(pos[c].empty())pos[c]=Element(4,"%direct_pos",c);
        return pos[c];
    }
    S& Input(U slot,U c) {
        auto& value=field[slot][c];
        if(value.empty())value=Element(4,"%"+P(slot),c);
        return value;
    }
    S Unary(const S& intrinsic,const S& value) {
        b.Declare("declare float @air."+intrinsic+".f32(float)");
        return b.Assign("call float @air."+intrinsic+".f32(float "+value+")");
    }
    struct Plane { S base, x, y; };
    struct Basis { S i,j,xx,xy,yx,yy,inv,valid; } basis{};
    std::array<std::array<Plane,4>,32> planes{};
    std::array<S,256> partial{};

    S Binary(const S& op,const S& x,const S& y) {
        return b.Assign(op+" float "+x+", "+y);
    }
    S Neg(const S& x) {return b.Assign("fneg float "+x);}
    S Fma(const S& a,const S& c,const S& d) {
        b.Declare("declare float @air.fma.f32(float, float, float)");
        return b.Assign("call float @air.fma.f32(float "+a+", float "+c+", float "+d+")");
    }
    S AboveTiny(const S& v) {
        return b.Assign("fcmp ogt float "+Unary("fabs",v)+", 0x39B4484C00000000");
    }
    S Select(const S& cond,const S& yes,const S& no) {
        return b.Assign("select i1 "+cond+", float "+yes+", float "+no);
    }
    Plane Solve(const S& value) {
        const auto ax=Unary("dfdx",value),ay=Unary("dfdy",value);
        const auto x=Binary("fmul",Fma(ax,basis.yy,Binary("fmul",Neg(ay),basis.xy)),basis.inv);
        const auto y=Binary("fmul",Fma(ay,basis.xx,Binary("fmul",Neg(ax),basis.yx)),basis.inv);
        const auto base=Fma(Neg(basis.i),x,Fma(Neg(basis.j),y,value));
        return {base,x,y};
    }
    void PreparePlanes() {
        basis.i=bary[1];
        basis.j=bary[2];
        basis.xx=Unary("dfdx",basis.i);
        basis.xy=Unary("dfdx",basis.j);
        basis.yx=Unary("dfdy",basis.i);
        basis.yy=Unary("dfdy",basis.j);
        const auto determinant=Fma(basis.xx,basis.yy,Binary("fmul",Neg(basis.xy),basis.yx));
        const auto exponent=b.Assign("and i32 "+Bits(determinant)+", 2139095040");
        const auto finite=b.Assign("icmp ne i32 "+exponent+", 2139095040");
        basis.valid=b.Assign("and i1 "+finite+", "+AboveTiny(determinant));
        const auto norm=Binary("fdiv","1.000000e+00",determinant);
        basis.inv=Select(basis.valid,norm,"0.000000e+00");
        if(shape.bary!=Mode::Center)return;
        const auto w=Position(3);
        const auto rw=Solve(w);
        const auto good=b.Assign("and i1 "+basis.valid+", "+AboveTiny(w));
        const auto project=[&](const S& bc,const S& delta){
            auto q=Binary("fmul",bc,Binary("fadd",rw.base,delta));
            return Select(good,Binary("fdiv",q,w),bc);
        };
        bary[1]=project(basis.i,rw.x);
        bary[2]=project(basis.j,rw.y);
    }
    S Manual(const Link& l,const Vin& v,U k) {
        auto& p=planes[l.slot][v.channel];
        if(p.base.empty())p=Solve(Input(l.slot,v.channel));
        if(v.op==2) {
            const bool round=!l.flat && (l.round&(1u<<v.channel));
            const auto base=round?Unary("rint",p.base):p.base;
            if(v.src==2)return base;
            const auto& slope=v.src==0?p.x:p.y;
            if(round)return Binary("fsub",Unary("rint",Binary("fadd",p.base,slope)),base);
            return l.raw?Binary("fadd",p.base,slope):slope;
        }
        S slope=v.op==0?p.x:p.y;
        if(l.raw)slope=Binary("fadd",p.base,slope);
        const auto& before=v.op==0?p.base:partial[v.dst];
        const auto& coord=bary[shape.bary_component[v.src]];
        const auto result=Fma(slope,coord,before);
        if(v.op==0)partial[v.dst]=result;
        else if(shape.prior[k]>=k)return {};
        return result;
    }


    void PrepareTriplet() {
        static_assert(triangle::IndexSlot==28 && triangle::VertexSlot==29 && triangle::ParamsSlot==30);
        b.Declare("%struct.DirectTriangle = type { i32, i32, i32, i32, i32, i32 }");
        b.Declare(kTriangleWord);
        Arg(out,"i32","direct_pid","!\"air.primitive_id\"","uint");
        Arg(out,"i8 addrspace(1)*","direct_indices",
            R"(!"air.buffer", !"air.location_index", i32 28, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1)",
            "uchar");
        Arg(out,"i32 addrspace(1)*","direct_vertices",
            R"(!"air.buffer", !"air.location_index", i32 29, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4)",
            "uint");
        Arg(out,"%struct.DirectTriangle addrspace(2)*","direct_triangle",
            R"(!"air.buffer", !"air.buffer_size", i32 24, !"air.location_index", i32 30, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", )"
            R"(!{i32 0, i32 4, i32 0, !"uint", !"stride_words", i32 4, i32 4, i32 0, !"uint", !"vertex_count", i32 8, i32 4, i32 0, !"uint", !"first", )"
            R"(i32 12, i32 4, i32 0, !"uint", !"elements", i32 16, i32 4, i32 0, !"uint", !"index_size", i32 20, i32 4, i32 0, !"int", !"base_vertex"}, )"
            R"(!"air.arg_type_size", i32 24, !"air.arg_type_align_size", i32 4)",
            "DirectTriangle");
        for(U i=0;i<3;++i) {
            const auto raw=b.Assign("call i32 @armgt_triangle_word(i32 %direct_pid, i32 "+Num(i)+
                ", i8 addrspace(1)* %direct_indices, i32 addrspace(1)* %direct_vertices, "
                "%struct.DirectTriangle addrspace(2)* %direct_triangle)");
            for(U c=0;c<state.triplet->Width();++c) {
                const auto shifted=c?b.Assign("lshr i32 "+raw+", "+Num(c*8)):raw;
                const auto byte=b.Assign("and i32 "+shifted+", 255");
                auto value=b.Assign("uitofp i32 "+byte+" to float");
                if(c==2)value=Binary("fmul",value,"0x3F70101020000000");
                if(i)triplet[i-1][c]=Binary("fsub",value,triplet[2][c]);
                else triplet[2][c]=value;
            }
        }
    }


    void Initial(const IoPlan& plan) {
        if(shape.bary!=Mode::None || shape.plane) {
            bary[1]=Element(3,"%bc",1);
            bary[2]=Element(3,"%bc",2);
            if(shape.plane)PreparePlanes();
            bary_bits[1]=Bits(bary[1]);
            bary_bits[2]=Bits(bary[2]);
        }
        U reg=0;
        for(U bit=0;bit<15;++bit) {
            if(!(state.input_addr&(1u<<bit)))continue;
            if(bit<7) {
                if(!(plan.raw_barycentric_mask & (1u<<bit))) {
                    reg+=2;
                    continue;
                }
                out.initial[reg++]=bary_bits[1];
                out.initial[reg++]=bary_bits[2];
            } else if(bit<12) {
                auto v=Position(bit-8);
                if(bit<10 && (state.baryc&0x100000u))v=Unary("floor",v);
                // Only the guest VGPR wants clip W. Plane reconstruction still
                // needs the original reciprocal W and its derivatives.
                if(bit==11)v=Binary("fdiv","1.000000e+00",v);
                out.initial[reg++]=Bits(v);
            } else if(bit==12) {
                out.initial[reg++]=b.Assign((state.baryc&0x1000000u) ?
                    "select i1 %direct_front, i32 1, i32 0" :
                    "select i1 %direct_front, i32 1065353216, i32 -1082130432");
            } else if(bit==13 && state.render_target_array_index) {
                const auto layer=b.Assign("and i32 %direct_layer, 2047");
                const auto bits=b.Assign("shl i32 "+layer+", 16");
                out.initial[reg++]=b.Assign("or i32 "+bits+", "+Num(state.ancillary));
            } else if(bit==13)out.initial[reg++]=Num(state.ancillary);
            else out.initial[reg++]="%direct_coverage";
        }
    }
    IoValues Run(Code code,const IoPlan& plan) {
        Arguments(out,shape);
        if(state.render_target_array_index)
            Arg(out,"i32","direct_layer","!\"air.render_target_array_index\"","uint");
        if(state.triplet)PrepareTriplet();
        Initial(plan);
        out.values.resize(code.size());
        for(U k=0;k<code.size();++k) {
            if(code[k].format!=Format::Vintrp || plan.steps[k].dst==IoNoRegister)continue;
            const Vin v(code[k]);
            const auto& l=shape.links[v.attr];
            if(v.op==2 && !l.constant && !l.flat && state.first_vertex_param)
                out.values[k]=Bits(Input(triangle::FirstVertexSlot,
                    state.replay_endpoints && v.src!=2 ? v.src+1 : v.channel));
            else if(v.op==2 && l.lane[v.channel]<3)
                out.values[k]=Bits(triplet[v.src][l.lane[v.channel]]);
            else if(!l.constant && shape.slots[l.slot]==Mode::Plane)
                out.values[k]=Bits(Manual(l,v,k));
            else if(v.op==2 && v.src!=2)out.values[k]="0";
            else if(l.constant)out.values[k]=(l.fill&(v.channel==3?1u:2u))?"1065353216":"0";
            else out.values[k]=Bits(Input(l.slot,v.channel));
        }
        return std::move(out);
    }
};

} // namespace

std::optional<IoValues> BuildIO(Builder& b,const IoState& state,Code code,const IoPlan& plan) {
    Shape shape;
    if(!Validate(state,code,plan,shape))return std::nullopt;
    return Writer{b,state,shape}.Run(code,plan);
}

} // namespace armgt::direct::air
