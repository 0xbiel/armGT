// Synthetic ISA microprograms built from encoding fields. No external shaders.
#include <armgt/direct/resources.hpp>
#include "../src/resource_lane.hpp"
#include <cassert>
#include <cstdio>
#include <limits>
#include <vector>

using namespace armgt::direct;
using U = std::uint32_t;
using Error = ResourceError;
using Words = std::vector<U>;
constexpr U sop1(U op, U dst, U a) { return (0x17du<<23)|(dst<<16)|(op<<8)|a; }
constexpr U sop2(U op, U dst, U a, U b) { return (2u<<30)|(op<<23)|(dst<<16)|(b<<8)|a; }
constexpr U movk(U dst, int n) { return (11u<<28)|(dst<<16)|(U(n)&65535); }
constexpr U br(U op, int delta=0) { return (0x17fu<<23)|(op<<16)|(U(delta)&65535); }
constexpr U end = br(1);
constexpr U read(U op, U dst, U src, U offset, bool immediate=true) {
    return (24u<<27)|(op<<22)|(dst<<15)|((src/2)<<9)|(U(immediate)<<8)|offset;
}
constexpr U image(U op, U mode=0) {return (60u<<26)|(op<<18)|mode|(1u<<8);}
constexpr U tex(U image, U sampler=0) {return ((image/4)<<16)|((sampler/4)<<21);}
constexpr U buf(U op, U offset=0, U mode=0) {return (56u<<26)|(op<<18)|offset|(mode<<12);}
constexpr U desc(U reg=0,U so=128) {return ((reg/4)<<16)|(so<<24);}
std::vector<Instruction> decode(const Words& code) {
    std::vector<Instruction> result;
    for (U pc = 0; pc < code.size();) {
        auto i=Decode(code,pc);assert(i);
        result.push_back(*i); pc+=i->words;
    }
    return result;
}
ResourcePlan analyze(const Words& code,U user=6) {
    auto ins=decode(code);
    auto p=AnalyzeResources(code,ins,user);
    if(p)assert(p.uses.size()==ins.size());
    else {assert(p.resources.empty());assert(p.uses.empty());}
    return p;
}
void rejected(const Words& code,Error error,U pc,U user=6) {
    auto p=analyze(code,user);
    if (p || p.error!=error || p.error_pc!=pc)
        std::fprintf(stderr,"expected %u at %u, got %u at %u\n",U(error),pc,U(p.error),p.error_pc);
    assert(!p && p.error==error && p.error_pc==pc);
}
void descriptors() {
    // Two encodings of the same access, different destination registers.
    auto p=analyze({read(3,8,4,13),read(2,16,0,9),image(32),tex(8,16),
                    read(3,24,4,255,false),13,image(47),tex(24,16),image(14),tex(8,36),end});
    assert(p && p.resources.size()==4);
    assert(p.uses[0].resource==p.uses[3].resource);
    assert(p.uses[0].width_bytes==32 && p.uses[3].offset_bytes==52);
    assert(p.uses[2].resource==p.uses[4].resource && p.uses[2].sampler==p.uses[4].sampler);
    assert(p.uses[5].resource==p.uses[2].resource && p.uses[5].sampler==kNoResource);
    auto& t=p.resources[p.uses[2].resource];
    assert(t.kind==ResourceKind::Image && t.word_count==8);
    for(U i=0;i<8;++i)assert((t.words[i]==ResourceWord{WordSource::RootWord,13+i,4}));
    assert(p.resources[0].min_bytes==84 && p.resources[1].min_bytes==52);
    assert(p.uses.back().resource==kNoResource && p.uses.back().reachable);
    // A user-pair copy still refers to the original root. A second root at
    // the same offset must never alias the first.
    p=analyze({sop1(4,8,2),read(2,12,8,255),read(2,16,2,255,false),255,read(2,20,4,255),
               buf(12),desc(12),buf(14),desc(16),buf(15),desc(20),end});
    assert(p && p.resources.size()==4);
    assert(p.uses[1].resource==p.uses[2].resource && p.uses[2].resource!=p.uses[3].resource);
    assert(p.uses[4].resource==p.uses[5].resource && p.uses[5].resource!=p.uses[6].resource);
    assert(p.resources[0].min_bytes==1036 && p.resources[2].min_bytes==16);
    assert(p.uses[6].width_bytes==12);
    auto q=analyze({image(0,1u<<15),tex(0),image(14),tex(0),end},8);
    assert(q && q.resources.size()==2 && q.resources[0].word_count==4 && q.resources[1].word_count==8);
}
void constants() {
    auto p=analyze({read(3,8,0,2),sop1(3,16,255),0x10203040,movk(17,-2),
                    sop1(11,18,129),sop2(36,19,131,130),image(96),tex(8,16),end});
    assert(p && p.resources.size()==3);
    auto& sam=p.resources.at(p.uses[5].sampler);
    assert(sam.kind==ResourceKind::Sampler && sam.word_count==4);
    U values[]={0x10203040,~1u,1u<<31,28};
    for(U i=0;i<4;++i)assert((sam.words[i]==ResourceWord{WordSource::Constant,values[i]}));
    p=analyze({sop1(4,8,0),sop1(3,10,193),sop1(3,11,128),buf(12,5,1),desc(8),
              buf(15,9,2),desc(8),read(10,20,8,2),end});
    assert(p && p.resources.size()==1);
    auto& raw=p.resources[0];
    assert(raw.kind==ResourceKind::Buffer && raw.dynamic && raw.min_bytes==24);
    assert((raw.words[1]==ResourceWord{WordSource::UserSGPR,1}));
    assert((raw.words[2]==ResourceWord{WordSource::Constant,~0u}));
    assert(p.uses[3].vector_offset && !p.uses[3].vector_index);
    assert(!p.uses[4].vector_offset && p.uses[4].vector_index);
    assert(!p.uses[5].dynamic && p.uses[5].offset_bytes==8 && p.uses[5].width_bytes==16);
}
void ranges() {
    auto p=analyze({read(4,8,0,8),read(2,24,0,2,false),read(0,7,0,255,false),301,
                    movk(6,7),read(1,28,0,6,false),end});
    assert(p && p.resources.size()==1 && p.resources[0].dynamic && p.resources[0].min_bytes==1208);
    assert(p.uses[0].width_bytes==64 && p.uses[0].offset_bytes==32);
    assert(p.uses[1].offset_sgpr==2 && p.uses[1].dynamic && p.uses[1].width_bytes==16);
    assert(p.uses[2].offset_bytes==1204);
    assert(p.uses[4].offset_bytes==4 && p.uses[4].offset_sgpr==kNoSgpr && !p.uses[4].dynamic);
    p=analyze({buf(0,4,2),desc(),buf(8,7),desc(0,130),buf(11,10),desc(0,4),
               buf(13,15),desc(0,129),end});
    assert(p && p.resources.size()==1 && p.resources[0].formatted && p.resources[0].dynamic);
    assert(p.resources[0].min_bytes==24 && p.uses[0].formatted && !p.uses[0].width_bytes);
    assert(p.uses[1].offset_bytes==9 && p.uses[1].width_bytes==1);
    assert(p.uses[2].offset_sgpr==4 && p.uses[2].width_bytes==2);
    assert(p.uses[3].offset_bytes==16 && p.uses[3].width_bytes==8);
    // The full expression must be captured before a load can clobber its own base.
    p=analyze({read(1,0,0,1),end});
    assert(p && p.resources[0].words[0].source==WordSource::UserSGPR);
    rejected({read(1,0,0,1),read(1,2,0,4),end},Error::Unresolved,1);
}
void control() {
    // Both arms establish the same binding and remain valid on loop-back.
    auto p=analyze({br(4,2),read(2,8,0,5),br(2,1),read(2,8,0,5),buf(12),desc(8),br(5,-3),end});
    assert(p && p.resources.size()==2 && p.uses[1].resource==p.uses[3].resource);
    rejected({br(4,2),read(2,8,0,5),br(2,1),read(2,8,0,7),buf(12),desc(8),end},Error::Divergent,4);
    rejected({read(2,8,0,5),buf(12),desc(8),read(2,8,0,7),br(4,-4),end},Error::Divergent,1);
    rejected({br(4,1),read(2,8,0,5),buf(12),desc(8),end},Error::Uninitialized,2);
    p=analyze({br(2,2),buf(12),desc(8),end});
    assert(p && p.resources.empty() && !p.uses[1].reachable);
    rejected({br(2,1),buf(12),desc(),end},Error::BadControlFlow,0);
    rejected({br(4,-2),end},Error::BadControlFlow,0);
    rejected({br(0)},Error::BadControlFlow,0);
    rejected({br(2,-1)},Error::BadControlFlow,0);
    rejected({sop2(10,0,0,1),buf(12),desc(),end},Error::Divergent,1);
    // VOP1 READFIRSTLANE and VOP3 comparison overwrite SGPR descriptors.
    rejected({(63u<<25)|(2u<<9)|256u,buf(12),desc(),end},Error::Unresolved,1);
    rejected({(52u<<26)|(1u<<17),0,buf(12),desc(),end},Error::Unresolved,2);
    // A nested scalar descriptor needs a validated runtime buffer read.
    rejected({read(10,8,0,1),read(8,12,8,0),end},Error::Unresolved,1);
}
void reject() {
    rejected({read(0,6,0,8,false),end},Error::Uninitialized,0);
    rejected({read(0,6,4,2),end},Error::Uninitialized,0,4);
    rejected({image(32),tex(0,8),end},Error::Uninitialized,0,8);
    rejected({read(2,8,0,2,false),buf(12),desc(8),end},Error::Unresolved,1);
    rejected({buf(12),desc(104),end},Error::InvalidRegister,0);
    rejected({read(2,9,0,1),end},Error::InvalidRegister,0);
    rejected({sop1(3,6,193),buf(12,3),desc(0,6),end},Error::Overflow,1);
    rejected({sop1(3,0,128),read(2,8,0,1),end},Error::Unresolved,1);
    rejected({buf(12,0,8),desc(),end},Error::Unsupported,0);
    rejected({sop1(3,6,193),buf(14),desc(0,6),end},Error::Overflow,1);
    rejected({read(0,8,0,255,false),0x40000000u,end},Error::Overflow,0);
    rejected({read(1,8,0,255,false),0x3fffffffu,end},Error::Overflow,0);
    rejected({sop1(4,8,1),end},Error::InvalidRegister,0);
    rejected({sop1(7,8,10),read(0,9,0,8,false),end},Error::Uninitialized,1);
    rejected({end},Error::BadInput,0,17);
    Words w{read(2,4,0,0),end};
    auto a=decode(w);a.front().opcode=1;
    assert(AnalyzeResources(w,a,4).error==Error::BadInput);
    assert(AnalyzeResources(w,{},4).error==Error::BadInput);
    assert(AnalyzeResources({},a,4).error==Error::BadInput);
}
void prefix_lane_sampler() {
    constexpr auto lane_write=[](U vgpr, U lane, U sgpr) {
        return (2u<<25)|(vgpr<<17)|((128u+lane)<<9)|sgpr;
    };
    constexpr auto lane_read=[](U sgpr, U lane, U vgpr) {
        return (1u<<25)|(sgpr<<17)|((128u+lane)<<9)|(256u+vgpr);
    };
    const Words code{read(3,20,2,46),read(3,12,4,12),
        lane_write(27,5,24),lane_write(27,5,20),lane_write(27,6,21),
        lane_write(27,7,22),lane_write(27,8,23),br(4,1),br(0),
        lane_read(8,5,27),lane_read(9,6,27),lane_read(10,7,27),lane_read(11,8,27),
        image(32),tex(12,8),br(0),end};
    const auto resolve=[](const Words& words) {
        return detail::AnalyzeFragmentPrefixLaneResources(words,decode(words),6);
    };
    rejected(code,Error::Unresolved,13);
    const auto plan=resolve(code);
    assert(plan);
    const auto& sampler=plan.resources.at(plan.uses[13].sampler);
    assert(sampler.kind==ResourceKind::Sampler && sampler.word_count==4);
    for(U i=0;i<4;++i)assert((sampler.words[i]==ResourceWord{WordSource::RootWord,46+i,2}));
    auto modified=code;
    modified[3]=lane_write(27,5,0);
    assert(!resolve(modified)); // The final writer is not a descriptor word.
    modified=code;
    modified[8]=lane_write(27,5,24);
    assert(!resolve(modified)); // A lane store in one arm is not universal.
    modified=code;
    modified[15]=br(5,-14);
    assert(!resolve(modified)); // No control-flow edge can re-enter the saved prefix.
    modified=code;
    modified[5]=lane_write(28,7,22);
    assert(!resolve(modified)); // A second bank has no alias to the first.
}
int main() {
    descriptors();constants();ranges();control();reject();prefix_lane_sampler();
    std::puts("synthetic resource provenance tests passed");
}
