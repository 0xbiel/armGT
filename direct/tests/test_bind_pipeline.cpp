// Synthetic instruction fields exercising resource analysis and runtime
// binding as one path. No external shader, game file or guest mapping.
#include <armgt/direct/bind.hpp>
#include <armgt/direct/air.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <utility>
#include <vector>

using namespace armgt::direct;
using U = std::uint32_t;
using Wide = std::uint64_t;
using K = ResourceKind;

constexpr U load(U width_code,U dest,U low_sgpr,U offset,bool imm=true) {
    return (24u<<27)|(width_code<<22)|(dest<<15)|((low_sgpr/2)<<9)|(U(imm)<<8)|offset;
}
constexpr U move(U dest,U source,bool pair=false) {
    return (0x17du<<23)|(dest<<16)|((pair?4u:3u)<<8)|source;
}
constexpr U done=(0x17fu<<23)|(1u<<16);

ResourcePlan analyze(std::span<const U> code) {
    std::vector<Instruction> ins;
    for (U pc=0; pc<code.size();) {
        const auto i=Decode(code,pc);
        assert(i && i->words>=1 && i->words<=2);
        ins.push_back(*i);
        pc+=i->words;
    }
    return AnalyzeResources(code,ins,6);
}

void checked_raw_buffers() {
    FragmentState state{};
    state.user_sgprs=4;
    state.io.targets[0]=IoTarget::Float;
    state.io.target_mask=state.io.shader_mask=15;
    state.io.spi_color_format=9;
    const auto program=[](bool scalar) {
        std::vector<U> words;
        // The same V# may also serve an unguarded S_BUFFER_LOAD_DWORD.
        if (scalar) words.push_back(load(8,4,0,0));
        words.insert(words.end(),{
            0x7e080280u, 0xe0382000u, 0x80000004u, 0xbf8c0000u,  // v4=0, load xyzw indexed
            0xf800180fu, 0x03020100u, done
        });
        return words;
    };
    {
        auto typed=state;
        typed.indexed_r32_float=true;
        std::vector<U> code{0x7e080280u,0xe0002000u,0x80000004u,0xbf8c0000u,
                            0xf800180fu,0u,done};
        assert(!air::Build(code,state));
        const auto module=air::Build(code,typed);
        assert(module && module.entries.size()==1);
        const auto& args=module.entries[0].bindings;
        assert(args.size()==1 && args[0].require_r32_float && !args[0].checked_raw_only);
        BindingReader reader;
        reader.extent=[](U,K,U,Wide)->std::optional<Wide> { return 4096; };
        std::array<U,4> desc{0x1000,4u<<16,32,0x20027204u};
        assert(ResolveBindings(args,desc,reader));
        desc[1]=128u<<16;
        assert(ResolveBindings(args,desc,reader));
        desc[3]^=1;
        assert(!ResolveBindings(args,desc,reader));
        desc[3]^=1;
        for (U stride : {0u,2u,6u,132u}) {
            desc[1]=stride<<16;
            assert(!ResolveBindings(args,desc,reader));
        }
        for (U op : {0xe0003000u,0xe0042000u,0xe0002004u}) {
            code[1]=op;
            assert(!air::Build(code,typed));
        }
    }
    const auto raw=program(false);
    const auto msl=CompileFragment(raw,state);
    const auto air_result=air::Build(raw,state);
    assert(msl && air_result && air_result.entries.size()==1);
    assert(msl.bindings.size()==1 && msl.bindings[0].checked_raw_only);
    const auto& bindings=air_result.entries[0].bindings;
    assert(bindings.size()==1 && bindings[0].checked_raw_only);
    const auto slot=bindings[0].slot;
    assert(bindings[0].resource.min_bytes==16 && air_result.entries[0].uses_parameters);
    std::array<U,4> v{0,64u<<16,0,0x20027204u};
    constexpr BindingLimits enabled{.allow_checked_empty=true};
    assert(!ResolveBindings(bindings,v,{}));
    assert(!DecodeBuffer(v));
    assert(!ResolveBinding(bindings[0].resource,v,{}));
    for (const U stride : {0u,4u,64u,128u}) {
        v[1]=stride<<16;
        for (const U base : {0u,0x1000u}) {
            v[0]=base;
            const auto p=ResolveBindings(bindings,v,{},enabled);
            assert(p && p.resources[0].dummy && p.resources[0].buffer->num_records==0);
            assert(p.parameters.bytes[slot]==0 && p.parameters.stride[slot]==stride);
            assert(!CheckedScalarIndex(p.resources[0],0,4));
            assert(std::equal(v.begin(),v.end(),p.flat_words.begin()+BindingDword(0)));
        }
    }
    v={0,64u<<16,1,0x20027204u};
    assert(ResolveBindings(bindings,v,{},enabled).error==BindingError::NullBufferAddress);
    v[0]=0x1000;
    assert(ResolveBindings(bindings,v,{},enabled).error==BindingError::NoExtent);
    v[1]=4u<<16;
    assert(ResolveBindings(bindings,v,{},enabled).error==BindingError::ShortRange);
    v={0,(64u<<16)|(1u<<31),0,0x20027204u};
    assert(ResolveBindings(bindings,v,{},enabled).error==BindingError::BadBuffer);
    v={0,64u<<16,0,0x20027204u|(1u<<23)};
    assert(ResolveBindings(bindings,v,{},enabled).error==BindingError::BadBuffer);
    v={0x1002,64u<<16,0,0x20027204u};
    assert(ResolveBindings(bindings,v,{},enabled).error==BindingError::BadBuffer);
    v={0,256,0,0x20027204u};
    assert(ResolveBindings(bindings,v,{},enabled).error==BindingError::Overflow);
    const auto mixed=CompileFragment(program(true),state);
    assert(mixed && mixed.bindings.size()==1 && !mixed.bindings[0].checked_raw_only);
    v={0x1000,64u<<16,0,0x20027204u};
    assert(ResolveBindings(mixed.bindings,v,{},enabled).error==BindingError::ShortRange);

    // An arbitrary IDXEN input cannot displace a zero-stride V#. Neither
    // OFFEN nor SOFFSET has that property, even alongside an indexed read.
    const auto prove=[&](const std::vector<U>& code,bool indexed,U prefix) {
        const auto m=CompileFragment(code,state);
        const auto a=air::Build(code,state);
        assert(m && a && a.entries.size()==1);
        BindingReader reader;
        reader.extent=[](U,K kind,U,Wide base)->std::optional<Wide> {
            assert(kind==K::Buffer && base==0x1000);
            return 4096;
        };
        for (const auto* stage:{static_cast<const FragmentInfo*>(&m),
                               static_cast<const FragmentInfo*>(&a.entries[0])}) {
            assert(stage->bindings.size()==1);
            const auto& row=stage->bindings.front();
            assert(row.index_only==indexed);
            const std::array<U,4> open{0x1000,0,~0u,0x2000c004u};
            const auto p=ResolveBindings(stage->bindings,open,reader,{.bounded_open_ended=true});
            assert(p && p.resources[0].bounded_open_ended==bool(prefix));
            assert(p.parameters.bytes[row.slot]==(prefix ? prefix : 4096));
        }
    };
    prove(raw,true,16);
    auto static_read=raw;
    static_read[1]=0xe0380030u;
    prove(static_read,false,64);
    auto multiple=raw;
    multiple.insert(multiple.begin()+1,{0xe0380030u,0x80000004u,0xbf8c0000u});
    prove(multiple,true,64);
    multiple[1]=0xe0381030u;
    prove(multiple,false,0);
    auto scalar_offset=raw;
    scalar_offset[2]=0x00000004u; // SOFFSET is the current value of s0.
    prove(scalar_offset,false,0);
    prove(program(true),false,0);
}

int main() {
    checked_raw_buffers();
    constexpr std::array<U,6> user{0x4000,0,95,0,0x10000,0};
    // Root 4 image from a full dword literal. Root 0 sampler from an
    // immediate dword. Independent raw buffer built from s0:s1 plus SALU.
    const std::vector<U> prefix{
        load(3,8,4,255,false),300,load(2,16,0,24),
        (60u<<26)|(32u<<18)|(1u<<8), (2u<<16)|(4u<<21),
        move(24,0,true),move(26,193),move(27,128),
        (56u<<26)|(12u<<18)|(1u<<12)|4u,(6u<<16)|(128u<<24),
    };
    auto code=prefix;
    for(U pass=0;pass<274;++pass)
        for(U j=0;j<4;++j) code.push_back(load(2,32+4*j,0,2,false));
    code.push_back(done);
    const auto analysis=analyze(code);
    assert(analysis && analysis.resources.size()==5);
    const auto& uses=analysis.uses;
    assert(uses[0].offset_bytes==1200 && uses[1].offset_bytes==96);
    const U root4=uses[0].resource,root0=uses[1].resource,im=uses[2].resource;
    const U sampler=uses[2].sampler,raw=uses[6].resource;
    assert(analysis.resources[root4].min_bytes==1232);
    assert(analysis.resources[root0].min_bytes==112 && analysis.resources[root0].dynamic);
    assert(analysis.resources[raw].kind==K::Buffer && analysis.resources[raw].min_bytes==8);

    std::vector<std::pair<Wide,std::size_t>> reads;
    Wide root4_capacity=1300;
    BindingReader io{
        [&](U i,K kind,U low,Wide base) -> std::optional<Wide> {
            if(i==root0 && kind==K::RootMemory && low==0 && base==user[0])return 192;
            if(i==root4 && kind==K::RootMemory && low==4 && base==user[4])return root4_capacity;
            if(i==raw && kind==K::Buffer && low==kNoSgpr && base==user[0])return 384;
            return {};
        },
        [&](U i,U low,Wide address,std::span<U> out) {
            assert((i==root0 && low==0 && address==user[0]+96 && out.size()==4) ||
                   (i==root4 && low==4 && address==user[4]+1200 && out.size()==8));
            reads.emplace_back(address,out.size());
            for (U j=0; j<out.size(); ++j) out[j]=static_cast<U>((address-user[low])/4)+j;
            return out.size();
        }
    };
    auto p=ResolveBindings(analysis.resources,user,io);
    assert(p && reads.size()==2 && p.resources.size()==5);
    assert(p.resources[im].word_count==8 && p.resources[im].words[0]==300);
    assert(p.resources[im].words[7]==307 && p.resources[sampler].words[3]==27);
    assert(p.resources[root4].byte_length==1232 && p.resources[root0].byte_length==192);
    assert(p.resources[raw].buffer->byte_length==~0u && p.resources[raw].byte_length==384);
    assert(p.parameters.bytes[p.resources[raw].slot]==384);
    U n=0;
    for (const auto& use:uses) {
        if(use.resource!=root0 || !use.dynamic)continue;
        ++n;
        assert(use.width_bytes==16 && use.offset_sgpr==2);
        assert(CheckedScalarIndex(p.resources[root0],user[use.offset_sgpr],use.width_bytes)==23);
        assert(!CheckedScalarIndex(p.resources[root0],180,use.width_bytes));
    }
    assert(n==1096);
    // One short region must prevent all reads from both roots.
    reads.clear();
    root4_capacity=1231;
    p=ResolveBindings(analysis.resources,user,io);
    assert(!p && p.error==BindingError::ShortRange && p.error_resource==root4);
    assert(reads.empty() && p.resources.empty() && p.flat_words.empty());
    std::puts("synthetic decode, provenance, 1096 dynamic loads and scoped bindings passed");
}
