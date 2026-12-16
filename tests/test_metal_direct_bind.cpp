// Pure CPU layout integration with the handoff types in metal-backend.
#include <armgt/direct/bind.hpp>
#include <armgt/metal_backend.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <set>

using namespace armgt;
using namespace armgt::direct;
using U = std::uint32_t;
using Wide = std::uint64_t;

static_assert(kBindingAddressLimit == kLiverpoolGpuAddressLimit);
static_assert(kMaxBindingResources < MetalDirectFragment::kParametersBinding);

int main() {
    std::array<U,16> user{0x4000,0,0x8000,0};
    user.back()=2026;
    constexpr U count=4;
    Resource root{ResourceKind::RootMemory,2};
    root.words[0]={WordSource::UserSGPR,0};
    root.words[1]={WordSource::UserSGPR,1};
    root.min_bytes=64;
    root.dynamic=true;

    Resource image{ResourceKind::Image,8};
    for (U i=0;i<image.word_count;++i) image.words[i]={WordSource::RootWord,4+i,0};
    Resource sampler{ResourceKind::Sampler,4};
    for (U i=0;i<sampler.word_count;++i) sampler.words[i]={WordSource::RootWord,12+i,0};
    Resource raw{ResourceKind::Buffer,4};
    raw.words[0]={WordSource::UserSGPR,2};
    raw.words[1]={WordSource::UserSGPR,3};
    raw.words[2]={WordSource::Constant,128};
    raw.words[3]={WordSource::Constant,0};
    raw.min_bytes=16;

    FragmentInfo info;
    info.bindings={{root,1,{}},{image,0,{}},{sampler,0,{}},{raw,2,{}}};
    U sequence=1;
    BindingReader reader{
        [](U i,ResourceKind k,U low,Wide base) -> std::optional<Wide> {
            if (i==0 && k==ResourceKind::RootMemory && low==0 && base==0x4000) return 95;
            if (i==3 && k==ResourceKind::Buffer && low==kNoSgpr && base==0x8000) return 72;
            return {};
        },
        [&](U i,U low,Wide base,std::span<U> words) {
            assert(i==0 && low==0 && base>=0x4010 && base+words.size_bytes()<=0x4040);
            for (U j=0;j<words.size();++j) words[j]=static_cast<U>((base-0x4000)/4)+j+sequence;
            return words.size();
        }
    };
    const auto active=std::span(user).first(count);
    const auto first=ResolveBindings(info.bindings,active,reader);
    assert(first && first.parameters.user[15]==0 && first.flat_words[15]==0);
    assert(first.parameters.bytes[1]==92 && first.parameters.bytes[2]==72);
    MetalVerifiedShaderStage stage{};
    auto& srt=stage.srt.emplace();
    srt.dword_count=BindingDwords(info.bindings.size());
    std::set<U> descriptors;
    for (U i=0;i<info.bindings.size();++i) {
        const auto& b=info.bindings[i];
        const auto& x=first.resources[i];
        assert(x.slot==b.slot && x.flat_dword==BindingDword(i));
        assert(descriptors.insert(i).second);
        switch (b.resource.kind) {
        case ResourceKind::RootMemory: case ResourceKind::Buffer: {
            auto& slot=stage.buffers.emplace_back();
            slot.descriptor_set=0;
            slot.descriptor_binding=i;
            slot.descriptor_dword=x.flat_dword;
            slot.shader_buffer_index=x.slot;
            if (b.resource.kind==ResourceKind::RootMemory)
                slot.fast_address_mode=MetalVerifiedShaderBuffer::AddressMode::ScalarPointer;
            assert(!slot.writable && !slot.fast_graphics);
            break;
        }
        case ResourceKind::Image: {
            assert(x.word_count==8);
            auto& slot=stage.images.emplace_back();
            slot.descriptor_set=0;
            slot.descriptor_binding=i;
            slot.descriptor_dword=x.flat_dword;
            slot.shader_image_index=x.slot;
            break;
        }
        case ResourceKind::Sampler: {
            auto& slot=stage.samplers.emplace_back();
            slot.descriptor_set=0;
            slot.descriptor_binding=i;
            slot.source=x.flat_dword;
            break;
        }
        }
    }
    assert(first.flat_words.size()==srt.dword_count && !srt.peek_shared_flat);
    const auto& tex=stage.images.at(0);
    std::array<U,8> words{};
    assert(tex.ReadWords(first.flat_words,words) && words==first.resources[1].words);
    assert(!tex.ReadWords(std::span(first.flat_words).first(tex.descriptor_dword+7),words));
    assert(words[0]==5 && words[7]==12);
    const auto index=std::get<U>(stage.samplers.at(0).source);
    assert(index==BindingDword(2) && first.flat_words.at(index)==13);
    assert(first.flat_words.at(index+3)==16);
    assert(stage.buffers.size()==2 && stage.buffers[0].shader_buffer_index==1 &&
           stage.buffers[1].shader_buffer_index==2);
    const auto full=ResolveBindings(info.bindings,user,reader);
    assert(full && full.flat_words[15]==user[15]);
    assert(std::equal(first.flat_words.begin()+16,first.flat_words.end(),full.flat_words.begin()+16));
    ++sequence;
    const auto newer=ResolveBindings(info.bindings,active,reader);
    assert(newer && tex.ReadWords(newer.flat_words,words) && words[0]==6);
    assert(newer.flat_words.at(index)==14 && first.flat_words.at(index)==13);
    std::puts("checked synthetic MetalVerifiedShaderStage layout and per-draw refresh passed");
}
