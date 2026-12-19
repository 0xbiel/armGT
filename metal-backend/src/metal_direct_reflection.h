#pragma once

#include "metal_direct_cube_copy.h"

#include <armgt/direct/reflection.hpp>
#include <armgt/guest_memory_map.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace armgt::metal::reflection {
using U = std::uint32_t;
using Q = std::uint64_t;
using Registers = std::span<const U,16>;
using Kind = MetalTessellationResourceKind;
using Type = MetalGuestTextureType;
using Format = MetalGuestTextureFormat;
using K = direct::ReflectionKernel;
using Grid = std::array<U,3>;
using Formats = std::array<Format,K::image_count>;

inline bool Supports(const MetalGuestComputeDispatch& d) {
    return d.shader_address && d.pgm_rsrc1 == 0x2c024du && d.pgm_rsrc2 == 0xb9cu &&
           d.workgroup_size == Grid{8,8,1} && d.group_start == Grid{} &&
           d.partial_workgroup_size == Grid{} && !d.indirect_args_address &&
           (d.group_count == Grid{8,8,6} || d.group_count == Grid{16,16,6});
}

inline Type ImageType(U i) {
    switch (K::Kind(i)) {
    case direct::ImageKind::D2Array: return Type::Texture2DArray;
    case direct::ImageKind::D3: return Type::Texture3D;
    default: return Type::Texture2D;
    }
}

// Preserve the distance cube's independent row pitch. Unlike the radiance
// destination, this is a one-level R32F shadow-tiled array.
inline std::optional<GuestMemoryRange> Distance(std::span<U,8> d, U side) {
    if (d[3] != 0xb0000924u || (d[1]&0x3fffff00u) != 0x1c400000u ||
        (d[4] & 8191u) || (d[5] & 0x03ffffffu) != (5u<<13) || d[6] || d[7]) return {};
    d[3] = (d[3] & 0x0fffffffu) | 0xd0000000u;
    d[4] |= 5u;
    bool oversized = false;
    const auto* t = DecodeMetalGuestTextureCached(d,Format::R32Float,Type::Texture2DArray,&oversized);
    if (!t || oversized || t->layers != 6 || t->guest_first_layer || t->mips.size() != 1 ||
        t->sample_count != 1 || t->mips.front().width != side || t->mips.front().height != side ||
        t->mips.front().depth != 1 || t->mips.front().guest_offset || t->GuestReadBytes() > (2u<<20)) return {};
    return GuestMemoryRange{t->address,t->GuestReadBytes()};
}

// Before the first bounce both cube bindings are constant zero. Later
// bounces sample the entire previous radiance atlas and its 32² companion.
// The ISA supplies an explicit face (including the parent cube index), so
// these are array views, not an implicit direction-to-face lookup.
inline bool PreviousBounce(std::span<const U,8> d, U slot, Format format) {
    if ((d[3]>>28)!=11u || (d[5]&8191u) || d[6] || d[7]) return false;
    if (format==Format::R8Unorm)
        return d[3]==0xb4800000u && !(d[2]&0x0fffffffu) && !(d[4]&8191u) &&
               (d[5]&0x03ffffffu)==(5u<<13);
    if (format!=Format::Rg11b10Float || (d[1]&0x3ff00000u)!=0x1c700000u) return false;
    const U count=(d[4]&8191u)+1;
    const U width=(d[2]&16383u)+1;
    const U height=((d[2]>>14)&16383u)+1;
    const U pitch=((d[4]>>13)&16383u)+1;
    if (width!=height || pitch!=width || (d[5]&0x03ffffffu)!=((count*6u-1u)<<13)) return false;
    if (!slot) {
        const U levels=((d[3]>>16)&15u)+1;
        return (d[3]&0xfff0ffffu)==0xb2d0032eu && FindDirectReflectionAtlas(width,levels,count);
    }
    return width==32 && d[3]==0xb0d0032eu &&
           (FindDirectReflectionAtlas(64,7,count) || FindDirectReflectionAtlas(128,8,count));
}

inline bool ShadowPages(std::span<U> flat, U pitch, GuestMemoryRange image,
                        std::span<const GuestMemoryRange> mapped, U slot=2) {
    constexpr Q page = 65536;
    if (slot<2 || slot>3 || flat.size() != K::words || !pitch || pitch % 256 || !image.size ||
        image.size % page || image.size/page > K::mask_count*32) return false;
    auto mask = flat.subspan(K::ShadowMask(slot)+1,K::mask_count);
    std::ranges::fill(mask,0u);
    flat[K::ShadowMask(slot)] = pitch/256;
    for (const auto& r : mapped) {
        const Q offset = r.address - image.address;
        if (offset >= image.size || r.size > image.size - offset || (offset|r.size)%page) return false;
        for (Q n=offset/page; n<(offset+r.size)/page; ++n) mask[n/32] |= 1u << (n%32);
    }
    return true;
}

template<class Read>
inline std::optional<Formats> Bind(Registers regs, std::span<U> flat, Read read, const GuestMemoryMap* map,
                                   U side, std::string* error = nullptr) {
    auto reject = [error](const char* reason, int slot = -1) -> std::optional<Formats> {
        if (error) {
            *error = std::string("Direct reflection rejected ") + reason;
            if (slot >= 0) *error += " at slot " + std::to_string(slot);
        }
        return {};
    };
    if (flat.size() != K::words || (side != 64 && side != 128) ||
        (regs[1] & 0xffffff00u) != (16u<<16) || regs[2] != K::params_words/4 ||
        regs[3] != 0x20077facu || !std::ranges::equal(regs.subspan<4,4>(),K::inline_samplers[0]))
        return reject("registers");
    auto valid = [](GuestMemoryRange r) {
        return r.address && !(r.address & 3) && r.size && r.size < kLiverpoolGpuAddressLimit &&
               r.address <= kLiverpoolGpuAddressLimit - r.size;
    };
    std::ranges::copy(regs,flat.begin());
    const auto pair = [regs](U n) { return regs[n] | (Q{regs[n+1]}<<32); };
    const GuestMemoryRange tables[] = {
        {regs[0] | (Q{regs[1]&255u}<<32), K::params_words*4},
        {pair(8),K::image_count*32}, {pair(10),32}, {pair(12),64},
    };
    constexpr U base[] = {K::params,K::images,K::samplers,K::targets};
    for (U i=0; i<4; ++i) {
        const auto& t = tables[i];
        if (!valid(t) || !read(t.address,std::as_writable_bytes(flat.subspan(base[i],t.size/4))))
            return reject("input table",i);
    }
    const auto extent = flat.subspan<K::params+K::bounds,4>();
    if (!std::ranges::equal(extent,std::array<U,4>{side,side,6,0})) return reject("face extent");
    auto rgb = flat.subspan<K::targets,8>();
    auto distance = flat.subspan<K::targets+8,8>();
    const auto color = cube_copy::Select(rgb,0,0,{side,side==64 ? 6u : 7u,1,true,true});
    if (!color || !valid(*color)) return reject("color cube");
    const auto depth = Distance(distance,side);
    if (!depth || !valid(*depth) || cube_copy::Overlap(map,*color,*depth)) return reject("distance cube");
    auto conflicts = [&](GuestMemoryRange r) {
        return cube_copy::Overlap(map,*color,r) || cube_copy::Overlap(map,*depth,r);
    };
    for (const auto& t : tables) if (conflicts(t)) return reject("output aliases table");

    std::ranges::fill(flat.subspan<K::mask>(),0u);
    Formats formats{};
    for (U i=0; i<K::image_count; ++i) {
        auto d = flat.subspan(K::images+8*i,8).first<8>();
        const auto type = ImageType(i);
        // The single-plane material uses the same array load as the
        // multi-plane variant. Expose exactly one slice without changing
        // its pitch, tiling, channel selection or backing allocation.
        if (i==10 && (d[3]>>28)==9) {
            if ((d[1]&0x3fffff00u)!=0x1c600000u || d[3]!=0x94d003acu ||
                (d[4]&8191u) || d[5] || d[6] || d[7]) return reject("material plane",i);
            d[3] |= 0x40000000u;
        }
        const U shape = d[3] >> 28;
        auto format = DecodeMetalGuestFloatTextureFormat(d[1]);
        if (K::Scalar(i)==direct::ImageScalar::UInt) {
            const U expected = i==11 ? 0x10100000u : 0x10400000u;
            if ((d[1]&0x3ff00000u)!=expected) return reject("index texture",i);
            format = i==11 ? Format::R8Uint : Format::R32Uint;
        }
        if (!format || (d[1]&0xfff00u) || HasReservedTextureSelector(d[3]) ||
            !IsAddressableMetalGuestTexture(MetalGuestTextureAddress(d[0],d[1]))) return reject("sample descriptor",i);
        if ((i<2 && !PreviousBounce(d,i,*format)) ||
            (i>=2 && shape != (type==Type::Texture2DArray ? 13u : type==Type::Texture3D ? 10u : 9u)))
            return reject("sample shape",i);
        if (i==1 && (d[4]&8191u)!=(flat[K::images+4]&8191u))
            return reject("mismatched bounce pair",i);
        if (type==Type::Texture2DArray && MetalGuestArrayBackingLayers(d) > kMaxMetalGuestArrayLayers)
            return reject("sample layers",i);
        bool oversized = false;
        const auto* t = DecodeMetalGuestTextureCached(d,*format,type,&oversized);
        if (!t || oversized || t->mips.empty() || !t->layers || t->sample_count != 1 || t->min_lod_fixed ||
            (IsSparsePrtLayout(t->layout) && i!=2 && i!=3)) return reject("sample layout",i);
        const GuestMemoryRange r{t->address,t->GuestReadBytes()};
        if (!valid(r) || conflicts(r)) return reject("sample extent or overlap",i);
        if (i==2 || i==3) {
            if (*format!=Format::R16Unorm && !(i==3 && *format==Format::R8Unorm && !IsSparsePrtLayout(t->layout)))
                return reject("shadow channels",i);
            if (map && !map->IsValidMapping(r.address,r.size)) {
                // Preserve TFE separately from texels. Missing pages are zero
                // in a dense snapshot, indistinguishable from valid depth 0.
                if (*format!=Format::R16Unorm || t->layout!=MetalGuestTextureLayout::Depth2DThinPrt256 || t->mips.size()!=1 ||
                    t->layers!=1 || t->mips.front().guest_offset ||
                    !ShadowPages(flat,t->mips.front().pitch_blocks,r,map->MappedRanges(r.address,r.size),i))
                    return reject("shadow residency",i);
            }
        }
        formats[i] = *format;
    }
    auto samplers = flat.subspan<K::samplers,4*K::sampler_count>();
    for (U i=0; i<K::inline_samplers.size(); ++i)
        std::ranges::copy(K::inline_samplers[i],samplers.begin() + 4*(i+2));
    for (U i=0; i<K::sampler_count; ++i) {
        const auto words = samplers.subspan(4*i,4).first<4>();
        if ((words[0]&0x0ffff000u) || (words[1]&0xff000000u) || (words[2]&0x300fc000u) ||
            (words[3]&0x3fffffffu) || (words[1]&0xfffu) > ((words[1]>>12)&0xfffu))
            return reject("sampler bits",i);
        const auto decoded = DecodeMetalGuestSampler(words,false,false);
        if (!decoded || decoded->depth_compare || decoded->reduction!=MetalGuestReduction::WeightedAverage)
            return reject("sampler",i);
    }
    return formats;
}

inline bool Refresh(const MetalShaderInputMemory& mem, Registers regs, std::span<U> flat, U side,
                    const Formats& expected, std::string* err = nullptr) {
    const auto bound = Bind(regs,flat,[&](auto a,auto b){return mem.Read(a,b);},&mem.map,side,err);
    return bound && *bound == expected;
}

inline std::optional<MetalVerifiedComputeProgram> Compile(
        const MetalGuestComputeDispatch& d, const MetalGuestShader& shader, MetalTessellationMslStage& msl,
        const MetalShaderInputReader& read, std::string& error) {
    if (!Supports(d) || !read) { error = "Direct reflection needs a complete six-face grid"; return {}; }
    const U side = d.group_count[0]*8;
    std::array<U,K::words> snapshot{};
    const auto bound = Bind(d.user_data,snapshot,read,nullptr,side,&error);
    if (!bound) return {};
    const auto kernel = direct::CompileReflection(shader.code);
    if (!kernel) { error = "Direct reflection cannot prove lighting shader"; return {}; }
    MetalVerifiedComputeProgram out{};
    out.workgroup_size = d.workgroup_size;
    out.pgm_rsrc1 = d.pgm_rsrc1;
    out.pgm_rsrc2 = d.pgm_rsrc2;
    auto& stage = out.stage;
    auto& program = stage.program;
    program.gcn = shader.code;
    program.resources1 = d.pgm_rsrc1;
    program.resources2 = d.pgm_rsrc2;
    program.orb_hash = shader.hash;
    msl.shader.entry_point = "armgt_direct_reflection";
    msl.shader.source = kernel->source;
    msl.resources.push_back({Kind::StorageBuffer,0,0,0,{},1});
    for (U j=0; j<2; ++j) {
        msl.resources.push_back({Kind::StorageTexture,0,16+j,j,{},1,false,true});
        stage.images.push_back({0,16+j,K::targets+8*j,j ? Format::R32Float : Format::Rg11b10Float,
                                Type::Texture2DArray,{},false,true});
    }
    for (U j=0; j<K::image_count; ++j) {
        msl.resources.push_back({Kind::Texture,0,18+j,2+j,{},1});
        stage.images.push_back({0,18+j,K::images+8*j,(*bound)[j],ImageType(j)});
    }
    for (U j=0; j<K::sampler_count; ++j) {
        const U binding = 18+K::image_count+j;
        msl.resources.push_back({Kind::Sampler,0,binding,j,{},1});
        stage.samplers.push_back({.descriptor_set=0, .descriptor_binding=binding,
            .source=K::samplers+4*j, .depth_comparison=false, .lowered_2d_addressing=false});
    }
    auto& srt = stage.srt.emplace();
    srt.flat_buffer = MetalVerifiedShaderSrt::Binding{0,0,{}};
    srt.dword_count = K::words;
    srt.refresh = [side,expected=*bound](const auto& mem,auto regs,auto flat,auto& err) {
        if (Refresh(mem,regs,flat,side,expected,&err)) return true;
        if (err.empty()) err = "Direct reflection material changed";
        return false;
    };
    program.matches_specialization = [side,expected=*bound](const auto& mem,const auto& prog) {
        if (prog.Resources2()!=0xb9cu) return false;
        std::array<U,K::words> flat{};
        return Refresh(mem,prog.UserData(),flat,side,expected);
    };
    return out;
}
} // namespace armgt::metal::reflection
