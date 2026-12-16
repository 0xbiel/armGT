#include "metal_direct_array_access.h"
#include "metal_direct_image_view.h"
#include "metal_direct_mip.h"
#include "metal_direct_cube.h"
#include "metal_direct_sky.h"
#include "metal_guest_texture_upload.h"
#include "armgt/guest_memory_map.hpp"
#include "test_check.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <unistd.h>
#include <vector>

namespace {
using namespace armgt;
using S = MetalGuestSwizzle;
using Word = std::uint32_t;

void CheckArrayAccess() {
    MetalDirectImageRequirement req{};
    req.native.width = req.native.height = 256;
    direct::FragmentInfo info;
    info.bindings.resize(2);
    auto& r = info.bindings[0].resource;
    r.kind = direct::ResourceKind::Image;
    r.word_count = 8;
    info.images.push_back({0, 1, {.opcode = 39, .dmask = 7, .needs_sampler = true}});
    const auto valid = [&] { return metal::DirectArrayAccess(info, 0, req); };
    for (Word base : {0u, 24u}) {
        for (Word i = 0; i < 8; ++i) r.words[i] = {direct::WordSource::RootWord, base + i, 12};
        info.images.front().instruction.dmask = base ? 15 : 7;
        for (Word first = 0; first < 6; ++first) {
            req.first_layer = first;
            req.backing_layers = 6 - first;
            ARMGT_CHECK(valid());
        }
        r.words[7].root_sgpr = 10;
        ARMGT_CHECK(!valid());
        r.words[7].root_sgpr = 12;
        ++r.words[6].value;
        ARMGT_CHECK(!valid());
    }
    --r.words[6].value;
    info.images.front().instruction.da = true;
    ARMGT_CHECK(!valid());
    info.images.front() = {0, direct::kNoResource, {.opcode = 0, .dmask = 7}};
    ARMGT_CHECK(!valid());
    for (Word i = 0; i < 8; ++i) r.words[i] = {direct::WordSource::UserSGPR, i};
    ARMGT_CHECK(valid());
}

void CheckRgPyramid() {
    MetalDirectImageRequirement req{};
    req.words[1] = 0x1c500000;
    req.words[3] = 0x90e8002c;
    req.native.format = MetalGuestTextureFormat::Rg16Float;
    req.native.width = req.native.height = 256;
    req.native.levels = 9;
    direct::FragmentInfo info;
    info.bindings.resize(2);
    auto& r = info.bindings[0].resource;
    r.kind = direct::ResourceKind::Image;
    r.word_count = 8;
    for (Word i = 0; i < 8; ++i) r.words[i] = {direct::WordSource::RootWord, 119 + i, 0};
    info.images.push_back({0, 1, {.opcode = 32, .dmask = 3, .needs_sampler = true}});
    const auto valid = [&] { return metal::DirectImplicitMipSample(info, 0, req); };
    ARMGT_CHECK(valid());
    req.native.levels = 8;
    ARMGT_CHECK(!valid());
    req.native.levels = 9;
    r.words[4].root_sgpr = 2;
    ARMGT_CHECK(!valid());
    r.words[4].root_sgpr = 0;
    info.images.push_back({0, 1, {.opcode = 32, .dmask = 1, .needs_sampler = true}});
    ARMGT_CHECK(valid());
    info.images.back().instruction.tfe = true;
    ARMGT_CHECK(!valid());
    info.images.back().instruction.tfe = false;
    req.words[1] = 10u << 20;
    req.words[3] = 0x90e30fac;
    req.native.format = MetalGuestTextureFormat::Rgba8Unorm;
    req.native.levels = 4;
    ARMGT_CHECK(!valid()); // single-channel reduction is not a material sample
    info.images.back().instruction.dmask = 7;
    ARMGT_CHECK(!valid());
    for (auto& op : info.images) op.instruction.auxiliary_bit = true;
    ARMGT_CHECK(valid());
    info.images.back().instruction.opcode = 36;
    ARMGT_CHECK(!valid());
    info.images.back().instruction.opcode = 32;
    req.native.levels = 3;
    ARMGT_CHECK(!valid());
    req.native.levels = 4;
    req.words[3] |= 1u << 12;
    ARMGT_CHECK(!valid());
}

constexpr auto kPixel = MTLPixelFormatRGBA8Unorm;
constexpr auto kFaces = R"MSL(
#include <metal_stdlib>
using namespace metal;
constant float3 directions[] = {
    float3(1,0,0), float3(-1,0,0), float3(0,1,0),
    float3(0,-1,0), float3(0,0,1), float3(0,0,-1)
};
kernel void check_views(texturecube<float> cube [[texture(0)]],
                        texturecube_array<float> arrayView [[texture(1)]],
                        device uint* pixels [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constexpr sampler point(coord::normalized, filter::nearest, address::clamp_to_edge);
    float3 dir = directions[i % 6];
    float4 c = i < 6 ? cube.sample(point, dir, level(0))
                     : arrayView.sample(point, dir, (i - 6) / 6, level(0));
    pixels[i] = as_type<uint>(uchar4(rint(c * 255.0f)));
}
kernel void check_bgra(texture2d<float> bgra [[texture(0)]], texture2d<float> rgba [[texture(1)]],
                       device uint* checks [[buffer(0)]], uint index [[thread_position_in_grid]]) {
    constexpr sampler point(coord::pixel, filter::nearest, address::clamp_to_edge);
    float2 xy = float2(index % 4, index / 4) + 0.5;
    float4 a = bgra.sample(point, xy), b = rgba.sample(point, xy);
    checks[index] = all(a == b) && any(a != 0.0f);
}
)MSL";

Word Color(Word face) {
    return 0xff004020u + (face * 0x00070503u);
}

id<MTLTexture> Populate(id<MTLDevice> device, unsigned layers) {
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kPixel
                                                                   width:4 height:4 mipmapped:NO];
    desc.textureType = MTLTextureType2DArray;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    desc.storageMode = MTLStorageModeShared;
    desc.arrayLength = layers;
    auto texture = [device newTextureWithDescriptor:desc];
    ARMGT_CHECK(texture);
    std::array<Word, 16> texels{};
    for (unsigned i = 0; i < layers; ++i) {
        texels.fill(Color(i));
        [texture replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 slice:i
                     withBytes:texels.data() bytesPerRow:16 bytesPerImage:sizeof(texels)];
    }
    return texture;
}

id<MTLTexture> Upload(id<MTLDevice> device, Word layers, Word tiling) {
    // Exercise the production upload and graphics cache. A manually
    // constructed array can accidentally grant extra view permissions.
    std::array<Word, 8> words{0x1000, 10u << 20, 63 | (63u << 14),
        (11u << 28) | (tiling << 20) | 0xfacu, layers / 6 - 1, (layers - 1) << 13};
    auto image = DecodeMetalGuestTexture(words, MetalGuestTextureFormat::Rgba8Unorm,
                                        MetalGuestTextureType::Texture2DArray);
    ARMGT_CHECK(image && image->layers == layers && image->mips.size() == 1);
    ARMGT_CHECK(MetalDirectCubeUpload(*image) && !MetalDirectCubeBacking(*image));
    auto invalid = *image;
    --invalid.layers;
    ARMGT_CHECK(!MetalDirectCubeUpload(invalid));
    invalid = *image;
    invalid.layout = MetalGuestTextureLayout::ThinPrt;
    ARMGT_CHECK(!MetalDirectCubeUpload(invalid));
    invalid = *image;
    invalid.repack_11_11_10 = true;
    ARMGT_CHECK(!MetalDirectCubeUpload(invalid));
    auto path = (std::filesystem::temp_directory_path() / "armgt_cube_XXXXXX").string();
    const int fd = ::mkstemp(path.data());
    ARMGT_CHECK(fd >= 0);
    const auto stride = image->GuestLayerBytes(image->mips.front());
    ARMGT_CHECK(stride && stride % sizeof(Word) == 0 && image->GuestReadBytes() == stride * layers);
    for (Word i = 0; i < layers; ++i) {
        const std::vector<Word> data(stride / sizeof(Word), Color(i));
        ARMGT_CHECK(::write(fd, data.data(), stride) == static_cast<ssize_t>(stride));
    }
    ::close(fd);
    GuestMemoryMap memory;
    const auto status = memory.MapRegion(0, image->address, image->GuestReadBytes(), 0, 3, path.c_str(), false);
    ::unlink(path.c_str());
    ARMGT_CHECK(status == Status::Ok);
    MetalSampledTextureCache cache(8u << 20);
    cache.SyncRendererWrites(memory);
    std::string error;
    std::size_t budget = 4u << 20;
    auto backing = cache.Upload(device, memory, *image, budget, error, {}, nullptr, false);
    ARMGT_CHECK(backing && (backing.usage & MTLTextureUsagePixelFormatView));
    __unsafe_unretained id<MTLTexture> cached = nil;
    ARMGT_CHECK(cache.PeekCompleteGraphics(device, memory, *image, cached) && backing == cached);
    // A compute-only acquire must not evict an already validated graphics view.
    const auto graphics = cache.GfxEpoch(), compute = cache.Epoch();
    cache.AdvanceComputeEpoch();
    ARMGT_CHECK(cache.GfxEpoch() == graphics && cache.Epoch() != compute);
    ARMGT_CHECK(cache.PeekCompleteGraphics(device, memory, *image, cached) && backing == cached);
    cache.AdvanceEpoch();
    ARMGT_CHECK(cache.GfxEpoch() != graphics);
    ARMGT_CHECK(!cache.PeekCompleteGraphics(device, memory, *image, cached));
    return backing;
}

id<MTLTexture> View(id<MTLTexture> backing, unsigned layers, unsigned width = 4) {
    MetalDirectImageRequirement req{};
    req.backing = MetalGuestTextureType::Texture2DArray;
    req.backing_layers = 6 * layers;
    auto& s = req.native;
    s.format = MetalGuestTextureFormat::Rgba8Unorm;
    s.kind = layers == 1 ? direct::ImageKind::Cube : direct::ImageKind::CubeArray;
    s.scalar = direct::ImageScalar::Float;
    s.width = s.height = width;
    s.depth = s.samples = s.levels = 1;
    s.layers = layers;
    s.swizzle = {S::Red, S::Green, S::Blue, S::Alpha};
    auto view = MakeMetalDirectImageView(backing, req);
    ARMGT_CHECK(view && MatchesMetalDirectImageView(view, req));
    ARMGT_CHECK(MakeMetalDirectImageView(view, req) == view);
    req.first_layer = 1;
    ARMGT_CHECK(!MakeMetalDirectImageView(backing, req));
    req.first_layer = 0;
    s.swizzle[0] = S::Blue;
    ARMGT_CHECK(!MakeMetalDirectImageView(backing, req) && !MatchesMetalDirectImageView(view, req));
    s.swizzle[0] = S::Red;
    ++s.levels;
    ARMGT_CHECK(!MakeMetalDirectImageView(backing, req) && !MatchesMetalDirectImageView(view, req));
    return view;
}
void CheckSkyCubeInput() {
    namespace sky = armgt::metal::sky;
    using Kernel = direct::SkyKernel;
    std::array<Word, 16> regs{0x10000, 16u << 16, 21, 0x20077fac,
        0x1000, 0x1c700000, 0x700fc03f, 0xb2d1032e, 63u << 13, 5u << 13, 0, 0,
        0x20000, 0, 0x30000, 0};
    std::array<std::array<Word, 8>, 5> images{};
    images[0] = {0x2000, 0x1c600000, 0x7c01f, 0xd0d003ac, (31u << 13) | 63, 63u << 13};
    for (Word i = 1; i < 4; ++i) images[i] = {0x3000 + i, 1u << 20, 0, 0x90800000};
    const std::array<Word, 8> cube{0x4000, 0x1c700000, 0x700fc03f, 0xb0d0032e, 63u << 13, 5u << 13};
    images[4] = cube;
    std::array<Word, 12> samplers{9, 0xfff000, 0x02500000, 0, 9, 0xfff000, 0x02500000, 0,
                                 0x24, 0xfff000, 0x02500000, 0};
    std::array<Word, Kernel::params_words> params{};
    std::array<Word, sky::kFlatWords<false>> flat{};
    constexpr std::uint64_t face_table = 0x40000;
    const auto read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        if (address == regs[0] && bytes.size() == sizeof(params)) std::memcpy(bytes.data(), params.data(), bytes.size());
        else if (address == regs[12] && bytes.size() == sizeof(images)) std::memcpy(bytes.data(), images.data(), bytes.size());
        else if (address == regs[14] && bytes.size() == sizeof(samplers)) std::memcpy(bytes.data(), samplers.data(), bytes.size());
        else if (address == face_table && bytes.size() == Kernel::face_words * 4) std::memset(bytes.data(), 0, bytes.size());
        else return false;
        return true;
    };
    const auto bind = [&] { return sky::Bind(regs, flat, read, true); };
    const auto valid = bind();
    ARMGT_CHECK(valid && valid->spec.CubeSampler(2) && !valid->spec.saturate_axes[2]);
    ARMGT_CHECK(std::ranges::equal(cube, std::span(flat).subspan(Kernel::images + 32, 8)));
    const auto view = DecodeMetalGuestTexture(cube, valid->formats[4], MetalGuestTextureType::Texture2DArray);
    ARMGT_CHECK(view && view->layers == 6 && view->mips.size() == 1 && view->repack_11_11_10);
    ARMGT_CHECK((view->swizzle == std::array{S::Red, S::Green, S::Blue, S::One}));
    for (auto [word, mask] : std::array<std::array<Word, 2>, 6>{{
             {1, 1u << 20}, {2, 1}, {3, 1u << 16}, {3, 1u << 25}, {3, 2}, {5, 1u << 13}}}) {
        images[4][word] ^= mask;
        ARMGT_CHECK(!bind());
        images[4] = cube;
    }
    images[4][0] = regs[4] - 1; // different base, overlapping faces
    ARMGT_CHECK(!bind());
    images[4] = cube;
    samplers[8] |= 1u << 28; // cube wrap disabled
    ARMGT_CHECK(!bind());
    samplers[8] = 0x24;
    // Only the exact one-level destination can be inactive. The cached
    // specialization cannot survive a change to an active or disjoint input.
    regs[7] = cube[3];
    images[4][0] = regs[4];
    const auto alias = bind();
    ARMGT_CHECK(alias && alias->spec.inactive_cube && !valid->spec.inactive_cube);
    GuestMemoryMap memory;
    const MetalShaderInputMemory inputs{memory, read};
    const auto refresh = [&] { return sky::Refresh(inputs, regs, flat, true, face_table, alias->spec); };
    ARMGT_CHECK(refresh());
    params[Kernel::cube_mode] = 0x3f800000u;
    ARMGT_CHECK(refresh() && flat[Kernel::params + Kernel::cube_mode] == 0x3f800000u);
    for (Word mode : {0x40000000u, 0x7fc00000u, 0x7f800000u}) {
        params[Kernel::cube_mode] = mode;
        ARMGT_CHECK(!bind() && !refresh());
    }
    params[Kernel::cube_mode] = 0;
    images[4][0]--;
    ARMGT_CHECK(!bind()); // a partial overlap is never a placeholder
    images[4] = cube;
    ARMGT_CHECK(bind() && !refresh());
    images[4] = images[3];
    const auto ordinary = bind();
    ARMGT_CHECK(ordinary && ordinary->spec != valid->spec && ordinary->spec.saturate_axes[2] == 3);
}

void CheckWeatherSkyInput() {
    namespace sky = armgt::metal::sky;
    using Kernel = direct::WeatherSkyKernel;
    std::array<Word, 16> regs{0x10000, 16u << 16, 105, 0x20077fac,
        0x1000, 0x1c700000, 0x700fc03f, 0xb0d0032e, 63u << 13, 5u << 13, 0, 0,
        0x20000, 0, 0x30000, 0};
    std::array<std::array<Word, 8>, Kernel::image_count> images{};
    images[0] = {0x2000, 1u << 20, (31u << 14) | 79, 0xa1300924, (79u << 13) | 39};
    for (Word i = 1; i < 3; ++i)
        images[i] = {0x2000 + i * 0x1000, 0x1c700000, 0x700fc03f, 0xb2d1032e, 63u << 13, 5u << 13};
    for (Word i = 3; i < 16; ++i) images[i] = {0x5000 + i, 1u << 20, 0, 0x90800000};
    images[12] = {0x6000, 0x1c600000, (127u << 14) | 31, 0xd0d003ac, (31u << 13) | 63, 63u << 13};
    images[16] = {0x8000, 0x1c700000, 0x700fc03f, 0xb0d0032e, 63u << 13, 5u << 13};
    std::array<std::array<Word, 4>, Kernel::sampler_count> samplers{};
    samplers.fill({9, 0xfff000, 0x02500000, 0});
    samplers[0] = sky::kEnvironmentSampler;
    samplers[6] = sky::kCubeSampler;
    std::array<Word, Kernel::params_words> params{};
    std::array<Word, sky::kFlatWords<true>> flat{};
    const auto read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        if (address == regs[0] && bytes.size() == sizeof(params)) std::memcpy(bytes.data(), params.data(), bytes.size());
        else if (address == regs[12] && bytes.size() == sizeof(images)) std::memcpy(bytes.data(), images.data(), bytes.size());
        else if (address == regs[14] && bytes.size() == sizeof(samplers)) std::memcpy(bytes.data(), samplers.data(), bytes.size());
        else return false;
        return true;
    };
    const auto bind = [&] { return sky::Bind<true>(regs, flat, read, true); };
    const auto valid = bind();
    ARMGT_CHECK(valid && valid->spec.CubeSampler(0) && valid->spec.CubeSampler(6));
    ARMGT_CHECK(valid->spec.images[0] == direct::ImageKind::D3 && valid->spec.images[12] == direct::ImageKind::D2Array);
    ARMGT_CHECK(std::ranges::equal(images[1], std::span(flat).subspan(Kernel::images + 8, 8)));
    MetalGuestComputeDispatch dispatch{};
    dispatch.workgroup_size = {8,8,1};
    dispatch.group_count = {32,32,6};
    dispatch.user_data = regs;
    ARMGT_CHECK(!sky::SupportsGrid<true>(dispatch));
    const auto small = regs;
    regs[4] = 0x10000;
    regs[6] = 0x703fc0ff;
    regs[8] = 255u << 13;
    dispatch.user_data = regs;
    ARMGT_CHECK(sky::SupportsGrid<true>(dispatch) && !sky::SupportsGrid<false>(dispatch) && bind());
    dispatch.group_count = {8,8,6};
    ARMGT_CHECK(!sky::SupportsGrid<true>(dispatch));
    dispatch.group_count = {32,32,1};
    ARMGT_CHECK((sky::SupportsGrid<true,true>(dispatch) && !sky::SupportsGrid<true>(dispatch)));
    const auto one = [&] { return sky::Bind<true>(regs, flat, read, true, std::nullopt, nullptr, true); };
    for (Word face = 0; face < 6; ++face) {
        params[197] = std::bit_cast<Word>(float(face));
        const auto bound = one();
        ARMGT_CHECK(bound && bound->spec.single_face && flat[Kernel::words+5] == (face | (face << 13)));
        if (face) ARMGT_CHECK(!bind());
    }
    for (float invalid : {-1.f, 0.5f, 6.f}) {
        params[197] = std::bit_cast<Word>(invalid);
        ARMGT_CHECK(!one());
    }
    params[197] = 0;
    regs[6] ^= 1u << 14;
    ARMGT_CHECK(!bind());
    regs = small;
    const auto placeholder = images[10];
    images[10] = {0x9000, 0x1c600000, (63u << 14) | 63, 0xa0d003ac, (63u << 13) | 63};
    const auto volume = bind();
    ARMGT_CHECK(volume && volume->spec.images[10] == direct::ImageKind::D3);
    std::swap(images[10], images[11]);
    ARMGT_CHECK(!bind());
    std::swap(images[10], images[11]);
    images[10] = placeholder;
    for (auto* word : {&regs[2], &params[197], &samplers[0][2], &images[1][3], &images[2][3]}) {
        --*word;
        ARMGT_CHECK(!bind());
        ++*word;
    }
    images[1][0] = regs[4]; // the environment cubes can never overlap the output
    ARMGT_CHECK(!bind());
    images[1][0] = 0x3000;
    images[16][0] = regs[4];
    const auto alias = bind();
    ARMGT_CHECK(alias && alias->spec.inactive_cube);
    params[232] = 0x40000000u;
    ARMGT_CHECK(!bind());
}

void CheckBgra(id<MTLCommandQueue> queue, id<MTLLibrary> library) {
    auto device = queue.device;
    auto fn = [library newFunctionWithName:@"check_bgra"];
    auto pipeline = [device newComputePipelineStateWithFunction:fn error:nil];
    ARMGT_CHECK(pipeline);
    const auto make = [&](MTLPixelFormat format) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:4 height:4 mipmapped:NO];
        d.usage = MTLTextureUsagePixelFormatView | MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        d.storageMode = MTLStorageModePrivate;
        return [device newTextureWithDescriptor:d];
    };
    constexpr std::array selectors{
        std::array{S::Red,S::Green,S::Blue,S::Alpha}, std::array{S::Blue,S::Green,S::Red,S::Alpha},
        std::array{S::One,S::Blue,S::Zero,S::Red}, std::array{S::Green,S::Green,S::Alpha,S::Blue}};
    using F = MetalGuestTextureFormat;
    for (auto storage : {F::Rgba8Unorm, F::Rgba8Srgb, F::Rgb10a2Unorm}) {
        const bool ten_bit = storage == F::Rgb10a2Unorm;
        const bool srgb = storage == F::Rgba8Srgb;
        auto src = make(ten_bit ? MTLPixelFormatBGR10A2Unorm :
                        srgb ? MTLPixelFormatBGRA8Unorm_sRGB : MTLPixelFormatBGRA8Unorm);
        auto ref = make(ten_bit ? MTLPixelFormatRGB10A2Unorm :
                        srgb ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm);
        auto other = make(ten_bit ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatBGR10A2Unorm);
        ARMGT_CHECK(other);
        ARMGT_CHECK(src && ref);
        auto command = [queue commandBuffer];
        const auto clear = [&](id<MTLTexture> tex, MTLClearColor value) {
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = tex;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.colorAttachments[0].clearColor = value;
            [[command renderCommandEncoderWithDescriptor:pass] endEncoding];
        };
        // Same physical bytes from two Metal render passes with opposite R/B order.
        clear(src,MTLClearColorMake(0.75,0.25,0.125,0.5));
        clear(ref,MTLClearColorMake(0.125,0.25,0.75,0.5));
        auto results = [device newBufferWithLength:128*sizeof(Word) options:MTLResourceStorageModeShared];
        auto encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        unsigned count = 0;
        for (auto format : {F::Rgba8Unorm, F::Rgba8Srgb, F::Rgb10a2Unorm}) for (auto channels : selectors) {
            if (ten_bit != (format == F::Rgb10a2Unorm)) continue;
            MetalGuestTexture image{};
            image.type = MetalGuestTextureType::Texture2D;
            image.layers = 1;
            image.format = format;
            image.swizzle = channels;
            auto view = MakeGuestColorSampleView(src,image,0);
            auto expected = MakeGuestColorSampleView(ref,image,0);
            MetalDirectImageRequirement req{};
            req.backing = image.type;
            req.backing_layers = 1;
            auto& sp = req.native;
            sp.kind = direct::ImageKind::D2;
            sp.scalar = direct::ImageScalar::Float;
            sp.width = sp.height = 4;
            sp.depth = sp.levels = sp.layers = sp.samples = 1;
            sp.format = format;
            sp.swizzle = channels;
            ARMGT_CHECK(view && expected && MatchesMetalDirectImageView(expected,req));
            ARMGT_CHECK(!MatchesMetalDirectImageView(view,req));
            ARMGT_CHECK(MatchesMetalDirectBgraColorView(view,src,req));
            ARMGT_CHECK(!MatchesMetalDirectBgraColorView(view,ref,req));
            ARMGT_CHECK(!MatchesMetalDirectBgraColorView(view,other,req));
            ARMGT_CHECK(!MatchesMetalDirectBgraColorView(expected,src,req));
            auto invalid = req;
            invalid.native.format = format == F::Rgba8Srgb ? F::Rgba8Unorm : F::Rgba8Srgb;
            ARMGT_CHECK(!MatchesMetalDirectBgraColorView(view,src,invalid));
            invalid = req;
            invalid.native.swizzle[0] = channels[0] == S::Zero ? S::One : S::Zero;
            ARMGT_CHECK(!MatchesMetalDirectBgraColorView(view,src,invalid));
            invalid = req;
            invalid.native.levels = 2;
            ARMGT_CHECK(!MatchesMetalDirectBgraColorView(view,src,invalid));
            [encoder setTexture:view atIndex:0];
            [encoder setTexture:expected atIndex:1];
            [encoder setBuffer:results offset:count*sizeof(Word) atIndex:0];
            [encoder dispatchThreads:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(16,1,1)];
            count += 16;
        }
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        ARMGT_CHECK(command.status == MTLCommandBufferStatusCompleted && count == (ten_bit ? 64 : 128));
        for (unsigned i=0; i<count; ++i) ARMGT_CHECK(static_cast<const Word*>(results.contents)[i] == 1);
    }
    std::puts("[PASS] 256 Direct BGRA8 and 64 BGR10A2 samples matched canonical RGBA storage");
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device || !device.hasUnifiedMemory) return 77;
        CheckArrayAccess();
        CheckRgPyramid();
        const bool upload = argc == 2 && !std::strcmp(argv[1], "--upload");
        auto single = upload ? Upload(device, 6, 8) : Populate(device, 6);
        auto paired = upload ? Upload(device, 12, 13) : Populate(device, 12);
        auto cube = View(single, 1, upload ? 64 : 4);
        auto array = View(paired, 2, upload ? 64 : 4);

        NSError* failure = nil;
        auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:kFaces]
                                           options:nil error:&failure];
        if (!library) std::fprintf(stderr, "%s\n", failure.localizedDescription.UTF8String);
        ARMGT_CHECK(library);
        auto fn = [library newFunctionWithName:@"check_views"];
        auto pipeline = [device newComputePipelineStateWithFunction:fn error:&failure];
        ARMGT_CHECK(pipeline);
        auto pixels = [device newBufferWithLength:18 * sizeof(Word) options:MTLResourceStorageModeShared];
        auto queue = [device newCommandQueue];
        auto commands = [queue commandBuffer];
        auto encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setTexture:cube atIndex:0];
        [encoder setTexture:array atIndex:1];
        [encoder setBuffer:pixels offset:0 atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(18, 1, 1) threadsPerThreadgroup:MTLSizeMake(18, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
        for (unsigned i = 0; i < 18; ++i) {
            ARMGT_CHECK(static_cast<const Word*>(pixels.contents)[i] == Color(i < 6 ? i : i - 6));
        }
        std::puts("[PASS] Direct cubemap and array views read all 18 face colors");
        if (!upload) {
            CheckSkyCubeInput();
            CheckWeatherSkyInput();
            CheckBgra(queue,library);
        }
    }
}
