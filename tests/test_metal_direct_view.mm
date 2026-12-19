#include "metal_direct_array_access.h"
#include "metal_direct_readonly_depth.h"
#include "metal_direct_image_view.h"
#include "metal_direct_mip.h"
#include "metal_direct_cube_view.h"
#include "metal_direct_inline_color.h"
#include "metal_direct_atlas_fixture.h"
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

void CheckOrderedShadow(id<MTLDevice> device) {
    constexpr unsigned side = 256, bytes = side*side*4, layers = kMetalDirectShadowLayers, pad = 256;
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
        width:side height:side mipmapped:NO];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = layers;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    desc.storageMode = MTLStorageModePrivate;
    auto depth = [device newTextureWithDescriptor:desc];
    auto source = [device newBufferWithLength:bytes+pad options:MTLResourceStorageModeShared];
    auto guest = [device newBufferWithLength:bytes+pad options:MTLResourceStorageModeShared];
    auto out = [device newBufferWithLength:layers*bytes options:MTLResourceStorageModeShared];
    auto queue = [device newCommandQueue];
    auto cb = [queue commandBuffer];
    ARMGT_CHECK(depth && source && guest && out && cb);
    auto* words = reinterpret_cast<Word*>(static_cast<std::byte*>(source.contents)+pad);
    for (unsigned i=0; i<side*side; ++i) words[i] = 0x3f000000u + i;
    auto writer = [cb blitCommandEncoder];
    [writer copyFromBuffer:source sourceOffset:pad toBuffer:guest destinationOffset:pad size:bytes];
    [writer endEncoding];
    ARMGT_CHECK(!EncodeDirectShadowSlice(cb,guest,pad+4,depth,0));
    ARMGT_CHECK(!EncodeDirectShadowSlice(cb,guest,pad,depth,layers));
    for (unsigned j=0; j<layers; ++j) ARMGT_CHECK(EncodeDirectShadowSlice(cb,guest,pad,depth,j));
    auto reader = [cb blitCommandEncoder];
    for (unsigned j=0; j<layers; ++j)
        [reader copyFromTexture:depth sourceSlice:j sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                     sourceSize:MTLSizeMake(side,side,1) toBuffer:out destinationOffset:j*bytes
             destinationBytesPerRow:side*4 destinationBytesPerImage:bytes];
    [reader endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    ARMGT_CHECK(cb.status == MTLCommandBufferStatusCompleted);
    const auto layout = DescribeMetalDepthBacking({0x10000,side,side,MetalGuestTextureFormat::Depth32,0},bytes,layers);
    ARMGT_CHECK(layout);
    std::vector<std::byte> expected(bytes);
    for (unsigned j=0; j<layers; ++j) {
        ARMGT_CHECK(layout->Detile(layout->mips.front(),std::as_bytes(std::span(words,side*side)),expected,j));
        ARMGT_CHECK(!std::memcmp(expected.data(),static_cast<std::byte*>(out.contents)+j*bytes,bytes));
    }
}

void CheckShadowInit() {
    constexpr std::uint64_t base = 0x200000000ull, n = metal::DirectShadowInit::stride;
    MetalGuestDepthSurface depth{base, 256, 256, MetalGuestTextureFormat::Depth32, 0};
    metal::DirectShadowInit init;
    MetalDepthContents writes;
    const auto covers = [&](GuestMemoryRange r) { return init.Covers(depth,n,r,writes,37); };
    init.Set({0,2},true,37);
    ARMGT_CHECK(!covers({base,n}));
    writes.Initialize({0,3});
    ARMGT_CHECK(covers({base,2*n}) && covers({base+n,n}) && !covers({base,3*n}));
    ARMGT_CHECK(!covers({base+1,n}) && !covers({base,n-1}) && !covers({base,0}));
    ARMGT_CHECK(!covers({base+6*n,n}) && !covers({base-n,n}));
    init.Set({1,1},false);
    ARMGT_CHECK(covers({base,n}) && !covers({base,2*n}));
    writes.Initialize({0,10});
    init.Set({0,10},true,37);
    ARMGT_CHECK(covers({base,10*n}) && !covers({base,11*n}));
    ARMGT_CHECK(!init.Covers(depth,n,{base,n},writes,0));
    init.Set({9,1},true,38);
    ARMGT_CHECK(!covers({base,n}) && !init.Covers(depth,n,{base,10*n},writes,38));
    ARMGT_CHECK(init.Covers(depth,n,{base+9*n,n},writes,38));
    init.Set({0,1},true,37);
    depth.format = MetalGuestTextureFormat::Depth16;
    ARMGT_CHECK(!covers({base,n}));
}

void CheckSparseDepthRetirement() {
    constexpr std::uint64_t base = 0x200000000ull, tile = 65536, bytes = 4 * tile;
    MetalGuestDepthSurface depth{base, 512, 256, MetalGuestTextureFormat::Depth16, 6};
    GuestMemoryMap map;
    const auto retire = [&](GuestMemoryRange changed, std::uint64_t extent = bytes) {
        return metal::DirectRetireSparseDepth(map, depth, bytes, extent, changed);
    };
    map.MarkGpuWritten(base + 3 * tile, tile);
    ARMGT_CHECK(!retire({base, tile}));
    map.ClearSubresourceGpuWritten(base + 3 * tile, tile);
    ARMGT_CHECK(retire({base, tile}) && retire({base + 3 * tile, tile}));
    ARMGT_CHECK(!retire({base - tile, tile}) && !retire({base + bytes, tile}));
    ARMGT_CHECK(!retire({base, tile}, bytes * 2) && !retire({base, 0}));
    depth.tile_mode = 0;
    ARMGT_CHECK(!retire({base, tile}));
}

void CheckShadowFills() {
    constexpr std::uint64_t base = 0x200000000ull;
    constexpr auto bytes = metal::DirectHtileFills::bytes;
    constexpr Word clear = 0xfffffff0u;
    auto path = (std::filesystem::temp_directory_path() / "armgt_shadow_fill_XXXXXX").string();
    const int fd = ::mkstemp(path.data());
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, 4 * bytes) == 0);
    GuestMemoryMap map;
    const auto status = map.MapRegion(0, base, 4 * bytes, 0, 3, path.c_str(), false);
    ::close(fd);
    ::unlink(path.c_str());
    ARMGT_CHECK(status == Status::Ok);
    MetalDepthContents restore;
    restore.Initialize({2, 2});
    metal::DirectHtileFills proof;
    const auto check = [&](bool allow = true) {
        return proof.Verify(map, base, clear, restore, [&](GuestMemoryRange r) {
            return allow || r.address != base + 3 * bytes;
        });
    };
    std::vector<Word> words(bytes / sizeof(Word), clear);
    ARMGT_CHECK(map.WriteDirect(base + 2 * bytes, words.data(), bytes));
    // CPU backing for the last slice still contains zeros. A fill of any
    // other slice, a conflicting target or a different word cannot cover it.
    proof.pending[1] = clear;
    ARMGT_CHECK(!check());
    proof.pending[3] = 0;
    ARMGT_CHECK(!check());
    proof.pending[3] = clear;
    ARMGT_CHECK(check() && !check(false));
    map.MarkGpuWritten(base + 3 * bytes, bytes);
    ARMGT_CHECK(!check());
    map.ClearGpuWritten(base + 3 * bytes, bytes);
    proof = {};
    ARMGT_CHECK(!check());
    ARMGT_CHECK(map.WriteDirect(base + 3 * bytes, words.data(), bytes) && check());
    words.back() = 0;
    ARMGT_CHECK(map.WriteDirect(base + 2 * bytes, words.data(), bytes) && !check());
}

// The 98 MiB address range spans holes. The reflection kernel reads it
// repeatedly as color; the second cube should not detile 98 MiB again.
void CheckSparseShadowColor(id<MTLDevice> device) {
    constexpr Word side = 7168, size = side * side * 2u, tile = 65536;
    const MetalGuestTexture image{
        .format = MetalGuestTextureFormat::R16Unorm, .type = MetalGuestTextureType::Texture2D,
        .layout = MetalGuestTextureLayout::Depth2DThinPrt256, .address = 0x200000000ull,
        .swizzle = {S::Red, S::Green, S::Blue, S::Alpha},
        .mips = {{0, size, side, side, 1, side}}, .layers = 1,
    };
    auto path = (std::filesystem::temp_directory_path() / "armgt_shadow_XXXXXX").string();
    const int fd = ::mkstemp(path.data());
    ARMGT_CHECK(fd >= 0);
    std::vector<Word> data(tile / sizeof(Word), 0x7ad07ad0u);
    ARMGT_CHECK(::write(fd, data.data(), tile) == tile);
    ::close(fd);
    GuestMemoryMap memory;
    const auto status = memory.MapRegion(0, image.address, tile, 0, 3, path.c_str(), false);
    ::unlink(path.c_str());
    ARMGT_CHECK(status == Status::Ok);
    MetalSampledTextureCache cache(256u << 20);
    std::string error;
    std::size_t budget = 256u << 20;
    auto first = cache.Upload(device, memory, image, budget, error);
    ARMGT_CHECK(first && first.pixelFormat == MTLPixelFormatR16Unorm);
    const auto before = budget;
    cache.AdvanceComputeEpoch();
    auto again = cache.Upload(device, memory, image, budget, error);
    ARMGT_CHECK(again == first && budget == before);
    std::uint16_t pixels[2]{};
    [again getBytes:&pixels[0] bytesPerRow:2 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0];
    [again getBytes:&pixels[1] bytesPerRow:2 fromRegion:MTLRegionMake2D(256, 0, 1, 1) mipmapLevel:0];
    ARMGT_CHECK(pixels[0] == 0x7ad0u && pixels[1] == 0);
    // Even a previously unmapped tile must invalidate the cached view.
    cache.Invalidate(image.address + tile, tile);
    budget = 0;
    ARMGT_CHECK(!cache.Upload(device, memory, image, budget, error));
}

void CheckAtlasCoverage() {
    GuestMemoryMap memory;
    constexpr std::uint64_t first=0x410000000ull;
    for (const auto range : std::array<GuestMemoryRange,4>{{{first+7,11},{first+18,4},{first+27,9},{first+49,8}}})
        memory.MarkGpuWritten(range.address,range.size);
    memory.ClearSubresourceGpuWritten(first+13,3);
    using Coverage=metal::AtlasCoverage;
    for(std::uint64_t begin=0;begin<57;begin+=3) {
        constexpr std::uint64_t end=63;
        const auto captured=memory.GpuWrittenRanges(first+begin,end-begin);
        for(std::uint64_t i=begin;i<end;++i) for(std::uint64_t n=1;n<=end-i;++n) {
            const auto expected=memory.IsRangeFullyGpuWritten(first+i,n)?Coverage::Gpu:
                memory.IsSubresourceGpuWritten(first+i,n)?Coverage::Mixed:Coverage::Cpu;
            ARMGT_CHECK(metal::AtlasCoverageAt(captured,{first+i,n})==expected);
        }
    }
}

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

    // The bloom pair is sampled via slot 24, with no layer argument.
    for (Word i = 0; i < 8; ++i) r.words[i] = {direct::WordSource::RootWord, 24+i, 12};
    req.native.width = 480;
    req.native.height = 540;
    req.native.format = MetalGuestTextureFormat::Rg11b10Float;
    req.native.levels = 1;
    req.first_layer = 0;
    req.backing_layers = req.native.layers = 2;
    info.images.assign(2, {0, 1, {.opcode = 32, .dmask = 7, .needs_sampler = true}});
    ARMGT_CHECK(valid());
    info.images.back().instruction.da = true;
    ARMGT_CHECK(!valid());
    info.images.back().instruction.da = false;
    req.first_layer = 1;
    ARMGT_CHECK(!valid());
    req.first_layer = 0;
    req.native.levels = 2;
    ARMGT_CHECK(!valid());
    req.native.levels = 1;
    info.images.front().sampler = direct::kNoResource;
    ARMGT_CHECK(!valid());
    info.images.front().sampler = 1;
    info.images.front().instruction.opcode = 39;
    ARMGT_CHECK(!valid());
    info.images.front().instruction.opcode = 32;
    ARMGT_CHECK(valid());
    --r.words[7].value;
    ARMGT_CHECK(!valid());
}

constexpr std::array<Word, 8> kSurfacePyramid{0x02000000u, 0x1c400000u, 0x703fc1ffu,
                                               0x96890004u, 0x003fe000u, 0, 0, 0};

void CheckSurfacePyramid() {
    for (Word root : {280u, 284u, 288u, 292u}) {
        constexpr std::array<Word, 2> users{0x4000, 0};
        auto words = kSurfacePyramid;
        direct::BindingReader reader;
        reader.extent = [&](Word, direct::ResourceKind kind, Word reg, std::uint64_t a) -> std::optional<std::uint64_t> {
            if (kind != direct::ResourceKind::RootMemory || reg || a != users[0]) return {};
            return (root + 8) * sizeof(Word);
        };
        reader.read = [&](Word, Word reg, std::uint64_t a, std::span<Word> out) -> std::size_t {
            const auto base = users[0] + root * sizeof(Word);
            if (reg || a < base || (a & 3) || a - base + out.size_bytes() > sizeof(words)) return 0;
            std::copy_n(words.begin() + (a - base) / sizeof(Word), out.size(), out.begin());
            return out.size();
        };
        direct::FragmentInfo tap;
        auto& bind = tap.bindings.emplace_back();
        bind.resource = {direct::ResourceKind::Image, 8};
        for (Word i = 0; i < 8; ++i)
            bind.resource.words[i] = {direct::WordSource::RootWord, root + i, 0};
        bind.image = direct::ImageView{direct::ImageKind::D2, direct::ImageScalar::Float};
        tap.images.push_back({0, direct::kNoResource, {.opcode = 1, .dmask = 1}});
        auto p = direct::ResolveBindings(tap.bindings, users, reader);
        const char* issue = nullptr;
        auto plan = MakeMetalDirectImagePlan(tap, p, {}, false, &issue);
        if (!plan) std::fprintf(stderr, "Surface pyramid: %s\n", issue ? issue : "binding");
        ARMGT_CHECK(plan && plan->requirements.size() == 1 && plan->Matches(p));
        const auto& good = plan->requirements.front();
        ARMGT_CHECK(metal::DirectSurfaceMipSample(tap, 0, good));
        ++words[0];
        ARMGT_CHECK(!plan->Matches(direct::ResolveBindings(tap.bindings, users, reader)));
        for (unsigned n = 0; n < 18; ++n) {
            auto req = good;
            auto info = tap;
            auto& i = info.images[0].instruction;
            switch (n) {
            case 0: i.dmask = 3; break;
            case 1: i.opcode = 0; break;
            case 2: i.needs_sampler = true; break;
            case 3: i.da = true; break;
            case 4: i.tfe = true; break;
            case 5: info.images[0].sampler = 0; break;
            case 6: info.images.push_back(tap.images.front()); break;
            case 7: req.native.levels = 9; break;
            case 8: req.words[3] ^= 1u << 12; break;
            case 9: req.words[1] ^= 1u << 8; break;
            case 10: req.words[4] ^= 1u << 13; break;
            case 11: req.words[3] &= ~(31u << 20); break;
            case 12: req.words[3] ^= 1; break;
            case 13: ++info.bindings[0].resource.words[7].value; break;
            case 14: info.bindings[0].resource.words[0].root_sgpr = 2; break;
            case 15: req.native.format = MetalGuestTextureFormat::Depth32; break;
            case 16: req.backing_layers = 2; break;
            case 17:
                for (auto& word : info.bindings[0].resource.words) ++word.value;
                break;
            }
            ARMGT_CHECK(!metal::DirectSurfaceMipSample(info, 0, req));
        }
    }
}

// Keep all ten levels, including the 1x1 tail. Alternate independently
// rendered slices with CPU data, poisoning the CPU copies of GPU levels.
template<class Pixel>
void CheckPyramidUpload(id<MTLDevice> device, const std::array<Word, 8>& words, MetalGuestTextureFormat format,
                        MTLPixelFormat pixel_format, Pixel first) {
    constexpr std::uint64_t base = 0x200000000ull, bytes = 4u << 20;
    const auto image = DecodeMetalGuestTexture(words, format, MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(image && image->mips.size() == 10 && image->GuestReadBytes() <= bytes);
    auto path = (std::filesystem::temp_directory_path() / "armgt_pyramid_XXXXXX").string();
    const auto fd = ::mkstemp(path.data());
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, bytes) == 0);
    GuestMemoryMap memory;
    const auto status = memory.MapRegion(0, base, bytes, 0, 3, path.c_str(), false);
    ::close(fd);
    ::unlink(path.c_str());
    ARMGT_CHECK(status == Status::Ok);
    std::array<MetalGuestTextureSliceSource, 10> sources{};
    const auto pixel = [first](unsigned level) { return first + level; };
    for (unsigned level = 0; level < sources.size(); ++level) {
        const auto& mip = image->mips[level];
        const auto addr = base + mip.guest_offset;
        const auto view = metal::DirectSampleMip(*image, level);
        ARMGT_CHECK(view && view->address == addr && view->GuestReadBytes() == mip.guest_slice_bytes);
        const bool gpu = level == 0 || level == 2 || level == 9;
        std::vector<Pixel> source(mip.guest_slice_bytes / sizeof(Pixel), gpu ? 0 : pixel(level));
        ARMGT_CHECK(memory.WriteDirect(addr, source.data(), mip.guest_slice_bytes));
        if (!gpu) continue;
        memory.MarkGpuWritten(addr, mip.guest_slice_bytes);
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixel_format
            width:mip.width height:mip.height mipmapped:NO];
        d.storageMode = MTLStorageModeShared;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        auto texture = [device newTextureWithDescriptor:d];
        ARMGT_CHECK(texture);
        source.assign(mip.width * mip.height, pixel(level));
        [texture replaceRegion:MTLRegionMake2D(0, 0, mip.width, mip.height)
                   mipmapLevel:0 withBytes:source.data() bytesPerRow:mip.width * sizeof(Pixel)];
        sources[level] = {texture, 0};
    }
    auto queue = [device newCommandQueue];
    auto cmd = [queue commandBuffer];
    std::string error;
    std::size_t remaining = bytes;
    auto mixed = UploadMixedGuestTexture(cmd, memory, *image, sources, remaining, error, true);
    if (!mixed) std::fprintf(stderr, "Pyramid: %s\n", error.c_str());
    ARMGT_CHECK(mixed && mixed.pixelFormat == pixel_format && mixed.mipmapLevelCount == 10);
    MetalDirectImageRequirement req{};
    req.words = words;
    req.backing = image->type;
    req.backing_layers = 1;
    req.native = {direct::ImageKind::D2, direct::ImageScalar::Float, image->format, image->swizzle,
                  512, 256, 1, 10, 1, 1};
    ARMGT_CHECK(MatchesMetalDirectImageView(mixed, req));
    req.native.format = MetalGuestTextureFormat::Rg16Float;
    ARMGT_CHECK(!MatchesMetalDirectImageView(mixed, req));
    [cmd commit];
    [cmd waitUntilCompleted];
    ARMGT_CHECK(cmd.status == MTLCommandBufferStatusCompleted);
    for (unsigned level = 0; level < sources.size(); ++level) {
        const auto& mip = image->mips[level];
        std::vector<Pixel> out(mip.width * mip.height);
        [mixed getBytes:out.data() bytesPerRow:mip.width * sizeof(Pixel)
             fromRegion:MTLRegionMake2D(0, 0, mip.width, mip.height) mipmapLevel:level];
        for (auto value : out) ARMGT_CHECK(value == pixel(level));
    }
    std::puts("[PASS] Direct 10-level pyramid with mixed producers");
}

void CheckHdrPyramid() {
    MetalDirectImageRequirement req{};
    req.words[1] = (12u | (7u << 6)) << 20;
    req.words[3] = 0x90e90fac;
    req.native.format = MetalGuestTextureFormat::Rgba16Float;
    req.native.width = 512;
    req.native.height = 256;
    req.native.levels = 10;
    direct::FragmentInfo info;
    info.bindings.resize(2);
    auto& r = info.bindings[0].resource;
    r.kind = direct::ResourceKind::Image;
    r.word_count = 8;
    for (Word i = 0; i < 8; ++i) r.words[i] = {direct::WordSource::RootWord, 124 + i, 4};
    info.images.push_back({0, 1, {.opcode = 39, .dmask = 7, .needs_sampler = true}});
    const auto valid = [&] { return metal::DirectRootMipSample(info, 0, req); };
    ARMGT_CHECK(valid());
    info.images.push_back({0, 1, {.opcode = 32, .dmask = 7, .needs_sampler = true}});
    ARMGT_CHECK(!valid()); // Another use could depend on an implicit derivative.
    info.images.pop_back();
    // Home water foam: an explicit LOD and the level count of the same chain.
    info.images.push_back({0, 1, {.opcode = 36, .dmask = 7, .needs_sampler = true}});
    info.images.push_back({0, direct::kNoResource, {.opcode = 14, .dmask = 8}});
    ARMGT_CHECK(valid());
    info.images.back().instruction.dmask = 15; // Width/height need their own proof.
    ARMGT_CHECK(!valid());
    info.images.pop_back();
    info.images.back().instruction.dmask = 15;
    ARMGT_CHECK(!valid());
    info.images.pop_back();
    info.images[0].instruction.dmask = 3;
    ARMGT_CHECK(!valid());
    info.images[0].instruction.dmask = 7;
    r.words[7].root_sgpr = 6;
    ARMGT_CHECK(!valid());
    r.words[7].root_sgpr = 4;
    ARMGT_CHECK(valid());
    req.native.width = 256;
    ARMGT_CHECK(!valid());
    req.native.width = 512;
    req.native.levels = 9;
    ARMGT_CHECK(!valid());
    req.native.levels = 10;
    req.words[1] = 12u << 20;
    ARMGT_CHECK(!valid()); // RGBA16 UNORM isn't a half-float backing.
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
    const auto valid = [&] { return metal::DirectRootMipSample(info, 0, req); };
    ARMGT_CHECK(valid());
    req.native.width = req.native.height = 64;
    req.native.levels = 7;
    ARMGT_CHECK(!valid()); // still advertises nine levels
    req.words[3] = 0x92e6002c;
    ARMGT_CHECK(valid());
    req.native.height = 32;
    ARMGT_CHECK(!valid());
    req.native.height = 64;
    req.words[3] ^= 1u;
    ARMGT_CHECK(!valid());
    req.words[3] = 0x90e8002c;
    req.native.width = 256;
    req.native.levels = 9;
    req.native.height = 128;
    ARMGT_CHECK(valid());
    req.native.width = 360;
    req.native.height = 203;
    ARMGT_CHECK(valid());
    req.native.width = 360;
    req.native.height = 256;
    ARMGT_CHECK(!valid());
    req.native.width = req.native.height = 256;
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
    // sRGB root pyramids (256x128 / 360x203 9-mip and 512x512 4-mip)
    req.native.format = MetalGuestTextureFormat::Rgba8Srgb;
    req.words[1] = (10u | (9u << 6)) << 20;
    req.words[3] = 0x90e80fac;
    req.native.levels = 9;
    req.native.width = 256;
    req.native.height = 128;
    ARMGT_CHECK(valid());
    info.images.back().instruction.dmask = 1;
    ARMGT_CHECK(valid());
    info.images.back().instruction.dmask = 7;
    req.native.width = 360;
    req.native.height = 203;
    ARMGT_CHECK(valid());
    req.native.levels = 4;
    req.words[3] = 0x90e30fac;
    req.native.width = 512;
    req.native.height = 512;
    ARMGT_CHECK(valid());
    req.native.width = 256;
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
    for (auto bc6h : {MetalGuestTextureFormat::Bc6hUfloat, MetalGuestTextureFormat::Bc6hSfloat}) {
        auto hdr = *image;
        hdr.format = bc6h;
        hdr.layout = MetalGuestTextureLayout::Thin2D;
        ARMGT_CHECK(MetalDirectCubeUpload(hdr) && !MetalDirectCubeBacking(hdr));
        hdr.layout = MetalGuestTextureLayout::ThinPrt;
        ARMGT_CHECK(!MetalDirectCubeUpload(hdr));
    }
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
void CheckMixedImageSlice() {
    // A six-face reflection cube with guest padding for eight faces.
    std::array<Word, 8> words{0x1000, (6u << 20) | (7u << 26), 255 | (255u << 14),
        (11u << 28) | (13u << 20) | (1u << 25) | (8u << 16) | 0x3acu, 255u << 13, 5u << 13};
    const auto cube = DecodeMetalGuestTexture(words, MetalGuestTextureFormat::Rg11b10Float,
                                              MetalGuestTextureType::Texture2DArray);
    ARMGT_CHECK(cube && MetalDirectCubeBacking(*cube) && cube->layers == 6 && cube->mips.size() == 9);
    auto slice = MetalMixedImageSlice(*cube);
    for (unsigned level : {1u, 5u, 8u, 0u}) {
        const auto& mip = cube->mips[level];
        for (unsigned face : {0u, 5u, 1u}) {
            SelectMetalMixedImageSlice(slice, *cube, mip, face);
            ARMGT_CHECK(slice.type == MetalGuestTextureType::Texture2D && slice.layers == 1 &&
                        slice.guest_first_layer == face && slice.mips.size() == 1 &&
                        slice.format == cube->format && slice.layout == cube->MipLayout(mip) &&
                        slice.address == cube->address && slice.mips.front().width == (256u >> level) &&
                        slice.mips.front().guest_offset == mip.guest_offset + face * cube->GuestLayerBytes(mip));
        }
    }
}

void CheckSmallComputeCubeJoin(id<MTLDevice> device, unsigned side) {
    constexpr std::uint64_t base = 0x200000000ull;
    const std::array<Word, 8> words{Word(base >> 8), (6u << 20) | (7u << 26),
        (side - 1u) | ((side - 1u) << 14),
        (11u << 28) | (13u << 20) | 0x3acu,
        (side - 1u) << 13, 5u << 13};
    const auto image = DecodeMetalGuestTexture(words, MetalGuestTextureFormat::Rg11b10Float,
                                              MetalGuestTextureType::Texture2DArray);
    ARMGT_CHECK(image && MetalDirectSmallComputeCube(*image));
    auto invalid = *image;
    --invalid.layers;
    ARMGT_CHECK(!MetalDirectSmallComputeCube(invalid));
    invalid = *image;
    ++invalid.mips.front().pitch_blocks;
    ARMGT_CHECK(!MetalDirectSmallComputeCube(invalid));
    constexpr std::uint64_t allocation = 1u << 20;
    auto path = (std::filesystem::temp_directory_path() / "armgt_join_faces_XXXXXX").string();
    const auto fd = ::mkstemp(path.data());
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, allocation) == 0);
    GuestMemoryMap memory;
    const auto status = memory.MapRegion(0, base, allocation, 0, 3, path.c_str(), false);
    ::close(fd);
    ::unlink(path.c_str());
    ARMGT_CHECK(status == Status::Ok);
    const auto& mip = image->mips.front();
    const auto stride = image->GuestLayerBytes(mip);
    const auto pixel = [](unsigned face) -> Word { return 0x781e03c0u + face; };
    std::array<MetalGuestTextureSliceSource, 6> producers{};
    std::vector<Word> raw(side * side);
    for (unsigned f = 0; f < producers.size(); ++f) {
        // CPU backing is intentionally wrong. Every face has a separate,
        // matching GPU producer, and none may read the poison.
        const auto address = image->address + mip.guest_offset + f * stride;
        std::ranges::fill(raw, 0x12345678u);
        ARMGT_CHECK(memory.WriteDirect(address, raw.data(), stride));
        memory.MarkGpuWritten(address, stride);
        auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
            width:side height:side mipmapped:NO];
        descriptor.storageMode = MTLStorageModeShared;
        descriptor.usage = MTLTextureUsageShaderRead;
        auto source = [device newTextureWithDescriptor:descriptor];
        ARMGT_CHECK(source);
        std::ranges::fill(raw, pixel(f));
        [source replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:0
                   withBytes:raw.data() bytesPerRow:4 * side];
        producers[f] = {source, 0, 0};
    }
    auto q = [device newCommandQueue];
    auto cmd = [q commandBuffer];
    // The consumer arrives while all six private faces are still pending on
    // this command buffer. No commit or CPU synchronization between encoders.
    auto writer = [cmd blitCommandEncoder];
    ARMGT_CHECK(writer);
    for (auto& plane : producers) {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
            width:side height:side mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        auto face = [device newTextureWithDescriptor:desc];
        ARMGT_CHECK(metal::DirectInlineColorWriter(true, false, false, cmd, cmd, face));
        [writer copyFromTexture:plane.texture toTexture:face];
        plane = {face, 0, 0};
    }
    [writer endEncoding];
    std::string error;
    std::size_t remaining = allocation;
    auto joined = UploadMixedGuestTexture(cmd, memory, *image, producers, remaining, error, true, 1u,
        MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView);
    if (!joined) std::fprintf(stderr, "Compute cube: %s\n", error.c_str());
    ARMGT_CHECK(joined && joined.arrayLength == 6 && joined.mipmapLevelCount == 1);
    constexpr NSUInteger row = 256;
    auto out = [device newBufferWithLength:row * side * 6 options:MTLResourceStorageModeShared];
    auto blit = [cmd blitCommandEncoder];
    ARMGT_CHECK(out && blit);
    for (unsigned f = 0; f < 6; ++f) {
        [blit copyFromTexture:joined sourceSlice:f sourceLevel:0
            sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(side, side, 1)
            toBuffer:out destinationOffset:row * side * f destinationBytesPerRow:row
            destinationBytesPerImage:row * side];
    }
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    ARMGT_CHECK(cmd.status == MTLCommandBufferStatusCompleted);
    const auto* b = static_cast<const Word*>(out.contents);
    for (unsigned f = 0; f < 6; ++f) for (unsigned y = 0; y < side; ++y)
        for (unsigned x = 0; x < side; ++x) ARMGT_CHECK(b[(f * side + y) * (row / 4) + x] == pixel(f));
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(image->address + mip.guest_offset, 6 * stride));

    // Reuse a completed CPU template, but never a changed CPU face, the
    // stale copy of a GPU face, or bytes that just switched ownership.
    const auto mixedPixel = [](unsigned face) -> Word {
        if (face == 0) return 0xffffffffu; // packed NaN payloads
        if (face == 2) return 0x00400801u; // subnormals
        return 0x781e03c0u + face;
    };
    MetalMixedCpuTemplate cache;
    auto mixed = producers;
    for (unsigned f : {0u, 1u, 2u, 3u}) {
        mixed[f] = {};
        const auto addr = image->address + mip.guest_offset + f * stride;
        memory.ClearGpuWritten(addr, stride);
        std::ranges::fill(raw, mixedPixel(f));
        ARMGT_CHECK(memory.WriteDirect(addr, raw.data(), stride));
    }
    const auto upload = [&](unsigned pass) {
        auto cb = [q commandBuffer];
        auto budget = std::size_t(allocation);
        auto t = UploadMixedGuestTexture(cb, memory, *image, mixed, budget, error, true, 1,
            MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView, {}, &cache);
        ARMGT_CHECK(t && budget < allocation);
        [cb commit];
        [cb waitUntilCompleted];
        ARMGT_CHECK(cb.status == MTLCommandBufferStatusCompleted);
        ARMGT_CHECK(cache.reused == (pass == 2 ? 4 : pass == 1 ? 2 : 0));
        for (unsigned f = 0; f < 6; ++f) {
            [t getBytes:raw.data() bytesPerRow:4 * side bytesPerImage:4 * side * side
             fromRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:0 slice:f];
            const unsigned expected[] = {0, 9, 2, 4, 5, 8};
            for (auto v : raw) ARMGT_CHECK(v == mixedPixel(pass == 1 ? expected[f] : f));
        }
    };
    upload(0);
    upload(2); // unchanged run, including packed NaN and subnormal bytes
    const auto face = [&](unsigned f) { return image->address + mip.guest_offset + f * stride; };
    std::ranges::fill(raw, pixel(9));
    ARMGT_CHECK(memory.WriteDirect(face(1), raw.data(), stride));
    memory.MarkGpuWritten(face(3), stride);
    mixed[3] = producers[4];
    mixed[4] = producers[5];
    memory.ClearGpuWritten(face(5), stride);
    mixed[5] = {};
    std::ranges::fill(raw, pixel(8));
    ARMGT_CHECK(memory.WriteDirect(face(5), raw.data(), stride));
    upload(1);
    // A cached CPU plane without a current CPU or GPU source must reject.
    memory.MarkGpuWritten(face(0), stride);
    auto reject = [q commandBuffer];
    remaining = allocation;
    ARMGT_CHECK(!UploadMixedGuestTexture(reject, memory, *image, mixed, remaining, error, true, 1,
        MTLTextureUsageShaderRead, {}, &cache));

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

void CheckReflectionPrefix() {
    // The view starts in the middle of an atlas. Guest mip offsets must
    // include its original first face, not the start of the allocation.
    for (const auto& atlas : reflection_test::atlases) {
        constexpr unsigned first = 42;
        const unsigned side = atlas.side, end = atlas.Faces() - 1;
        MetalDirectImageRequirement req{};
        req.words = {0x4000, 0x1c700000, 0x70000000 | (side-1) | ((side-1)<<14),
            0xb2d0032e | ((atlas.levels-1)<<16), ((side-1)<<13) | (atlas.cubes-1),
            first | (end<<13)};
        auto& s = req.native;
        s.width = s.height = side;
        s.levels = atlas.levels;
        s.samples = s.layers = s.depth = 1;
        s.kind = direct::ImageKind::CubeArray;
        s.scalar = direct::ImageScalar::Float;
        s.format = MetalGuestTextureFormat::Rg11b10Float;
        req.backing = MetalGuestTextureType::Texture2DArray;
        req.first_cube_only = true;
        req.first_layer = first;
        req.backing_layers = atlas.Faces()-first;
        const auto decoded = DecodeMetalGuestTexture(req.words, s.format, req.backing);
        ARMGT_CHECK(decoded);
        req.address = decoded->address;
        req.guest_bytes = decoded->GuestReadBytes();
        s.swizzle = decoded->swizzle;
        metal::DirectCubeView view;
        ARMGT_CHECK(view.Describe(req));
        using Q = std::uint64_t;
        Q mark = 0, extra = 0;
        const auto written = [&](Q a, Q n) {return (mark >= a && mark-a<n) || (extra >= a && extra-a<n);};
        ARMGT_CHECK(!view.CpuPrefixWithGpuTail(written));
        for (const auto& mip : decoded->mips) {
            auto start = req.address + mip.guest_offset;
            mark = start + decoded->GuestLayerBytes(mip)*6;
            ARMGT_CHECK(view.CpuPrefixWithGpuTail(written));
            extra = mark-1;
            ARMGT_CHECK(!view.CpuPrefixWithGpuTail(written));
            extra = start;
            ARMGT_CHECK(!view.CpuPrefixWithGpuTail(written));
            extra = 0;
        }
        view.req.first_cube_only = false;
        ARMGT_CHECK(!view.CpuPrefixWithGpuTail(written));
        view.req.first_cube_only = true;
        view.req.array = true;
        ARMGT_CHECK(!view.CpuPrefixWithGpuTail(written));
    }
}

void CheckIrradianceCompanion(id<MTLDevice> device) {
    // R508 car materials: one cube of the unpadded 32^2 BGR irradiance
    // array (one cube per 128^2 reflection probe, 822 layers).
    const auto request = [](unsigned cubes, unsigned first, Word w3) {
        const unsigned end = cubes * 6 - 1;
        MetalDirectImageRequirement req{};
        req.words = {0x4000, 0x1c700000, 0x70000000 | 31u | (31u << 14), w3, (31u << 13) | (cubes - 1),
                     first | (end << 13)};
        auto& s = req.native;
        s.width = s.height = 32;
        s.levels = 1;
        s.samples = s.layers = s.depth = 1;
        s.kind = direct::ImageKind::CubeArray;
        s.scalar = direct::ImageScalar::Float;
        s.format = MetalGuestTextureFormat::Rg11b10Float;
        req.backing = MetalGuestTextureType::Texture2DArray;
        req.first_cube_only = true;
        req.first_layer = first;
        req.backing_layers = cubes * 6 - first;
        if (const auto decoded = DecodeMetalGuestTexture(req.words, s.format, req.backing)) {
            req.address = decoded->address;
            req.guest_bytes = decoded->GuestReadBytes();
            s.swizzle = decoded->swizzle;
        }
        return req;
    };
    metal::DirectCubeView view;
    ARMGT_CHECK(view.Describe(request(137, 42, 0xb0d0032e)));
    ARMGT_CHECK(view.image.layers == 6 && view.levels == 1);
    ARMGT_CHECK(view.Describe(request(137, 0, 0xb0d0032e)));
    ARMGT_CHECK(!metal::DirectCubeView{}.Describe(request(137, 43, 0xb0d0032e)));  // not a cube boundary
    ARMGT_CHECK(!metal::DirectCubeView{}.Describe(request(84, 42, 0xb0d0032e)));   // no matching atlas
    ARMGT_CHECK(!metal::DirectCubeView{}.Describe(request(137, 42, 0xb2d0032e)));  // padded backing
    auto shifted = request(137, 42, 0xb0d0032e);
    shifted.words[5] -= 1u << 13;  // view ends before the allocation
    ARMGT_CHECK(!metal::DirectCubeView{}.Describe(shifted));
    auto whole = request(137, 42, 0xb0d0032e);
    whole.array = true;
    whole.first_cube_only = false;
    ARMGT_CHECK(!metal::DirectCubeView{}.Describe(whole));
    // Home uses DA=1 even for a single padded 64x64 reflection cube.
    auto sky = request(1, 0, 0xb2d6032e);
    sky.words[2] = 0x70000000 | 63u | (63u << 14);
    sky.words[4] = 63u << 13;
    sky.native.width = sky.native.height = 64;
    sky.native.levels = 7;
    sky.first_cube_only = false;
    sky.array = true;
    const auto decoded = DecodeMetalGuestTexture(sky.words, sky.native.format, sky.backing);
    ARMGT_CHECK(decoded);
    sky.address = decoded->address;
    sky.guest_bytes = decoded->GuestReadBytes();
    sky.native.swizzle = decoded->swizzle;
    ARMGT_CHECK(view.Describe(sky) && view.image.layers == 6);
    // R509 Watkins Glen: both road shaders dynamically index 159 probes.
    auto indexed = request(159, 0, 0xb0d0032e);
    indexed.array = true;
    indexed.first_cube_only = false;
    indexed.native.layers = 159;
    ARMGT_CHECK(view.Describe(indexed));
    ARMGT_CHECK(view.image.layers == 954 && view.snapshot_limit == (4u << 20));
    ARMGT_CHECK(metal::DirectMixedIrradianceAtlas(view.image));
    auto trial = request(243, 0, 0xb0d0032e);
    trial.array = true;
    trial.first_cube_only = false;
    trial.native.layers = 243;
    metal::DirectCubeView companion;
    ARMGT_CHECK(companion.Describe(trial));
    ARMGT_CHECK(metal::DirectMixedIrradianceAtlas(companion.image));
    auto bad = companion.image;
    bad.guest_first_layer = 6;
    ARMGT_CHECK(!metal::DirectMixedIrradianceAtlas(bad));
    bad = companion.image;
    --bad.layers;
    ARMGT_CHECK(!metal::DirectMixedIrradianceAtlas(bad));
    bad = companion.image;
    bad.repack_11_11_10 = false;
    ARMGT_CHECK(!metal::DirectMixedIrradianceAtlas(bad));
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
                                                                    width:32 height:32 mipmapped:NO];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = view.image.layers;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
    for (auto mode : {MTLStorageModePrivate, MTLStorageModeShared}) {
        desc.storageMode = mode;
        auto texture = [device newTextureWithDescriptor:desc];
        ARMGT_CHECK(texture && texture.allocatedSize <= view.snapshot_limit);
    }
    auto truncated = indexed;
    truncated.native.layers--;
    ARMGT_CHECK(!metal::DirectCubeView{}.Describe(truncated));
    truncated = indexed;
    truncated.guest_bytes--;
    ARMGT_CHECK(!metal::DirectCubeView{}.Describe(truncated));
    whole.native.layers = 137;
    ARMGT_CHECK(!metal::DirectCubeView{}.Describe(whole));
    // A CPU-written selected cube can sit in front of GPU-written probes.
    ARMGT_CHECK(view.Describe(request(137, 42, 0xb0d0032e)));
    const auto stride = view.image.GuestLayerBytes(view.image.mips[0]);
    const auto start = view.req.address + view.image.mips[0].guest_offset;
    const auto tail = [&](std::uint64_t a, std::uint64_t n) { return start + 6 * stride >= a && start + 6 * stride - a < n; };
    ARMGT_CHECK(view.CpuPrefixWithGpuTail(tail));
}

void CheckWeatherCubeView() {
    // The weather kernel writes 256 visible texels into a 512-texel
    // physical pitch. All six faces must keep that spacing when sampled.
    const auto request = [](unsigned pitch) {
        MetalDirectImageRequirement req{};
        req.words = {0x4000, 0x1c700000, 0x703fc0ff, 0xb0d0032e, (pitch - 1) << 13, 5u << 13};
        auto& s = req.native;
        s.width = s.height = 256;
        s.levels = s.samples = s.layers = s.depth = 1;
        s.kind = direct::ImageKind::Cube;
        s.scalar = direct::ImageScalar::Float;
        s.format = MetalGuestTextureFormat::Rg11b10Float;
        req.backing = MetalGuestTextureType::Texture2DArray;
        req.backing_layers = 6;
        const auto decoded = DecodeMetalGuestTexture(req.words, s.format, req.backing);
        ARMGT_CHECK(decoded && decoded->mips.front().pitch_blocks == pitch);
        req.address = decoded->address;
        req.guest_bytes = decoded->GuestReadBytes();
        s.swizzle = decoded->swizzle;
        return req;
    };
    for (unsigned pitch : {256u, 512u}) {
        auto req = request(pitch);
        metal::DirectCubeView view;
        ARMGT_CHECK(view.Describe(req));
        ARMGT_CHECK(view.levels == 1 && view.image.layers == 6 && view.image.repack_11_11_10);
        ARMGT_CHECK(view.OwnerUnit() == 1);
        ARMGT_CHECK(view.image.GuestLayerBytes(view.image.mips.front()) == pitch * 256u * 4u);
        ARMGT_CHECK(view.req.guest_bytes == pitch * 256u * 4u * 6u);
        req.guest_bytes -= 1;
        ARMGT_CHECK(!view.Describe(req));
        ++req.guest_bytes;
        req.native.layers = 2;
        ARMGT_CHECK(!view.Describe(req));
    }
    ARMGT_CHECK(!metal::DirectCubeView{}.Describe(request(1024)));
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
    // The full-size sky can use a 512-texel physical pitch. The final two
    // faces live beyond the normal 2 MiB view limit and must not alias inputs.
    regs[8] = 511u << 13;
    ARMGT_CHECK(bind() && flat[Kernel::words + 4] == ((511u << 13) | 5u));
    const auto env_base = images[1][0];
    images[1][0] = regs[4] + (2u << 12);
    ARMGT_CHECK(!bind());
    images[1][0] = env_base;
    regs[8] = 1023u << 13;
    ARMGT_CHECK(!bind());
    regs[8] = 511u << 13;
    dispatch.user_data = regs;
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
    CheckShadowInit();
    CheckSparseDepthRetirement();
    CheckShadowFills();
    CheckAtlasCoverage();
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device || !device.hasUnifiedMemory) return 77;
        CheckOrderedShadow(device);
        CheckArrayAccess();
        if (argc == 2 && !std::strcmp(argv[1], "--upload")) CheckSparseShadowColor(device);
        CheckMixedImageSlice();
        CheckSmallComputeCubeJoin(device, 32);
        CheckSmallComputeCubeJoin(device, 64);
        CheckRgPyramid();
        CheckHdrPyramid();
        CheckSurfacePyramid();
        CheckPyramidUpload(device, {0x02000000u, (12u << 20) | (7u << 26), 511u | (255u << 14),
                                  0x90e90fac, 511u << 13}, MetalGuestTextureFormat::Rgba16Float,
                          MTLPixelFormatRGBA16Float, 0x3c00380034003000ull);
        CheckPyramidUpload(device, kSurfacePyramid, MetalGuestTextureFormat::R32Float,
                          MTLPixelFormatR32Float, 0x3e010101u);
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
            CheckWeatherCubeView();
            CheckReflectionPrefix();
            CheckIrradianceCompanion(device);
            CheckWeatherSkyInput();
            CheckBgra(queue,library);
        }
    }
}
