// An old 2D color or compute texture can still own the padding of a newly
// written 3D image. Sample the new volume in a real Direct draw before DMA
// reads the original storage, then check every visible and padding byte.
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_direct.hpp"
#include "armgt/metal_guest_texture.hpp"
#include "metal_direct_volume_fixture.h"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using namespace armgt;
using U = std::uint32_t;
using Address = std::uint64_t;
using Code = std::vector<U>;
using Pixels = std::array<U,32*32>;
enum class PriorDepth { None, Local, Retained };
enum class Later { None, Color, Compute, Depth };
struct Case {
    U archives; // 1 = prior color, 2 = prior compute
    PriorDepth prior = PriorDepth::None;
    Later later = Later::None;
};
constexpr Case cases[]{
    {0}, {1}, {2}, {3},
    {3,PriorDepth::None,Later::Color}, {3,PriorDepth::None,Later::Compute},
    {0,PriorDepth::Local}, {3,PriorDepth::Local}, {3,PriorDepth::Local,Later::Depth},
    {0,PriorDepth::Retained}, {3,PriorDepth::Retained}, {3,PriorDepth::Retained,Later::Depth},
};
constexpr Address vs = 0x7201000000ull, ps = vs+256, indices = vs+512, seed = vs+768, clear = vs+2048;
constexpr Address target = vs+4096, table = vs+0x9000, writer = vs+0xa000, volume = vs+4*kPs4PageSize;
constexpr Address depthBytes = 8*kPs4PageSize, stride = depthBytes+4*kPs4PageSize, warm = volume+std::size(cases)*stride;
constexpr Address depthColor = warm+stride, warmDepth = depthColor+stride, mirror = warmDepth+stride;
constexpr U depth = 65, seedColor = 0xffff00bf, voxelColor = 0xff386850;

void Shader(GuestMemoryMap& map, Address a, std::span<const U> words) {
    std::array<std::uint8_t,28> info{'O','r','b','S','h','d','r',1};
    const U packed = U(words.size_bytes()) << 8;
    std::memcpy(info.data()+8,&packed,sizeof(packed));
    ARMGT_CHECK(map.WriteDirect(a,words.data(),words.size_bytes()));
    ARMGT_CHECK(map.WriteDirect(a+words.size_bytes(),info.data(),info.size()));
}

// A single indexed triangle from test_arm64_direct_raster. Start with a
// distinct color so a rejected second draw is visible in the readback.
Code Triangle(Address address, bool hdr) {
    return {
        0xc0047600,0x48,U(vs>>8),U(vs>>40),1,0,
        0xc0047600,0x08,U(seed>>8),U(seed>>40),0,0,
        0xc0017900,0x242,4, 0xc0016900,0x1c5,9, 0xc0026900,0x08e,15,15,
        0xc0016900,0x200,0, 0xc0016900,0x202,0x00cc0010, 0xc0016900,0x1e0,0,
        0xc0066900,0x318,U(address>>8),3,hdr?31u:15u,0,hdr?0x171cu:0x828u,hdr?13u:8u,
        0xc0012600,U(indices),U(indices>>32), 0xc0033500,3,0,3,0,
    };
}

// Full 256x128 D32 attachment and independent color plane.
Code DepthTriangle(Address a, bool write=true) {
    auto cmd = Triangle(depthColor,false);
    auto cb = std::ranges::find(cmd,0x318u);
    cb[2] = 31;
    cb[3] = 511;
    cmd.insert(std::ranges::find(cmd,0xc0033500u),{
        0xc0086900,0x10,0x80000003,0,U(a>>8),0,U(a>>8),0,31|(15<<11),511,
        0xc0016900,0x00b,0x3f800000,0xc0016900,0x000,write?0x61u:0x60u,0xc0016900,0x200,write?0x76u:0x72u});
    cmd.insert(cmd.end(),{
        0xc0086900,0x10,0,0,0,0,0,0,0,0,
        0xc0016900,0x00b,0,0xc0016900,0x000,0,0xc0016900,0x200,0});
    return cmd;
}

void Check(bool enabled) {
    GuestMemoryMap map;
    auto file = (std::filesystem::temp_directory_path() / "armgt_volume_XXXXXX").string();
    const int fd = ::mkstemp(file.data());
    ARMGT_CHECK(fd >= 0 && !::ftruncate(fd,mirror+stride-vs));
    ARMGT_CHECK(map.MapRegion(0,vs,mirror+stride-vs,0,3,file.c_str(),false) == Status::Ok);
    ::close(fd);
    ::unlink(file.c_str());
    const std::vector<std::byte> initial(mirror-volume,std::byte{0x71});
    ARMGT_CHECK(map.WriteDirect(volume,initial.data(),initial.size()));
    constexpr std::array<std::uint16_t,3> ids{0,1,2};
    ARMGT_CHECK(map.WriteDirect(indices,ids.data(),sizeof(ids)));
    Shader(map,vs,Code{0xbeeb03ff,0,0x7e0602ff,0x3f400000,0x7e0802ff,0x3e800000,
        0x7e0a02ff,0xbf400000,0x7d840081,0x00020705,0x7d840082,0x00040905,
        0x7e0a02f2,0xf80008cf,0x05040201,0xbf810000});
    Shader(map,seed,Code{0xbeeb03ff,0,0x7e0002ff,0x3f800000,0x7e020280,0x7e0402ff,
        0x3f400000,0x7e0602f2,0xf800180f,0x03020100,0xbf810000});
    // Sample the center of voxel (3,6,5). Its three distinct channels
    // detect a missing Z coordinate and packed red/blue inversions.
    Shader(map,ps,Code{0xbeeb03ff,0,0x7e0002ff,std::bit_cast<U>(3.5f/13),
        0x7e0202ff,std::bit_cast<U>(6.5f/11),0x7e0402ff,std::bit_cast<U>(5.5f/depth),
        0xf0800f00,0x00400400,0xbf8c0000,0xf800180f,0x07060504,0xbf810000});
    Shader(map,clear,Code{0x7e040280,0x7e060280,0x7e080280,0x7e0a0280,0xf0200f00,0x200,0xbf810000});
    // 13x11x65 occupies 68 KiB in Thick1D. A padded image of this size
    // also exercises lazy preservation with only an older compute owner.
    volume_test::Fixture f;
    f.matrix[1] = (7u<<20)|(7u<<26);
    f.matrix[3] = (10u<<28)|(19u<<20)|0x32e;
    f.matrix[4] = (depth-1)|(15u<<13);
    f.matrix[62] = depth;
    Shader(map,writer,f.guest.code);
    ARMGT_CHECK(map.WriteDirect(table+1024,f.parameters.data(),sizeof(f.parameters)));
    const Code write{
        0xc0027602,0x20c,U(writer>>8),U(writer>>40), 0xc0027602,0x212,f.dispatch.pgm_rsrc1,f.dispatch.pgm_rsrc2,
        0xc0037602,0x207,8,8,1, 0xc0047602,0x240,U(table),U(table>>32),U(table+1024),U(table>>32),
        0xc0031502,2,2,1,1};

    MetalBackendConfig config{.create_window=false};
    config.window_width = config.window_height = 32;
    config.async_shader_compilation = config.async_compute_execution = true;
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config,&map));
    const auto submit = [&](const Code& cmd){ backend.SubmitGfx(cmd.data(),cmd.size(),nullptr,0); };
    const auto download = [&](Address a, std::span<std::byte> out) {
        ARMGT_CHECK(out.size() <= stride);
        submit({0xc0055000,0,U(a),U(a>>32),U(mirror),U(mirror>>32),U(out.size())});
        backend.SynchronizeGuestMemory();
        const auto stats = backend.GetTelemetry();
        ARMGT_CHECK(!stats.graphics_submissions_rejected && !stats.spirv_to_msl_compiles);
        ARMGT_CHECK(map.ReadNonFaulting(mirror,out.data(),out.size()));
    };
    const auto draw = [&](const Code& cmd, U waitFor = 0) {
        Pixels pixels{};
        const auto until = std::chrono::steady_clock::now()+std::chrono::seconds(5);
        do {
            submit(cmd);
            download(target,std::as_writable_bytes(std::span(pixels)));
            if (!waitFor || pixels[8*32+8] == waitFor) return pixels;
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
        } while (std::chrono::steady_clock::now() < until);
        ARMGT_CHECK(false);
    };
    const auto seeded = draw(Triangle(target,false),seedColor);
    ARMGT_CHECK(std::ranges::count(seeded,seedColor) == 192);
    Pixels expected = seeded;
    std::ranges::replace(expected,seedColor,voxelColor);

    // Warm the packed color producer in separate storage and keep a copy
    // for the padding oracle. Conflict cases each draw exactly once.
    std::array<std::byte,8192> color{};
    const auto until = std::chrono::steady_clock::now()+std::chrono::seconds(5);
    do {
        submit(Triangle(warm,true));
        download(warm,color);
        if (!std::ranges::equal(color,std::span(initial).first(color.size()))) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    } while (std::chrono::steady_clock::now() < until);
    ARMGT_CHECK(!std::ranges::equal(color,std::span(initial).first(color.size())));

    const auto writeDepth = [&](Address addr) {
        const auto cmd = DepthTriangle(addr);
        const auto deadline = std::chrono::steady_clock::now()+std::chrono::seconds(5);
        do {
            submit(cmd);
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
            if (map.IsRangeFullyGpuWritten(addr,depthBytes)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
        } while (std::chrono::steady_clock::now() < deadline);
        ARMGT_CHECK(false);
    };
    {
        std::vector<U> colorProof(depthBytes/4);
        const auto deadline = std::chrono::steady_clock::now()+std::chrono::seconds(5);
        do {
            submit(DepthTriangle(warmDepth,false));
            download(depthColor,std::as_writable_bytes(std::span(colorProof)));
            if (std::ranges::count(colorProof,seedColor)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
        } while (std::chrono::steady_clock::now() < deadline);
        ARMGT_CHECK(std::ranges::count(colorProof,seedColor));
    }
    for (U i = 0; i < std::size(cases); ++i) {
        const auto [stale,prior,later] = cases[i];
        const auto addr = volume+i*stride, old = addr+kPs4PageSize;
        f.matrix[0] = U(addr>>8);
        ARMGT_CHECK(map.WriteDirect(table,f.matrix.data(),sizeof(f.matrix)));
        backend.NotifyGuestWrite(table,sizeof(f.matrix));
        auto desc = std::span(f.matrix).first<8>();
        const auto image = DecodeMetalGuestTexture(desc,MetalGuestTextureFormat::Rg11b10Float,
                                                   MetalGuestTextureType::Texture3D);
        ARMGT_CHECK(image && image->GuestReadBytes() == 69632);
        const auto bytes = image->GuestReadBytes();
        auto cmd = Triangle(target,false);
        cmd.insert(cmd.end(),{0xc0107600,8,U(ps>>8),U(ps>>40),0x41,24});
        const auto index = cmd.size();
        cmd.insert(cmd.end(),desc.begin(),desc.end());
        cmd.insert(cmd.end(),{0x3092,0xfff000,0,0,0xc0033500,3,0,3,0});

        std::vector<std::byte> reference(bytes,std::byte{0x71}), actual(bytes);
        const auto before = backend.GetTelemetry().compute_dispatches_encoded;
        // Overlap only the last 4 KiB of the volume. A read-only pass
        // leaves a local allocation. A published D32 write followed by
        // guest replacement leaves old ownership bits in the retained list.
        const auto db = addr+4*kPs4PageSize;
        if (prior == PriorDepth::Local) {
            submit(DepthTriangle(db,false));
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        } else if (prior == PriorDepth::Retained) {
            writeDepth(db);
            backend.NotifyGuestWrite(db,depthBytes);
            ARMGT_CHECK(map.WriteDirect(db,initial.data(),depthBytes));
        }
        ARMGT_CHECK(!map.IsSubresourceGpuWritten(db,depthBytes));
        if (stale & 1) {
            std::ranges::copy(color,reference.begin());
            submit(Triangle(addr,true));
        }
        const Code clearTile{0xc0027602,0x20c,U(clear>>8),U(clear>>40), 0xc0027602,0x212,0xc1,0x990,
            0xc0037602,0x207,8,8,1, 0xc0087602,0x240,U(old>>8),10u<<20,63|(63<<14),0x90800fac,
            0,0,0,0, 0xc0031502,1,1,1,1};
        if (stale & 2) {
            // Clear one 8x8 tile in a 64x64 linear image on another page.
            for (U y = 0; y < 8; ++y) std::fill_n(reference.begin()+kPs4PageSize+y*256,32,std::byte{});
            submit(clearTile);
        }
        submit(write);
        const bool overlap = stale || prior != PriorDepth::None;
        const auto result = draw(cmd,overlap ? 0 : voxelColor);
        ARMGT_CHECK(result == (!overlap || enabled ? expected : seeded));
        ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == before+1+bool(stale&2));
        bool gpu = false;
        ARMGT_CHECK(map.ReadSubresource(addr,actual.data(),bytes,&gpu));
        ARMGT_CHECK(gpu && map.IsRangeFullyGpuWritten(addr,bytes));
        ARMGT_CHECK(std::ranges::equal(actual,std::span(initial).first(bytes)));
        auto shifted = cmd, cropped = cmd;
        ++shifted[index]; // 256-byte offset
        --cropped[index+2]; // same pitch, one column narrower
        ARMGT_CHECK(draw(shifted) == seeded && draw(cropped) == seeded);
        ARMGT_CHECK(draw(cmd) == result && map.IsRangeFullyGpuWritten(addr,bytes));

        // A fresh overlapping producer must invalidate the previously
        // sampled volume even if both older archives still exist.
        if (later != Later::None) {
            if (later == Later::Depth) writeDepth(db);
            else submit(later == Later::Color ? Triangle(addr,true) : clearTile);
            ARMGT_CHECK(draw(cmd) == seeded);
            ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == before+2+(later == Later::Compute));
            continue;
        }
        // This gradient is exactly representable. Truncating half mantissas
        // to six or five bits gives its native R11G11B10 encoding.
        const auto half = [](float x){ return U(std::bit_cast<std::uint16_t>(_Float16(x))); };
        std::array<U,13*11*depth> voxels{};
        for (U j = 0; j < voxels.size(); ++j) {
            voxels[j] = (half((float(j%13)+.5f)/16)>>4) | ((half((float(j/13%11)+.5f)/16)>>4)<<11) |
                        ((half(float(j/143)/16)>>5)<<22);
        }
        ARMGT_CHECK(image->Retile(image->mips.front(),std::as_bytes(std::span(voxels)),reference));
        download(addr,actual);
        ARMGT_CHECK(actual == reference);
    }
    backend.Shutdown();
}
} // namespace

int main() {
    for (const char* flag : {"ARMGT_DIRECT_VERTEX","ARMGT_DIRECT_PS_UMA","ARMGT_DIRECT_VOLUME_SEED",
            "ARMGT_DIRECT_COLOR_SOURCE","ARMGT_DIRECT_INLINE_COLOR","ARMGT_DIRECT_COMPUTE_SOURCE",
            "ARMGT_DIRECT_COMPUTE_VOLUME","ARMGT_DIRECT_DENSE_RANGES","ARMGT_METAL_ASYNC_SHADER_THREADS"})
        ARMGT_CHECK(!setenv(flag,"1",1));
    ARMGT_CHECK(!setenv("ARMGT_METAL_MATH_MODE","safe",1));
    const auto* flag = std::getenv("ARMGT_DIRECT_VOLUME_ARCHIVE");
    ARMGT_CHECK(flag && (std::string_view(flag) == "0" || std::string_view(flag) == "1"));
    @autoreleasepool {
        if (!armgt::MetalDirectAvailable()) return 77;
        Check(*flag == '1');
    }
    std::printf("[PASS] Direct volume archive=%s, stale color, compute, local and retained depth, later writes and padding\n",flag);
}

