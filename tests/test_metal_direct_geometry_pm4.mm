// Offscreen synthetic line draw through PM4, Direct AIR and DMA readback.
// PARAM3 swizzles red and blue, so reusing the three-attribute copy fails.
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_direct.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "metal_direct_geometry_fixture.hpp"
#include "test_check.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <thread>
#include <unistd.h>

namespace {
using namespace armgt;
using namespace armgt::test::geometry;
using Address = std::uint64_t;
using Pixels = std::array<U,1024>;
constexpr Address base = 0x200000000ull;
constexpr Address es = base+4096, gs = base+8192, vs = base+12288, ps = base+16384;
constexpr Address scanout = base+2*kPs4PageSize, readback = base+3*kPs4PageSize;

void Shader(GuestMemoryMap& map, Address address, std::span<const U> code) {
    std::array<std::uint8_t,28> info{'O','r','b','S','h','d','r',1};
    const U packed = U(code.size_bytes()) << 8;
    std::memcpy(info.data()+8,&packed,sizeof(packed));
    ARMGT_CHECK(map.WriteDirect(address,code.data(),code.size_bytes()));
    ARMGT_CHECK(map.WriteDirect(address+code.size_bytes(),info.data(),info.size()));
}

void Check(U geometry, U pixel, U users) {
    const bool wide = geometry != 0x2c0114;
    GuestMemoryMap map;
    auto file = (std::filesystem::temp_directory_path() / "armgt_line_XXXXXX").string();
    const int fd = ::mkstemp(file.data());
    constexpr std::size_t bytes = 4*kPs4PageSize;
    ARMGT_CHECK(fd >= 0 && !::ftruncate(fd,bytes));
    ARMGT_CHECK(map.MapRegion(0,base,bytes,0,3,file.c_str(),false) == Status::Ok);
    ::close(fd);
    ::unlink(file.c_str());

    constexpr std::array<U,13> fetch{
        Smrd(2,8,2,0),Smrd(2,12,2,4),0xbf8c007f,0xe0042000,0x80020400,
        Smrd(2,8,2,8),0xe00c2000,0x80030800,0xbf8c007f,0xe00c2000,0x80020c00,waitcnt,0xbe802000};
    constexpr std::array<U,12> descriptors{
        1024,2|(8u<<16),3,0x2005f22c,1280,2|(16u<<16),3,float4,1536,2|(16u<<16),3,float4};
    // A nonzero vertex offset must skip the first point.
    constexpr std::array<float,6> xy{0,0,0.25f,-0.5f,0.75f,0.5f};
    std::array<float,68> data{0.125f,0.5f,0.75f,1.0f};
    const auto write = [&](U offset,const auto& src) {
        ARMGT_CHECK(map.WriteDirect(base+offset,src.data(),sizeof(src)));
    };
    write(0,fetch);
    write(512,descriptors);
    write(1024,xy);
    const Programs p(wide);
    Shader(map,es,p.es);
    Shader(map,gs,p.gs);
    Shader(map,vs,p.vs);
    Code fragment{header,0,0xbefc0310};
    const U attr = wide ? 3 : 0;
    for (U c = 0; c < 4; ++c) for (U op : {0u,1u})
        fragment.push_back(0xc8000000u | ((c+4)<<18) | (op<<16) | (attr<<10) | (c<<8) | op);
    fragment.insert(fragment.end(),{(47u<<25)|(5u<<9)|260u,(47u<<25)|(1u<<17)|(7u<<9)|262u,
                                    0xf8001c0f,0x100,end});
    Shader(map,ps,fragment);

    Code commands{
        0xc0087600,0xc8,U(es>>8),U(es>>40),0x32c0043,12,0,2,512,2,
        0xc0087600,0x88,U(gs>>8),U(gs>>40),geometry,12,2048,2|(16u<<16),wide?17u:16u,float4,
        0xc0067600,0x48,U(vs>>8),U(vs>>40),wide?0x32c0085u:0x32c0084u,4,1024,2,
        0xc0047600,0x08,U(ps>>8),U(ps>>40),pixel,users,
        0xc0017900,0x242,2, 0xc0016900,0x102,1, 0xc0016900,0x2d5,0xb0,
        0xc0016900,0x290,0x180003, 0xc0016900,0x29b,2, 0xc0016900,0x2ab,16,
        0xc0016900,0x2d7,wide?24u:20u, 0xc0016900,0x2ce,40,
        0xc0016900,0x207,0x1240000, 0xc0046900,0x191,0,1,2,3,
        0xc0026900,0x1b3,2,2, 0xc0016900,0x1b6,wide?4u:3u, 0xc0016900,0x1c5,4,
        0xc0026900,0x08e,0xffffffffu,15, 0xc0016900,0x200,0,
        0xc0016900,0x202,0x00cc0010, 0xc0016900,0x1e0,0x61000504,
        0xc0026900,0x203,0x50,0x80000, 0xc0066900,0x318,U(scanout>>8),3,15,0,0x8824,8,
        0xc0012d00,2,2};
    constexpr std::array<U,7> dma{0xc0055000,0,U(scanout),U(scanout>>32),U(readback),
                                   U(readback>>32),sizeof(Pixels)};
    MetalBackendConfig config{.create_window=false};
    config.window_width = config.window_height = 32;
    config.async_shader_compilation = true;
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config,&map));
    for (U selector : {1u,0u}) {
        // The second draw reuses the plan with a new uniform and a wider rectangle.
        data[48] = float(selector);
        write(2048,data);
        Pixels pixels{};
        const auto deadline = std::chrono::steady_clock::now()+std::chrono::seconds(5);
        const U left = selector ? 24 : 22;
        const U color = wide ? 0xeff80080u : 0xc80802ffu;
        do {
            backend.SubmitGfx(commands.data(),commands.size(),nullptr,0);
            backend.SubmitGfx(dma.data(),dma.size(),nullptr,0);
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
            ARMGT_CHECK(map.ReadNonFaulting(readback,pixels.data(),sizeof(pixels)));
            if (pixels[10*32+left] == color) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(9));
        } while (std::chrono::steady_clock::now() < deadline);
        for (U y = 0; y < 32; ++y) for (U x = 0; x < 32; ++x) {
            const bool inside = x >= left && x < 28 && y >= 8 && y < 24;
            const U expected = inside ? color : 0xc0000000u;
            if (pixels[32*y+x] != expected)
                std::fprintf(stderr,"GS %x branch %u pixel (%u,%u) got %08x expected %08x %s\n",
                             geometry,selector,x,y,pixels[32*y+x],expected,backend.LastError().c_str());
            ARMGT_CHECK(pixels[32*y+x] == expected);
        }
    }
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
}
} // namespace

int main() {
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_VERTEX","1",1));
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_LINES","1",1));
    ARMGT_CHECK(!setenv("ARMGT_METAL_ASYNC_SHADER_THREADS","1",1));
    @autoreleasepool {
        if (!armgt::MetalDirectAvailable()) return 77;
        Check(0x2c0114,0x2c00c4,32);
        Check(0x2c0154,0x2c00c3,32);
        Check(0x2c019f,0x2c00c3,28);
        Check(0x2c015f,0x2c00c4,32);
    }
    std::puts("[PASS] 4 Direct line layouts, 8192 pixels");
}
