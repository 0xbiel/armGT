// Offscreen PM4 to Direct AIR. Every output is read back in guest order,
// with deliberately different RGB and alpha values on each attachment.
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_direct.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "metal_direct_link.h"
#include "armgt/metal_guest_shader.hpp"
#include "test_check.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using namespace armgt;
using U = std::uint32_t;
using Address = std::uint64_t;
constexpr Address base = 0x200000000ull, vs = base, ps = base + 256;
constexpr U width = 128, height = 64, pixels = width * height;
constexpr Address span = 8 * pixels, color = base + kPs4PageSize;
constexpr Address copy = color + 4 * span, cmask = copy + span;
constexpr std::array vertex{
    0xbeeb03ffu, 0u, 0x7e0602ffu, 0x40400000u, 0x7e0802ffu, 0x40400000u,
    0x7e0a02ffu, 0xbf800000u, 0x7d840081u, 0x00020705u, 0x7d840082u, 0x00040905u,
    0x7e0a02f2u, 0x7e0c0280u, 0xf80008cfu, 0x05060201u, 0xbf810000u,
};

void Shader(GuestMemoryMap& map, Address at, std::span<const U> words) {
    std::array<std::uint8_t, 28> info{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
    const U packed = U(words.size_bytes()) << 8;
    std::memcpy(info.data() + 8, &packed, sizeof(packed));
    ARMGT_CHECK(map.WriteDirect(at, words.data(), words.size_bytes()));
    ARMGT_CHECK(map.WriteDirect(at + words.size_bytes(), info.data(), info.size()));
}

struct Profile {
    U target, shader, spi;
    std::array<U, 4> info;
};

constexpr std::array profiles{
    Profile{15, 1, 1, {0x40710}},
    Profile{15, 1, 1, {0x40708}},
    Profile{0xffff, 1, 4, {0x40708}},
    Profile{0xffff, 3, 4, {0x40714}},
    Profile{0xff, 7, 4, {0x4171c}},
    Profile{0xffff, 7, 4, {0x40718}},
    Profile{0xffff, 0x71, 0x44, {0x40708, 0x4171c}},
    Profile{0xff, 0xff, 0x44, {0x41730, 0x40730}},
    Profile{0xff, 0xff, 0x44, {0x40730, 0x41730}},
    Profile{0xff, 0xff, 0x44, {0x41730, 0x41730}},
    Profile{0xff, 0xff, 0x44, {0x42718, 0x40730}},
    Profile{0xffff, 0x1337, 0x4444, {0x40718, 0x40714, 0x40714, 0x40708}},
};

constexpr std::array<U, 4> half{0x3000, 0x3400, 0x3a00, 0x3800};

void Check(Profile p, bool enabled, U primitive) {
    GuestMemoryMap memory;
    auto path = (std::filesystem::temp_directory_path() / "armgt_float_XXXXXX").string();
    const int fd = ::mkstemp(path.data());
    constexpr auto bytes = cmask + kPs4PageSize - base;
    ARMGT_CHECK(fd >= 0 && !::ftruncate(fd, bytes));
    ARMGT_CHECK(memory.MapRegion(0, base, bytes, 0, 3, path.c_str(), false) == Status::Ok);
    ::close(fd);
    ::unlink(path.c_str());
    Shader(memory, vs, vertex);
    std::vector<U> fragment{0xbeeb03ff, 0};
    std::vector<U> commands{
        0xc0047600, 0x48, U(vs >> 8), U(vs >> 40), 0x2c0082, 0x10,
        0xc0047600, 8, U(ps >> 8), U(ps >> 40), 0x2c0186, 0x1c,
        0xc0026900, 0x08e, p.target, p.shader, 0xc0016900, 0x1c5, p.spi,
        0xc0026900, 0x1b3, 2, 2, 0xc0016900, 0x200, 0,
        0xc0026900, 0x202, 0xcc0010, 0x10, 0xc0017900, 0x242, primitive,
    };
    std::array<U, 4> stride{};
    std::array<Address, 4> expected{};
    const U n = p.shader > 255 ? 4 : p.shader > 15 ? 2 : 1;
    for (U i = 0; i < n; ++i) {
        const auto info = p.info[i];
        const auto h = [i](U c) { return half[(c + i) & 3]; };
        const auto addr = color + i * span;
        commands.insert(commands.end(), {0xc0016900, 0x1e0 + i, 0x25010501});
        if (info == 0x42718) {
            commands.insert(commands.end(), {0xc00d6900, 0x318 + 15 * i, U(addr >> 8), 15, 127,
                0, info, 0x1ce, 0, U(cmask >> 8), 0, 0, 0, 0, 0});
        } else {
            commands.insert(commands.end(), {0xc0066900, 0x318 + 15 * i, U(addr >> 8), 15, 127, 0, info, 13});
        }
        fragment.insert(fragment.end(), {0x7e0002ffu | (2 * i << 17),
            p.spi == 1 ? 0x3e000000u : (h(0) | (h(1) << 16)),
            0x7e0002ffu | ((2 * i + 1) << 17), h(2) | (h(3) << 16)});
        stride[i] = 4;
        switch (info) {
        case 0x40708: stride[i] = 2; expected[i] = h(0); break;
        case 0x40710: expected[i] = 0x3e000000u; break;
        case 0x40714: expected[i] = h(0) | (h(1) << 16); break;
        case 0x40718: case 0x42718:
            expected[i] = (h(0) >> 4) | ((h(1) >> 4) << 11) | ((h(2) >> 5) << 22);
            break;
        case 0x4171c:
            expected[i] = (h(2) >> 5) | ((h(1) >> 4) << 10) | ((h(0) >> 4) << 21);
            break;
        default:
            stride[i] = 8;
            for (U c = 0; c < 4; ++c)
                expected[i] |= Address(h(info == 0x41730 ? 3 - c : c)) << (16 * c);
        }
    }
    for (U i = 0; i < n; ++i) {
        const U mask = (p.shader >> (4 * i)) & 15;
        const U en = p.spi == 1 ? 1 : mask > 3 ? 15 : 3;
        const U flags = (p.spi != 1 ? 1 : 0) | (i == 0 ? 4 : 0) | (i + 1 == n ? 2 : 0);
        fragment.insert(fragment.end(), {0xf8000000u | (flags << 10) | (i << 4) | en,
                                         (2 * i) | ((2 * i + 1) << 8)});
    }
    fragment.push_back(0xbf810000);
    Shader(memory, ps, fragment);
    const U count = primitive == 5 ? 4 : 3;
    commands.insert(commands.end(), {0xc0012d00, count, 2});
    MetalGuestDraw draw{};
    draw.count = count;
    draw.initiator = 2;
    auto& s = draw.state;
    s.primitive = primitive;
    s.programs[unsigned(MetalGuestGraphicsStage::Vs)].words[0] = U(vs >> 8);
    s.programs[unsigned(MetalGuestGraphicsStage::Ps)].words[0] = U(ps >> 8);
    s.shaders.color_control = 0xcc0010;
    s.shaders.depth_shader_control = 0x10;
    s.shaders.color_shader_mask = p.shader;
    s.color_target_mask = p.target;
    s.color_export = p.spi;
    for (U i = 0; i < n; ++i) {
        s.shaders.color_info[i] = s.ColorTarget(i).info = p.info[i];
        s.shaders.blend_control[i] = 0x25010501;
    }
    MetalShaderInputMemory inputs(memory);
    std::string err;
    const auto link = metal::BuildDirectLink(inputs, draw, vertex, fragment, {}, err);
    ARMGT_CHECK(bool(link) == enabled);
    if (link) {
        ARMGT_CHECK(metal::MatchesDirectLink(*link, inputs, draw));
        ARMGT_CHECK(link->float_info == p.info && link->io.target_mask == p.shader);
        for (U i = 0; i < n; ++i) {
            const auto channels = (p.shader >> (4 * i)) & 15;
            ARMGT_CHECK(metal::DirectFloatChannels(p.info[i], channels));
            const auto wrong = channels == 1 ? 0x40714u : 0x40708u;
            ARMGT_CHECK(!metal::DirectFloatChannels(wrong, channels));
            for (U k = 0; k < 9; ++k) {
                auto bad = draw;
                auto& b = bad.state;
                switch (k) {
                case 0: b.shaders.blend_control[i] |= (1u << 30); break;
                case 1: b.ColorTarget(i).view = 0x2000; break;
                case 2: b.ColorTarget(i).attrib |= 0x1000; break;
                case 3: b.shaders.color_info[i] ^= 4; break;
                case 4: b.shaders.color_info[i] = b.ColorTarget(i).info = 0x828; break;
                case 5: b.color_export &= ~(15u << (4 * i)); break;
                case 6: b.color_target_mask &= ~(15u << (4 * i)); break;
                case 7: b.shaders.z_export_format = 1; break;
                case 8: b.shaders.color_info[i] = b.ColorTarget(i).info = wrong; break;
                }
                ARMGT_CHECK(!metal::MatchesDirectLink(*link, inputs, bad));
                ARMGT_CHECK(!metal::BuildDirectLink(inputs, bad, vertex, fragment, {}, err));
            }
        }
        auto short_export = fragment;
        short_export.erase(short_export.end() - 3, short_export.end() - 1);
        ARMGT_CHECK(!metal::BuildDirectLink(inputs, draw, vertex, short_export, {}, err));
    }
    MetalBackendConfig config{.create_window = false};
    config.window_width = width;
    config.window_height = height;
    config.async_shader_compilation = true;
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    std::array<std::byte, 8 * pixels> result{};
    const auto read = [&](U i) {
        const auto addr = color + i * span;
        const std::array<U, 7> dma{0xc0055000, 0, U(addr), U(addr >> 32), U(copy), U(copy >> 32),
                                   pixels * stride[i]};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        ARMGT_CHECK(memory.ReadNonFaulting(copy, result.data(), pixels * stride[i]));
    };
    const auto value = [&](U i, U at) {
        Address word = 0;
        std::memcpy(&word, result.data() + stride[i] * at, stride[i]);
        return word;
    };
    const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    do {
        backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        read(0);
        if (!enabled || value(0, 0)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    } while (std::chrono::steady_clock::now() < stop);
    for (U i = 0; i < n; ++i) {
        if (i) read(i);
        for (U j = 0; j < pixels; ++j) {
            const auto v = value(i, j);
            if (v == (enabled ? expected[i] : 0)) continue;
            std::fprintf(stderr, "masks=%x/%x/%x slot=%u info=%x pixel=%u got=%llx expected=%llx %s\n",
                         p.target, p.shader, p.spi, i, p.info[i], j, v, expected[i], backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
    }
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
}

// Direct-only cropped Depth32 comparison: stage compare_sample on first read,
// reuse across draws, invalidate on depth clear, and recreate from retained depth.
void CheckCroppedDepthComparison() {
    GuestMemoryMap memory;
    auto path = (std::filesystem::temp_directory_path() / "armgt_crop_depth_XXXXXX").string();
    const int fd = ::mkstemp(path.data());
    constexpr Address depth = base + kPs4PageSize;
    constexpr U depth_w = 256, depth_h = 128;
    constexpr Address depth_bytes = Address(depth_w) * depth_h * sizeof(float);
    constexpr Address clear_color = depth + depth_bytes;
    constexpr Address out_color = clear_color + depth_bytes;
    constexpr Address out_bytes = Address(width) * height * 4;
    constexpr Address readback = out_color + out_bytes;
    constexpr Address flip_color = readback + out_bytes;
    constexpr Address total = flip_color + out_bytes - base;
    ARMGT_CHECK(fd >= 0 && !::ftruncate(fd, total));
    ARMGT_CHECK(memory.MapRegion(0, base, total, 0, 3, path.c_str(), false) == Status::Ok);
    ::close(fd);
    ::unlink(path.c_str());

    constexpr Address seed_ps = ps + 256;
    Shader(memory, vs, vertex);
    constexpr std::array seed_frag{
        0xbeeb03ffu, 0u,
        0x7e000280u, 0x7e020280u,
        0xf800180fu, 0x00000000u,
        0xbf810000u,
    };
    Shader(memory, seed_ps, seed_frag);
    // 2D non-array image_sample_c on a 192x96 crop of the 256x128 D32 buffer.
    // Exports (cmp, cmp, cmp, cmp) as RGBA8 UNORM (0x00000000 or 0xffffffff).
    constexpr std::array cmp_frag{
        0xbeeb03ffu, 0u,
        0x7e00020cu,
        0x7e0202ffu, 0x3e800000u,
        0x7e0402ffu, 0x3e800000u,
        0xf0000101u | (40u << 18), (2u << 21) | (4u << 8),
        0xbf8c0000u,
        0xf800180fu, 0x04040404u,
        0xbf810000u,
    };
    Shader(memory, ps, cmp_frag);

    MetalBackendConfig config{.create_window = false};
    config.window_width = width;
    config.window_height = height;
    config.async_shader_compilation = true;
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto handle = backend.VideoOutOpen();
    ARMGT_CHECK(handle == 1);
    const std::uint64_t flip_addr = flip_color;
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &flip_addr, 1,
                                                width, height, width, 0x80000000u, 1) == 0);

    const auto clear_depth_cmd = [&](U z_bits) {
        return std::vector<U>{
            0xc0047600u, 0x48u, U(vs >> 8), U(vs >> 40), 0x2c0082u, 0x10u,
            0xc0047600u, 0x08u, U(seed_ps >> 8), U(seed_ps >> 40), 0x2c0186u, 0x1cu,
            0xc0026900u, 0x08eu, 15u, 15u,
            0xc0016900u, 0x1c5u, 9u,
            0xc0026900u, 0x1b3u, 2u, 2u,
            0xc0016900u, 0x200u, 0x72u,
            0xc0026900u, 0x202u, 0xcc0010u, 0x10u,
            0xc0016900u, 0x1e0u, 0u,
            0xc0066900u, 0x318u, U(clear_color >> 8), 31u, 511u, 0u, 0x828u, 8u,
            0xc0086900u, 0x10u, 3u, 0u, U(depth >> 8), 0u, U(depth >> 8), 0u,
            31u | (15u << 11), 511u,
            0xc0016900u, 0x00bu, z_bits,
            0xc0016900u, 0x000u, 1u,
            0xc0017900u, 0x242u, 4u,
            0xc0012d00u, 3u, 2u,
            0xc0086900u, 0x10u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            0xc0016900u, 0x000u, 0u,
            0xc0016900u, 0x200u, 0u,
        };
    };
    const auto sample_cmd = [&](U ref_bits) {
        return std::vector<U>{
            0xc0047600u, 0x48u, U(vs >> 8), U(vs >> 40), 0x2c0082u, 0x10u,
            0xc0117600u, 0x08u, U(ps >> 8), U(ps >> 40), 0x41u, 26u,
            U(depth >> 8), 0x1c400000u, 191u | (95u << 14), 0x90000facu, 255u << 13, 0u, 0u, 0u,
            0x3092u, 0xfff000u, 0u, 0u, ref_bits,
            0xc0026900u, 0x08eu, 15u, 15u,
            0xc0016900u, 0x1c5u, 9u,
            0xc0026900u, 0x1b3u, 2u, 2u,
            0xc0016900u, 0x200u, 0u,
            0xc0026900u, 0x202u, 0xcc0010u, 0x10u,
            0xc0016900u, 0x1e0u, 0u,
            0xc0066900u, 0x318u, U(out_color >> 8), 15u, 127u, 0u, 0x828u, 8u,
            0xc0017900u, 0x242u, 4u,
            0xc0012d00u, 3u, 2u,
        };
    };
    const auto read_pixel = [&]() {
        const std::array<U, 7> dma{0xc0055000u, 0u, U(out_color), U(out_color >> 32),
                                   U(readback), U(readback >> 32), U(out_bytes)};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        U px = 0;
        ARMGT_CHECK(memory.ReadNonFaulting(readback + 4 * (8 * width + 8), &px, sizeof(px)));
        return px;
    };

    // Wait for async Direct shader compilation while proving local cropped compare creation.
    // Sampler word 0x3092 uses LESS_EQUAL (ref <= depth).
    auto warm = clear_depth_cmd(0x3e800000u); // depth = 0.25
    const auto s_lo = sample_cmd(0x3e000000u); // ref 0.125 <= 0.25 -> 0xffffffff
    const auto s_hi = sample_cmd(0x3f000000u); // ref 0.5 <= 0.25 -> 0
    const auto s_top = sample_cmd(0x3f600000u); // ref 0.875 <= 0.75 -> 0
    warm.insert(warm.end(), s_lo.begin(), s_lo.end());
    U got = 0;
    const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    do {
        backend.SubmitGfx(warm.data(), warm.size(), nullptr, 0);
        got = read_pixel();
        if (got == 0xffffffffu) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    } while (std::chrono::steady_clock::now() < stop);
    ARMGT_CHECK(got == 0xffffffffu);

    // Same frame: create crop (ref=0.125 -> 1.0), reuse crop (ref=0.5 -> 0.0),
    // re-clear depth to 0.75 (invalidates crop), recreate crop (ref=0.5 -> 1.0, ref=0.875 -> 0.0).
    backend.SubmitGfx(warm.data(), warm.size(), nullptr, 0);
    ARMGT_CHECK(read_pixel() == 0xffffffffu);
    backend.SubmitGfx(s_hi.data(), s_hi.size(), nullptr, 0);
    ARMGT_CHECK(read_pixel() == 0u);

    auto reclear = clear_depth_cmd(0x3f400000u); // depth = 0.75
    reclear.insert(reclear.end(), s_hi.begin(), s_hi.end());
    backend.SubmitGfx(reclear.data(), reclear.size(), nullptr, 0);
    ARMGT_CHECK(read_pixel() == 0xffffffffu);
    backend.SubmitGfx(s_top.data(), s_top.size(), nullptr, 0);
    ARMGT_CHECK(read_pixel() == 0u);

    // Retained across a frame boundary (local=false -> ImportDepth -> staged crop).
    auto ret_src = clear_depth_cmd(0x3f400000u); // depth = 0.75
    backend.SubmitGfx(ret_src.data(), ret_src.size(), nullptr, 0);
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
    backend.SubmitGfx(s_hi.data(), s_hi.size(), nullptr, 0);
    ARMGT_CHECK(read_pixel() == 0xffffffffu);
    backend.SubmitGfx(s_top.data(), s_top.size(), nullptr, 0);
    ARMGT_CHECK(read_pixel() == 0u);

    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
    std::puts("[PASS] Direct cropped D32 comparison creation, reuse, invalidation and retained import");
}
} // namespace

int main(int argc, char**) {
    const bool enabled = argc == 1;
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_VERTEX", "1", 1));
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_RASTER_DEPTH", "1", 1));
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_FLOAT_TARGETS", enabled ? "1" : "0", 1));
    ARMGT_CHECK(!setenv("ARMGT_METAL_ASYNC_SHADER_THREADS", "1", 1));
    if (!MetalDirectAvailable()) return 77;
    for (auto profile : profiles) {
        for (U primitive : {4u, 5u}) @autoreleasepool { Check(profile, enabled, primitive); }
    }
    if (enabled) @autoreleasepool { CheckCroppedDepthComparison(); }
    std::printf("Direct float attachments, %zu profiles, enabled=%d\n", profiles.size(), enabled);
}
