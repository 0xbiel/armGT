#include "metal_raster_pipeline.h"
#include "metal_guest_texture_upload.h"
#include "metal_depth_float_copy.h"
#include "metal_msl_library.h"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_color_attachment.hpp"
#include "test_check.hpp"

#include <ImageIO/ImageIO.h>

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

void RunFastClearCmask() {
    using namespace armgt;
    constexpr std::uint64_t color = 0x7205000000ull;
    constexpr std::size_t color_bytes = 128 * 64 * 4;
    constexpr std::uint64_t cmask = color + color_bytes;
    constexpr std::size_t cmask_bytes = 128;
    constexpr auto mapped_bytes = 2 * color_bytes + kPs4PageSize;
    char file[] = "/tmp/armgt-cmask-XXXXXX";
    const auto fd = ::mkstemp(file);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, mapped_bytes) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, color, mapped_bytes, 0, 3, file, false) == Status::Ok);
    ::close(fd);
    ::unlink(file);

    constexpr std::array fast_clear{
        0xc00d6900u, 0x318u, std::uint32_t(color >> 8), 15u, 127u, 0u, 0x42718u, 0x1ceu, 0u,
        std::uint32_t(cmask >> 8), 0u, 0u, 0u, 0x3c0u, 0u,
        0xc0001000u, 96u | (64u << 16),
        0xc0016900u, 0x202u, 0x00cc0020u,
        0xc0017900u, 0x242u, 5u,
        0xc0012d00u, 4u, 2u,
    };
    MetalBackendConfig config{
        .window_width = 32, .window_height = 32, .create_window = false,
    };
    config.verified_raster_programs.emplace_back(); // Enable the native PM4 path.
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const std::uint8_t guard = 0xa5;
    ARMGT_CHECK(memory.WriteDirect(cmask + cmask_bytes, &guard, 1));
    const auto verify_expanded = [&] {
        std::array<std::uint8_t, cmask_bytes + 1> raw{};
        bool gpu_owned = false;
        ARMGT_CHECK(memory.ReadNonFaulting(cmask, raw.data(), raw.size(), &gpu_owned) && !gpu_owned);
        ARMGT_CHECK(std::all_of(raw.begin(), raw.end() - 1, [](auto value) { return value == 0xff; }));
        ARMGT_CHECK(raw.back() == guard && memory.IsRangeGpuWritten(color, color_bytes));
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    };

    const auto initial = backend.GetTelemetry().command_buffers_submitted;
    backend.SubmitGfx(fast_clear.data(), fast_clear.size(), nullptr, 0);
    verify_expanded();
    const auto after_clear = backend.GetTelemetry().command_buffers_submitted;
    ARMGT_CHECK(after_clear == initial + 1);
    backend.SubmitGfx(fast_clear.data(), fast_clear.size(), nullptr, 0);
    verify_expanded();
    ARMGT_CHECK(backend.GetTelemetry().command_buffers_submitted == after_clear);

    constexpr std::array dma_refill{
        0xc0055000u, 2u << 29, 0u, 0u, std::uint32_t(cmask), std::uint32_t(cmask >> 32),
        std::uint32_t(cmask_bytes),
    };
    std::vector refill(dma_refill.begin(), dma_refill.end());
    refill.insert(refill.end(), fast_clear.begin(), fast_clear.end());
    backend.SubmitGfx(refill.data(), refill.size(), nullptr, 0);
    verify_expanded();
    ARMGT_CHECK(backend.GetTelemetry().command_buffers_submitted == after_clear + 1);

    // Reuse the old color allocation for metadata after a guest DMA fill.
    auto reuse_metadata = dma_refill;
    reuse_metadata[4] = std::uint32_t(color);
    reuse_metadata[5] = std::uint32_t(color >> 32);
    reuse_metadata[6] = std::uint32_t(color_bytes);
    backend.SubmitGfx(reuse_metadata.data(), reuse_metadata.size(), nullptr, 0);
    auto second_target = fast_clear;
    second_target[2] = std::uint32_t((cmask + kPs4PageSize) >> 8);
    second_target[9] = std::uint32_t(color >> 8);
    backend.SubmitGfx(second_target.data(), second_target.size(), nullptr, 0);
    std::array<std::uint8_t, cmask_bytes + 1> reused{};
    ARMGT_CHECK(memory.ReadSubresource(color, reused.data(), reused.size(), nullptr));
    ARMGT_CHECK(std::all_of(reused.begin(), reused.end() - 1, [](auto byte) { return byte == 0xff; }));
    ARMGT_CHECK(reused.back() == 0 && backend.GetTelemetry().graphics_submissions_rejected == 0);
    const auto after_reuse = backend.GetTelemetry().command_buffers_submitted;

    const std::uint8_t mixed = 0xf0;
    ARMGT_CHECK(memory.WriteDirect(cmask, &mixed, 1));
    backend.NotifyGuestWrite(cmask, 1);
    auto disabled = fast_clear;
    disabled[6] &= ~kMetalColorFastClear;
    backend.SubmitGfx(disabled.data(), disabled.size(), nullptr, 0);
    auto invalid = fast_clear;
    invalid[2] = 0u;
    backend.SubmitGfx(invalid.data(), invalid.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    ARMGT_CHECK(backend.GetTelemetry().command_buffers_submitted == after_reuse);
    std::uint8_t unchanged = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(cmask, &unchanged, 1) && unchanged == mixed);
    backend.SubmitGfx(fast_clear.data(), fast_clear.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 1);
    ARMGT_CHECK(backend.LastError().find("nibbles=0x8001") != std::string::npos);
}

void RunCpuHtileDepth(const std::vector<std::uint32_t>& vertex, const std::vector<std::uint32_t>& fragment,
                      const std::vector<std::uint32_t>& depth_reader,
                      const std::vector<std::uint32_t>& comparison_reader) {
    using namespace armgt;
    constexpr std::uint32_t depth_width = 512;
    constexpr std::uint32_t height = 640;
    constexpr std::uint32_t color_width = 2 * depth_width;
    constexpr std::uint64_t base = 0x7206000000ull;
    constexpr std::uint64_t depth = base + kPs4PageSize;
    constexpr std::size_t slice_bytes = depth_width * height * sizeof(float);
    constexpr std::uint64_t color = depth + slice_bytes;
    constexpr std::uint64_t htile = color + color_width * height * 4;
    constexpr std::size_t htile_bytes = depth_width * 1024 / 16;
    constexpr std::uint64_t stencil = htile + htile_bytes;
    constexpr std::size_t stencil_bytes = depth_width * height;
    constexpr std::uint64_t cpu_depth = stencil + stencil_bytes;
    constexpr std::uint64_t equal_depth = cpu_depth + 2 * slice_bytes;
    constexpr std::uint64_t equal_stencil = equal_depth + slice_bytes;
    constexpr std::uint64_t alias_depth = equal_stencil + stencil_bytes - kPs4PageSize;
    constexpr std::uint32_t alias_width = 256;
    constexpr std::uint32_t alias_height = 128;
    constexpr std::size_t alias_bytes = alias_width * alias_height * sizeof(float);
    constexpr std::uint64_t raw_depth = alias_depth + alias_bytes;
    constexpr std::uint64_t unknown_image = raw_depth + alias_bytes;
    constexpr std::uint64_t test_stencil = unknown_image + alias_bytes;
    constexpr std::uint32_t cube_layers = 6;
    constexpr std::uint32_t cube_extent = 256;
    constexpr std::size_t cube_stencil_stride = cube_extent * cube_extent;
    constexpr std::size_t cube_depth_stride = cube_stencil_stride * sizeof(float);
    constexpr std::uint64_t cube_depth = test_stencil + stencil_bytes;
    constexpr std::uint64_t cube_stencil = cube_depth + cube_layers * cube_depth_stride;
    constexpr std::uint64_t packed_chain = cube_stencil + cube_layers * cube_stencil_stride;
    constexpr std::uint64_t packed_mip1 = packed_chain + 0x400000;
    constexpr std::uint64_t packed_mip2 = packed_chain + 0x500000;
    constexpr std::uint64_t packed_color = packed_mip2 + 0x20000;
    constexpr std::size_t packed_color_stride = 0xa0000;
    char directory[] = "/tmp/armgt-htile-XXXXXX";
    ARMGT_CHECK(::mkdtemp(directory));
    const std::string backing = std::string(directory) + "/guest";
    const int fd = ::open(backing.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    constexpr auto mapped_bytes = packed_color - base + packed_color_stride;
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, mapped_bytes) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, base, mapped_bytes, 0, 3, backing.c_str(), false) == Status::Ok);
    ARMGT_CHECK(::close(fd) == 0 && ::unlink(backing.c_str()) == 0);

    MetalBackendConfig config{.window_width = 64, .window_height = 32, .create_window = false};
    auto& shaders = config.verified_raster_programs.emplace_back();
    const auto shader = [&](MetalVerifiedShaderProgram& program, std::uint64_t address,
                            std::uint32_t instruction, const std::vector<std::uint32_t>& spirv) {
        program.gcn = {instruction, 0xbf810000u};
        program.spirv = spirv;
        ARMGT_CHECK(memory.WriteDirect(address, program.gcn.data(), 8));
        std::array<std::uint8_t, 28> record{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
        constexpr std::uint32_t length = 8u << 8;
        std::memcpy(record.data() + 8, &length, sizeof(length));
        ARMGT_CHECK(memory.WriteDirect(address + 8, record.data(), record.size()));
    };
    constexpr std::uint64_t vs = base + 0x100;
    constexpr std::uint64_t ps = base + 0x200;
    constexpr std::uint64_t depth_ps = base + 0x300;
    constexpr std::uint64_t stencil_fence = base + 0x400;
    constexpr std::uint64_t raw_ps = base + 0x500;
    constexpr std::uint64_t packed_ps = base + 0x600;
    shader(shaders.vertex.program, vs, 0x7e000280u, vertex);
    shader(shaders.fragment.emplace().program, ps, 0x7e000281u, fragment);
    auto stencil_only = shaders;
    stencil_only.fragment.reset();
    auto reading = shaders;
    reading.vertex.srt = MetalVerifiedShaderSrt{
        .dword_count = 16,
        .refresh = [](const GuestMemoryMap&, std::span<const std::uint32_t, 16> user,
                      std::span<std::uint32_t> flat, std::string&) {
            std::ranges::copy(user, flat.begin());
            return true;
        },
    };
    shader(reading.fragment->program, depth_ps, 0x7e000282u, depth_reader);
    reading.fragment->images.push_back({0, 0, 0, MetalGuestTextureFormat::R32Float,
                                        MetalGuestTextureType::Texture2D});
    reading.fragment->samplers.push_back({0, 1, std::array<std::uint32_t, 4>{}});
    constexpr std::uint64_t compare_ps = base + 0x700;
    auto comparing = reading;
    shader(comparing.fragment->program, compare_ps, 0x7e000285u, comparison_reader);
    comparing.fragment->images[0].format = MetalGuestTextureFormat::Depth32;
    auto& sampler = comparing.fragment->samplers[0];
    sampler.source = std::array{3u << 12, 0u, 0u, 0u};
    sampler.depth_comparison = true;
    config.verified_raster_programs.emplace_back(std::move(comparing));
    auto raw_reading = reading;
    shader(raw_reading.fragment->program, raw_ps, 0x7e000283u, depth_reader);
    raw_reading.fragment->images[0].format = MetalGuestTextureFormat::Rgba8Unorm;
    auto packed_reading = reading;
    shader(packed_reading.fragment->program, packed_ps, 0x7e000284u, depth_reader);
    packed_reading.fragment->images[0].format = MetalGuestTextureFormat::Rg11b10Float;
    config.verified_raster_programs.emplace_back(std::move(reading));
    config.verified_raster_programs.emplace_back(std::move(raw_reading));
    config.verified_raster_programs.emplace_back(std::move(packed_reading));
    config.verified_raster_programs.emplace_back(std::move(stencil_only));

    constexpr auto depth_base = static_cast<std::uint32_t>(depth >> 8);
    constexpr auto tiles_x = depth_width / 8;
    constexpr auto tiles_y = height / 8;
    constexpr std::array dcb{
        0xc0047600u, 0x48u, static_cast<std::uint32_t>(vs >> 8), 0u, 0u, 0u,
        0xc0047600u, 0x08u, static_cast<std::uint32_t>(ps >> 8), 0u, 0u, 0u,
        0xc0086900u, 0x10u, 0xa0000003u, 1u, depth_base, static_cast<std::uint32_t>(htile >> 8),
        depth_base, static_cast<std::uint32_t>(htile >> 8),
        (tiles_x - 1) | ((tiles_y - 1) << 11), tiles_x * tiles_y - 1,
        0xc0036900u, 0x10bu, 0x330033u, 0xaau << 8, 0x23u,
        0xc0016900u, 0x000u, 0x60u, // Depth and stencil compression disabled for output.
        0xc0016900u, 0x005u, static_cast<std::uint32_t>(htile >> 8),
        0xc0016900u, 0x2afu, 8u,
        0xc0016900u, 0x200u, 0x7007e3u, // GreaterEqual depth, Always stencil with zero write masks.
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0026900u, 0x08eu, 0xfu, 0xfu,
        0xc0016900u, 0x1c5u, 9u,
        0xc0066900u, 0x318u, static_cast<std::uint32_t>(color >> 8), 2 * tiles_x - 1, 2 * tiles_x * tiles_y - 1,
        0u, 0x828u, 8u,
        0xc0017900u, 0x242u, 4u,
        0xc0012d00u, 3u, 2u,
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const int handle = backend.VideoOutOpen();
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &color, 1, color_width, height, color_width,
                                                0x80000000u, 1) == 0);
    memory.MarkGpuWritten(depth, slice_bytes);
    const auto tail_address = htile + htile_bytes - sizeof(std::uint32_t);
    const std::uint32_t nonclear = 0xf;
    ARMGT_CHECK(memory.WriteDirect(tail_address, &nonclear, sizeof(nonclear)));
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.LastError().find("does not contain a uniform register clear") != std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 0, false));

    constexpr std::uint32_t zero = 0;
    ARMGT_CHECK(memory.WriteDirect(tail_address, &zero, sizeof(zero)));
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 1);
    ARMGT_CHECK(memory.WriteDirect(tail_address, &nonclear, sizeof(nonclear)));
    backend.NotifyGuestWrite(tail_address, sizeof(nonclear));
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 2);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 1, false));

    ARMGT_CHECK(memory.WriteDirect(tail_address, &zero, sizeof(zero)));
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    if (!backend.VideoOutSubmitFlip(handle, 0, 2, false)) {
        std::fprintf(stderr, "%s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    const auto check_scanout = [&](std::array<std::uint8_t, 4> expected, bool clipped) {
        const auto image_path = std::string(directory) + "/frame.png";
        ARMGT_CHECK(backend.CaptureFramePng(image_path));
        const auto url = CFURLCreateFromFileSystemRepresentation(
            nullptr, reinterpret_cast<const UInt8*>(image_path.data()), image_path.size(), false);
        ARMGT_CHECK(url);
        const auto source = CGImageSourceCreateWithURL(url, nullptr);
        CFRelease(url);
        ARMGT_CHECK(source);
        const auto image = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
        CFRelease(source);
        ARMGT_CHECK(image && CGImageGetWidth(image) == 64 && CGImageGetHeight(image) == 32 &&
                    CGImageGetBitsPerPixel(image) == 32);
        const auto row_bytes = CGImageGetBytesPerRow(image);
        const auto pixels = CGDataProviderCopyData(CGImageGetDataProvider(image));
        CGImageRelease(image);
        ARMGT_CHECK(pixels);
        const auto* inside = CFDataGetBytePtr(pixels) + 8 * row_bytes + 16 * 4;
        ARMGT_CHECK(std::ranges::equal(std::span{inside, 4}, expected));
        if (clipped) {
            const auto* outside = CFDataGetBytePtr(pixels) + 8 * row_bytes + 34 * 4;
            ARMGT_CHECK(outside[0] == 0 && outside[1] == 0 && outside[2] == 0);
        }
        CFRelease(pixels);
        ARMGT_CHECK(::unlink(image_path.c_str()) == 0);
    };
    check_scanout({255, 0, 255, 255}, true);

    constexpr auto read_commands = [=](std::uint32_t base, std::uint32_t type, std::uint32_t layer) {
        return std::array{
            0xc0047600u, 0x08u, static_cast<std::uint32_t>(depth_ps >> 8), 0u, 0u, 0u,
            0xc0087600u, 0x00cu, base, (4u << 20) | (7u << 26), 499u | (599u << 14),
            (type << 28) | 0x924u, ((depth_width - 1) << 13) | layer, layer | (layer << 13), 0u, 0u,
            0xc0016900u, 0x200u, 0u,
            0xc0016900u, 0x000u, 0u,
            0xc0012d00u, 3u, 2u,
        };
    };
    constexpr auto read_dcb = read_commands(depth_base, 9, 0);
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    backend.SubmitGfx(read_dcb.data(), read_dcb.size(), nullptr, 0);
    if (!backend.VideoOutSubmitFlip(handle, 0, 3, false)) {
        std::fprintf(stderr, "%s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    check_scanout({0, 255, 0, 255}, false);

    auto active_depth_sample = read_dcb;
    const auto control = std::ranges::find(active_depth_sample, 0x200u);
    ARMGT_CHECK(control != active_depth_sample.end() && control[1] == 0u);
    control[1] = 0x72u; // Z enabled, Always, writes disabled.
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    backend.SubmitGfx(active_depth_sample.data(), active_depth_sample.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 31, false));
    check_scanout({0, 255, 0, 255}, true);
    control[1] |= 4u;
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    backend.SubmitGfx(active_depth_sample.data(), active_depth_sample.size(), nullptr, 0);
    ARMGT_CHECK(backend.LastError().find("active writable depth slice") != std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 32, false));

    const auto stencil_base = static_cast<std::uint32_t>(stencil >> 8);
    constexpr auto stencil_state = std::array{
        0xc0056900u, 0x11u, 0x20000001u, depth_base, stencil_base, depth_base, stencil_base,
        0xc0036900u, 0x10bu, 0x10010u, 0xff0000u, 0xff0000u,
        0xc0016900u, 0x200u, 0x7007e7u,
        0xc0012d00u, 3u, 2u,
    };
    std::vector stencil_draw(dcb.begin(), dcb.end() - 3);
    stencil_draw.insert(stencil_draw.end(), stencil_state.begin(), stencil_state.end());
    const std::vector<std::uint8_t> initial_stencil(stencil_bytes, 0x5a);
    ARMGT_CHECK(memory.WriteDirect(stencil, initial_stencil.data(), initial_stencil.size()));
    memory.MarkGpuWritten(stencil, stencil_bytes);
    backend.SubmitGfx(stencil_draw.data(), stencil_draw.size(), nullptr, 0);
    ARMGT_CHECK(backend.LastError().find("Guest stencil requires readable CPU-owned backing") != std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 4, false));
    memory.ClearGpuWritten(stencil, stencil_bytes);

    backend.SubmitGfx(stencil_draw.data(), stencil_draw.size(), nullptr, 0);
    if (!backend.VideoOutSubmitFlip(handle, 0, 5, false)) {
        std::fprintf(stderr, "%s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    ARMGT_CHECK(memory.IsRangeGpuWritten(stencil, stencil_bytes));
    check_scanout({255, 0, 255, 255}, true);

    auto near_draw = stencil_draw;
    near_draw[near_draw.size() - 2] = 6; // The second triangle writes Z=0.25 over the first at Z=0.125.
    backend.SubmitGfx(near_draw.data(), near_draw.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 51, false));
    constexpr std::array clear_metadata{
        0xc0055000u, 2u << 29, 0u, 0u, std::uint32_t(htile), std::uint32_t(htile >> 32),
        std::uint32_t(htile_bytes),
    };
    auto partial_clear = clear_metadata;
    partial_clear[4] = std::uint32_t(tail_address);
    partial_clear.back() = sizeof(std::uint32_t);
    backend.SubmitGfx(partial_clear.data(), partial_clear.size(), nullptr, 0);
    backend.SubmitGfx(stencil_draw.data(), stencil_draw.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 52, false));
    check_scanout({0, 0, 0, 255}, true);
    backend.SubmitGfx(clear_metadata.data(), clear_metadata.size(), nullptr, 0);
    backend.SubmitGfx(stencil_draw.data(), stencil_draw.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 53, false));
    check_scanout({255, 0, 255, 255}, true);

    // Keep raw depth at 0.75, then let the float shader be the first reader of a new HTILE clear.
    auto clear_z = stencil_draw;
    constexpr std::array set_z{
        0xc0016900u, 0x00bu, std::bit_cast<std::uint32_t>(0.75f),
        0xc0016900u, 0x000u, 0x61u,
    };
    clear_z.insert(clear_z.end() - 3, set_z.begin(), set_z.end());
    backend.SubmitGfx(clear_z.data(), clear_z.size(), nullptr, 0);
    constexpr std::array clear_register{0xc0016900u, 0x00bu, 0u};
    backend.SubmitGfx(clear_register.data(), clear_register.size(), nullptr, 0);
    backend.SubmitGfx(stencil_draw.data(), stencil_draw.size(), nullptr, 0);
    backend.SubmitGfx(read_dcb.data(), read_dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 54, false));
    check_scanout({0, 0, 255, 255}, false);
    backend.SubmitGfx(clear_metadata.data(), clear_metadata.size(), nullptr, 0);
    backend.SubmitGfx(read_dcb.data(), read_dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 55, false));
    check_scanout({0, 255, 0, 255}, false);
    backend.SubmitGfx(clear_metadata.data(), clear_metadata.size(), nullptr, 0);
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    backend.SubmitGfx(partial_clear.data(), partial_clear.size(), nullptr, 0);
    backend.SubmitGfx(read_dcb.data(), read_dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 56, false));
    check_scanout({0, 255, 0, 255}, false);

    constexpr auto cpu_depth_base = static_cast<std::uint32_t>(cpu_depth >> 8);
    constexpr std::array cpu_depth_commands{
        0xc0056900u, 0x10u, 0x80000003u, 0u, cpu_depth_base, 0u, cpu_depth_base,
        0xc0016900u, 0x002u, 1u << 13,
        0xc0016900u, 0x000u, 1u,
        0xc0016900u, 0x200u, 0x62u,
        0xc0012d00u, 3u, 2u,
    };
    std::vector cpu_depth_draw(dcb.begin(), dcb.end() - 3);
    cpu_depth_draw.insert(cpu_depth_draw.end(), cpu_depth_commands.begin(), cpu_depth_commands.end());
    constexpr auto read_cpu_dcb = read_commands(cpu_depth_base, 13, 1);
    const std::vector<float> cpu_pixels(slice_bytes / sizeof(float), 0.75f);
    ARMGT_CHECK(memory.WriteDirect(cpu_depth + slice_bytes, cpu_pixels.data(), slice_bytes));
    memory.MarkGpuWritten(cpu_depth + slice_bytes, slice_bytes);
    backend.SubmitGfx(cpu_depth_draw.data(), cpu_depth_draw.size(), nullptr, 0);
    backend.SubmitGfx(read_cpu_dcb.data(), read_cpu_dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.LastError().find("Guest sampled image requires readable, CPU-owned backing") != std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 6, false));
    memory.ClearGpuWritten(cpu_depth + slice_bytes, slice_bytes);
    backend.SubmitGfx(cpu_depth_draw.data(), cpu_depth_draw.size(), nullptr, 0);
    backend.SubmitGfx(read_cpu_dcb.data(), read_cpu_dcb.size(), nullptr, 0);
    if (!backend.VideoOutSubmitFlip(handle, 0, 7, false)) {
        std::fprintf(stderr, "%s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    check_scanout({0, 0, 255, 255}, false);
    backend.SubmitGfx(read_cpu_dcb.data(), read_cpu_dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 8, false));
    check_scanout({0, 0, 255, 255}, false);

    auto compressed_depth_commands = cpu_depth_commands;
    compressed_depth_commands[2] = 0xa0000003u; // Enable HTILE on this backing.
    std::vector compressed_depth_draw(dcb.begin(), dcb.end() - 3);
    compressed_depth_draw.insert(compressed_depth_draw.end(), compressed_depth_commands.begin(),
                                 compressed_depth_commands.end());
    backend.SubmitGfx(compressed_depth_draw.data(), compressed_depth_draw.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 9, false));
    backend.SubmitGfx(read_cpu_dcb.data(), read_cpu_dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.LastError().find("uninitialized slice") != std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 10, false));

    // The first slice was rendered as compressed Z. Reusing its entire allocation
    // for a tiled R32 image makes the guest bytes authoritative for this sample.
    constexpr auto read_replaced_depth = read_commands(cpu_depth_base, 9, 0);
    const auto replacement_bytes = std::as_bytes(std::span{cpu_pixels});
    const GuestMemoryWrite prefix{cpu_depth, replacement_bytes.first(kPs4PageSize)};
    ARMGT_CHECK(memory.PublishGpuSubresources({&prefix, 1}));
    backend.NotifyGuestWrite(cpu_depth, kPs4PageSize);
    backend.SubmitGfx(read_replaced_depth.data(), read_replaced_depth.size(), nullptr, 0);
    ARMGT_CHECK(backend.LastError().find("needs a Metal producer") != std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 25, false));
    const GuestMemoryWrite replacement{cpu_depth + kPs4PageSize, replacement_bytes.subspan(kPs4PageSize)};
    ARMGT_CHECK(memory.PublishGpuSubresources({&replacement, 1}));
    backend.NotifyGuestWrite(replacement.address, replacement.bytes.size());
    backend.SubmitGfx(read_replaced_depth.data(), read_replaced_depth.size(), nullptr, 0);
    if (!backend.VideoOutSubmitFlip(handle, 0, 26, false)) {
        std::fprintf(stderr, "Replaced R32 depth sample failed: %s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    check_scanout({0, 0, 255, 255}, false);

    constexpr auto equal_depth_base = static_cast<std::uint32_t>(equal_depth >> 8);
    constexpr auto equal_stencil_base = static_cast<std::uint32_t>(equal_stencil >> 8);
    constexpr std::array equal_commands{
        0xc0066900u, 0x10u, 0x80000003u, 0x20000001u, equal_depth_base, equal_stencil_base,
        equal_depth_base, equal_stencil_base,
        0xc0016900u, 0x002u, 0u,
        0xc0036900u, 0x10bu, 0x10010u, 0xff0000u, 0xff0000u,
        0xc0016900u, 0x200u, 0x7007a3u,
        0xc0012d00u, 3u, 2u,
    };
    std::vector equal_draw(dcb.begin(), dcb.end() - 3);
    equal_draw.insert(equal_draw.end(), equal_commands.begin(), equal_commands.end());
    const std::vector<float> equal_pixels(slice_bytes / sizeof(float), 0.125f);
    ARMGT_CHECK(memory.WriteDirect(equal_depth, equal_pixels.data(), slice_bytes));
    ARMGT_CHECK(memory.WriteDirect(equal_stencil, initial_stencil.data(), stencil_bytes));

    constexpr std::uint32_t stencil_done = 1;
    constexpr std::array stencil_only_commands{
        0xc0047600u, 0x08u, 0u, 0u, 0u, 0u,
        0xc0016900u, 0x202u, 0u,
        0xc0026900u, 0x08eu, 0u, 0u,
        0xc0012d00u, 3u, 2u,
        0xc0044700u, 0x528u, static_cast<std::uint32_t>(stencil_fence),
        (1u << 29) | static_cast<std::uint32_t>(stencil_fence >> 32), stencil_done, 0u,
    };
    std::vector stencil_only_draw(equal_draw.begin(), equal_draw.end() - 3);
    stencil_only_draw.insert(stencil_only_draw.end(), stencil_only_commands.begin(), stencil_only_commands.end());
    const auto before_stencil = backend.GetTelemetry();
    backend.SubmitGfx(stencil_only_draw.data(), stencil_only_draw.size(), nullptr, 0);
    const auto after_stencil = backend.GetTelemetry();
    ARMGT_CHECK(after_stencil.graphics_submissions_rejected == before_stencil.graphics_submissions_rejected);
    ARMGT_CHECK(after_stencil.command_buffers_submitted == before_stencil.command_buffers_submitted + 1);
    ARMGT_CHECK(memory.IsRangeGpuWritten(equal_stencil, stencil_bytes));
    ARMGT_CHECK(!memory.IsRangeGpuWritten(equal_depth, slice_bytes));
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 11, false));

    const auto check_equal = [&](int flip, std::array<std::uint8_t, 4> expected) {
        backend.SubmitGfx(equal_draw.data(), equal_draw.size(), nullptr, 0);
        if (!backend.VideoOutSubmitFlip(handle, 0, flip, false)) {
            std::fprintf(stderr, "Read-only depth flip %d failed: %s\n", flip, backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        ARMGT_CHECK(memory.IsRangeGpuWritten(equal_stencil, stencil_bytes));
        ARMGT_CHECK(!memory.IsRangeGpuWritten(equal_depth, slice_bytes));
        check_scanout(expected, true);
    };
    check_equal(12, {255, 0, 255, 255});
    ARMGT_CHECK(backend.PollCompletions());
    std::uint32_t fence = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(stencil_fence, &fence, sizeof(fence)) && fence == stencil_done);
    check_equal(13, {255, 0, 255, 255});

    const std::vector<float> unequal_pixels(slice_bytes / sizeof(float), 0.25f);
    ARMGT_CHECK(memory.WriteDirect(equal_depth, unequal_pixels.data(), slice_bytes));
    backend.NotifyGuestWrite(equal_depth, slice_bytes);
    check_equal(14, {0, 0, 0, 255});

    const GuestMemoryWrite stencil_write{equal_stencil, std::as_bytes(std::span{initial_stencil})};
    ARMGT_CHECK(memory.PublishGpuSubresources({&stencil_write, 1}));
    backend.NotifyGuestWrite(equal_stencil, stencil_bytes);
    ARMGT_CHECK(memory.WriteDirect(equal_depth, equal_pixels.data(), slice_bytes));
    backend.NotifyGuestWrite(equal_depth, slice_bytes);
    check_equal(15, {255, 0, 255, 255});

    const auto check_stencil_only = [&](std::uint64_t address, int flip, std::array<std::uint8_t, 4> expected,
                                        bool zero_on_pass = false) {
        const auto s8_base = static_cast<std::uint32_t>(address >> 8);
        const std::array state{
            0xc0056900u, 0x11u, 0x20000001u, 0u, s8_base, 0u, zero_on_pass ? s8_base : 0u,
            0xc0036900u, 0x10bu, zero_on_pass ? 0x10010u : 0u, 0xff8080u, 0xff8080u,
            0xc0016900u, 0x200u, zero_on_pass ? 0x700781u : 0x2002c1u,
            0xc0012d00u, 3u, 2u,
        };
        std::vector draw(dcb.begin(), dcb.end() - 3);
        draw.insert(draw.end(), state.begin(), state.end());
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        if (!backend.VideoOutSubmitFlip(handle, 0, flip, false)) {
            std::fprintf(stderr, "Stencil-only test failed: %s\n", backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        check_scanout(expected, true);
    };
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(equal_stencil, stencil_bytes));
    check_stencil_only(equal_stencil, 22, {0, 0, 0, 255});
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(equal_stencil, stencil_bytes));

    const std::vector<std::uint8_t> pass_stencil(stencil_bytes, 0x81);
    ARMGT_CHECK(memory.WriteDirect(test_stencil, pass_stencil.data(), stencil_bytes));
    check_stencil_only(test_stencil, 23, {255, 0, 255, 255});
    std::vector<std::uint8_t> tested_stencil(stencil_bytes);
    bool stencil_gpu_owned = false;
    ARMGT_CHECK(memory.ReadSubresource(test_stencil, tested_stencil.data(), stencil_bytes, &stencil_gpu_owned) &&
                !stencil_gpu_owned && tested_stencil == pass_stencil);
    check_stencil_only(test_stencil, 24, {255, 0, 255, 255}, true);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(test_stencil, stencil_bytes));
    check_stencil_only(test_stencil, 25, {0, 0, 0, 255});
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(test_stencil, stencil_bytes));

    constexpr auto alias_tiles_x = alias_width / 8;
    constexpr auto alias_tiles_y = alias_height / 8;
    constexpr std::uint32_t alias_clear = 0x3ec00000u;
    constexpr auto depth_commands = [=](std::uint64_t address, std::uint32_t z_info,
                                         std::uint32_t render, std::uint32_t control) {
        const auto db_base = static_cast<std::uint32_t>(address >> 8);
        return std::array{
            0xc0047600u, 0x48u, static_cast<std::uint32_t>(vs >> 8), 0u, 0u, 0u,
            0xc0047600u, 0x08u, 0u, 0u, 0u, 0u,
            0xc0086900u, 0x10u, z_info, 0u, db_base, 0u, db_base, 0u,
            (alias_tiles_x - 1) | ((alias_tiles_y - 1) << 11), alias_tiles_x * alias_tiles_y - 1,
            0xc0016900u, 0x000u, render,
            0xc0016900u, 0x00bu, alias_clear,
            0xc0016900u, 0x200u, control,
            0xc0016900u, 0x202u, 0u,
            0xc0026900u, 0x08eu, 0u, 0u,
            0xc0012d00u, 3u, 2u,
        };
    };
    constexpr auto alias_draw = depth_commands(alias_depth, 0x80000003u, 1u, 0x72u);
    const auto before_alias = backend.GetTelemetry();
    backend.SubmitGfx(alias_draw.data(), alias_draw.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().command_buffers_submitted == before_alias.command_buffers_submitted);
    backend.SubmitGfx(equal_draw.data(), equal_draw.size(), nullptr, 0);
    if (backend.GetTelemetry().graphics_submissions_rejected != before_alias.graphics_submissions_rejected) {
        std::fprintf(stderr, "Stencil rebind failed: %s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    std::vector<std::uint8_t> preserved_stencil(alias_depth - equal_stencil);
    bool gpu_owned = false;
    ARMGT_CHECK(memory.ReadSubresource(equal_stencil, preserved_stencil.data(), preserved_stencil.size(), &gpu_owned) &&
                !gpu_owned);
    ARMGT_CHECK(std::ranges::find(preserved_stencil, 0u) != preserved_stencil.end());
    ARMGT_CHECK(std::ranges::find(preserved_stencil, 0x5au) != preserved_stencil.end());
    std::vector<std::uint32_t> preserved_depth(alias_bytes / sizeof(std::uint32_t));
    ARMGT_CHECK(memory.ReadSubresource(alias_depth, preserved_depth.data(), alias_bytes, &gpu_owned) && !gpu_owned);
    ARMGT_CHECK(std::ranges::all_of(preserved_depth, [](auto word) { return word == alias_clear; }));
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 16, false));
    check_scanout({255, 0, 255, 255}, true);

    constexpr auto read_raw_commands = [=](std::uint64_t address, std::uint32_t rows) {
        return std::array{
            0xc0047600u, 0x08u, static_cast<std::uint32_t>(raw_ps >> 8), 0u, 0u, 0u,
            0xc0087600u, 0x00cu, static_cast<std::uint32_t>(address >> 8), 10u << 20, 255u | ((rows - 1) << 14),
            (9u << 28) | (8u << 20) | 0xfacu, 255u << 13, 0u, 0u, 0u,
            0xc0016900u, 0x200u, 0u,
            0xc0016900u, 0x000u, 0u,
            0xc0016900u, 0x202u, 0x00cc0010u,
            0xc0026900u, 0x08eu, 0xfu, 0xfu,
            0xc0012d00u, 3u, 2u,
        };
    };
    const auto check_raw = [&](auto& packet, int flip) {
        backend.SubmitGfx(packet.data(), packet.size(), nullptr, 0);
        if (!backend.VideoOutSubmitFlip(handle, 0, flip, false)) {
            std::fprintf(stderr, "Raster attachment reinterpretation failed: %s\n", backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        check_scanout({0, 255, 0, 255}, false);
    };
    constexpr auto read_raw_stencil = read_raw_commands(equal_stencil, stencil_bytes / (256 * sizeof(float)));
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(equal_stencil, stencil_bytes));
    check_raw(read_raw_stencil, 17);
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(equal_stencil, stencil_bytes));
    backend.SubmitGfx(equal_draw.data(), equal_draw.size(), nullptr, 0);
    check_raw(read_raw_stencil, 18);

    constexpr auto clear_raw_depth = depth_commands(raw_depth, 0x80000003u, 1u, 0x72u);
    constexpr auto write_raw_depth = depth_commands(raw_depth, 0xa0000003u, 0x40u, 0x76u);
    constexpr auto read_raw_depth = read_raw_commands(raw_depth, alias_height);
    backend.SubmitGfx(clear_raw_depth.data(), clear_raw_depth.size(), nullptr, 0);
    backend.SubmitGfx(write_raw_depth.data(), write_raw_depth.size(), nullptr, 0);
    check_raw(read_raw_depth, 19);

    constexpr auto compressed_raw_depth = depth_commands(raw_depth, 0xa0000003u, 1u, 0x72u);
    backend.SubmitGfx(compressed_raw_depth.data(), compressed_raw_depth.size(), nullptr, 0);
    backend.SubmitGfx(read_raw_depth.data(), read_raw_depth.size(), nullptr, 0);
    ARMGT_CHECK(backend.LastError().find("needs a Metal producer") != std::string::npos &&
                backend.LastError().find("raw=0") != std::string::npos &&
                backend.LastError().find("graphics shader=") != std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 20, false));

    constexpr auto read_unknown_image = read_raw_commands(raw_depth, alias_height + 1);
    backend.SubmitGfx(clear_raw_depth.data(), clear_raw_depth.size(), nullptr, 0);
    memory.MarkGpuWritten(unknown_image, sizeof(std::uint32_t));
    backend.SubmitGfx(read_unknown_image.data(), read_unknown_image.size(), nullptr, 0);
    char missing[64];
    std::snprintf(missing, sizeof(missing), "missing=%#llx", static_cast<unsigned long long>(unknown_image));
    ARMGT_CHECK(backend.LastError().find(missing) != std::string::npos);
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(raw_depth, alias_bytes) &&
                memory.IsSubresourceGpuWritten(unknown_image, sizeof(std::uint32_t)));
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 21, false));

    const std::vector<float> cube_depth_pixels(cube_layers * cube_stencil_stride, 0.0625f);
    ARMGT_CHECK(memory.WriteDirect(cube_depth, cube_depth_pixels.data(), cube_layers * cube_depth_stride));
    std::vector<std::uint8_t> cube_stencil_pixels(cube_stencil_stride);
    for (std::uint32_t layer = 0; layer < cube_layers; ++layer) {
        std::ranges::fill(cube_stencil_pixels, static_cast<std::uint8_t>(0x40u + layer));
        ARMGT_CHECK(memory.WriteDirect(cube_stencil + layer * cube_stencil_stride,
                                       cube_stencil_pixels.data(), cube_stencil_stride));
    }
    constexpr auto cube_draw = [=](std::uint32_t first, std::uint32_t last) {
        constexpr auto z = static_cast<std::uint32_t>(cube_depth >> 8);
        constexpr auto s = static_cast<std::uint32_t>(cube_stencil >> 8);
        return std::array{
            0xc0047600u, 0x48u, static_cast<std::uint32_t>(vs >> 8), 0u, 0u, 0u,
            0xc0047600u, 0x08u, 0u, 0u, 0u, 0u,
            0xc0086900u, 0x10u, 0x80000003u, 0x20000001u, z, s, z, s, 0xf81fu, 0x3ffu,
            0xc0016900u, 0x002u, first | (last << 13),
            0xc0036900u, 0x10bu, 0x10010u, 0xff0000u, 0xff0000u,
            0xc0016900u, 0x000u, 0u,
            0xc0016900u, 0x200u, 0x7007e7u,
            0xc0016900u, 0x202u, 0u,
            0xc0026900u, 0x08eu, 0u, 0u,
            0xc0012d00u, 3u, 2u,
        };
    };
    constexpr std::array cube_fence{
        0xc0044700u, 0x528u, static_cast<std::uint32_t>(stencil_fence),
        (1u << 29) | static_cast<std::uint32_t>(stencil_fence >> 32), 2u, 0u,
    };
    // Only slice two is bound as a render target. Slice zero must still read its own
    // uncompressed guest data, without synthesizing a clear or disturbing slice two.
    constexpr auto cube_subview = cube_draw(2, 2);
    constexpr std::array compare_zero{
        0xc0047600u, 0x08u, static_cast<std::uint32_t>(compare_ps >> 8), 0u, 0u, 0u,
        0xc0087600u, 0x00cu, static_cast<std::uint32_t>(cube_depth >> 8), (4u << 20) | (7u << 26),
        255u | (255u << 14), (9u << 28) | 0x924u, 255u << 13, 0u, 0u, 0u,
        0xc0016900u, 0x002u, 0u,
        0xc0016900u, 0x200u, 0u,
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0026900u, 0x08eu, 0xfu, 0xfu,
        0xc0012d00u, 3u, 2u,
    };
    backend.SubmitGfx(cube_subview.data(), cube_subview.size(), nullptr, 0);
    backend.SubmitGfx(compare_zero.data(), compare_zero.size(), nullptr, 0);
    if (!backend.VideoOutSubmitFlip(handle, 0, 33, false)) {
        std::fprintf(stderr, "Comparison of guest depth slice failed: %s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    check_scanout({0, 255, 0, 255}, false);
    const std::vector<std::uint8_t> zero_slice(cube_depth_stride);
    ARMGT_CHECK(memory.WriteDirect(cube_depth, zero_slice.data(), cube_depth_stride));
    backend.NotifyGuestWrite(cube_depth, cube_depth_stride);
    backend.SubmitGfx(cube_subview.data(), cube_subview.size(), nullptr, 0);
    backend.SubmitGfx(compare_zero.data(), compare_zero.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 34, false));
    check_scanout({255, 0, 0, 255}, false);
    backend.NotifyGuestWrite(cube_depth, cube_depth_stride);
    memory.MarkGpuWritten(cube_depth, cube_depth_stride);
    backend.SubmitGfx(cube_subview.data(), cube_subview.size(), nullptr, 0);
    backend.SubmitGfx(compare_zero.data(), compare_zero.size(), nullptr, 0);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 35, false));
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(cube_depth, cube_depth_stride));
    memory.ClearGpuWritten(cube_depth, cube_depth_stride);
    ARMGT_CHECK(memory.WriteDirect(cube_depth, cube_depth_pixels.data(), cube_depth_stride));
    backend.NotifyGuestWrite(cube_depth, cube_depth_stride);
    backend.SubmitGfx(cube_subview.data(), cube_subview.size(), nullptr, 0);
    backend.SubmitGfx(cube_fence.data(), cube_fence.size(), nullptr, 0);
    for (std::uint32_t layer = 0; layer < cube_layers; ++layer) {
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(cube_stencil + layer * cube_stencil_stride,
                                                   cube_stencil_stride) == (layer == 2));
    }
    constexpr auto cube_all = cube_draw(0, 5);
    backend.SubmitGfx(cube_all.data(), cube_all.size(), nullptr, 0);
    constexpr auto read_cube_stencil = read_raw_commands(cube_stencil, 384);
    backend.SubmitGfx(read_cube_stencil.data(), read_cube_stencil.size(), nullptr, 0);
    const MetalGuestDepthSurface cube_surface{cube_depth, cube_extent, cube_extent, MetalGuestTextureFormat::Depth32, 0};
    const auto cube_backing = DescribeMetalStencilBacking(cube_surface, cube_stencil, cube_layers);
    ARMGT_CHECK(cube_backing);
    std::vector<std::byte> cube_tiled(cube_stencil_stride), cube_linear(cube_stencil_stride);
    for (std::uint32_t layer = 0; layer < cube_layers; ++layer) {
        bool owned = false;
        ARMGT_CHECK(memory.ReadSubresource(cube_stencil + layer * cube_stencil_stride,
                                            cube_tiled.data(), cube_tiled.size(), &owned) && !owned);
        ARMGT_CHECK(cube_backing->Detile(cube_backing->mips.front(), cube_tiled, cube_linear, layer));
        const auto guard = static_cast<std::byte>(0x40u + layer);
        if (layer == 0 || layer == 2) {
            ARMGT_CHECK(cube_linear[64 * cube_extent + 64] == std::byte{0} && cube_linear.front() == guard);
        } else {
            ARMGT_CHECK(std::ranges::all_of(cube_linear, [&](auto byte) { return byte == guard; }));
        }
    }
    if (!backend.VideoOutSubmitFlip(handle, 0, 30, false)) {
        std::fprintf(stderr, "Layered Z/S8 draw failed: %s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    check_scanout({0, 255, 0, 255}, false);

    // Layer zero is empty. Layer one starts staging, layer two is another
    // clear and layer three must retain its own bank swizzle and buffer slot.
    const auto mixed_depth = DescribeMetalDepthBacking(cube_surface, cube_depth_stride, cube_layers);
    ARMGT_CHECK(mixed_depth);
    std::vector<std::byte> mixed(cube_layers * cube_depth_stride);
    for (const auto layer : {1u, 3u}) {
        std::vector<float> linear(cube_extent * cube_extent);
        for (auto y : {127u, 128u}) {
            for (auto x : {127u, 128u}) {
                linear[y * cube_extent + x] = layer == 1 ? 0.0625f : 0.5f;
            }
        }
        ARMGT_CHECK(mixed_depth->Retile(mixed_depth->mips.front(), std::as_bytes(std::span{linear}),
            std::span{mixed}.subspan(layer * cube_depth_stride, cube_depth_stride), layer));
    }
    std::memset(mixed.data() + 4 * cube_depth_stride, 0x3f, cube_depth_stride);
    const auto check_mixed = [&](std::uint32_t layer, std::array<std::uint8_t, 4> expected) {
        backend.SynchronizeGuestMemory();
        memory.ClearGpuWritten(cube_depth, mixed.size());
        ARMGT_CHECK(memory.WriteDirect(cube_depth, mixed.data(), mixed.size()));
        backend.NotifyGuestWrite(cube_depth, mixed.size());
        auto sample = compare_zero;
        sample[11] = (13u << 28) | 0x924u;
        sample[12] |= cube_layers - 1;
        sample[13] = layer | (layer << 13);
        backend.SubmitGfx(cube_all.data(), cube_all.size(), nullptr, 0);
        backend.SubmitGfx(sample.data(), sample.size(), nullptr, 0);
        ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 40 + layer, false));
        check_scanout(expected, false);
    };
    check_mixed(1, {0, 255, 0, 255});
    check_mixed(2, {255, 0, 0, 255});
    check_mixed(3, {0, 0, 255, 255});
    check_mixed(4, {0, 0, 255, 255});

    const auto check_blend_alpha = [&](std::uint32_t factor, std::optional<std::uint32_t> bits,
                                       int flip, std::uint8_t expected) {
        std::vector draw(dcb.begin(), dcb.end() - 3);
        draw.insert(draw.end(), {
            0xc0016900u, 0x000u, 0u,
            0xc0016900u, 0x200u, 0u,
            0xc0016900u, 0x1e0u, 0x60010000u | factor,
        });
        if (bits) draw.insert(draw.end(), {0xc0016900u, 0x108u, *bits});
        draw.insert(draw.end(), dcb.end() - 3, dcb.end());
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        if (!backend.VideoOutSubmitFlip(handle, 0, flip, false)) {
            std::fprintf(stderr, "Constant-alpha blend failed: %s\n", backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        check_scanout({expected, 0, expected, 255}, false);
    };
    check_blend_alpha(19, 0x3e800000u, 26, 64);
    const auto blend_compiles = backend.GetTelemetry().spirv_to_msl_compiles;
    check_blend_alpha(19, 0x3f400000u, 27, 191);
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles == blend_compiles);
    constexpr std::array clear_state{0xc0001200u, 0u};
    backend.SubmitGfx(clear_state.data(), clear_state.size(), nullptr, 0);
    check_blend_alpha(19, std::nullopt, 28, 0);
    check_blend_alpha(20, 0x3e800000u, 29, 191);

    constexpr std::uint32_t packed_guard = (0x380u << 21) | (0x340u << 10) | 0x180u;
    const std::vector<std::uint32_t> packed_backing((mapped_bytes - (packed_chain - base)) / 4, packed_guard);
    ARMGT_CHECK(memory.WriteDirect(packed_chain, packed_backing.data(), packed_backing.size() * sizeof(std::uint32_t)));
    constexpr auto float_bits = [](float value) { return std::bit_cast<std::uint32_t>(value); };
    constexpr auto draw_packed = [=](std::uint64_t address, std::uint32_t slice, std::uint32_t info) {
        return std::array{
            0xc0047600u, 0x48u, static_cast<std::uint32_t>(vs >> 8), 0u, 0u, 0u,
            0xc0047600u, 0x08u, static_cast<std::uint32_t>(ps >> 8), 0u, 0u, 0u,
            0xc0016900u, 0x202u, 0x00cc0010u,
            0xc0016900u, 0x1e0u, 0u,
            0xc0016900u, 0x1c5u, 4u,
            0xc0026900u, 0x08eu, 0xfu, 0xfu,
            0xc00b6900u, 0x318u, static_cast<std::uint32_t>(address >> 8), 63u, slice, 0u, info, 0x1ceu,
            0u, 0u, 0u, 0u, 0u,
            0xc0001000u, 480u | (270u << 16),
            0xc0016900u, 0x206u, 15u,
            0xc0066900u, 0x10fu, float_bits(240), float_bits(240), float_bits(8), float_bits(8), 0u, 0u,
            0xc0012d00u, 3u, 2u,
        };
    };
    constexpr auto draw_mip1 = draw_packed(packed_mip1, 0xfffu, 0x4171cu);
    constexpr auto draw_hdr = draw_packed(packed_color, 0x9ffu, 0x40718u);
    constexpr std::array read_hdr{
        0xc0047600u, 0x08u, static_cast<std::uint32_t>(packed_ps >> 8), 0u, 0u, 0u,
        0xc0087600u, 0x00cu, static_cast<std::uint32_t>(packed_chain >> 8), 0x1c700000u, 0x7086c3bfu,
        0x96e7032eu, 0x007fe000u, 0u, 0u, 0u,
        0xc0016900u, 0x1c5u, 9u,
        0xc0066900u, 0x10fu, float_bits(512), float_bits(512), float_bits(320), float_bits(320), 0u, 0u,
        0xc0066900u, 0x318u, static_cast<std::uint32_t>(color >> 8), 2 * tiles_x - 1, 2 * tiles_x * tiles_y - 1,
        0u, 0x828u, 8u,
        0xc0012d00u, 3u, 2u,
    };
    backend.SubmitGfx(draw_mip1.data(), draw_mip1.size(), nullptr, 0);
    backend.SubmitGfx(draw_hdr.data(), draw_hdr.size(), nullptr, 0);
    backend.SubmitGfx(read_hdr.data(), read_hdr.size(), nullptr, 0);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(packed_mip1, 0x100000));
    std::vector<std::uint32_t> cpu_half(0x20000 / sizeof(std::uint32_t));
    bool packed_gpu_owned = false;
    ARMGT_CHECK(memory.ReadSubresource(packed_mip2, cpu_half.data(), 0x20000, &packed_gpu_owned) && !packed_gpu_owned);
    ARMGT_CHECK(std::ranges::all_of(cpu_half, [](auto word) { return word == packed_guard; }));
    std::uint32_t produced = 0, padding = 0;
    ARMGT_CHECK(memory.ReadSubresource(packed_color + 0x9080, &produced, sizeof(produced), &packed_gpu_owned) &&
                !packed_gpu_owned && produced == 0x780003c0u);
    ARMGT_CHECK(memory.ReadSubresource(packed_color + 0x1bfc0, &padding, sizeof(padding), &packed_gpu_owned) &&
                !packed_gpu_owned && padding == packed_guard);
    if (!backend.VideoOutSubmitFlip(handle, 0, 31, false)) {
        std::fprintf(stderr, "Overlapping packed HDR mips failed: %s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    check_scanout({0, 255, 0, 255}, false);

    memory.MarkGpuWritten(packed_mip2, sizeof(std::uint32_t));
    backend.SubmitGfx(read_hdr.data(), read_hdr.size(), nullptr, 0);
    std::snprintf(missing, sizeof(missing), "missing=%#llx", static_cast<unsigned long long>(packed_mip2));
    ARMGT_CHECK(backend.LastError().find("mip 2") != std::string::npos &&
                backend.LastError().find(missing) != std::string::npos &&
                memory.IsSubresourceGpuWritten(packed_mip2, sizeof(std::uint32_t)));
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 32, false));
    // Two culled, instanced draws cross the command buffer vertex budget in one guest batch.
    std::vector large_frame(dcb.begin(), dcb.end() - 3);
    large_frame.insert(large_frame.end(), {
        0xc0016900u, 0x200u, 0u, 0xc0016900u, 0x205u, 3u,
        0xc0002f00u, 3u << 20,
        0xc0012d00u, 3u, 2u, 0xc0012d00u, 3u, 2u,
        0xc0002f00u, 1u, 0xc0016900u, 0x205u, 4u,
    });
    const auto rejected = backend.GetTelemetry().graphics_submissions_rejected;
    backend.SubmitGfx(large_frame.data(), large_frame.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == rejected);
    check_blend_alpha(19, 0x3f400000u, 30, 191);

    ARMGT_CHECK(::rmdir(directory) == 0);
}

constexpr std::string_view kVertexSource = R"glsl(
#version 450
layout(location = 0) out vec4 color;
const vec2 positions[3] = vec2[3](vec2(-0.75, -0.75), vec2(0.75, -0.75), vec2(-0.75, 0.25));
const float depths[4] = float[4](0.125, 0.25, 0.5, -0.25);
void main() {
    uint vertex = uint(gl_VertexIndex);
    uint triangle = vertex / 3u;
    gl_Position = vec4(positions[vertex % 3u], depths[triangle], 1.0);
    color = triangle == 1u ? vec4(17, 83, 231, 193) / 255.0 : vec4(1.0, 0.0, 1.0, 1.0);
}
)glsl";

constexpr std::string_view kFragmentSource = R"glsl(
#version 450
layout(set = 0, binding = 6) uniform Unused { vec4 value; } unused;
layout(location = 0) in vec4 color;
layout(location = 0) out vec4 output_color;
void main() {
    output_color = color;
}
)glsl";

constexpr std::string_view kMaskedColorFragmentSource = R"glsl(
#version 450
layout(location = 0) out vec4 color;
void main() {
    if (gl_FragCoord.x >= 12.0) discard;
    color = vec4(1.0);
}
)glsl";

constexpr std::string_view kBoundFragmentSource = R"glsl(
#version 450
layout(set = 2, binding = 7) uniform Color { vec4 value; } color;
layout(location = 0) out vec4 output_color;
void main() {
    output_color = color.value;
}
)glsl";

constexpr std::string_view kAttributeVertexSource = R"glsl(
#version 450
layout(location = 3) in vec4 vertex_position;
void main() {
    gl_Position = vertex_position;
}
)glsl";

constexpr std::string_view kMrtFragmentSource = R"glsl(
#version 450
layout(location = 0) out vec4 color0;
layout(location = 2) out vec4 color2;
void main() {
    color0 = vec4(223, 160, 7, 197) / 255.0;
    color2 = vec4(104, 101, 64, 111) / 255.0;
}
)glsl";

constexpr std::string_view kComparisonReadSource = R"glsl(
#version 450
layout(set = 0, binding = 0) uniform texture2D z_image;
layout(set = 0, binding = 1) uniform samplerShadow z_sampler;
layout(location = 0) out vec4 output_color;
void main() {
    float a = texture(sampler2DShadow(z_image, z_sampler), vec3(0.5, 0.5, 0.0625));
    float b = texture(sampler2DShadow(z_image, z_sampler), vec3(0.5, 0.5, 0.09375));
    output_color = vec4(1.0 - a, a - b, b, 1.0);
}
)glsl";

constexpr std::string_view kDepthReadSource = R"glsl(
#version 450
layout(set = 0, binding = 0) uniform texture2D z_image;
layout(set = 0, binding = 1) uniform sampler z_sampler;
layout(location = 0) out vec4 output_color;
void main() {
    ivec2 extent = textureSize(sampler2D(z_image, z_sampler), 0);
    float depth = textureLod(sampler2D(z_image, z_sampler), vec2(0.5), 0.0).r;
    output_color = vec4(1, 0, 0, 1);
    if (extent == ivec2(500, 600)) {
        if (depth == 0.0) output_color = vec4(0, 1, 0, 1);
        if (depth == 0.75) output_color = vec4(0, 0, 1, 1);
    }
    if (extent == ivec2(256, 128)) {
        // These linear texels address tiled Z at (64, 32) and (224, 96).
        vec4 drawn = round(texelFetch(sampler2D(z_image, z_sampler), ivec2(0, 19), 0) * 255.0);
        vec4 cleared = round(texelFetch(sampler2D(z_image, z_sampler), ivec2(0, 30), 0) * 255.0);
        if (drawn == vec4(0, 0, 0, 62) && cleared == vec4(0, 0, 192, 62)) output_color = vec4(0, 1, 0, 1);
    }
    if (extent == ivec2(256, 320)) {
        // Linear texel (0, 81) addresses four covered S8 texels beginning at (128, 160).
        vec4 drawn = round(texelFetch(sampler2D(z_image, z_sampler), ivec2(0, 81), 0) * 255.0);
        vec4 unchanged = round(texelFetch(sampler2D(z_image, z_sampler), ivec2(0, 0), 0) * 255.0);
        if (drawn == vec4(0) && unchanged == vec4(90)) output_color = vec4(0, 1, 0, 1);
    }
    if (extent == ivec2(256, 384)) {
        vec4 changed0 = round(texelFetch(sampler2D(z_image, z_sampler), ivec2(0, 10), 0) * 255.0);
        vec4 changed2 = round(texelFetch(sampler2D(z_image, z_sampler), ivec2(0, 150), 0) * 255.0);
        vec4 unchanged5 = round(texelFetch(sampler2D(z_image, z_sampler), ivec2(0, 332), 0) * 255.0);
        if (changed0 == vec4(0) && changed2 == vec4(0) && unchanged5 == vec4(69)) output_color = vec4(0, 1, 0, 1);
    }
    if (extent == ivec2(960, 540)) {
        vec3 direct = texelFetch(sampler2D(z_image, z_sampler), ivec2(128, 4), 1).rgb;
        vec3 cpu = texelFetch(sampler2D(z_image, z_sampler), ivec2(0, 0), 2).rgb;
        // This mip-2 pixel maps to render target pixel (128, 4) at a different tile pitch.
        vec3 gpu = texelFetch(sampler2D(z_image, z_sampler), ivec2(128, 132), 2).rgb;
        if (direct == vec3(1, 0, 1) && cpu == vec3(0.5, 0.25, 0.125) && gpu == vec3(1, 0, 32768)) {
            output_color = vec4(0, 1, 0, 1);
        }
    }
}
)glsl";

void WriteFixture(const std::filesystem::path& path, std::string_view source) {
    std::ofstream file(path, std::ios::binary);
    file << source;
    file.close();
    ARMGT_CHECK(file.good());
}

std::vector<std::uint32_t> ReadSpirv(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    ARMGT_CHECK(file.good());
    const auto byte_count = static_cast<std::streamoff>(file.tellg());
    ARMGT_CHECK(byte_count > 0 && byte_count % sizeof(std::uint32_t) == 0);
    std::vector<std::uint32_t> words(static_cast<std::size_t>(byte_count) / sizeof(std::uint32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(words.data()), byte_count);
    ARMGT_CHECK(file.good());
    return words;
}

using Pixel = std::array<std::uint8_t, 4>;
constexpr NSUInteger kExtent = 32;
constexpr NSUInteger kRowPitch = 256;

void CheckThin1DColorBacking() {
    using namespace armgt;
    constexpr std::uint32_t base = 0x800b1b00u;
    constexpr auto stride = 256u * 256u * 4u;
    MetalGuestColorTarget target{base, 0x1f0001fu, 0x3ffu, 0xa000u, 0x40718u, 0x1adu, 0x1000100u};
    const auto surface = ResolveMetalColorTarget(target);
    ARMGT_CHECK(surface && surface->slices.first == 0 && surface->slices.count == 6);
    ARMGT_CHECK(surface->GuestSliceBytes() == stride && surface->GuestBackingBytes() == stride * 6);
    target.view |= 2u;
    const auto view = ResolveMetalColorTarget(target);
    ARMGT_CHECK(view && view->SameBacking(*surface) && view->slices.first == 2 && view->slices.count == 4);

    constexpr std::array<std::uint32_t, 8> words{
        base, (6u << 20) | (7u << 26), 255u | (255u << 14),
        (13u << 28) | (13u << 20) | 0xfacu, (255u << 13) | 5u, 2u | (5u << 13),
    };
    const auto image = DecodeMetalGuestTexture(words, MetalGuestTextureFormat::Rg11b10Float,
                                               MetalGuestTextureType::Texture2DArray);
    ARMGT_CHECK(image && ResolveMetalColorSampleSlices(*surface, *image) == view->slices);
    auto invalid = *image;
    ++invalid.layers;
    ARMGT_CHECK(!ResolveMetalColorSampleSlices(*surface, invalid));
    invalid = *image;
    invalid.mips.front().guest_offset += 256;
    ARMGT_CHECK(!ResolveMetalColorSampleSlices(*surface, invalid));

    // GT7 uses two 480x540 HDR layers in a 512x576 tile-mode-14 allocation.
    const MetalGuestColorTarget hdr{0x80118000u, 0x3fu, 0x11ffu, 0x2000u, 0x4171cu, 0x1ceu, 0x21c01e0u};
    const auto array = ResolveMetalColorTarget(hdr);
    ARMGT_CHECK(array && array->slices.count == 2 && array->repack_11_11_10);
    auto second = DescribeMetalColorBacking(*array);
    ARMGT_CHECK(second && second->layout == MetalGuestTextureLayout::Thin2D);
    second->layers = 1;
    second->type = MetalGuestTextureType::Texture2D;
    second->address += *array->GuestSliceBytes();
    ARMGT_CHECK(!ResolveMetalColorSampleSlices(*array, *second));
    second->guest_first_layer = 1;
    ARMGT_CHECK(ResolveMetalColorSampleSlices(*array, *second) == (MetalColorSlices{1, 1}));
}

id<MTLTexture> MakeAttachment(id<MTLDevice> device, MTLPixelFormat format, NSUInteger sample_count = 1) {
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                           width:kExtent
                                                          height:kExtent
                                                       mipmapped:NO];
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.usage = MTLTextureUsageRenderTarget;
    if (sample_count > 1) {
        descriptor.textureType = MTLTextureType2DMultisample;
        descriptor.sampleCount = sample_count;
    }
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    ARMGT_CHECK(texture);
    return texture;
}

Pixel ExpectPixel(id<MTLBuffer> buffer, NSUInteger x, NSUInteger y, Pixel expected) {
    const auto* data = static_cast<const std::uint8_t*>(buffer.contents) + y * kRowPitch + x * 4;
    const Pixel actual{data[0], data[1], data[2], data[3]};
    if (actual != expected) {
        std::fprintf(stderr, "Pixel (%lu, %lu) read [%u, %u, %u, %u], expected [%u, %u, %u, %u]\n",
                     x, y, actual[0], actual[1], actual[2], actual[3], expected[0], expected[1],
                     expected[2], expected[3]);
    }
    ARMGT_CHECK(actual == expected);
    return actual;
}

id<MTLBuffer> ReadColor(id<MTLCommandBuffer> commands, id<MTLTexture> color, NSUInteger slice = 0,
                        MTLSize extent = MTLSizeMake(kExtent, kExtent, 1), NSUInteger row_pitch = kRowPitch) {
    const auto plane_bytes = extent.height * row_pitch;
    id<MTLBuffer> readback = [commands.device newBufferWithLength:plane_bytes
                                                         options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    ARMGT_CHECK(readback && blit);
    [blit copyFromTexture:color
              sourceSlice:slice
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:extent
                 toBuffer:readback
        destinationOffset:0
   destinationBytesPerRow:row_pitch
 destinationBytesPerImage:plane_bytes];
    [blit endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "GPU command buffer failed: %s\n",
                     commands.error.localizedDescription.UTF8String ?: "(no detail)");
    }
    ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
    return readback;
}

void RunCroppedDepthFloat(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    constexpr NSUInteger extent = 2 * kExtent;
    auto* info = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                    width:extent height:extent mipmapped:NO];
    info.textureType = MTLTextureType2DArray;
    info.arrayLength = 2;
    info.storageMode = MTLStorageModePrivate;
    info.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> depth = [device newTextureWithDescriptor:info];
    std::array<float, extent * extent> source;
    source.fill(0.25f);
    source[8 * extent + 8] = 0.625f;
    id<MTLBuffer> upload = [device newBufferWithBytes:source.data() length:sizeof(source)
                                             options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    ARMGT_CHECK(depth && upload && blit);
    [blit copyFromBuffer:upload sourceOffset:0 sourceBytesPerRow:extent * sizeof(float)
     sourceBytesPerImage:sizeof(source) sourceSize:MTLSizeMake(extent, extent, 1)
               toTexture:depth destinationSlice:1 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    id<MTLComputePipelineState> pipeline = nil;
    std::string error;
    id<MTLTexture> cropped = armgt::EncodeMetalDepthFloatCopy(commands, depth, 1, MTLSizeMake(kExtent, kExtent, 1),
                                                             pipeline, error);
    ARMGT_CHECK(cropped && cropped.width == kExtent && cropped.height == kExtent &&
                cropped.pixelFormat == MTLPixelFormatR32Float);
    const auto result = ReadColor(commands, cropped);
    float center = 0;
    std::memcpy(&center, static_cast<const std::byte*>(result.contents) + 8 * kRowPitch + 8 * sizeof(float),
                sizeof(center));
    ARMGT_CHECK(center == 0.625f);
}

void RunCroppedDepthCompare(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    using namespace armgt;
    // T# used by GT7 vertex shader 0x59b5b0b6 for its depth comparison.
    constexpr std::array descriptor{0x80058000u, 0x1c400000u, 0x710dc77fu, 0x94000924u,
                                    0x00ffe000u, 0u, 0u, 0u};
    const auto sample = DecodeMetalGuestSampledDepth(descriptor, MetalGuestTextureFormat::Depth32,
                                                    MetalGuestTextureType::Texture2D);
    constexpr auto pitch = 2048u;
    constexpr auto rows = 1152u;
    constexpr auto width = 1920u;
    constexpr auto height = 1080u;
    constexpr auto stride = pitch * rows * sizeof(float);
    ARMGT_CHECK(sample && sample->crop && sample->surface.address == 0x8005800000ull);
    ARMGT_CHECK(sample->surface.width == pitch && sample->surface.height == rows &&
                sample->crop->width == width && sample->crop->height == height &&
                sample->RequiredSliceBytes() == stride);
    ARMGT_CHECK(sample->MatchesBacking(sample->surface, stride) &&
                !sample->MatchesBacking(sample->surface, stride + 256));
    auto invalid = descriptor;
    invalid[4] = (pitch - 2) << 13;
    ARMGT_CHECK(!DecodeMetalGuestSampledDepth(invalid, MetalGuestTextureFormat::Depth32,
                                             MetalGuestTextureType::Texture2D));
    invalid = descriptor;
    invalid[6] |= 1u << 21;
    ARMGT_CHECK(!DecodeMetalGuestSampledDepth(invalid, MetalGuestTextureFormat::Depth32,
                                             MetalGuestTextureType::Texture2D));

    auto* source_info = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
        width:pitch height:rows mipmapped:NO];
    source_info.textureType = MTLTextureType2DArray;
    source_info.storageMode = MTLStorageModePrivate;
    source_info.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
    id<MTLTexture> depth = [device newTextureWithDescriptor:source_info];
    std::vector<float> pixels(pitch * rows, 0.25f);
    pixels[(height - 1) * pitch + width - 1] = 0.75f;
    id<MTLBuffer> upload = [device newBufferWithBytes:pixels.data() length:stride options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    ARMGT_CHECK(depth && upload && blit);
    const auto origin = MTLOriginMake(0, 0, 0);
    [blit copyFromBuffer:upload sourceOffset:0 sourceBytesPerRow:pitch * sizeof(float)
     sourceBytesPerImage:stride sourceSize:MTLSizeMake(pitch, rows, 1)
               toTexture:depth destinationSlice:0 destinationLevel:0 destinationOrigin:origin];
    [blit endEncoding];

    std::size_t remaining = width * height * sizeof(float);
    std::string error;
    id<MTLTexture> cropped = MakeMetalSampledDepthView(commands, depth, *sample, remaining, error);
    ARMGT_CHECK(cropped && remaining == 0 && cropped.pixelFormat == MTLPixelFormatDepth32Float &&
                cropped.width == width && cropped.height == height);
    auto uncropped_sample = *sample;
    uncropped_sample.crop.reset();
    // More layers than the image has: keep the existing ones, never abort.
    auto excess = uncropped_sample;
    excess.type = MetalGuestTextureType::Texture2DArray;
    excess.slices = {0, static_cast<std::uint32_t>(depth.arrayLength + 2)};
    id<MTLTexture> clamped = MakeMetalSampledDepthView(commands, depth, excess, remaining, error);
    ARMGT_CHECK(clamped && clamped.arrayLength == depth.arrayLength);
    excess.slices = {static_cast<std::uint32_t>(depth.arrayLength), 1};
    ARMGT_CHECK(!MakeMetalSampledDepthView(commands, depth, excess, remaining, error));
    error.clear();
    id<MTLTexture> uncropped = MakeMetalSampledDepthView(commands, depth, uncropped_sample, remaining, error);
    ARMGT_CHECK(uncropped && uncropped.width == pitch && uncropped.height == rows);

    const MetalMslSource vertex{R"msl(
#include <metal_stdlib>
using namespace metal;
vertex float4 main_vs(uint id [[vertex_id]]) {
    constexpr float2 points[] = {{-1.0, -1.0}, {3.0, -1.0}, {-1.0, 3.0}};
    return float4(points[id], 0.0, 1.0);
}
)msl", "main_vs"};
    const MetalMslSource fragment{R"msl(
#include <metal_stdlib>
using namespace metal;
fragment float4 main_ps(depth2d<float> visible [[texture(0)]], depth2d<float> padded [[texture(1)]]) {
    constexpr sampler nearest(coord::normalized, address::clamp_to_edge, filter::nearest, compare_func::less);
    constexpr float2 uv = float2(1919.5 / 1920.0, 1079.5 / 1080.0);
    return float4(visible.sample_compare(nearest, uv, 0.5), padded.sample_compare(nearest, uv, 0.5), 0.0, 1.0);
}
)msl", "main_ps"};
    auto* pipeline_info = [MTLRenderPipelineDescriptor new];
    pipeline_info.vertexFunction = CompileMetalFunction(device, vertex, "Compare test vertex", error);
    pipeline_info.fragmentFunction = CompileMetalFunction(device, fragment, "Compare test fragment", error);
    ARMGT_CHECK(pipeline_info.vertexFunction && pipeline_info.fragmentFunction);
    pipeline_info.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:pipeline_info error:nil];
    id<MTLTexture> color = MakeAttachment(device, MTLPixelFormatRGBA8Unorm);
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = color;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> draw = [commands renderCommandEncoderWithDescriptor:pass];
    ARMGT_CHECK(pipeline && color && draw);
    [draw setRenderPipelineState:pipeline];
    [draw setFragmentTexture:cropped atIndex:0];
    [draw setFragmentTexture:uncropped atIndex:1];
    [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [draw endEncoding];
    ExpectPixel(ReadColor(commands, color), kExtent / 2, kExtent / 2, {255, 0, 0, 255});
}

void RunDepthReadbackLayout(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    using namespace armgt;
    constexpr MetalGuestDepthSurface surface{0x800a160000ull, 512, 256, MetalGuestTextureFormat::Depth32, 0};
    constexpr auto row_bytes = surface.width * sizeof(float);
    constexpr auto slice_bytes = row_bytes * surface.height;
    constexpr auto padded_bytes = slice_bytes + kPs4PageSize;
    const auto captured = DescribeMetalDepthBacking(surface, slice_bytes, 1);
    const auto padded = DescribeMetalDepthBacking(surface, padded_bytes, 2);
    ARMGT_CHECK(captured && padded && captured->GuestReadBytes() == slice_bytes &&
                padded->GuestReadBytes() == 2 * padded_bytes);
    ARMGT_CHECK(!DescribeMetalDepthBacking(surface, slice_bytes - 256, 1));
    auto* info = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
        width:surface.width height:surface.height mipmapped:NO];
    info.textureType = MTLTextureType2DArray;
    info.arrayLength = 2;
    info.storageMode = MTLStorageModePrivate;
    info.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> texture = [device newTextureWithDescriptor:info];
    std::vector<std::uint32_t> source(surface.width * surface.height);
    std::iota(source.begin(), source.end(), 0x3e800000u);
    id<MTLBuffer> upload = [device newBufferWithBytes:source.data() length:slice_bytes
                                              options:MTLResourceStorageModeShared];
    ARMGT_CHECK(texture && upload);

    // Each checksum covers every visible byte using shadGT's Liverpool macro-tile address calculation.
    constexpr std::array<std::uint64_t, 2> expected_hash{0x80295fcb81e81325ull, 0xe50dc4d57ce81325ull};
    const auto extent = MTLSizeMake(surface.width, surface.height, 1);
    for (std::uint32_t slice = 0; slice < expected_hash.size(); ++slice) {
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        ARMGT_CHECK(blit);
        [blit copyFromBuffer:upload sourceOffset:0 sourceBytesPerRow:row_bytes sourceBytesPerImage:slice_bytes
                  sourceSize:extent toTexture:texture destinationSlice:slice destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        const auto readback = ReadColor(commands, texture, slice, extent, row_bytes);
        const std::span<const std::byte> pixels{static_cast<const std::byte*>(readback.contents), slice_bytes};
        ARMGT_CHECK(std::ranges::equal(pixels, std::as_bytes(std::span{source})));
        const auto& backing = slice == 0 ? *captured : *padded;
        const auto& mip = backing.mips.front();
        std::vector<std::byte> tiled(mip.guest_slice_bytes, std::byte{0xa5});
        ARMGT_CHECK(backing.Retile(mip, pixels, tiled, slice));
        std::uint64_t hash = 0xcbf29ce484222325ull;
        for (const auto byte : std::span{tiled}.first(slice_bytes)) {
            hash = (hash ^ std::to_integer<std::uint8_t>(byte)) * 0x100000001b3ull;
        }
        ARMGT_CHECK(hash == expected_hash[slice]);
        ARMGT_CHECK(std::ranges::all_of(std::span{tiled}.subspan(slice_bytes), [](auto byte) {
            return byte == std::byte{0xa5};
        }));
    }
}

void RunStencilZeroOnDepthPass(id<MTLDevice> device, id<MTLCommandQueue> queue,
                               const armgt::MetalRasterPrograms& programs) {
    using namespace armgt;
    constexpr auto color_format = MTLPixelFormatRGBA8Unorm;
    constexpr auto depth_format = MTLPixelFormatDepth32Float;
    constexpr Pixel background{0, 0, 255, 255};
    constexpr Pixel rendered{17, 83, 231, 193};
    const auto stencil = MakeAttachment(device, MTLPixelFormatStencil8);
    std::string error;
    const auto pipeline = MetalRasterPipeline::Create(device, programs, color_format, error, depth_format,
        {}, MTLPrimitiveTopologyClassTriangle, true);
    ARMGT_CHECK(stencil && pipeline);
    const MetalStencilFace zero_on_pass{.pass = MetalStencilOp::Zero, .write_mask = 0xff};
    const MetalRasterTarget target{
        .color = MakeAttachment(device, color_format), .depth = MakeAttachment(device, depth_format),
        .clear_color = MTLClearColorMake(0, 0, 1, 1), .clear_depth = 0.25,
        .depth_state = CreateMetalDepthState(device, MetalDepthCompare::Equal, false,
                                             MetalStencilState{zero_on_pass, zero_on_pass}),
        .stencil = stencil,
    };
    ARMGT_CHECK(target.depth_state);
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    auto* clear = [MTLRenderPassDescriptor renderPassDescriptor];
    clear.stencilAttachment.texture = stencil;
    clear.stencilAttachment.loadAction = MTLLoadActionClear;
    clear.stencilAttachment.storeAction = MTLStoreActionStore;
    clear.stencilAttachment.clearStencil = 0x5a;
    id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:clear];
    ARMGT_CHECK(encoder);
    [encoder endEncoding];

    ARMGT_CHECK(pipeline->Encode(commands, target, {6, 3}, error)); // Fragment depth 0.5 fails.
    auto contents = ReadColor(commands, stencil);
    const auto byte = [&](NSUInteger x, NSUInteger y) {
        return static_cast<const std::uint8_t*>(contents.contents)[y * kRowPitch + x];
    };
    ARMGT_CHECK(byte(8, 8) == 0x5a && byte(26, 8) == 0x5a);
    ExpectPixel(ReadColor([queue commandBuffer], target.color), 8, 8, background);
    commands = [queue commandBuffer];
    ARMGT_CHECK(pipeline->Encode(commands, target, {3, 3}, error)); // Fragment depth 0.25 passes.
    contents = ReadColor(commands, stencil);
    ARMGT_CHECK(byte(8, 8) == 0 && byte(26, 8) == 0x5a);
    const auto color = ReadColor([queue commandBuffer], target.color);
    ExpectPixel(color, 8, 8, rendered);
    ExpectPixel(color, 26, 8, background);
}

void RunStencilMaskedTest(id<MTLDevice> device, id<MTLCommandQueue> queue,
                          const armgt::MetalRasterPrograms& programs) {
    using namespace armgt;
    constexpr auto color_format = MTLPixelFormatRGBA8Unorm;
    constexpr Pixel background{0, 0, 255, 255};
    constexpr Pixel rendered{17, 83, 231, 193};
    const auto stencil = MakeAttachment(device, MTLPixelFormatStencil8);
    std::string error;
    const auto pipeline = MetalRasterPipeline::Create(device, programs, color_format, error, MTLPixelFormatInvalid,
        {}, MTLPrimitiveTopologyClassTriangle, true);
    const MetalStencilFace face{.compare = MetalDepthCompare::Equal, .read_mask = 0x80};
    const MetalRasterTarget target{
        .color = MakeAttachment(device, color_format), .depth = nil, .clear_color = MTLClearColorMake(0, 0, 1, 1),
        .depth_state = CreateMetalDepthState(device, MetalDepthCompare::Always, false, MetalStencilState{face, face}),
        .stencil = stencil, .stencil_refs = {0x80, 0x80},
    };
    ARMGT_CHECK(pipeline && target.depth_state);
    std::array<std::uint8_t, kExtent * kRowPitch> initial{};
    for (NSUInteger y = 0; y < kExtent; ++y) {
        for (NSUInteger x = 0; x < kExtent; ++x) {
            initial[y * kRowPitch + x] = static_cast<std::uint8_t>(((x + 3 * y) & 0x7f) | (x < 16 ? 0x80 : 0));
        }
    }
    id<MTLBuffer> upload = [device newBufferWithBytes:initial.data() length:initial.size()
                                              options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    ARMGT_CHECK(upload && blit);
    [blit copyFromBuffer:upload sourceOffset:0 sourceBytesPerRow:kRowPitch sourceBytesPerImage:initial.size()
              sourceSize:MTLSizeMake(kExtent, kExtent, 1) toTexture:stencil destinationSlice:0
        destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    for (const bool clockwise : {false, true}) {
        const MetalRasterDraw draw{.geometry = MetalTriangleList{3, 3}, .faces = {.clockwise = clockwise}};
        ARMGT_CHECK(pipeline->EncodePass(commands, target, {&draw, 1}, error));
        const auto color = ReadColor(commands, target.color);
        ExpectPixel(color, 8, 8, rendered);
        ExpectPixel(color, 20, 8, background);
        ExpectPixel(color, 26, 8, background);
        const auto checked = ReadColor([queue commandBuffer], stencil);
        const auto* values = static_cast<const std::uint8_t*>(checked.contents);
        for (NSUInteger y = 0; y < kExtent; ++y) {
            ARMGT_CHECK(std::equal(values + y * kRowPitch, values + y * kRowPitch + kExtent,
                                   initial.begin() + y * kRowPitch));
        }
        commands = [queue commandBuffer];
    }

    auto writes = target;
    const MetalStencilState faces{
        {.compare = MetalDepthCompare::Equal, .pass = MetalStencilOp::Replace, .read_mask = 0x80, .write_mask = 0x0f},
        {.compare = MetalDepthCompare::Equal, .pass = MetalStencilOp::Invert, .read_mask = 0x80, .write_mask = 0x0f},
    };
    writes.depth_state = CreateMetalDepthState(device, MetalDepthCompare::Always, false, faces);
    writes.stencil_refs = {0x85, 0};
    ARMGT_CHECK(writes.depth_state);
    const MetalRasterDraw front{.geometry = MetalTriangleList{3, 3}, .faces = {.clockwise = true}};
    ARMGT_CHECK(pipeline->EncodePass(commands, writes, {&front, 1}, error));
    const auto front_color = ReadColor(commands, target.color);
    ExpectPixel(front_color, 8, 8, rendered);
    ExpectPixel(front_color, 20, 8, background);
    commands = [queue commandBuffer];
    const MetalRasterDraw back{.geometry = MetalTriangleList{3, 3}, .faces = {.clockwise = false}};
    ARMGT_CHECK(pipeline->EncodePass(commands, writes, {&back, 1}, error));
    const auto back_color = ReadColor(commands, target.color);
    ExpectPixel(back_color, 8, 8, background);
    ExpectPixel(back_color, 20, 8, rendered);
    const auto updated = ReadColor([queue commandBuffer], stencil);
    const auto* values = static_cast<const std::uint8_t*>(updated.contents);
    ARMGT_CHECK(values[8 * kRowPitch + 8] == 0xa5 && values[8 * kRowPitch + 20] == 0x23);
}

void RunMultisampledDepthStencil(id<MTLDevice> device, id<MTLCommandQueue> queue,
                                 const armgt::MetalRasterPrograms& programs,
                                 std::span<const std::uint32_t> masked_color_fragment) {
    using namespace armgt;
    constexpr auto color_format = MTLPixelFormatRGBA8Unorm;
    constexpr auto depth_format = MTLPixelFormatDepth32Float;
    constexpr NSUInteger samples = 2;
    std::string error;
    const auto producer = MetalRasterPipeline::Create(device, {programs.vertex, masked_color_fragment, true},
        MTLPixelFormatInvalid, error, depth_format, {}, MTLPrimitiveTopologyClassTriangle, false, samples);
    const auto overlay = MetalRasterPipeline::Create(device, programs, color_format, error,
        depth_format, {}, MTLPrimitiveTopologyClassTriangle, true, samples);
    ARMGT_CHECK(producer && overlay);
    MetalRasterTarget depth{
        .depth = MakeAttachment(device, depth_format, samples), .clear_depth = 0,
        .depth_state = CreateMetalDepthState(device, MetalDepthCompare::GreaterEqual, true),
    };
    const MetalStencilFace face{
        .compare = MetalDepthCompare::NotEqual, .pass = MetalStencilOp::Replace, .read_mask = 1, .write_mask = 1,
    };
    const MetalRasterTarget layout{
        .color = MakeAttachment(device, color_format, samples), .depth = depth.depth,
        .clear_color = MTLClearColorMake(0, 0, 0, 1), .depth_load = MetalRasterLoad::Load,
        .depth_state = CreateMetalDepthState(device, MetalDepthCompare::GreaterEqual, false, MetalStencilState{face, face}),
        .stencil = MakeAttachment(device, MTLPixelFormatStencil8, samples), .stencil_refs = {1, 1},
    };
    auto commands = [queue commandBuffer];
    auto* stencil_clear = [MTLRenderPassDescriptor renderPassDescriptor];
    stencil_clear.stencilAttachment.texture = layout.stencil;
    stencil_clear.stencilAttachment.loadAction = MTLLoadActionClear;
    stencil_clear.stencilAttachment.storeAction = MTLStoreActionStore;
    stencil_clear.stencilAttachment.clearStencil = 0x80;
    auto seed = [commands renderCommandEncoderWithDescriptor:stencil_clear];
    ARMGT_CHECK(seed);
    [seed endEncoding];
    ARMGT_CHECK(producer->Encode(commands, depth, {6, 3}, error));

    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto* color = pass.colorAttachments[0];
    color.texture = layout.color;
    color.resolveTexture = MakeAttachment(device, color_format);
    color.loadAction = MTLLoadActionLoad;
    color.storeAction = MTLStoreActionMultisampleResolve;
    const auto draw_and_read = [&](std::uint32_t first_vertex) {
        ARMGT_CHECK(overlay->Encode(commands, layout, {first_vertex, 3}, error));
        auto resolve = [commands renderCommandEncoderWithDescriptor:pass];
        ARMGT_CHECK(resolve);
        [resolve endEncoding];
        auto result = ReadColor(commands, color.resolveTexture);
        commands = [queue commandBuffer];
        return result;
    };
    constexpr Pixel background{0, 0, 0, 255};
    const auto rejected_depth = draw_and_read(3);
    ExpectPixel(rejected_depth, 8, 8, background); // Z=0.25 fails and leaves stencil at 0x80.
    ExpectPixel(rejected_depth, 14, 8, {17, 83, 231, 193}); // The producer's discard left clear Z in this region.
    const auto passed = draw_and_read(6);
    ExpectPixel(passed, 8, 8, {255, 0, 255, 255}); // Z=0.5 passes and sets only stencil bit 0.
    ExpectPixel(passed, 14, 8, background); // The prior successful sample set the masked stencil bit.
    bool edge_sample = false;
    const auto* bytes = static_cast<const std::uint8_t*>(passed.contents);
    for (NSUInteger y = 0; y < kExtent; ++y) {
        for (NSUInteger x = 0; x < kExtent; ++x) {
            const auto* pixel = bytes + y * kRowPitch + x * 4;
            edge_sample |= pixel[0] == 128 && pixel[1] == 0 && pixel[2] == 128 && pixel[3] == 255;
        }
    }
    ARMGT_CHECK(edge_sample);
    ExpectPixel(draw_and_read(6), 8, 8, background); // The same samples now fail the masked stencil test.
}

void RunMixedSrgbMips(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    using namespace armgt;
    constexpr std::uint64_t base = 0x8000000000ull;
    char file[] = "/tmp/armgt-mixed-srgb-XXXXXX";
    const auto fd = ::mkstemp(file);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(0, base, kPs4PageSize, 0, 3, file, false) == Status::Ok);
    ARMGT_CHECK(::close(fd) == 0 && ::unlink(file) == 0);
    constexpr std::uint32_t cpu_pixel = 0xff0302c0u, rendered_pixel = 0xaf503287u;
    ARMGT_CHECK(memory.WriteDirect(base + 256, &cpu_pixel, 4));
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                    width:8 height:8 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsagePixelFormatView | MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    auto source = [device newTextureWithDescriptor:desc];
    [source replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&rendered_pixel bytesPerRow:4];
    const MetalGuestTexture image{
        .format = MetalGuestTextureFormat::Rgba8Srgb, .type = MetalGuestTextureType::Texture2D,
        .layout = MetalGuestTextureLayout::Linear, .address = base,
        .swizzle = {MetalGuestSwizzle::Red, MetalGuestSwizzle::Green, MetalGuestSwizzle::Blue, MetalGuestSwizzle::Alpha},
        .mips = {{0, 256, 8, 8, 1, 8}, {256, 256, 4, 4, 1, 8}}, .layers = 1,
    };
    const std::array<MetalGuestTextureSliceSource, 2> planes{{{source, 0}, {}}};
    std::size_t remaining = 1u << 20;
    std::string error;
    auto commands = [queue commandBuffer];
    auto mixed = UploadMixedGuestTexture(commands, memory, image, planes, remaining, error);
    ARMGT_CHECK(mixed && mixed.pixelFormat == MTLPixelFormatRGBA8Unorm_sRGB);
    [commands commit];
    [commands waitUntilCompleted];
    ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
    std::uint32_t actual;
    for (NSUInteger level = 0; level < 2; ++level) {
        [mixed getBytes:&actual bytesPerRow:4 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:level];
        ARMGT_CHECK(actual == (level == 0 ? rendered_pixel : cpu_pixel));
    }

    // A mixed CPU/GPU patch must filter invalid destinations before encoding.
    constexpr std::uint32_t new_cpu = 0xff4c5092u, new_gpu = 0xaf122c9bu;
    ARMGT_CHECK(memory.WriteDirect(base + 256, &new_cpu, 4));
    [source replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&new_gpu bytesPerRow:4];
    const std::array<MetalGuestTexturePatchSlice, 4> delta{{
        {0, 0, {source, 0, 0}}, {0, 1, {source, 99, 0}}, {1, 0, {}}, {2, 0, {source, 0, 0}},
    }};
    commands = [queue commandBuffer];
    ARMGT_CHECK(PatchMixedGuestTexture(commands, memory, image, mixed, mixed, delta,
                                       remaining, error, true) == mixed);
    [commands commit];
    [commands waitUntilCompleted];
    ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
    for (NSUInteger level = 0; level < 2; ++level) {
        [mixed getBytes:&actual bytesPerRow:4 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:level];
        ARMGT_CHECK(actual == (level == 0 ? new_gpu : new_cpu));
    }

    auto storage = image;
    storage.format = MetalGuestTextureFormat::Rgba8Unorm;
    storage.mips.push_back({kPs4PageSize, 256, 2, 2, 1, 8});
    const std::array<MetalGuestTextureSliceSource, 3> sources{{{source, 0}, {}, {source, 99}}};
    commands = [queue commandBuffer];
    auto writable = UploadMixedGuestTexture(commands, memory, storage, sources, remaining, error,
        true, 0b011, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView);
    ARMGT_CHECK(writable && writable.mipmapLevelCount == 3 && (writable.usage & MTLTextureUsageShaderWrite));
    [commands commit];
    [commands waitUntilCompleted];
    ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
    for (NSUInteger level = 0; level < 2; ++level) {
        [writable getBytes:&actual bytesPerRow:4 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:level];
        ARMGT_CHECK(actual == (level == 0 ? new_gpu : new_cpu));
    }
}

void RunMultisampledGuestDepth(const std::vector<std::uint32_t>& vertex,
                               const std::vector<std::uint32_t>& fragment, bool async_compute) {
    using namespace armgt;
    constexpr std::uint64_t htile = 0x800a250800ull;
    constexpr std::uint64_t depth = 0x800a258000ull;
    constexpr std::uint64_t stencil = 0x800a358000ull;
    constexpr std::uint64_t base = 0x800a24c000ull;
    constexpr std::uint64_t vs = base + 0x100;
    constexpr std::uint64_t ps = base + 0x200;
    constexpr std::uint64_t fence = base + 0x300;
    constexpr std::size_t depth_bytes = 0x100000;
    constexpr std::size_t stencil_bytes = 0x40000;
    constexpr auto color = stencil + stencil_bytes;
    constexpr auto color_bytes = 512 * 256 * sizeof(std::uint32_t);
    constexpr auto mapped = color + color_bytes - base;
    char file[] = "/tmp/armgt-msaa-depth-XXXXXX";
    const auto fd = ::mkstemp(file);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, mapped) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, base, mapped, 0, 3, file, false) == Status::Ok);
    constexpr std::uint64_t sparse = 0xa900000000ull;
    constexpr std::uint32_t page_bytes = 65536;
    constexpr auto dense = sparse + 8 * page_bytes;
    ARMGT_CHECK(::ftruncate(fd, mapped + 10 * page_bytes) == 0);
    ARMGT_CHECK(memory.MapRegion(3, dense, 8 * page_bytes, mapped + 2 * page_bytes, 3, file, false) == Status::Ok);
    ARMGT_CHECK(memory.MapRegion(1, sparse, page_bytes, mapped, 3, file, false) == Status::Ok);
    ARMGT_CHECK(memory.MapRegion(2, sparse + 3 * page_bytes, page_bytes, mapped + page_bytes, 3, file, false) == Status::Ok);
    ARMGT_CHECK(::close(fd) == 0 && ::unlink(file) == 0);

    MetalBackendConfig config{.create_window = false};
    config.async_compute_execution = async_compute;
    auto& shaders = config.verified_raster_programs.emplace_back();
    const auto shader = [&](MetalVerifiedShaderProgram& program, std::uint64_t address,
                            std::uint32_t instruction, const std::vector<std::uint32_t>& spirv) {
        program.gcn = {instruction, 0xbf810000u};
        program.spirv = spirv;
        ARMGT_CHECK(memory.WriteDirect(address, program.gcn.data(), 8));
        std::array<std::uint8_t, 28> record{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
        constexpr auto length = 8u << 8;
        std::memcpy(record.data() + 8, &length, sizeof(length));
        ARMGT_CHECK(memory.WriteDirect(address + 8, record.data(), record.size()));
    };
    shader(shaders.vertex.program, vs, 0x7e000280u, vertex);
    shader(shaders.fragment.emplace().program, ps, 0x7e000281u, fragment);
    const MetalVerifiedShaderSrt direct_user_data{
        .dword_count = 16,
        .refresh = [](const GuestMemoryMap&, std::span<const std::uint32_t, 16> user,
                      std::span<std::uint32_t> flat, std::string&) {
            std::ranges::copy(user, flat.begin());
            return true;
        },
    };
    shaders.vertex.srt = direct_user_data;
    shaders.fragment->srt = direct_user_data;
    // The test's raw Z data is invalid. The register clear is proved by the full zero HTILE plane.
    const std::vector<std::uint32_t> invalid_z(depth_bytes / sizeof(std::uint32_t), 0x7fc00000u);
    ARMGT_CHECK(memory.WriteDirect(depth, invalid_z.data(), depth_bytes));

    constexpr std::array programs{
        0xc0047600u, 0x48u, std::uint32_t(vs >> 8), 0u, 0u, 0u,
        0xc0047600u, 0x08u, std::uint32_t(ps >> 8), 0u, 0u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0016900u, 0x1c5u, 4u,
    };
    constexpr std::array draw{
        0xc0016900u, 0x000u, 0x60u, // Raw Z and S8 writes, matching the captured DB_RENDER_CONTROL.
        0xc0026900u, 0x08eu, 0u, 0xfu,
        0xc0086900u, 0x010u, 0xa0102007u, 0x20102001u, std::uint32_t(depth >> 8), std::uint32_t(stencil >> 8),
        std::uint32_t(depth >> 8), std::uint32_t(stencil >> 8), 0xf83fu, 0x7ffu,
        0xc0016900u, 0x005u, std::uint32_t(htile >> 8),
        0xc0016900u, 0x2afu, 8u,
        0xc0016900u, 0x200u, 0x7007e6u,
        0xc0012d00u, 3u, 2u,
        0xc0016900u, 0x200u, 0x5005e3u,
        0xc0036900u, 0x10bu, 0x30030u, 0x10101u, 0x10101u,
        0xc0012d00u, 3u, 2u,
        0xc0016900u, 0x200u, 0x5005e2u,
        0xc0012d00u, 3u, 2u,
        0xc0044700u, 0x528u, std::uint32_t(fence), (1u << 29) | std::uint32_t(fence >> 32), 1u, 0u,
    };
    const auto check_rejected = [&](std::uint64_t edited, std::string_view reason) {
        constexpr std::uint8_t nonuniform = 1;
        ARMGT_CHECK(memory.WriteDirect(edited, &nonuniform, sizeof(nonuniform)));
        DirectMetalBackend backend;
        ARMGT_CHECK(backend.Initialize(config, &memory));
        backend.SubmitGfx(programs.data(), programs.size(), nullptr, 0);
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        if (backend.LastError().find(reason) == std::string::npos) {
            std::fprintf(stderr, "Multisample depth unexpectedly failed: %s\n", backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 1);
        ARMGT_CHECK(!memory.IsSubresourceGpuWritten(depth, depth_bytes));
        ARMGT_CHECK(!memory.IsSubresourceGpuWritten(stencil, stencil_bytes));
        constexpr std::uint8_t zero = 0;
        ARMGT_CHECK(memory.WriteDirect(edited, &zero, sizeof(zero)));
    };
    check_rejected(htile + 0x3fff, "does not contain a uniform register clear");
    // The guest draw replaces only bit zero. Give the two samples distinct high bits.
    std::vector<std::uint8_t> initial_stencil(stencil_bytes);
    for (std::size_t i = 0; i < initial_stencil.size(); ++i) {
        initial_stencil[i] = static_cast<std::uint8_t>(((i ^ (i >> 7) ^ (i >> 14)) << 1) & 0xfe);
    }
    ARMGT_CHECK(memory.WriteDirect(stencil, initial_stencil.data(), stencil_bytes));
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.SubmitGfx(programs.data(), programs.size(), nullptr, 0);

    // The metadata fill changes the owner of bytes in a previously rendered color allocation.
    constexpr std::array prior_color{
        0xc0026900u, 0x08eu, 0xfu, 0xfu,
        0xc0016900u, 0x200u, 0u,
        0xc0066900u, 0x318u, std::uint32_t(htile >> 8), 7u, 63u, 0u, 0x828u, 8u,
        0xc0012d00u, 3u, 2u,
        0xc0044700u, 0x528u, std::uint32_t(fence), (1u << 29) | std::uint32_t(fence >> 32), 2u, 0u,
    };
    constexpr std::array clear_metadata{
        0xc0055000u, 2u << 29, 0u, 0u, std::uint32_t(htile), std::uint32_t(htile >> 32), 0x4000u,
    };
    backend.SubmitGfx(prior_color.data(), prior_color.size(), nullptr, 0);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(htile, 0x4000));
    backend.SubmitGfx(clear_metadata.data(), clear_metadata.size(), nullptr, 0);
    const auto timeout = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (memory.IsSubresourceGpuWritten(htile, 0x4000) && std::chrono::steady_clock::now() < timeout) {
        backend.PollCompletions();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(htile, 0x4000));
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    if (backend.GetTelemetry().graphics_submissions_rejected) {
        std::fprintf(stderr, "Multisample layout depth rejected: %s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(depth, depth_bytes));
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(stencil, stencil_bytes));

    // Two coverage positions, but only one stored HDR color. Both Z and S8
    // are subsequently read back in full, including the per-sample high bits.
    constexpr std::uint32_t background = 0x701c0380u; // RGB 0.5, packed 11/11/10
    const auto test_mask = [&](std::uint32_t control, std::uint32_t reference, std::uint32_t expected,
                               std::uint32_t fill = 0x701c0380u, std::uint32_t edit = 0u) {
        std::vector<std::uint32_t> seed(color_bytes / 4, fill);
        if (edit) seed.at(0x28800 / 4) = edit;
        ARMGT_CHECK(memory.WriteDirect(color, seed.data(), color_bytes));
        backend.NotifyGuestWrite(color, color_bytes);
        // Tile-mode 14 at (128,64), macrotile 5, bank 1, pipe 0.
        constexpr auto interior = color + 0x28800;
        constexpr auto result = fence + 24;
        constexpr std::uint32_t zero = 0;
        ARMGT_CHECK(memory.WriteDirect(result, &zero, sizeof(zero)));
        const std::array masked{
            0xc0026900u, 0x08eu, 0xfu, 0xfu,
            0xc00b6900u, 0x318u, std::uint32_t(color >> 8), 63u, 2047u, 0u, 0x40718u, 0x1ceu,
            0u, 0u, 0u, 0u, 0u,
            0xc0001000u, 512u | (256u << 16),
            0xc0016900u, 0x2f8u, 0x108001u,
            0xc0016900u, 0x292u, 3u,
            0xc0016900u, 0x1e0u, (control & 1u) ? 0x21040104u : 0x61040104u,
            0xc0026900u, 0x200u, control, 0x51101u,
            0xc0036900u, 0x10bu, 0u, reference, reference,
            0xc0012d00u, 3u, 2u,
            0xc0055000u, 0u, std::uint32_t(interior), std::uint32_t(interior >> 32),
            std::uint32_t(result), std::uint32_t(result >> 32), 4u,
        };
        backend.SubmitGfx(masked.data(), masked.size(), nullptr, 0);
        if (backend.GetTelemetry().graphics_submissions_rejected) {
            std::fprintf(stderr, "Single-sample color with 2x Z/S rejected: %s\n", backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        std::uint32_t pixel = 0;
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        do {
            backend.PollCompletions();
            ARMGT_CHECK(memory.ReadNonFaulting(result, &pixel, sizeof(pixel)));
            if (!pixel) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (!pixel && std::chrono::steady_clock::now() < limit);
        if (pixel != expected) {
            std::fprintf(stderr, "Masked color for control %#x, ref %#x was %#x, expected %#x\n",
                         control, reference, pixel, expected);
            ARMGT_CHECK(false);
        }
    };
    test_mask(0xc2u, 0x808000u, background);     // Greater fails at equal depth.
    // Unequal HDR channels reveal a channel-order mistake. Keep a single
    // differing texel far from the prefix, midpoint, and end in the next case.
    constexpr std::uint32_t unequal = (0x1d1u << 22) | (0x321u << 11) | 0x431u;
    test_mask(0xc2u, 0x808000u, unequal, unequal);
    test_mask(0xc2u, 0x808000u, unequal, background, unequal);
    test_mask(0xc2u, 0x808000u, background); // Rewriting the full seed must restore the original color.
    test_mask(0x22u, 0x808000u, 0x7c1c03e0u);   // Add magenta to the original gray.
    test_mask(0x5005c1u, 0x101u, background);   // Both stencil samples have bit zero set.
    test_mask(0x5005c1u, 0xff0808u, 0x780003c0u);
    test_mask(0x5005c1u, 0x200u, 0x741a03a0u); // Only sample one has bit one set.

    constexpr std::array read_planes{
        0xc0055000u, 0u, std::uint32_t(depth), std::uint32_t(depth >> 32),
        std::uint32_t(fence + 8), std::uint32_t(fence >> 32), 4u,
        0xc0055000u, 0u, std::uint32_t(stencil), std::uint32_t(stencil >> 32),
        std::uint32_t(fence + 12), std::uint32_t(fence >> 32), 4u,
    };
    backend.SubmitGfx(read_planes.data(), read_planes.size(), nullptr, 0);
    const auto read_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (memory.IsSubresourceGpuWritten(stencil, stencil_bytes) && std::chrono::steady_clock::now() < read_deadline) {
        backend.PollCompletions();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (backend.GetTelemetry().graphics_submissions_rejected) {
        std::fprintf(stderr, "Multisample depth/stencil DMA: %s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    bool gpu_owned = true;
    std::vector<float> z(depth_bytes / sizeof(float));
    std::vector<std::uint8_t> s8(stencil_bytes);
    ARMGT_CHECK(memory.ReadSubresource(depth, z.data(), depth_bytes, &gpu_owned) && !gpu_owned);
    ARMGT_CHECK(memory.ReadSubresource(stencil, s8.data(), stencil_bytes, &gpu_owned) && !gpu_owned);
    ARMGT_CHECK(std::ranges::all_of(z, [](float v) { return v == 0 || v == 0.125f; }));
    for (std::size_t i = 0; i < s8.size(); ++i) {
        ARMGT_CHECK((s8[i] & 0xfe) == initial_stencil[i]);
        s8[i] &= 1;
    }
    ARMGT_CHECK(std::ranges::count(z, 0.125f) > 1000 && std::ranges::count(s8, 1) == std::ranges::count(z, 0.125f));
    // Tile-mode 1 addresses for the two samples at interior (128,64) and exterior (384,192).
    for (unsigned sample = 0; sample < 2; ++sample) {
        ARMGT_CHECK(z[8192 + sample] == 0.125f && s8[32768 + sample] == 1);
        ARMGT_CHECK(z[60928 + sample] == 0 && s8[243712 + sample] == 0);
    }

    // Two resident 256x128 pages lie diagonally across a 512x256 D16 PRT target.
    const std::vector<std::uint16_t> far_depth(page_bytes / 2, 0xffff);
    for (const auto page : {0u, 3u}) {
        ARMGT_CHECK(memory.WriteDirect(sparse + page * page_bytes, far_depth.data(), page_bytes));
    }
    // (128,64) maps to pipe 0, bank 6 on the first page. A preexisting
    // near sample there must reject the triangle while (129,64) accepts it.
    constexpr std::uint16_t near_depth = 0;
    ARMGT_CHECK(memory.WriteDirect(sparse + 0x3000, &near_depth, sizeof(near_depth)));
    const std::array sparse_words{std::uint32_t(sparse >> 8), 0x00200000u,
        511u | (255u << 14), 0x90600924u, 511u << 13, 0u, 0u, 0u};
    const auto sample_view = DecodeMetalGuestTexture(sparse_words, MetalGuestTextureFormat::R16Unorm,
                                                    MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(sample_view && sample_view->mips.front().guest_slice_bytes == 4 * page_bytes);
    std::size_t upload_budget = 4 * page_bytes;
    std::string sparse_error;
    auto sampled = UploadGuestSampledTexture(MTLCreateSystemDefaultDevice(), memory, *sample_view,
                                            upload_budget, sparse_error);
    ARMGT_CHECK(sampled);
    const auto sample_u16 = [&](NSUInteger x, NSUInteger y) {
        std::uint16_t value = 0xcccc;
        [sampled getBytes:&value bytesPerRow:2 fromRegion:MTLRegionMake2D(x, y, 1, 1) mipmapLevel:0];
        return value;
    };
    ARMGT_CHECK(sample_u16(128, 64) == 0 && sample_u16(129, 64) == 0xffff);
    ARMGT_CHECK(sample_u16(256, 0) == 0 && sample_u16(0, 128) == 0 && sample_u16(256, 128) == 0xffff);
    {
        auto device = sampled.device;
        auto queue = [device newCommandQueue];
        auto commands = [queue commandBuffer];
        upload_budget = 4 * page_bytes;
        auto storage = UploadGuestSampledTexture(device, memory, *sample_view, upload_budget, sparse_error,
                                                MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        ARMGT_CHECK(storage);
        NSError* error = nil;
        auto lib = [device newLibraryWithSource:@R"(
            #include <metal_stdlib>
            using namespace metal;
            kernel void paint(texture2d<float, access::write> dst, uint i [[thread_position_in_grid]]) {
                dst.write(float4(0.25f), uint2((i & 1) * 256, (i >> 1) * 128));
            }
            kernel void probe(texture2d<float, access::read> src, device float* out,
                              uint i [[thread_position_in_grid]]) {
                out[i] = src.read(uint2((i & 1) * 256, (i >> 1) * 128)).r;
            }
        )" options:nil error:&error];
        ARMGT_CHECK(lib);
        auto result = [device newBufferWithLength:8 * sizeof(float) options:MTLResourceStorageModeShared];
        const auto dispatch = [&](NSString* name, NSUInteger offset) {
            auto pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
            ARMGT_CHECK(pipeline);
            auto enc = [commands computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setTexture:storage atIndex:0];
            if ([name isEqualToString:@"probe"]) [enc setBuffer:result offset:offset atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(4,1,1)];
            [enc endEncoding];
        };
        dispatch(@"probe", 0);
        dispatch(@"paint", 0);
        [commands commit];
        [commands waitUntilCompleted];
        ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
        std::vector<MetalGuestStorageWriteback> writes;
        ARMGT_CHECK(ReadBackGuestStorageTexture(storage, memory, *sample_view, writes, sparse_error, 1));
        ARMGT_CHECK(writes.size() == 2 && writes[0].address == sparse && writes[1].address == sparse + 3 * page_bytes);
        for (const auto& write : writes) {
            ARMGT_CHECK(write.bytes.size() == page_bytes && memory.WriteDirect(write.address, write.bytes.data(), page_bytes));
        }
        upload_budget = 4 * page_bytes;
        storage = UploadGuestSampledTexture(device, memory, *sample_view, upload_budget, sparse_error);
        ARMGT_CHECK(storage);
        commands = [queue commandBuffer];
        dispatch(@"probe", 4 * sizeof(float));
        [commands commit];
        [commands waitUntilCompleted];
        ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
        const auto* values = static_cast<const float*>(result.contents);
        ARMGT_CHECK(values[0] == 1 && values[1] == 0 && values[2] == 0 && values[3] == 1);
        ARMGT_CHECK(values[4] > 0.249f && values[4] < 0.251f && values[5] == 0 && values[6] == 0 &&
                    values[7] == values[4]);
        commands = [queue commandBuffer];
        auto* empty_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Unorm
                                                                             width:512 height:256 mipmapped:NO];
        empty_desc.storageMode = MTLStorageModePrivate;
        empty_desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        ARMGT_CHECK(!NewSparseR16Texture(commands, empty_desc, sparse, 512, {}, sparse_error));
        upload_budget = 0;
        ARMGT_CHECK(!NewUnmappedR16Binding(commands, sparse, 512, 256, 512, true, upload_budget, sparse_error));
        upload_budget = 8 * page_bytes;
        storage = NewUnmappedR16Binding(commands, sparse, 512, 256, 512, true, upload_budget, sparse_error);
        ARMGT_CHECK(storage && (storage.usage & MTLTextureUsageShaderWrite) && upload_budget < 8 * page_bytes);
        dispatch(@"paint", 0);
        storage = NewUnmappedR16Binding(commands, sparse, 512, 256, 512, false, upload_budget, sparse_error);
        ARMGT_CHECK(storage && !(storage.usage & MTLTextureUsageShaderWrite));
        dispatch(@"probe", 0);
        [commands commit];
        [commands waitUntilCompleted];
        ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
        ARMGT_CHECK(values[0] == 0 && values[1] == 0 && values[2] == 0 && values[3] == 0);
        for (const auto page : {0u, 3u}) {
            ARMGT_CHECK(memory.WriteDirect(sparse + page * page_bytes, far_depth.data(), page_bytes));
        }
        ARMGT_CHECK(memory.WriteDirect(sparse + 0x3000, &near_depth, sizeof(near_depth)));
    }
    constexpr std::array sparse_draw{
        0xc0016900u, 0x000u, 0u,
        0xc0086900u, 0x010u, 0x80604001u, 0x20604000u, std::uint32_t(sparse >> 8), 0u,
        std::uint32_t(sparse >> 8), 0u, 63u | (31u << 11), 2047u,
        0xc0016900u, 0x200u, 0x96u,
        0xc0012d00u, 3u, 2u,
        0xc0044700u, 0x528u, std::uint32_t(fence), (1u << 29) | std::uint32_t(fence >> 32), 3u, 0u,
    };
    backend.SubmitGfx(sparse_draw.data(), sparse_draw.size(), nullptr, 0);
    for (const auto page : {0u, 1u, 2u, 3u}) {
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(sparse + page * page_bytes, page_bytes) == (page == 0 || page == 3));
    }
    constexpr std::array sparse_dma{
        0xc0055000u, 0u, std::uint32_t(sparse), std::uint32_t(sparse >> 32),
        std::uint32_t(fence + 16), std::uint32_t(fence >> 32), 4u,
    };
    backend.SubmitGfx(sparse_dma.data(), sparse_dma.size(), nullptr, 0);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (memory.IsSubresourceGpuWritten(sparse, page_bytes) && std::chrono::steady_clock::now() < deadline) {
        backend.PollCompletions();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::vector<std::uint16_t> result(page_bytes / 2);
    for (const auto page : {0u, 3u}) {
        ARMGT_CHECK(memory.ReadSubresource(sparse + page * page_bytes, result.data(), page_bytes, &gpu_owned) && !gpu_owned);
        if (page == 0) {
            ARMGT_CHECK(result[0x3000 / 2] == 0 && result[0x3000 / 2 + 1] == 8192);
            result[0x3000 / 2] = 0xffff;
        }
        ARMGT_CHECK(std::ranges::all_of(result, [](auto v) { return v == 0xffff || v == 8192; }));
    }
    backend.SubmitGfx(sparse_draw.data(), sparse_draw.size(), nullptr, 0);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(sparse, page_bytes));
    backend.NotifyMemoryMappingChanged(sparse + 3 * page_bytes, page_bytes);
    ARMGT_CHECK(memory.UnmapRegion(2) == Status::Ok);
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(sparse, 4 * page_bytes));
    ARMGT_CHECK(memory.ReadNonFaulting(sparse, result.data(), page_bytes));
    ARMGT_CHECK(result[0x3000 / 2] == 0 && result[0x3000 / 2 + 1] == 8192);
    ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);

    // A fully resident D16 target can start with one native load clear.
    // Verify that the clear survives outside the triangle and that the
    // normal guest depth comparison still accepts the interior sample.
    for (unsigned index = 0; index < 2; ++index) {
        const auto address = dense + index * 4 * page_bytes;
        const std::uint16_t initial = index ? 0x8080u : 0xffffu;
        std::vector<std::uint16_t> plane(4 * page_bytes / sizeof(initial), initial);
        ARMGT_CHECK(memory.WriteDirect(address, plane.data(), 4 * page_bytes));
        auto seeded = sparse_draw;
        seeded[7] = seeded[9] = static_cast<std::uint32_t>(address >> 8);
        backend.SubmitGfx(seeded.data(), seeded.size(), nullptr, 0);
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(address, 4 * page_bytes));
        auto read = sparse_dma;
        read[2] = static_cast<std::uint32_t>(address);
        read[3] = static_cast<std::uint32_t>(address >> 32);
        backend.SubmitGfx(read.data(), read.size(), nullptr, 0);
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (memory.IsSubresourceGpuWritten(address, 4 * page_bytes) && std::chrono::steady_clock::now() < limit) {
            backend.PollCompletions();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ARMGT_CHECK(memory.ReadSubresource(address, plane.data(), 4 * page_bytes, &gpu_owned) && !gpu_owned);
        ARMGT_CHECK(plane[0x3000 / 2] == 8192 && std::ranges::count(plane, initial) > 1000);
        ARMGT_CHECK(std::ranges::all_of(plane, [=](auto value) { return value == initial || value == 8192; }));
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
    }

    // A color allocation reuses the tail of the HTILE-enabled 2x Z surface.
    // Preserve the actual samples from the completed depth draw across the rebind.
    ARMGT_CHECK(memory.WriteDirect(depth, invalid_z.data(), depth_bytes));
    auto compressed_draw = draw;
    compressed_draw[2] &= ~(1u << 6);
    backend.SubmitGfx(compressed_draw.data(), compressed_draw.size(), nullptr, 0);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(depth, depth_bytes));
    auto rebind_color = prior_color;
    rebind_color[9] = std::uint32_t((depth + depth_bytes - kPs4PageSize) >> 8);
    rebind_color[13] = 0x28u; // RGBA color load
    backend.SubmitGfx(rebind_color.data(), rebind_color.size(), nullptr, 0);
    if (backend.GetTelemetry().graphics_submissions_rejected) {
        std::fprintf(stderr, "Compressed MSAA depth/color rebind failed: %s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    ARMGT_CHECK(memory.ReadSubresource(depth, z.data(), depth_bytes - kPs4PageSize, &gpu_owned) && !gpu_owned);
    ARMGT_CHECK(z[8192] == 0.125f && z[8193] == 0.125f && z[60928] == 0 && z[60929] == 0);
}

void RunRasterFaces(id<MTLDevice> device, id<MTLCommandQueue> queue, armgt::MetalRasterPrograms programs) {
    using namespace armgt;
    constexpr auto color_format = MTLPixelFormatRGBA8Unorm;
    constexpr auto depth_format = MTLPixelFormatDepth32Float;
    constexpr Pixel rendered{17, 83, 231, 193};
    constexpr Pixel clear{0, 0, 255, 255};
    std::string error;
    const auto positive_y = MetalRasterPipeline::Create(device, programs, color_format, error);
    programs.flip_vertex_y = false;
    const auto negative_y = MetalRasterPipeline::Create(device, programs, color_format, error);
    ARMGT_CHECK(positive_y && negative_y);

    for (const auto primitive : {0u, 1u, 2u, 3u, 10u, 11u, 17u, 18u}) {
        ARMGT_CHECK(DecodeMetalRasterFaceState(primitive, 7).cull == MetalFaceCull::None);
    }
    for (const auto primitive : {4u, 5u, 6u, 9u, 12u, 13u, 19u, 20u, 21u}) {
        ARMGT_CHECK(DecodeMetalRasterFaceState(primitive, 7).cull == MetalFaceCull::Both);
    }

    struct DrawCase {
        bool positive_y;
        std::uint32_t polygon_control;
        bool visible;
    };
    constexpr std::array cases{
        DrawCase{true, 6, true},  // Positive guest Y, clockwise front, cull back.
        DrawCase{true, 2, false},
        DrawCase{true, 1, true},
        DrawCase{false, 2, true}, // Negative guest Y, counterclockwise front, cull back.
        DrawCase{false, 6, false},
        DrawCase{true, 7, false},
    };
    const auto make_target = [&] {
        return MetalRasterTarget{
            MakeAttachment(device, color_format), MakeAttachment(device, depth_format),
            MTLClearColorMake(0, 0, 1, 1), 0.75,
        };
    };
    for (const auto& test : cases) {
        const auto& pipeline = test.positive_y ? *positive_y : *negative_y;
        const auto target = make_target();
        const MetalRasterDraw draw{
            .geometry = MetalTriangleList{3, 3},
            .faces = DecodeMetalRasterFaceState(4, test.polygon_control),
        };
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        ARMGT_CHECK(pipeline.EncodePass(commands, target, {&draw, 1}, error));
        const auto y = test.positive_y ? 8u : 23u;
        const auto readback = ReadColor(commands, target.color);
        ExpectPixel(readback, 8, y, test.visible ? rendered : clear);
        ExpectPixel(readback, 8, test.positive_y ? 23u : 8u, clear);
        const auto depth_pixels = ReadColor([queue commandBuffer], target.depth);
        float depth = 0;
        std::memcpy(&depth, static_cast<const std::byte*>(depth_pixels.contents) + y * kRowPitch + 8 * 4,
                    sizeof(depth));
        ARMGT_CHECK(depth == (test.visible ? 0.25f : 0.75f));
    }

    const auto target = make_target();
    const std::array mixed{
        MetalRasterDraw{.geometry = MetalTriangleList{0, 3}, .faces = DecodeMetalRasterFaceState(4, 7)},
        MetalRasterDraw{.geometry = MetalTriangleList{3, 3}, .faces = DecodeMetalRasterFaceState(17, 7)},
    };
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    ARMGT_CHECK(positive_y->EncodePass(commands, target, mixed, error));
    ExpectPixel(ReadColor(commands, target.color), 8, 8, rendered);
}

void RunSingleLayerCullModes(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    using namespace armgt;
    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:@R"MSL(
#include <metal_stdlib>
using namespace metal;
struct RasterOutput { float4 position [[position]]; uint layer [[render_target_array_index]]; };
vertex RasterOutput vs(uint index [[vertex_id]], device atomic_uint& calls [[buffer(0)]]) {
    atomic_fetch_add_explicit(&calls, 1, memory_order_relaxed);
    return {float4(index == 1 ? 3.0 : -1.0, index == 2 ? 3.0 : -1.0, 0, 1), 0};
}
fragment half4 ps(device atomic_uint& calls [[buffer(0)]]) {
    atomic_fetch_add_explicit(&calls, 1, memory_order_relaxed);
    return half4(1, 0, 0, 1);
}
)MSL" options:nil error:&error];
    if (!library) std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
    ARMGT_CHECK(library);
    auto* layout = [MTLRenderPipelineDescriptor new];
    layout.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    layout.vertexFunction = [library newFunctionWithName:@"vs"];
    layout.fragmentFunction = [library newFunctionWithName:@"ps"];
    layout.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:layout error:&error];
    ARMGT_CHECK(pipeline);
    const std::uint32_t zero = 0;
    id<MTLBuffer> vertex_calls = [device newBufferWithBytes:&zero length:sizeof(zero)
                                                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> fragment_calls = [device newBufferWithBytes:&zero length:sizeof(zero)
                                                      options:MTLResourceStorageModeShared];
    ARMGT_CHECK(vertex_calls && fragment_calls);
    id<MTLTexture> color = MakeAttachment(device, MTLPixelFormatRGBA8Unorm);
    std::string pass_error;
    const MetalRasterTarget target{.color = color, .clear_color = MTLClearColorMake(0, 0, 1, 1)};
    auto* pass = MakeMetalRasterPass(target, device, layout.colorAttachments[0].pixelFormat,
                                     MTLPixelFormatInvalid, pass_error);
    ARMGT_CHECK(pass && pass.renderTargetArrayLength == 1);
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
    [encoder setRenderPipelineState:pipeline];
    [encoder setVertexBuffer:vertex_calls offset:0 atIndex:0];
    [encoder setFragmentBuffer:fragment_calls offset:0 atIndex:0];
    SetMetalRasterFaces(encoder, DecodeMetalRasterFaceState(4, 7), MetalRasterPassScissor(pass));
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];
    ExpectPixel(ReadColor(commands, color), 8, 8, {0, 0, 255, 255});
    ARMGT_CHECK(*static_cast<const std::uint32_t*>(vertex_calls.contents) == 3);
    ARMGT_CHECK(*static_cast<const std::uint32_t*>(fragment_calls.contents) == 0);

    commands = [queue commandBuffer];
    encoder = [commands renderCommandEncoderWithDescriptor:pass];
    [encoder setRenderPipelineState:pipeline];
    [encoder setVertexBuffer:vertex_calls offset:0 atIndex:0];
    [encoder setFragmentBuffer:fragment_calls offset:0 atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];
    ExpectPixel(ReadColor(commands, color), 8, 8, {255, 0, 0, 255});
}

void RunLayeredColor(id<MTLDevice> device, id<MTLCommandQueue> queue,
                     const armgt::MetalRasterPrograms& programs) {
    using namespace armgt;
    constexpr auto format = MTLPixelFormatRGBA8Unorm;
    constexpr auto depth_format = MTLPixelFormatDepth32Float;
    std::string error;
    const auto pipeline = MetalRasterPipeline::Create(device, programs, format, error, depth_format);
    ARMGT_CHECK(pipeline);
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                      width:kExtent height:kExtent mipmapped:NO];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = 6;
    desc.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> color = [device newTextureWithDescriptor:desc];
    desc.pixelFormat = depth_format;
    desc.width = 2 * kExtent;
    id<MTLTexture> depth = [device newTextureWithDescriptor:desc];
    auto* depth_info = [MTLDepthStencilDescriptor new];
    depth_info.depthCompareFunction = MTLCompareFunctionLess;
    id<MTLDepthStencilState> depth_read = [device newDepthStencilStateWithDescriptor:depth_info];
    ARMGT_CHECK(color && depth && depth_read);
    std::array<Pixel, kExtent * kExtent> guard;
    guard.fill({0, 255, 0, 255});
    for (NSUInteger i = 0; i < color.arrayLength; ++i) {
        [color replaceRegion:MTLRegionMake2D(0, 0, kExtent, kExtent) mipmapLevel:0 slice:i
                   withBytes:guard.data() bytesPerRow:kExtent * sizeof(Pixel) bytesPerImage:sizeof(guard)];
    }
    constexpr float initial_depth = 0.375f;
    const MetalRasterTarget depth_clear{
        .depth = depth, .clear_depth = initial_depth, .depth_slices = {1, 3},
    };
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    auto* clear_pass = MakeMetalRasterPass(depth_clear, device, MTLPixelFormatInvalid, depth_format, error);
    ARMGT_CHECK(clear_pass);
    id<MTLRenderCommandEncoder> clear = [commands renderCommandEncoderWithDescriptor:clear_pass];
    ARMGT_CHECK(clear);
    [clear endEncoding];
    auto target = depth_clear;
    target.color = color;
    target.color_slices = {2, 3};
    target.clear_color = MTLClearColorMake(0, 0, 1, 1);
    target.depth_load = MetalRasterLoad::Load;
    target.depth_state = depth_read;
    auto incompatible_clear = target;
    incompatible_clear.depth_load = MetalRasterLoad::Clear;
    ARMGT_CHECK(!MakeMetalRasterPass(incompatible_clear, device, format, depth_format, error));
    const std::array draws{
        MetalRasterDraw{.geometry = MetalTriangleList{3, 3}},
        MetalRasterDraw{.geometry = MetalTriangleList{6, 3}},
    };
    ARMGT_CHECK(pipeline->EncodePass(commands, target, draws, error));
    ExpectPixel(ReadColor(commands, color, 2), 8, 8, {17, 83, 231, 193});
    ExpectPixel(ReadColor([queue commandBuffer], color, 4), 8, 8, {0, 0, 255, 255});
    ExpectPixel(ReadColor([queue commandBuffer], color, 5), 8, 8, {0, 255, 0, 255});
    const auto depth_pixels = ReadColor([queue commandBuffer], depth, 1);
    float sampled_depth = 0;
    std::memcpy(&sampled_depth, static_cast<const std::byte*>(depth_pixels.contents) + 8 * kRowPitch + 8 * 4,
                sizeof(sampled_depth));
    ARMGT_CHECK(sampled_depth == initial_depth);

    // Blue Moon Bay binds a four-layer R32 shadow target covering 16 MiB.
    const MetalGuestColorTarget registers{0x80206000, 0x7f, 0x3fff, 0x6000, 0x40710, 0x1ce, 0x4000400};
    const auto surface = ResolveMetalColorTarget(registers);
    ARMGT_CHECK(surface && surface->encoding == MetalColorEncoding::R32Float &&
                surface->GuestBackingBytes() == (16u << 20));
    const auto image = DescribeMetalColorBacking(*surface);
    ARMGT_CHECK(image && image->layers == 4 && image->type == MetalGuestTextureType::Texture2DArray &&
                image->layout == MetalGuestTextureLayout::Thin2D);
    desc.pixelFormat = MTLPixelFormatR32Float;
    desc.width = surface->width;
    desc.height = surface->height;
    desc.arrayLength = image->layers;
    id<MTLTexture> shadow = [device newTextureWithDescriptor:desc];
    ARMGT_CHECK(shadow);
    const MetalRasterTarget shadows{.color = shadow, .clear_color = MTLClearColorMake(0.625, 0, 0, 1),
                                    .color_slices = surface->slices};
    commands = [queue commandBuffer];
    auto* pass = MakeMetalRasterPass(shadows, device, desc.pixelFormat, MTLPixelFormatInvalid, error);
    ARMGT_CHECK(pass && pass.renderTargetArrayLength == image->layers);
    auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
    for (NSUInteger slice = 0; slice < image->layers; ++slice) {
        float texel = 0;
        [shadow getBytes:&texel bytesPerRow:sizeof(texel) bytesPerImage:sizeof(texel)
              fromRegion:MTLRegionMake2D(511, 511, 1, 1) mipmapLevel:0 slice:slice];
        ARMGT_CHECK(texel == 0.625f);
    }
}

void RunMultipleRenderTargets(id<MTLDevice> device, id<MTLCommandQueue> queue,
                              const armgt::MetalRasterPrograms& programs) {
    using namespace armgt;
    constexpr auto rgba = MTLPixelFormatRGBA8Unorm;
    constexpr auto bgra = MTLPixelFormatBGRA8Unorm;
    constexpr auto additive = (1u << 30) | (1u << 8) | 1u;
    MetalRasterColorLayout layout{};
    layout[0] = {rgba, {.write_mask = 0x5}};
    layout[2] = {bgra, {.blend = additive, .write_mask = 0xa}};
    std::string error;
    const auto pipeline = MetalRasterPipeline::Create(device, programs, layout, error, MTLPixelFormatInvalid);
    if (!pipeline) std::fprintf(stderr, "%s\n", error.c_str());
    ARMGT_CHECK(pipeline);

    const auto make_array = [&](MTLPixelFormat format) {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                          width:kExtent height:kExtent mipmapped:NO];
        desc.textureType = MTLTextureType2DArray;
        desc.arrayLength = 6;
        desc.usage = MTLTextureUsageRenderTarget;
        return [device newTextureWithDescriptor:desc];
    };
    id<MTLTexture> first = make_array(rgba);
    id<MTLTexture> second = make_array(bgra);
    ARMGT_CHECK(first && second);
    MetalRasterTarget target{
        .color = first, .clear_color = MTLClearColorMake(10.0 / 255, 20.0 / 255, 30.0 / 255, 1),
        .color_slices = {1, 2},
    };
    target.extra_colors[1] = {second, {3, 2}, MetalRasterLoad::Clear,
                              MTLClearColorMake(40.0 / 255, 50.0 / 255, 60.0 / 255, 20.0 / 255)};

    auto invalid = target;
    invalid.extra_colors[1].texture = first;
    invalid.extra_colors[1].slices = {1, 2};
    const MetalRasterColorFormats same_formats{rgba, MTLPixelFormatInvalid, rgba};
    ARMGT_CHECK(!MakeMetalRasterPass(invalid, device, same_formats, MTLPixelFormatInvalid, error));
    ARMGT_CHECK(error.find("overlap") != std::string::npos);

    id<MTLCommandBuffer> commands = [queue commandBuffer];
    const auto encoded = pipeline->Encode(commands, target, {3, 3}, error);
    if (!encoded) std::fprintf(stderr, "%s\n", error.c_str());
    ARMGT_CHECK(encoded);
    ExpectPixel(ReadColor(commands, first, 1), 8, 8, {223, 20, 7, 255});
    ExpectPixel(ReadColor([queue commandBuffer], second, 3), 8, 8, {60, 151, 40, 131});
    ExpectPixel(ReadColor([queue commandBuffer], first, 2), 8, 8, {10, 20, 30, 255});
    ExpectPixel(ReadColor([queue commandBuffer], second, 4), 8, 8, {60, 50, 40, 20});

    target.clear_color.green = 33.0 / 255;
    target.extra_colors[1].load = MetalRasterLoad::Load;
    commands = [queue commandBuffer];
    ARMGT_CHECK(pipeline->Encode(commands, target, {3, 3}, error));
    ExpectPixel(ReadColor(commands, first, 1), 8, 8, {223, 33, 7, 255});
    ExpectPixel(ReadColor([queue commandBuffer], second, 3), 8, 8, {60, 252, 40, 242});

    // A missing full-overwrite pipeline can clear the discarded slice
    // without damaging the contents of another attachment in the pass.
    const MetalRasterColorFormats formats{rgba, MTLPixelFormatInvalid, bgra};
    const auto defer = [&](MetalRasterTarget pending) {
        pending.ClearDiscardedColors();
        auto* pass = MakeMetalRasterPass(pending, device, formats, MTLPixelFormatInvalid, error);
        ARMGT_CHECK(pass);
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass];
        ARMGT_CHECK(enc);
        [enc endEncoding];
        return cmd;
    };
    target.color_load = MetalRasterLoad::DontCare;
    ExpectPixel(ReadColor(defer(target), first, 1), 8, 8, {10, 33, 30, 255});
    ExpectPixel(ReadColor([queue commandBuffer], second, 3), 8, 8, {60, 252, 40, 242});
    target.color_load = MetalRasterLoad::Load;
    target.clear_color.red = 1.0;
    target.extra_colors[1].load = MetalRasterLoad::DontCare;
    ExpectPixel(ReadColor(defer(target), second, 3), 8, 8, {60, 50, 40, 20});
    ExpectPixel(ReadColor([queue commandBuffer], first, 1), 8, 8, {10, 33, 30, 255});

    // A smaller secondary target clips the pass, not the primary backing.
    MetalColorRenderArea area;
    area.Include(kExtent, kExtent);
    ARMGT_CHECK(!area.mixed && area.OverwriteRows(kExtent, kExtent, 0) == 0);
    area.Include(16, 24);
    ARMGT_CHECK(area.mixed && area.width == 16 && area.height == 24);
    ARMGT_CHECK(!area.OverwriteRows(kExtent, kExtent, 0));
    ARMGT_CHECK(!area.OverwriteRows(kExtent, kExtent, 4));
    ARMGT_CHECK(area.OverwriteRows(16, 24, 4) == 4);
    auto* small = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:bgra
                                                                    width:16 height:24 mipmapped:NO];
    small.textureType = MTLTextureType2DArray;
    small.arrayLength = 2;
    small.usage = MTLTextureUsageRenderTarget;
    auto& secondary = target.extra_colors[1];
    secondary.texture = [device newTextureWithDescriptor:small];
    secondary.slices = {0, 2};
    secondary.load = MetalRasterLoad::Clear;
    auto* clipped = MakeMetalRasterPass(target, device, formats, MTLPixelFormatInvalid, error);
    ARMGT_CHECK(clipped && clipped.renderTargetWidth == area.width && clipped.renderTargetHeight == area.height);
    commands = [queue commandBuffer];
    ARMGT_CHECK(pipeline->Encode(commands, target, {3, 3}, error));
    const auto pixels = ReadColor(commands, first, 1);
    ExpectPixel(pixels, 8, 8, {223, 33, 7, 255});
    ExpectPixel(pixels, 17, 8, {10, 33, 30, 255});
    ExpectPixel(pixels, 8, 25, {10, 33, 30, 255});
    ExpectPixel(ReadColor([queue commandBuffer], secondary.texture, 0, MTLSizeMake(16, 24, 1)),
                8, 8, {60, 151, 40, 131});
}

void RunReversedAlphaFetch(id<MTLDevice> device, id<MTLCommandQueue> queue,
                           const armgt::MetalRasterPrograms& programs) {
    using namespace armgt;
    constexpr auto format = MTLPixelFormatRGBA8Unorm;
    constexpr std::array color{0.5f, 0.25f, 0.5f, 0.75f};
    auto buffer = [device newBufferWithBytes:color.data() length:sizeof(color)
                                     options:MTLResourceStorageModeShared];
    ARMGT_CHECK(buffer);
    const MetalRasterDraw draw{
        .geometry = MetalTriangleList{3, 3},
        .uniform = MetalRasterUniformBuffer{2, 7, buffer, 0, sizeof(color)},
    };
    const std::array draws{draw, draw};
    MetalRasterTarget target{
        .color = MakeAttachment(device, format), .depth = nil,
        .clear_color = MTLClearColorMake(128.0 / 255, 32.0 / 255, 64.0 / 255, 96.0 / 255),
    };
    // The guest alpha is stored in the first byte. The second triangle
    // must read the first triangle's result, including the write mask.
    const auto check = [&](std::uint32_t mask, std::size_t count, Pixel expected, NSUInteger samples = 1) {
        std::string error;
        target.multisample_color = samples == 1 ? nil : MakeAttachment(device, format, samples);
        const auto pipeline = MetalRasterPipeline::Create(
            device, programs, format, error, MTLPixelFormatInvalid,
            {.blend = 0x65000206, .info = 0xf028, .write_mask = mask},
            MTLPrimitiveTopologyClassTriangle, false, samples);
        if (!pipeline) std::fprintf(stderr, "Destination alpha fetch: %s\n", error.c_str());
        ARMGT_CHECK(pipeline);
        auto commands = [queue commandBuffer];
        ARMGT_CHECK(pipeline->EncodePass(commands, target, std::span{draws}.first(count), error));
        auto readback = ReadColor(commands, target.color);
        ExpectPixel(readback, 8, 8, expected);
        ExpectPixel(readback, 26, 8, {128, 32, 64, 96});
    };
    check(0xf, 1, {64, 40, 96, 168});
    check(0xf, 2, {32, 26, 80, 174});
    check(0xe, 2, {128, 42, 112, 222});
    check(0xf, 2, {32, 26, 80, 174}, 2);
    check(0xe, 2, {128, 42, 112, 222}, 2);
}

void RunBatchedBlendAlpha(id<MTLDevice> device, id<MTLCommandQueue> queue,
                          const armgt::MetalRasterPrograms& programs) {
    using namespace armgt;
    constexpr auto format = MTLPixelFormatRGBA8Unorm;
    constexpr auto blend_add = (1u << 30) | (1u << 8) | 19u;
    std::string error;
    const auto pipeline = MetalRasterPipeline::Create(
        device, programs, format, error, MTLPixelFormatInvalid, {.blend = blend_add, .write_mask = 7});
    ARMGT_CHECK(pipeline);
    const MetalRasterTarget target{
        .color = MakeAttachment(device, format), .depth = nil, .clear_color = MTLClearColorMake(0, 0, 0, 1),
    };
    const std::array draws{
        MetalRasterDraw{.geometry = MetalTriangleList{0, 3}, .blend_alpha = 64.0f / 255.0f},
        MetalRasterDraw{.geometry = MetalTriangleList{0, 3}, .blend_alpha = 128.0f / 255.0f},
    };
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    ARMGT_CHECK(pipeline->EncodePass(commands, target, draws, error));
    const auto readback = ReadColor(commands, target.color);
    ExpectPixel(readback, 8, 8, {192, 0, 192, 255});
    ExpectPixel(readback, 26, 8, {0, 0, 0, 255});

    // Cross the queue capacity several times. Alternate between handing the
    // encoder back for a borrowed draw and ending a pass with work in flight.
    MetalRasterWorker worker;
    for (unsigned round = 0; round < 3; ++round) {
        auto* pass = MakeMetalRasterPass(target, device, format, MTLPixelFormatInvalid, error);
        ARMGT_CHECK(pass);
        const auto scissor = MetalRasterPassScissor(pass);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLRenderCommandEncoder> encoder = [cb renderCommandEncoderWithDescriptor:pass];
        MetalRasterEncoderState state{};
        for (unsigned i = 0; i < 96; ++i) {
            worker.batch.Reset(2);
            worker.batch.draws.assign(2, MetalRasterDraw{
                .geometry = MetalTriangleList{0, 3}, .blend_alpha = 1.0f / 255.0f});
            ARMGT_CHECK(pipeline->EncodeDraws(encoder, target, scissor, worker.batch.draws,
                                              error, true, &state, &worker));
            if (i == 0) ARMGT_CHECK(!worker.Active());
        }
        ARMGT_CHECK(worker.Active());
        if (round == 1) {
            const MetalRasterDraw extra{
                .geometry = MetalTriangleList{0, 3}, .blend_alpha = 16.0f / 255.0f};
            ARMGT_CHECK(pipeline->EncodeDraws(encoder, target, scissor, {&extra, 1},
                                              error, true, &state, &worker));
            ARMGT_CHECK(!worker.Active());
        }
        if (round == 2) worker.Shutdown();
        else worker.Finish();
        ARMGT_CHECK(!worker.Active());
        [encoder endEncoding];
        const auto pixels = ReadColor(cb, target.color);
        const auto channel = static_cast<std::uint8_t>(round == 1 ? 208 : 192);
        ExpectPixel(pixels, 8, 8, {channel, 0, channel, 255});
        ExpectPixel(pixels, 26, 8, {0, 0, 0, 255});
    }
}

void RunIndexedPass(id<MTLDevice> device, id<MTLCommandQueue> queue,
                    const armgt::MetalRasterPipeline& pipeline) {
    constexpr std::array<std::uint16_t, 4> indices16{9, 0, 1, 2};
    constexpr std::array<std::uint32_t, 4> indices32{9, 0, 1, 2};
    id<MTLBuffer> buffer16 = [device newBufferWithBytes:indices16.data()
                                                   length:sizeof(indices16)
                                                  options:MTLResourceStorageModeShared];
    id<MTLBuffer> buffer32 = [device newBufferWithBytes:indices32.data()
                                                   length:sizeof(indices32)
                                                  options:MTLResourceStorageModeShared];
    ARMGT_CHECK(buffer16 && buffer32);
    const armgt::MetalRasterDraw far{
        armgt::MetalRasterIndexBuffer{{armgt::MetalIndexFormat::Uint32, 3, 6, 1}, buffer32, 4},
        std::nullopt,
    };
    const armgt::MetalRasterDraw near{
        armgt::MetalRasterIndexBuffer{{armgt::MetalIndexFormat::Uint16, 3, 3, 1}, buffer16, 2},
        std::nullopt,
    };
    armgt::MetalRasterTarget target{
        MakeAttachment(device, MTLPixelFormatBGRA8Unorm),
        MakeAttachment(device, MTLPixelFormatDepth32Float),
        MTLClearColorMake(3.0 / 255, 5.0 / 255, 7.0 / 255, 1.0), 0.75,
    };
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    ARMGT_CHECK(commands);

    auto invalid = near;
    ++std::get<armgt::MetalRasterIndexBuffer>(invalid.geometry).offset;
    std::string error;
    ARMGT_CHECK(!pipeline.EncodePass(commands, target, std::array{far, invalid}, error));
    ARMGT_CHECK(error.find("aligned triangle-list range") != std::string::npos);
    ARMGT_CHECK(pipeline.EncodePass(commands, target, std::array{far, near}, error));

    target.color_load = armgt::MetalRasterLoad::Load;
    target.depth_load = armgt::MetalRasterLoad::Load;
    target.clear_color = MTLClearColorMake(1.0, 0.0, 0.0, 1.0);
    target.clear_depth = 1.0;
    ARMGT_CHECK(pipeline.EncodePass(commands, target, {&far, 1}, error));
    id<MTLBuffer> readback = ReadColor(commands, target.color);
    ExpectPixel(readback, 8, 8, {231, 83, 17, 193});
    ExpectPixel(readback, 26, 8, {7, 5, 3, 255});
}

void RunDraw(id<MTLDevice> device, id<MTLCommandQueue> queue,
             const armgt::MetalRasterPrograms& programs, MTLPixelFormat format) {
    std::string error;
    const auto pipeline = armgt::MetalRasterPipeline::Create(device, programs, format, error);
    if (!pipeline) {
        std::fprintf(stderr, "Create failed: %s\n", error.c_str());
    }
    ARMGT_CHECK(pipeline && error.empty());

    const armgt::MetalRasterTarget target{
        MakeAttachment(device, format), MakeAttachment(device, MTLPixelFormatDepth32Float),
        MTLClearColorMake(3.0 / 255, 5.0 / 255, 7.0 / 255, 1.0), 0.75,
    };
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    ARMGT_CHECK(commands);

    const armgt::MetalRasterTarget missing_depth{target.color, nil, target.clear_color};
    ARMGT_CHECK(!pipeline->Encode(commands, missing_depth, {3, 9}, error));
    ARMGT_CHECK(error.find("pipeline formats") != std::string::npos);
    ARMGT_CHECK(!pipeline->Encode(commands, target, {3, 8}, error));
    ARMGT_CHECK(error.find("triangle list") != std::string::npos);
    const armgt::MetalRasterUniformBuffer unexpected_uniform{2, 7, nil, 0, 0};
    ARMGT_CHECK(!pipeline->Encode(commands, target, {3, 9}, error, unexpected_uniform));
    ARMGT_CHECK(error.find("no uniform buffer binding") != std::string::npos);
    const bool encoded = pipeline->Encode(commands, target, {3, 9}, error);
    if (!encoded) {
        std::fprintf(stderr, "Encode failed: %s\n", error.c_str());
    }
    ARMGT_CHECK(encoded && error.empty());

    id<MTLBuffer> readback = ReadColor(commands, target.color);
    const bool bgra = format == MTLPixelFormatBGRA8Unorm;
    const Pixel triangle = bgra ? Pixel{231, 83, 17, 193} : Pixel{17, 83, 231, 193};
    const Pixel clear = bgra ? Pixel{7, 5, 3, 255} : Pixel{3, 5, 7, 255};
    const Pixel actual = ExpectPixel(readback, 8, 8, triangle);
    ExpectPixel(readback, 8, 23, clear);
    ExpectPixel(readback, 26, 8, clear);
    std::printf("%s triangle at (8, 8): [%u, %u, %u, %u]. Mirrored and outside pixels clear.\n",
                bgra ? "BGRA8Unorm" : "RGBA8Unorm", actual[0], actual[1], actual[2], actual[3]);
    if (bgra) {
        RunIndexedPass(device, queue, *pipeline);
    }
}

void RunMultisampledColor(id<MTLDevice> device, id<MTLCommandQueue> queue,
                          const armgt::MetalRasterPrograms& programs, MTLPixelFormat format) {
    using namespace armgt;
    constexpr NSUInteger samples = 2;
    std::string error;
    const auto pipeline = MetalRasterPipeline::Create(device, programs, format, error,
        MTLPixelFormatDepth32Float, {}, MTLPrimitiveTopologyClassTriangle, false, samples);
    ARMGT_CHECK(pipeline);
    const auto single = MetalRasterPipeline::Create(device, programs, format, error);
    ARMGT_CHECK(single);
    const MetalRasterTarget target{
        MakeAttachment(device, format, samples), MakeAttachment(device, MTLPixelFormatDepth32Float, samples),
        MTLClearColorMake(3.0 / 255, 5.0 / 255, 7.0 / 255, 1.0), 0.75,
    };
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    ARMGT_CHECK(!single->Encode(commands, target, {3, 9}, error));
    ARMGT_CHECK(error.find("target sample count must match") != std::string::npos);
    auto mismatched = target;
    mismatched.depth = MakeAttachment(device, MTLPixelFormatDepth32Float);
    ARMGT_CHECK(!pipeline->Encode(commands, mismatched, {3, 9}, error));
    ARMGT_CHECK(error.find("attachments must share a sample count") != std::string::npos);
    ARMGT_CHECK(pipeline->Encode(commands, target, {3, 9}, error));

    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto* color = pass.colorAttachments[0];
    color.texture = target.color;
    color.resolveTexture = MakeAttachment(device, format);
    color.loadAction = MTLLoadActionLoad;
    color.storeAction = MTLStoreActionMultisampleResolve;
    id<MTLRenderCommandEncoder> resolve = [commands renderCommandEncoderWithDescriptor:pass];
    ARMGT_CHECK(resolve);
    [resolve endEncoding];
    id<MTLBuffer> readback = ReadColor(commands, color.resolveTexture);
    const bool bgra = format == MTLPixelFormatBGRA8Unorm;
    ExpectPixel(readback, 8, 8, bgra ? Pixel{231, 83, 17, 193} : Pixel{17, 83, 231, 193});
    ExpectPixel(readback, 8, 23, bgra ? Pixel{7, 5, 3, 255} : Pixel{3, 5, 7, 255});
    const auto edge = bgra ? Pixel{119, 44, 10, 224} : Pixel{10, 44, 119, 224};
    const auto* bytes = static_cast<const std::uint8_t*>(readback.contents);
    bool covered_one_sample = false;
    for (NSUInteger y = 0; y < kExtent; ++y) {
        for (NSUInteger x = 0; x < kExtent; ++x) {
            const auto* pixel = bytes + y * kRowPitch + x * 4;
            covered_one_sample |= std::equal(edge.begin(), edge.end(), pixel);
        }
    }
    ARMGT_CHECK(covered_one_sample);
}

void RunMultisampledGuestColor(const std::vector<std::uint32_t>& vertex,
                              const std::vector<std::uint32_t>& fragment,
                              const std::vector<std::uint32_t>& writable) {
    using namespace armgt;
    constexpr std::uint64_t base = 0x720a000000ull;
    constexpr auto color = base + kPs4PageSize;
    constexpr auto color_bytes = 128 * 64 * 4 * 2;
    constexpr auto fmask = color + color_bytes;
    constexpr auto fmask_pitch = 256u;
    constexpr auto fmask_bytes = fmask_pitch * 64;
    constexpr auto cmask = fmask + fmask_bytes;
    constexpr auto cmask_bytes = 128u;
    constexpr auto single_color = (cmask + cmask_bytes + 1 + kPs4PageMask) & ~kPs4PageMask;
    constexpr auto mapped = single_color - base + color_bytes / 2;
    constexpr auto vs = base + 0x100;
    constexpr auto ps = base + 0x200;
    constexpr auto fence = base + 0x300;
    char file[] = "/tmp/armgt-msaa-color-XXXXXX";
    const auto fd = ::mkstemp(file);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, mapped) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, base, mapped, 0, 3, file, false) == Status::Ok);
    ARMGT_CHECK(::close(fd) == 0 && ::unlink(file) == 0);
    MetalBackendConfig config{.create_window = false};
    auto& shaders = config.verified_raster_programs.emplace_back();
    const auto shader = [&](MetalVerifiedShaderProgram& program, std::uint64_t address,
                            std::uint32_t instruction, const std::vector<std::uint32_t>& spirv) {
        program.gcn = {instruction, 0xbf810000u};
        program.spirv = spirv;
        ARMGT_CHECK(memory.WriteDirect(address, program.gcn.data(), 8));
        std::array<std::uint8_t, 28> record{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
        constexpr auto length = 8u << 8;
        std::memcpy(record.data() + 8, &length, sizeof(length));
        ARMGT_CHECK(memory.WriteDirect(address + 8, record.data(), record.size()));
    };
    shader(shaders.vertex.program, vs, 0x7e000280u, vertex);
    shader(shaders.fragment.emplace().program, ps, 0x7e000281u, fragment);

    constexpr auto bad_ps = base + 0x500;
    auto unsupported = shaders;
    shader(unsupported.fragment->program, bad_ps, 0x7e000282u, writable);
    unsupported.vertex.srt = unsupported.fragment->srt = MetalVerifiedShaderSrt{
        .dword_count = 16,
        .refresh = [](const GuestMemoryMap&, std::span<const std::uint32_t, 16> user,
                      std::span<std::uint32_t> flat, std::string&) {
            std::ranges::copy(user, flat.begin());
            return true;
        },
    };
    config.verified_raster_programs.push_back(std::move(unsupported));
    constexpr std::array color_setup{
        0xc00d6900u, 0x318u, std::uint32_t(color >> 8), 15u | ((fmask_pitch / 8 - 1) << 20), 127u, 0u,
        0xf028u, 0xa1ceu, 0u, std::uint32_t(cmask >> 8), 0u, std::uint32_t(fmask >> 8), fmask_bytes / 64 - 1,
        0x68563412u, 0u, 0xc0001000u, 96u | (56u << 16),
    };
    constexpr std::array draw{
        0xc0047600u, 0x48u, std::uint32_t(vs >> 8), std::uint32_t(vs >> 40), 0u, 0u,
        0xc0047600u, 0x08u, std::uint32_t(ps >> 8), std::uint32_t(ps >> 40), 0u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0026900u, 0x08eu, 0xfu, 0xfu,
        0xc0016900u, 0x1c5u, 9u,
        0xc0016900u, 0x200u, 0u,
        0xc0012d00u, 3u, 2u,
    };
    constexpr std::array clear{
        0xc0016900u, 0x202u, 0x00cc0020u,
        0xc0017900u, 0x242u, 5u,
        0xc0012d00u, 4u, 2u,
    };
    std::array<std::uint8_t, cmask_bytes> metadata;
    metadata.fill(0xff);
    ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
    {
        DirectMetalBackend backend;
        ARMGT_CHECK(backend.Initialize(config, &memory));
        backend.SubmitGfx(color_setup.data(), color_setup.size(), nullptr, 0);
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 1);
        ARMGT_CHECK(backend.LastError().find("requires an initialized native producer") != std::string::npos);
    }

    metadata.fill(0);
    ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
    memory.MarkGpuWritten(cmask + cmask_bytes, 1);
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.SubmitGfx(color_setup.data(), color_setup.size(), nullptr, 0);
    backend.SubmitGfx(clear.data(), clear.size(), nullptr, 0);
    bool gpu_owned = true;
    ARMGT_CHECK(memory.ReadSubresource(cmask, metadata.data(), metadata.size(), &gpu_owned) && !gpu_owned);
    ARMGT_CHECK(std::ranges::all_of(metadata, [](auto byte) { return byte == 0xff; }));
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(color, color_bytes) &&
                memory.IsSubresourceGpuWritten(cmask + cmask_bytes, 1));
    // The next frame loads the expanded samples from the previous frame's offscreen producer.
    const auto handle = backend.VideoOutOpen();
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &base, 1, 32, 32, 32, 0x80000000u, 1) == 0);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 1, false));
    // Unsupported storage writes must not discard the following draw or its fence.
    auto bad_draw = draw;
    bad_draw[8] = std::uint32_t(bad_ps >> 8);
    for (int n = 0; n < 2; ++n) {
        backend.SubmitGfx(bad_draw.data(), bad_draw.size(), nullptr, 0);
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    }
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    constexpr std::array signal{
        0xc0044700u, 0x528u, std::uint32_t(fence), std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u,
    };
    backend.SubmitGfx(signal.data(), signal.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles == 2);

    // A DMA read of the first pixel must publish the raw fragments, including edge coverage.
    constexpr auto result = base + 0x400;
    constexpr std::array copy{
        0xc0055000u, 0u, std::uint32_t(color), std::uint32_t(color >> 32),
        std::uint32_t(result), std::uint32_t(result >> 32), 4u,
    };
    backend.SubmitGfx(copy.data(), copy.size(), nullptr, 0);
    std::uint32_t pixel = 0;
    const auto timeout = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!pixel && std::chrono::steady_clock::now() < timeout) {
        backend.PollCompletions();
        ARMGT_CHECK(memory.ReadSubresource(result, &pixel, sizeof(pixel), nullptr));
        if (!pixel) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    constexpr std::uint32_t clear_word = 0x68563412u;
    constexpr std::uint32_t triangle_word = 0xffff00ffu;
    if (pixel != clear_word) std::fprintf(stderr, "Multisample DMA: %s\n", backend.LastError().c_str());
    ARMGT_CHECK(pixel == clear_word);
    std::array<std::uint32_t, color_bytes / 4> fragments;
    ARMGT_CHECK(memory.ReadSubresource(color, fragments.data(), color_bytes, &gpu_owned) && !gpu_owned);
    // One 128x64 macro tile. AddrLib offsets for (24,14) and padded (127,63).
    ARMGT_CHECK(fragments[4328] == triangle_word && fragments[12520] == triangle_word);
    ARMGT_CHECK(fragments[7807] == clear_word && fragments[15999] == clear_word);
    bool edge = false;
    for (std::size_t i = 0; i < fragments.size() / 2; ++i) {
        const auto a = fragments[i], b = fragments[i + fragments.size() / 2];
        ARMGT_CHECK((a == clear_word || a == triangle_word) && (b == clear_word || b == triangle_word));
        edge |= a != b;
    }
    ARMGT_CHECK(edge && memory.IsSubresourceGpuWritten(cmask + cmask_bytes, 1));

    // Two equal-sized color targets need different implicit Z attachments
    // when no DB_DEPTH_CONTROL packet has been sent yet.
    DirectMetalBackend implicit;
    ARMGT_CHECK(implicit.Initialize(config, &memory));
    auto single = color_setup;
    single[2] = std::uint32_t(single_color >> 8);
    single[3] = 15u;
    single[6] = 0x9028u;
    single[7] = 0x1ceu;
    std::fill(single.begin() + 9, single.begin() + 15, 0u);
    auto implicit_draw = draw;
    implicit_draw[draw.size() - 6] = 0xc0011000u; // NOP in place of SET_CONTEXT_REG
    metadata.fill(0);
    ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
    for (const auto& setup : {single, color_setup, single}) {
        implicit.SubmitGfx(setup.data(), setup.size(), nullptr, 0);
        implicit.SubmitGfx(implicit_draw.data(), implicit_draw.size(), nullptr, 0);
        if (implicit.GetTelemetry().graphics_submissions_rejected) {
            std::fprintf(stderr, "Implicit depth transition failed: %s\n", implicit.LastError().c_str());
            ARMGT_CHECK(false);
        }
    }
}

void RunUniformDraw(id<MTLDevice> device, id<MTLCommandQueue> queue,
                    const armgt::MetalRasterPipeline& pipeline) {
    struct ColorInput {
        NSUInteger offset;
        std::array<float, 4> rgba;
        Pixel expected;
    };
    constexpr std::array inputs{
        ColorInput{256, {186.0f / 255, 77.0f / 255, 31.0f / 255, 149.0f / 255}, {31, 77, 186, 149}},
        ColorInput{512, {27.0f / 255, 206.0f / 255, 113.0f / 255, 239.0f / 255}, {113, 206, 27, 239}},
    };
    const auto page_size = static_cast<NSUInteger>(getpagesize());
    void* backing = mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
    ARMGT_CHECK(backing != MAP_FAILED);
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:backing
                                                    length:page_size
                                                   options:MTLResourceStorageModeShared
                                               deallocator:^(void* address, NSUInteger length) {
                                                   munmap(address, length);
                                               }];
    ARMGT_CHECK(buffer && buffer.contents == backing);
    for (const auto& input : inputs) {
        std::memcpy(static_cast<std::uint8_t*>(backing) + input.offset, input.rgba.data(),
                    sizeof(input.rgba));
    }

    const armgt::MetalRasterTarget target{
        MakeAttachment(device, MTLPixelFormatBGRA8Unorm), MakeAttachment(device, MTLPixelFormatDepth32Float),
        MTLClearColorMake(3.0 / 255, 5.0 / 255, 7.0 / 255, 1.0), 0.75,
    };
    constexpr armgt::MetalTriangleList triangle{3, 3};
    std::string error;
    id<MTLCommandBuffer> validation = [queue commandBuffer];
    ARMGT_CHECK(validation);
    ARMGT_CHECK(!pipeline.Encode(validation, target, triangle, error));
    ARMGT_CHECK(error.find("uniform buffer at set 2, binding 7") != std::string::npos);
    armgt::MetalRasterUniformBuffer invalid{2, 8, buffer, inputs[0].offset, sizeof(inputs[0].rgba)};
    ARMGT_CHECK(!pipeline.Encode(validation, target, triangle, error, invalid));
    ARMGT_CHECK(error.find("uniform buffer at set 2, binding 7") != std::string::npos);
    invalid.binding = 7;
    invalid.descriptor_set = 1;
    ARMGT_CHECK(!pipeline.Encode(validation, target, triangle, error, invalid));
    invalid.descriptor_set = 2;
    invalid.buffer = nil;
    ARMGT_CHECK(!pipeline.Encode(validation, target, triangle, error, invalid));
    invalid.buffer = buffer;
    invalid.length = sizeof(inputs[0].rgba) - 1;
    ARMGT_CHECK(!pipeline.Encode(validation, target, triangle, error, invalid));
    ARMGT_CHECK(error.find("aligned range") != std::string::npos);
    invalid.length = sizeof(inputs[0].rgba);
    ++invalid.offset;
    ARMGT_CHECK(!pipeline.Encode(validation, target, triangle, error, invalid));
    invalid.offset = page_size;
    ARMGT_CHECK(!pipeline.Encode(validation, target, triangle, error, invalid));

    for (const auto& input : inputs) {
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        ARMGT_CHECK(commands);
        const armgt::MetalRasterUniformBuffer uniform{2, 7, buffer, input.offset, sizeof(input.rgba)};
        const bool encoded = pipeline.Encode(commands, target, triangle, error, uniform);
        if (!encoded) {
            std::fprintf(stderr, "Encode with uniform buffer failed: %s\n", error.c_str());
        }
        ARMGT_CHECK(encoded && error.empty());
        id<MTLBuffer> readback = ReadColor(commands, target.color);
        const Pixel actual = ExpectPixel(readback, 8, 8, input.expected);
        ExpectPixel(readback, 8, 23, {7, 5, 3, 255});
        std::printf("Uniform buffer at offset %lu rendered BGRA [%u, %u, %u, %u].\n",
                    input.offset, actual[0], actual[1], actual[2], actual[3]);
    }
}

void CheckSharedSampledUpload(id<MTLDevice> device) {
    using namespace armgt;
    constexpr std::uint64_t address = 0x7207000000ull;
    constexpr unsigned edge = 128, bytes = edge * edge * 4;
    char path[] = "/tmp/armgt-shared-sample-XXXXXX";
    const auto fd = ::mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, bytes) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, address, bytes, 0, 3, path, false) == Status::Ok);
    ::close(fd);
    ::unlink(path);
    const MetalGuestTexture image{
        .format = MetalGuestTextureFormat::Rgba8Unorm, .type = MetalGuestTextureType::Texture2D,
        .layout = MetalGuestTextureLayout::Linear, .address = address,
        .swizzle = {MetalGuestSwizzle::Blue, MetalGuestSwizzle::Green, MetalGuestSwizzle::Red, MetalGuestSwizzle::One},
        .mips = {{0, bytes, edge, edge, 1, edge}}, .layers = 1,
    };
    const std::uint32_t marker = 0xeeaa6633u;
    auto* guest = memory.Translate(address, bytes);
    ARMGT_CHECK(guest);
    std::memcpy(guest + bytes - sizeof(marker), &marker, sizeof(marker));
    MetalSampledTextureCache cache;
    std::string error;
    std::size_t budget = 8 * bytes;
    // A CPU upload large enough to have triggered the old private copy must
    // be ready immediately even if the graphics queue has no free slots.
    id<MTLTexture> tex = cache.Upload(device, memory, image, budget, error);
    ARMGT_CHECK(tex && error.empty() && tex.storageMode == MTLStorageModeShared);
    ARMGT_CHECK(tex.swizzle.red == MTLTextureSwizzleBlue && tex.swizzle.alpha == MTLTextureSwizzleOne);
    std::uint32_t pixel = 0;
    [tex getBytes:&pixel bytesPerRow:4 fromRegion:MTLRegionMake2D(edge - 1, edge - 1, 1, 1) mipmapLevel:0];
    ARMGT_CHECK(pixel == marker);
    ARMGT_CHECK(cache.Upload(device, memory, image, budget, error) == tex);

    // The raster batch borrows a raw Metal texture until encoding. Drain
    // autoreleases between resolving the descriptor and reading the texture.
    enum class Drop { Bypass, Clear, Invalidate };
    for (auto drop : {Drop::Bypass, Drop::Clear, Drop::Invalidate}) {
        MetalSampledTextureCache batch{drop == Drop::Bypass ? 1u : 8u * bytes};
        batch.SetDeferEviction(true);
        __weak id<MTLTexture> observed = nil;
        MetalSampledTextureCache::GraphicsTicket ticket;
        @autoreleasepool {
            std::size_t remaining = 8 * bytes;
            auto texture = batch.Upload(device, memory, image, remaining, error, {}, nullptr, false, &ticket);
            ARMGT_CHECK(texture && error.empty());
            observed = texture;
            ARMGT_CHECK(batch.EntryCount() == (drop == Drop::Bypass ? 0u : 1u));
            if (drop == Drop::Clear) batch.Clear();
            if (drop == Drop::Invalidate) batch.Invalidate(address, bytes);
            ARMGT_CHECK(!batch.ResolveGraphics(ticket, memory));
        }
        @autoreleasepool {
            id<MTLTexture> borrowed = observed;
            ARMGT_CHECK(borrowed && batch.EntryCount() == 0 && batch.UsedBytes() == 0);
            pixel = 0;
            [borrowed getBytes:&pixel bytesPerRow:4 fromRegion:MTLRegionMake2D(edge - 1, edge - 1, 1, 1) mipmapLevel:0];
            ARMGT_CHECK(pixel == marker);
        }
        batch.SetDeferEviction(false);
        ARMGT_CHECK(!observed);
    }
}

// A page the guest wrote once (texture streaming) must not stay unwatchable for the session:
// after its cooldown the texture is protected again and validation stops comparing bytes.
void CheckNoisyPageRewatch(id<MTLDevice> device) {
    using namespace armgt;
    constexpr std::uint64_t address = 0x7206000000ull;
    constexpr unsigned extent = 512;
    constexpr unsigned blocks_per_row = extent / 4;
    constexpr unsigned bytes = blocks_per_row * blocks_per_row * 8;
    char path[] = "/tmp/armgt-noisy-rewatch-XXXXXX";
    const auto fd = ::mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, 3 * bytes) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, address, 3 * bytes, 0, 3, path, false) == Status::Ok);
    ::close(fd);
    ::unlink(path);
    const MetalGuestTexture image{
        .format = MetalGuestTextureFormat::Bc1Unorm, .type = MetalGuestTextureType::Texture2D,
        .layout = MetalGuestTextureLayout::Linear, .address = address,
        .swizzle = {MetalGuestSwizzle::Red, MetalGuestSwizzle::Green, MetalGuestSwizzle::Blue, MetalGuestSwizzle::Alpha},
        .mips = {{0, bytes, extent, extent, 1, blocks_per_row}}, .layers = 1,
    };
    // The guest can still change a large, streamed texture between the
    // upload and the first acknowledged write protection.
    {
        std::uint64_t acknowledged = 0;
        MetalSampledTextureCache pending;
        pending.SetWriteWatch([](auto, auto, auto) { return 7u; }, [&] { return acknowledged; });
        std::size_t remaining = 4 * bytes;
        std::string message;
        auto original = pending.Upload(device, memory, image, remaining, message);
        ARMGT_CHECK(original);
        if (GuestMemoryMap::PreferTransientRead(bytes)) {
            ARMGT_CHECK(pending.UsedBytes() == original.allocatedSize);
        }
        auto* raw = memory.Translate(address, bytes);
        ARMGT_CHECK(raw);
        raw[bytes - 1] = 0xaf;
        acknowledged = 7;
        pending.AdvanceEpoch();
        auto changed = pending.Upload(device, memory, image, remaining, message);
        ARMGT_CHECK(changed && changed != original);
        pending.AdvanceEpoch();
        ARMGT_CHECK(pending.Upload(device, memory, image, remaining, message) == changed);
        if (GuestMemoryMap::PreferTransientRead(bytes)) {
            // Two textures fit after their upload snapshots are released. Charging the
            // scratch copy to the cache would evict the first texture on the second miss.
            const std::size_t allocation = original.allocatedSize;
            const auto limit = allocation + std::max<std::size_t>(bytes, allocation);
            enum class Read { None, Synced, Normal, Both, Frequent, Saturated };
            for (const auto read : {Read::None, Read::Synced, Read::Normal, Read::Both,
                                    Read::Frequent, Read::Saturated}) {
                MetalSampledTextureCache tight{limit};
                tight.SetWriteWatch([](auto, auto, auto) { return 9u; }, [] { return 0u; });
                MetalSampledTextureCache::GraphicsTicket tickets[3];
                std::size_t available = 4 * bytes;
                auto next = image;
                for (unsigned i = 0; i != 3; ++i) {
                    next.address = address + i * bytes;
                    auto* pixels = memory.Translate(next.address, bytes);
                    ARMGT_CHECK(pixels);
                    pixels[bytes - 1] = 0xaf;
                    ARMGT_CHECK(tight.Upload(device, memory, next, available, message, {}, nullptr,
                                             false, &tickets[i]));
                    ARMGT_CHECK(tight.UsedBytes() <= limit);
                    if (i != 1) continue;
                    ARMGT_CHECK(tight.EntryCount() == 2 && tight.UsedBytes() == 2 * allocation);
                    ARMGT_CHECK(tight.IsPageWatched(address));
                    __unsafe_unretained id<MTLTexture> tex = nil;
                    if (read == Read::Synced) ARMGT_CHECK(tight.ResolveGraphicsSynced(tickets[0], tex));
                    if (read == Read::Normal || read == Read::Both)
                        ARMGT_CHECK(tight.ResolveGraphics(tickets[0], memory));
                    if (read == Read::Both) ARMGT_CHECK(tight.ResolveGraphics(tickets[1], memory));
                    if (read == Read::Frequent || read == Read::Saturated) {
                        // Keep a frequently sampled texture through a scan, even
                        // when the next texture has also been touched once.
                        for (unsigned sample = 0; sample != 512; ++sample) {
                            ARMGT_CHECK(tight.ResolveGraphicsSynced(tickets[0], tex));
                            if (read == Read::Saturated)
                                ARMGT_CHECK(tight.ResolveGraphics(tickets[1], memory));
                        }
                        if (read == Read::Frequent) ARMGT_CHECK(tight.ResolveGraphics(tickets[1], memory));
                    }
                }
                // With no preference or a tie, evict the oldest. A direct ticket hit
                // on the first texture alone should keep it ahead of the second.
                const unsigned evicted = read == Read::Synced || read == Read::Normal ||
                                         read == Read::Frequent ? 1 : 0;
                ARMGT_CHECK(tight.EntryCount() == 2);
                ARMGT_CHECK(!tight.IsPageWatched(address + evicted * bytes));
                ARMGT_CHECK(!tight.ResolveGraphics(tickets[evicted], memory));
                ARMGT_CHECK(tight.ResolveGraphics(tickets[1 - evicted], memory));
                ARMGT_CHECK(tight.ResolveGraphics(tickets[2], memory));
            }
            for (unsigned i = 0; i != 3; ++i)
                memory.Translate(address + i * bytes, bytes)[bytes - 1] = 0;
        }
        raw[bytes - 1] = 0;
    }
    unsigned protects = 0;
    MetalSampledTextureCache cache;
    cache.SetWriteWatch([&](auto, auto, std::uint32_t perms) {
        if (perms == 1u) ++protects;
        return 1u;
    }, [] { return 1u; });
    std::size_t budget = bytes * 8;
    std::string error;
    const auto validate = [&] {
        cache.AdvanceEpoch();
        return cache.Upload(device, memory, image, budget, error);
    };
    MetalSampledTextureCache::GraphicsTicket ticket;
    auto texture = cache.Upload(device, memory, image, budget, error, {}, nullptr, false, &ticket);
    ARMGT_CHECK(texture && cache.ResolveGraphics(ticket, memory) == texture);
    ARMGT_CHECK(validate() == texture); // Validated, then armed.
    ARMGT_CHECK(protects > 0);
    ARMGT_CHECK(validate() == texture);            // Acked: one compare, then watched.
    const auto watched_compares = cache.Compares();
    ARMGT_CHECK(validate() == texture && cache.Compares() == watched_compares);

    // One guest write: the page is noisy only for its cooldown.
    cache.AdvanceEpoch();
    ARMGT_CHECK(cache.ResolveGraphics(ticket, memory) == texture);
    cache.OnGuestCpuWrite(address, 4);
    ARMGT_CHECK(!cache.ResolveGraphics(ticket, memory));
    const auto protects_after_write = protects;
    ARMGT_CHECK(validate() == texture && cache.Compares() == watched_compares + 1);
    ARMGT_CHECK(protects == protects_after_write); // Still cooling down: compare, no re-protect.
    // The written page is no longer protected, so a second write raises no fault: validation must
    // still see it (a stale armed state used to mark the entry watched and skip the compare).
    const std::array<std::uint8_t, 8> block{0xff, 0xff, 0, 0, 0x55, 0x55, 0x55, 0x55};
    auto* guest = memory.Translate(address, bytes); // The guest's own mapping: no renderer write log.
    ARMGT_CHECK(guest);
    std::memcpy(guest + 8, block.data(), block.size());
    const auto updated = validate();
    ARMGT_CHECK(updated && updated != texture);
    texture = updated;
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    ARMGT_CHECK(validate() == texture && protects > protects_after_write); // Re-armed.
    ARMGT_CHECK(validate() == texture);            // Acked compare.
    const auto rewatched = cache.Compares();
    ARMGT_CHECK(validate() == texture && validate() == texture && cache.Compares() == rewatched);
    const auto rearmed = protects;
    for (unsigned n = 0; n < 10; ++n) cache.OnGuestCpuWrite(address, 4);
    ARMGT_CHECK(!cache.IsPageWatched(address) && validate() == texture);
    std::memset(guest + 8, 0, block.size());
    const auto changed_again = validate();
    ARMGT_CHECK(changed_again && changed_again != texture && protects == rearmed);
    ARMGT_CHECK(!cache.IsPageWatched(address));
    std::printf("Noisy texture page re-watched after cooldown.\n");
}

void CheckInactiveMultisampleTexture(id<MTLDevice> device) {
    using namespace armgt;
    GuestMemoryMap memory;
    const auto image = MetalGuestTexture::Unbacked(
        MetalGuestTextureFormat::Bc3Unorm, MetalGuestTextureType::Texture2DMultisample);
    std::size_t budget = 1u << 20;
    std::string error;
    auto texture = UploadGuestSampledTexture(device, memory, image, budget, error);
    ARMGT_CHECK(texture && error.empty() && texture.sampleCount == 2 &&
                texture.textureType == MTLTextureType2DMultisample && texture.pixelFormat == MTLPixelFormatRGBA8Unorm);
}

void CheckPartialBcTextureUpdate(id<MTLDevice> device) {
    using namespace armgt;
    constexpr std::uint64_t address = 0x7205000000ull;
    constexpr unsigned extent = 512;
    constexpr unsigned blocks_per_row = extent / 4;
    constexpr unsigned bytes = blocks_per_row * blocks_per_row * 8;
    char path[] = "/tmp/armgt-bc-update-XXXXXX";
    const auto fd = ::mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, bytes) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, address, bytes, 0, 3, path, false) == Status::Ok);
    ::close(fd);
    ::unlink(path);
    const MetalGuestTexture image{
        .format = MetalGuestTextureFormat::Bc1Unorm, .type = MetalGuestTextureType::Texture2D,
        .layout = MetalGuestTextureLayout::Linear, .address = address,
        .swizzle = {MetalGuestSwizzle::Red, MetalGuestSwizzle::Green, MetalGuestSwizzle::Blue, MetalGuestSwizzle::Alpha},
        .mips = {{0, bytes, extent, extent, 1, blocks_per_row}}, .layers = 1,
    };
    MetalSampledTextureCache cache;
    std::size_t budget = bytes * 4;
    std::string error;
    auto before = cache.Upload(device, memory, image, budget, error);
    ARMGT_CHECK(before && cache.Upload(device, memory, image, budget, error) == before);
    ARMGT_CHECK(cache.UsedBytes() == before.allocatedSize);
    // The guest can change a single block through its shared mapping without notifying the GPU.
    constexpr unsigned x = 21, y = 18;
    auto* guest = memory.Translate(address, bytes);
    ARMGT_CHECK(guest);
    constexpr std::array<std::uint8_t, 8> red{0, 0xf8, 0, 0, 0, 0, 0, 0};
    std::memcpy(guest + (y * blocks_per_row + x) * red.size(), red.data(), red.size());
    // Between guest synchronization points the validated snapshot is reused as is.
    ARMGT_CHECK(cache.Upload(device, memory, image, budget, error) == before);
    cache.AdvanceEpoch();
    auto after = cache.Upload(device, memory, image, budget, error);
    ARMGT_CHECK(after);
    std::array<std::uint8_t, 8> updated{};
    [after getBytes:updated.data() bytesPerRow:updated.size() fromRegion:MTLRegionMake2D(x * 4, y * 4, 4, 4)
        mipmapLevel:0];
    ARMGT_CHECK(updated == red);

    // Read the last block after a direct write beyond the stored nonzero prefix.
    constexpr std::array<std::uint8_t, 8> green{0xe0, 0x07, 0, 0, 0, 0, 0, 0};
    std::memcpy(guest + bytes - green.size(), green.data(), green.size());
    cache.AdvanceEpoch();
    auto last = cache.Upload(device, memory, image, budget, error);
    ARMGT_CHECK(last && last != after);
    [last getBytes:updated.data() bytesPerRow:updated.size()
        fromRegion:MTLRegionMake2D(extent - 4, extent - 4, 4, 4) mipmapLevel:0];
    ARMGT_CHECK(updated == green);
    std::memset(guest + bytes - green.size(), 0, green.size());
    cache.AdvanceEpoch();
    ARMGT_CHECK(cache.Upload(device, memory, image, budget, error));
    // Renderer writes can outlive the log even while guest page protection is armed.
    {
        MetalSampledTextureCache watched;
        watched.SetWriteWatch([](auto, auto, auto) { return 1u; }, [] { return 1u; });
        std::size_t remaining = 2 * bytes;
        auto original = watched.Upload(device, memory, image, remaining, error);
        ARMGT_CHECK(original && watched.Upload(device, memory, image, remaining, error) == original);
        auto cursor = memory.RendererWriteSequence();
        for (std::size_t i = 0; i < GuestMemoryMap::kMaxRendererWriteLog + 2; ++i) {
            ARMGT_CHECK(memory.WriteDirect(address + (i % 2) * green.size(), green.data(), green.size()));
        }
        std::vector<GuestMemoryRange> history;
        ARMGT_CHECK(!memory.RendererWritesSince(cursor, history));
        auto refreshed = watched.Upload(device, memory, image, remaining, error);
        ARMGT_CHECK(refreshed);
        [refreshed getBytes:updated.data() bytesPerRow:updated.size()
                  fromRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0];
        ARMGT_CHECK(updated == green);
    }
    // Renderer ownership changes are observed without a new epoch.
    memory.MarkGpuWritten(address + bytes - 1, 1);
    budget = bytes;
    ARMGT_CHECK(!cache.Upload(device, memory, image, budget, error));
    memory.ClearSubresourceGpuWritten(address + bytes - 1, 1);

    auto tile = image;
    tile.mips = {{0, 8, 4, 4, 1, 1}};
    memory.MarkGpuWritten(address + 8, 4);
    auto first_tile = cache.Upload(device, memory, tile, budget, error);
    ARMGT_CHECK(first_tile && cache.Upload(device, memory, tile, budget, error) == first_tile);
    memory.MarkGpuWritten(address + 4, 4);
    ARMGT_CHECK(!cache.Upload(device, memory, tile, budget, error));

    // Two visible array slices per mip, with other guest slices occupying the
    // space between mips. Only the visible slices contribute to upload bytes.
    constexpr unsigned mip0 = 16384, mip1 = 65536;
    const MetalGuestTexture array{
        .format = MetalGuestTextureFormat::R32Uint, .type = MetalGuestTextureType::Texture2DArray,
        .layout = MetalGuestTextureLayout::Linear, .address = address,
        .swizzle = {MetalGuestSwizzle::Red, MetalGuestSwizzle::Green,
                    MetalGuestSwizzle::Blue, MetalGuestSwizzle::Alpha},
        .mips = {{mip0, 256, 8, 8, 1, 8}, {mip1, 64, 4, 4, 1, 4}}, .layers = 2,
    };
    constexpr auto texel_address = address + mip1 + 64;
    std::uint32_t texel = 123;
    ARMGT_CHECK(memory.WriteDirect(texel_address, &texel, sizeof(texel)));
    budget = 2 * (256 + 64);
    MetalSampledTextureCache::GraphicsTicket ticket;
    auto selected = cache.Upload(device, memory, array, budget, error, {}, nullptr, false, &ticket);
    ARMGT_CHECK(selected && budget == 0);
    const auto read_last = [](id<MTLTexture> texture) {
        std::uint32_t result = 0;
        [texture getBytes:&result bytesPerRow:4 bytesPerImage:4 fromRegion:MTLRegionMake2D(0, 0, 1, 1)
              mipmapLevel:1 slice:1];
        return result;
    };
    ARMGT_CHECK(read_last(selected) == texel && cache.ResolveGraphics(ticket, memory) == selected);
    auto neighbor = array;
    neighbor.address += 1024;
    std::size_t neighbor_budget = 2 * (256 + 64);
    ARMGT_CHECK(cache.Upload(device, memory, neighbor, neighbor_budget, error));
    cache.Invalidate(neighbor.address + mip0, 4);
    ARMGT_CHECK(cache.ResolveGraphics(ticket, memory) == selected);
    memory.MarkGpuWritten(address + 32768, 4);
    cache.Invalidate(address + 32768, 4);
    ARMGT_CHECK(cache.Upload(device, memory, array, budget, error) == selected);
    ARMGT_CHECK(cache.ResolveGraphics(ticket, memory) == selected);
    ++texel;
    ARMGT_CHECK(memory.WriteDirect(texel_address, &texel, sizeof(texel)));
    ARMGT_CHECK(!cache.ResolveGraphics(ticket, memory));
    auto stale = ticket;
    budget = 2 * (256 + 64);
    selected = cache.Upload(device, memory, array, budget, error, {}, nullptr, false, &ticket);
    ARMGT_CHECK(!cache.ResolveGraphics(stale, memory) && cache.ResolveGraphics(ticket, memory) == selected);
    ARMGT_CHECK(selected && budget == 0 && read_last(selected) == texel);
    cache.Invalidate(texel_address, 4);
    ARMGT_CHECK(!cache.ResolveGraphics(ticket, memory));
    ARMGT_CHECK(!cache.Upload(device, memory, array, budget, error, {}, nullptr, false, &ticket));
    ARMGT_CHECK(!cache.ResolveGraphics(ticket, memory));
}

void CheckSampledArrayLayerValidation(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    using namespace armgt;
    constexpr std::uint64_t address = 0x7205000000ull;
    constexpr auto stride0 = kPs4PageSize, stride1 = stride0 / 4;
    constexpr auto mapped_bytes = 10 * stride0;
    char path[] = "/tmp/armgt-sampled-array-XXXXXX";
    const auto fd = ::mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, mapped_bytes) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, address, mapped_bytes, 0, 3, path, false) == Status::Ok);
    ::close(fd);
    ::unlink(path);
    const MetalGuestTexture image{
        .format = MetalGuestTextureFormat::R32Uint, .type = MetalGuestTextureType::Texture2DArray,
        .layout = MetalGuestTextureLayout::Linear, .address = address,
        .swizzle = {MetalGuestSwizzle::Red, MetalGuestSwizzle::Green,
                    MetalGuestSwizzle::Blue, MetalGuestSwizzle::Alpha},
        .mips = {{2 * stride0, stride0, 64, 64, 1, 64}, {8 * stride0 + 2 * stride1, stride1, 32, 32, 1, 32}},
        .layers = 4, .guest_first_layer = 2,
    };
    const auto texel_address = [&](unsigned mip, unsigned slice) {
        return address + image.mips[mip].guest_offset + image.GuestLayerBytes(image.mips[mip]) * slice;
    };
    const auto write = [&](unsigned mip, unsigned slice, std::uint32_t value) {
        ARMGT_CHECK(memory.WriteDirect(texel_address(mip, slice), &value, sizeof(value)));
    };

    NSError* msl_error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:@R"MSL(
#include <metal_stdlib>
using namespace metal;
vertex float4 vs(uint index [[vertex_id]]) {
    return float4(index == 1 ? 3.0 : -1.0, index == 2 ? 3.0 : -1.0, 0, 1);
}
fragment uint ps(texture2d_array<uint, access::read> image [[texture(0)]],
                 constant uint2& subresource [[buffer(0)]]) {
    return image.read(uint2(0), subresource.x, subresource.y).r;
}
)MSL" options:nil error:&msl_error];
    if (!library) std::fprintf(stderr, "%s\n", msl_error.localizedDescription.UTF8String);
    ARMGT_CHECK(library);
    auto* layout = [MTLRenderPipelineDescriptor new];
    layout.vertexFunction = [library newFunctionWithName:@"vs"];
    layout.fragmentFunction = [library newFunctionWithName:@"ps"];
    layout.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:layout error:&msl_error];
    ARMGT_CHECK(pipeline);
    id<MTLTexture> color = MakeAttachment(device, MTLPixelFormatR32Uint);
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = color;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    const auto draw = [&](id<MTLTexture> texture, std::uint32_t slice, std::uint32_t mip) {
        const std::array subresource{slice, mip};
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:pipeline];
        [encoder setFragmentTexture:texture atIndex:0];
        [encoder setFragmentBytes:subresource.data() length:sizeof(subresource) atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [encoder endEncoding];
        auto readback = ReadColor(commands, color);
        return *static_cast<const std::uint32_t*>(readback.contents);
    };

    constexpr std::array selected{MetalGuestTextureLayers{0, 1}, MetalGuestTextureLayers{2, 2}};
    constexpr std::array gap{MetalGuestTextureLayers{1, 1}};
    const auto upload_bytes = image.layers * (stride0 + stride1);
    MetalSampledTextureCache cache;
    std::string error;
    auto budget = std::size_t(upload_bytes);
    write(0, 0, 11);
    write(0, 1, 22);
    auto before = cache.Upload(device, memory, image, budget, error, selected);
    ARMGT_CHECK(before && budget == 0 && before.arrayLength == image.layers && before.mipmapLevelCount == 2);
    ARMGT_CHECK(cache.UsedBytes() == before.allocatedSize + 2 * stride0);
    ARMGT_CHECK(draw(before, 1, 0) == 22);

    write(0, 1, 33);
    // Slice 1 in mip 1 shares a guest page with selected slice 0.
    memory.MarkGpuWritten(texel_address(1, 1), 1);
    auto reused = cache.Upload(device, memory, image, budget, error, selected);
    ARMGT_CHECK(reused == before && draw(reused, 0, 0) == 11 && draw(reused, 3, 1) == 0);
    memory.ClearSubresourceGpuWritten(texel_address(1, 1), 1);
    budget = upload_bytes;
    auto refreshed = cache.Upload(device, memory, image, budget, error, gap);
    ARMGT_CHECK(refreshed && refreshed != before && budget == 0 && draw(refreshed, 1, 0) == 33);
    ARMGT_CHECK(draw(before, 1, 0) == 22);

    write(1, 3, 44); // This subresource lies in the omitted zero suffix of the snapshot.
    budget = upload_bytes;
    auto current = cache.Upload(device, memory, image, budget, error, selected);
    ARMGT_CHECK(current && current != refreshed && budget == 0 && draw(current, 3, 1) == 44);

    std::uint32_t gap_value = 33;
    const auto check_full_validation = [&](std::span<const MetalGuestTextureLayers> proof) {
        write(0, 1, ++gap_value);
        budget = upload_bytes;
        auto next = cache.Upload(device, memory, image, budget, error, proof);
        ARMGT_CHECK(next && next != current && budget == 0 && draw(next, 1, 0) == gap_value);
        current = next;
    };
    check_full_validation({});
    check_full_validation(std::array{selected[0], MetalGuestTextureLayers{2, 0}});
    check_full_validation(std::array{selected[0], MetalGuestTextureLayers{2, UINT32_MAX}});
    check_full_validation(std::array{selected[1], selected[0]});
    check_full_validation(std::array{selected[1], MetalGuestTextureLayers{3, 1}});

    const auto seed_snapshot = [&](const MetalGuestTexture& key, id<MTLTexture> texture) {
        const auto first = key.mips.front().guest_offset;
        std::vector<std::byte> snapshot(key.GuestReadBytes() - first);
        ARMGT_CHECK(memory.ReadSubresource(address + first, snapshot.data(), snapshot.size(), nullptr));
        cache.Put(key, address + first, std::move(snapshot), texture);
    };
    seed_snapshot(image, current); // This Put snapshot includes the gap between the mips.
    write(0, 1, ++gap_value);
    ARMGT_CHECK(!cache.Upload(device, memory, image, budget, error, selected));

    auto contiguous = image;
    contiguous.mips[1].guest_offset = contiguous.mips[0].guest_offset + image.layers * stride0;
    budget = upload_bytes;
    auto seeded = cache.Upload(device, memory, contiguous, budget, error);
    ARMGT_CHECK(seeded && budget == 0);
    seed_snapshot(contiguous, seeded);
    write(0, 1, ++gap_value);
    ARMGT_CHECK(cache.Upload(device, memory, contiguous, budget, error, selected) == seeded);
    memory.MarkGpuWritten(texel_address(0, 2), 1);
    budget = upload_bytes;
    ARMGT_CHECK(!cache.Upload(device, memory, contiguous, budget, error, selected));
}

void CheckStorageArrayLayerWriteback(id<MTLDevice> device) {
    using namespace armgt;
    constexpr std::uint64_t base = 0x7205000000ull;
    constexpr std::size_t layer_words = 16 * 16;
    constexpr std::size_t stride = layer_words * sizeof(std::uint32_t);
    char path[] = "/tmp/armgt-array-writeback-XXXXXX";
    const auto fd = ::mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, kPs4PageSize) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, base, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    ::close(fd);
    ::unlink(path);
    std::array<std::uint32_t, 8 * layer_words> expected;
    for (std::size_t i = 0; i < expected.size(); ++i) expected[i] = 0x9abc0000u + i;
    ARMGT_CHECK(memory.WriteDirect(base, expected.data(), sizeof(expected)));
    const MetalGuestTexture image{
        .format = MetalGuestTextureFormat::R32Uint, .type = MetalGuestTextureType::Texture2DArray,
        .layout = MetalGuestTextureLayout::Thin1D, .address = base,
        .swizzle = {MetalGuestSwizzle::Red, MetalGuestSwizzle::Green, MetalGuestSwizzle::Blue, MetalGuestSwizzle::Alpha},
        .mips = {{3 * stride, stride, 11, 9, 1, 16}}, .layers = 4, .guest_first_layer = 3,
    };
    // View slices 1 and 2 correspond to guest layers 4 and 5. Guest layer 6 owns a separate GPU result.
    memory.MarkGpuWritten(base + 6 * stride, stride);
    constexpr MetalGuestTextureLayers range{1, 2};
    std::size_t remaining = kPs4PageSize;
    std::string error;
    auto texture = UploadGuestSampledTexture(device, memory, image, remaining, error,
                                             MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 1, true, range);
    ARMGT_CHECK(texture && texture.arrayLength == 4);
    for (auto slice = range.first; slice < range.first + range.count; ++slice) {
        std::uint32_t pixel = 0;
        const auto region = MTLRegionMake2D(1, 2, 1, 1);
        [texture getBytes:&pixel bytesPerRow:4 bytesPerImage:4 fromRegion:region mipmapLevel:0 slice:slice];
        const auto index = (image.guest_first_layer + slice) * layer_words + 9;
        ARMGT_CHECK(pixel == expected[index]);
        expected[index] = 0x11220000u + slice;
        [texture replaceRegion:region mipmapLevel:0 slice:slice withBytes:&expected[index] bytesPerRow:4 bytesPerImage:4];
    }
    expected[3 * layer_words] ^= UINT32_MAX;
    ARMGT_CHECK(memory.WriteDirect(base + 3 * stride, &expected[3 * layer_words], 4));
    std::vector<MetalGuestStorageWriteback> staged;
    ARMGT_CHECK(ReadBackGuestStorageTexture(texture, memory, image, staged, error, 1, false, range));
    ARMGT_CHECK(staged.size() == 2);
    for (std::size_t i = 0; i < staged.size(); ++i) {
        ARMGT_CHECK(staged[i].address == base + (4 + i) * stride && staged[i].bytes.size() == stride);
        ARMGT_CHECK(memory.WriteDirect(staged[i].address, staged[i].bytes.data(), stride));
    }
    std::array<std::uint32_t, expected.size()> actual;
    ARMGT_CHECK(memory.ReadNonFaulting(base, actual.data(), sizeof(actual)) && actual == expected);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(base + 6 * stride, stride));
}

} // namespace

static void CheckTextureCacheInvalidation(id<MTLDevice> device) {
    armgt::MetalSampledTextureCache cache;
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                    width:1 height:1 mipmapped:NO];
    auto texture = [device newTextureWithDescriptor:desc];
    ARMGT_CHECK(texture);
    armgt::MetalGuestTexture key{};
    const auto put = [&](uint64_t address, size_t size) {
        key.address = address;
        cache.Put(key, address, std::vector<std::byte>(size), texture);
    };
    constexpr uint64_t boundary = 0x8000040000;
    put(boundary - 8, 16);
    put(boundary - 8, 16); // Replace a snapshot spanning a block boundary.
    put(boundary + 1, 12);
    put(boundary + 16, 8);
    cache.Invalidate(boundary - 9, 1);
    ARMGT_CHECK(cache.EntryCount() == 3);
    cache.Invalidate(boundary - 4, 20);
    ARMGT_CHECK(cache.EntryCount() == 1);
    cache.Invalidate(boundary + 23, UINT64_MAX);
    ARMGT_CHECK(cache.EntryCount() == 0 && cache.UsedBytes() == 0);
    put(boundary, 512u * 1024);
    cache.Invalidate(boundary + 512u * 1024 - 1, 1);
    ARMGT_CHECK(cache.EntryCount() == 0 && cache.UsedBytes() == 0);
    put(boundary, 16);
    cache.Clear();
    cache.Invalidate(boundary, 16);
    ARMGT_CHECK(cache.EntryCount() == 0);
}

void CheckMultisampleSubgroupBroadcastFirst(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    // Regression test for Apple Silicon 4x MSAA per-sample fragment shader hang where
    // simd_broadcast_first() reads inactive/exited lanes inside a GCN waterfall loop.
    std::string msl = R"msl(
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;

template<typename T>
inline T spvSubgroupBroadcastFirst(T value)
{
    return simd_broadcast_first(value);
}

template<>
inline bool spvSubgroupBroadcastFirst(bool value)
{
    return !!simd_broadcast_first((ushort)value);
}

template<uint N>
inline vec<bool, N> spvSubgroupBroadcastFirst(vec<bool, N> value)
{
    return (vec<bool, N>)simd_broadcast_first((vec<ushort, N>)value);
}

struct VSOut {
    float4 pos [[position]];
    float4 attr [[user(locn0), sample_perspective]];
};

vertex VSOut vs_full(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VSOut o;
    o.pos = float4(p[vid], 0.0, 1.0);
    o.attr = float4(float(vid), float(vid * 3u), 1.0, 1.0);
    return o;
}

vertex VSOut vs_tiny(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-0.1, -0.1), float2(0.15, -0.07), float2(-0.03, 0.13) };
    VSOut o;
    o.pos = float4(p[vid], 0.0, 1.0);
    o.attr = float4(float(vid), float(vid * 3u), 1.0, 1.0);
    return o;
}

fragment uint4 fs_waterfall(VSOut in [[stage_in]],
                            uint sid [[sample_id]],
                            device atomic_uint* bad_cnt [[buffer(0)]],
                            device atomic_uint* wrong_cnt [[buffer(1)]],
                            device atomic_uint* max_it [[buffer(2)]]) {
    uint x = uint(in.pos.x);
    uint y = uint(in.pos.y);
    uint tid = y * 64u + x + sid * 13u;
    bool _2080 = (tid % 3u) != 0u;
    uint outv = 0u;
    uint iters = 0u;
    if (_2080) {
        uint _2082 = (tid % 7u == 0u) ? 0u : ((tid % 7u == 1u) ? 0xFFFFFFFFu : (((tid * 7u) % 19u) * 3u));
        uint expected = _2082 ^ 0xA5A55A5Au;
        bool _2083 = _2080;
        bool _2084 = _2080;
        uint _2085 = 0u;
        uint _2460 = 0u;
        for (;;) {
            iters++;
            if (iters > 64u) {
                atomic_fetch_add_explicit(bad_cnt, 1u, memory_order_relaxed);
                _2460 = 0xDEADu;
                break;
            }
            uint _2088 = spvSubgroupBroadcastFirst(_2082);
            bool _2090 = _2083 && (_2088 == _2082);
            bool _2092 = _2084 && (!_2090);
            if (_2090) {
                _2460 = _2088 ^ 0xA5A55A5Au;
            } else {
                _2460 = _2085;
            }
            if (_2092) {
                _2083 = _2092;
                _2084 = _2092;
                _2085 = _2460;
                continue;
            } else {
                break;
            }
        }
        outv = _2460;
        if (outv != expected) {
            atomic_fetch_add_explicit(wrong_cnt, 1u, memory_order_relaxed);
        }
    }
    atomic_fetch_max_explicit(max_it, iters, memory_order_relaxed);
    float d = dfdx(float(outv)) + dfdy(in.attr.y);
    return uint4(outv, iters, as_type<uint>(d), 0u);
}
)msl";

    ARMGT_CHECK(armgt::PatchMetalFragmentSubgroupBroadcastFirst(msl));
    ARMGT_CHECK(!armgt::PatchMetalFragmentSubgroupBroadcastFirst(msl));
    ARMGT_CHECK(msl.find("simd_broadcast_first") == std::string::npos);

    std::string error;
    id<MTLFunction> vs_full = armgt::CompileMetalFunction(device, {msl, "vs_full"}, "Vertex", error);
    ARMGT_CHECK(vs_full != nil && error.empty());
    id<MTLFunction> vs_tiny = armgt::CompileMetalFunction(device, {msl, "vs_tiny"}, "Vertex", error);
    ARMGT_CHECK(vs_tiny != nil && error.empty());
    id<MTLFunction> fs = armgt::CompileMetalFunction(device, {msl, "fs_waterfall"}, "Fragment", error);
    ARMGT_CHECK(fs != nil && error.empty());

    MTLTextureDescriptor* td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
                                                           width:64
                                                          height:64
                                                       mipmapped:NO];
    td.textureType = MTLTextureType2DMultisample;
    td.sampleCount = 4;
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = [device newTextureWithDescriptor:td];
    ARMGT_CHECK(tex != nil);

    for (id<MTLFunction> vs : {vs_full, vs_tiny}) {
        MTLRenderPipelineDescriptor* rpd = [MTLRenderPipelineDescriptor new];
        rpd.vertexFunction = vs;
        rpd.fragmentFunction = fs;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Uint;
        rpd.rasterSampleCount = 4;
        NSError* err = nil;
        id<MTLRenderPipelineState> rps = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        ARMGT_CHECK(rps != nil && err == nil);

        id<MTLBuffer> bad_buf = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> wrong_buf = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> max_buf = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        *static_cast<std::uint32_t*>(bad_buf.contents) = 0;
        *static_cast<std::uint32_t*>(wrong_buf.contents) = 0;
        *static_cast<std::uint32_t*>(max_buf.contents) = 0;

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor new];
        rp.colorAttachments[0].texture = tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:rps];
        [enc setFragmentBuffer:bad_buf offset:0 atIndex:0];
        [enc setFragmentBuffer:wrong_buf offset:0 atIndex:1];
        [enc setFragmentBuffer:max_buf offset:0 atIndex:2];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const std::uint32_t bad = *static_cast<std::uint32_t*>(bad_buf.contents);
        const std::uint32_t wrong = *static_cast<std::uint32_t*>(wrong_buf.contents);
        const std::uint32_t max_it = *static_cast<std::uint32_t*>(max_buf.contents);
        ARMGT_CHECK(cb.status == MTLCommandBufferStatusCompleted);
        ARMGT_CHECK(bad == 0);
        ARMGT_CHECK(wrong == 0);
        ARMGT_CHECK(max_it > 1 && max_it <= 32);
    }
    std::printf("CheckMultisampleSubgroupBroadcastFirst: PASS (4x MSAA full & helper-lane triangles)\n");
}

// A fragment attribute can be blended and also read at the triangle's first corner. The corner value
// arrives in a flat copy, which must be exact in every pixel while the original stays smooth.
void CheckFirstCornerInputs(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    const std::string header = "#include <metal_stdlib>\nusing namespace metal;\n";
    std::string vertex = header + R"msl(
struct main0_out
{
    float4 out_attr2 [[user(locn2)]];
    float4 out_attr12 [[user(locn12)]];
    float4 gl_Position [[position, invariant]];
};

vertex main0_out main0(uint vid [[vertex_id]])
{
    main0_out out = {};
    float2 p[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    float index[3] = { 7.0, 191.0, 40.0 };
    out.gl_Position = float4(p[vid], 0.0, 1.0) * (1.0 + float(vid));
    out.out_attr2 = float4(index[vid]);
    out.out_attr12 = float4(1.0);
    return out;
}
)msl";
    std::string fragment = header + R"msl(
template<typename T>
inline T spvSubgroupBroadcastFirst(T value)
{
    return simd_broadcast_first(value);
}

struct main0_in
{
    float4 fs_in_attr5 [[user(locn2)]];
    float4 fs_first_attr5 [[user(locn42), flat]];
};

fragment float4 main0(main0_in in [[stage_in]], float3 weights [[barycentric_coord]])
{
    uint _2 = uint(in.fs_first_attr5.x);
    uint _8 = 0u;
    for (uint step = 0u; step < 64u; ++step)
    {
        uint _3 = spvSubgroupBroadcastFirst(_2);
        bool _4 = (_3 == _2);
        if (_4)
        {
            _8 = _3;
            break;
        }
    }
    return float4(float(_8), in.fs_in_attr5.x, dot(weights, float3(7.0, 191.0, 40.0)), 1.0);
}
)msl";
    armgt::NormalizeMetalFragmentSource(fragment);
    ARMGT_CHECK(fragment.find("uint _3 = _2;") != std::string::npos);
    const std::string relaxed = "#pragma METAL fp math_mode(relaxed)";
    ARMGT_CHECK(fragment.find(relaxed) != std::string::npos);
    const auto normalized = fragment;
    armgt::NormalizeMetalFragmentSource(fragment);
    ARMGT_CHECK(fragment == normalized);
    // Of the shaders that already exist, only heavy full-screen filters change.
    std::string filter = header + "struct main0_in\n{\n    float4 fs_in_attr0 [[user(locn0)]];\n};\n";
    for (int i = 0; i < 9; ++i) filter += "a.sample(b, c);\n";
    auto light = filter, surface = filter + "a.sample(b, c); in.fs_in_attr1;\n";
    filter += "a.sample(b, c);\n";
    for (auto* source : {&filter, &light, &surface}) armgt::NormalizeMetalFragmentSource(*source);
    ARMGT_CHECK(filter.find(relaxed) != std::string::npos);
    ARMGT_CHECK(light.find(relaxed) == std::string::npos && surface.find(relaxed) == std::string::npos);
    const auto unchanged = vertex;
    armgt::AddFirstCornerOutputs(vertex, "float4 fs_in_attr5 [[user(locn2)]];");
    ARMGT_CHECK(vertex == unchanged);
    armgt::AddFirstCornerOutputs(vertex, fragment);
    ARMGT_CHECK(vertex.find("[[user(locn42), flat]];") != std::string::npos);
    const auto once = vertex;
    armgt::AddFirstCornerOutputs(vertex, fragment);
    ARMGT_CHECK(vertex == once);

    std::string error;
    id<MTLFunction> vs = armgt::CompileMetalFunction(device, {vertex, "main0"}, "Vertex", error);
    id<MTLFunction> fs = armgt::CompileMetalFunction(device, {fragment, "main0"}, "Fragment", error);
    if (!error.empty()) std::fprintf(stderr, "%s\n", error.c_str());
    ARMGT_CHECK(vs != nil && fs != nil);
    constexpr unsigned size = 256;
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                 width:size height:size mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [device newTextureWithDescriptor:td];
    MTLRenderPipelineDescriptor* rpd = [MTLRenderPipelineDescriptor new];
    rpd.vertexFunction = vs;
    rpd.fragmentFunction = fs;
    rpd.colorAttachments[0].pixelFormat = td.pixelFormat;
    NSError* err = nil;
    id<MTLRenderPipelineState> rps = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
    if (err) std::fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
    ARMGT_CHECK(rps != nil);
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor new];
    rp.colorAttachments[0].texture = tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:rps];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    ARMGT_CHECK(cb.status == MTLCommandBufferStatusCompleted);
    std::vector<std::array<float, 4>> pixels(size * size);
    [tex getBytes:pixels.data() bytesPerRow:size * 16 fromRegion:MTLRegionMake2D(0, 0, size, size) mipmapLevel:0];
    for (const auto& pixel : pixels) {
        ARMGT_CHECK(pixel[0] == 7.0f);
        ARMGT_CHECK(std::abs(pixel[1] - pixel[2]) < 1e-2f);
    }
    ARMGT_CHECK(pixels.front()[1] != pixels.back()[1]);
    std::puts("CheckFirstCornerInputs: PASS");
}

void CheckSparseThinPrtMinLodUpload(id<MTLDevice> device) {
    using namespace armgt;
    // 1024x1024 BC7 ThinPrt (11 mips). Map ONLY mip 2 (256x256, 64 KiB) and the mip tail,
    // leaving mips 0 and 1 unmapped (as PS4 PRT streaming textures do).
    constexpr std::uint64_t base = 0x3009270000ull;
    constexpr std::array<std::uint32_t, 8> words{
        static_cast<std::uint32_t>(base >> 8), 0x26900000u, 0x70ffc3ffu, 0x970a0facu,
        0x007fe000u, 0u, 0u, 0u,
    };
    const auto decoded = DecodeMetalGuestTexture(words, MetalGuestTextureFormat::Bc7Srgb,
                                                 MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(decoded && decoded->layout == MetalGuestTextureLayout::ThinPrt && decoded->mips.size() == 11);
    const std::uint64_t mip2_off = decoded->mips[2].guest_offset;
    const std::uint64_t total = decoded->GuestReadBytes();
    const std::size_t mapped_len = static_cast<std::size_t>(total - mip2_off);
    ARMGT_CHECK(mip2_off == 0x140000ull && mapped_len > 0x10000u);

    char file[] = "/tmp/armgt-prt-minlod-XXXXXX";
    const int fd = ::mkstemp(file);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, static_cast<off_t>(mapped_len)) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, base + mip2_off, mapped_len, 0, 3, file, false) == Status::Ok);
    ::close(fd);
    ::unlink(file);

    std::vector<std::byte> pattern(mapped_len, std::byte{0x5au});
    ARMGT_CHECK(memory.WriteDirect(base + mip2_off, pattern.data(), pattern.size()));

    std::size_t remaining = 64u * 1024u * 1024u;
    std::string error;
    id<MTLTexture> tex = UploadGuestSampledTexture(device, memory, *decoded, remaining, error);
    ARMGT_CHECK(tex != nil && error.empty());
    // Should skip unmapped mips 0 & 1 and start at resident mip 2 (256x256, 9 mips).
    ARMGT_CHECK(tex.width == 256 && tex.height == 256 && tex.mipmapLevelCount == 9);

    // Also test explicit T# min_lod = 3.0 (starts at 128x128, 8 mips, cacheable via MetalSampledTextureCache).
    auto lod3_words = words;
    lod3_words[1] |= (0x300u << 8);
    const auto decoded_lod3 = DecodeMetalGuestTexture(lod3_words, MetalGuestTextureFormat::Bc7Srgb,
                                                      MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(decoded_lod3 && decoded_lod3->MinLodLevel() == 3u);
    MetalSampledTextureCache cache;
    std::size_t rem2 = 64u * 1024u * 1024u;
    id<MTLTexture> tex3 = cache.Upload(device, memory, *decoded_lod3, rem2, error);
    ARMGT_CHECK(tex3 != nil && error.empty());
    ARMGT_CHECK(tex3.width == 128 && tex3.height == 128 && tex3.mipmapLevelCount == 8);

    // Multi-region sparse ThinPrt caching (separate 64 KiB slots at 0x90_xxxx_xxxx,
    // descending physical file offsets like GT7's PRT free list, plus prefix invalidation).
    constexpr std::uint64_t prt_base = 0x9009270000ull;
    std::array<std::uint32_t, 8> prt_words = words;
    prt_words[0] = static_cast<std::uint32_t>(prt_base >> 8);
    const auto prt = DecodeMetalGuestTexture(prt_words, MetalGuestTextureFormat::Bc7Srgb,
                                             MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(prt && prt->address == prt_base);
    constexpr std::size_t kPrtPage = 0x10000u;
    const std::size_t page_count = static_cast<std::size_t>((total + kPrtPage - 1) / kPrtPage);
    char prt_file[] = "/tmp/armgt-prt-multi-XXXXXX";
    const int pfd = ::mkstemp(prt_file);
    ARMGT_CHECK(pfd >= 0 && ::ftruncate(pfd, static_cast<off_t>(page_count * kPrtPage)) == 0);
    GuestMemoryMap prt_mem;
    std::uint32_t slot = 0;
    for (std::size_t p = mip2_off / kPrtPage; p < page_count; ++p) {
        const std::uint64_t foff = (page_count - 1 - p) * kPrtPage;
        ARMGT_CHECK(prt_mem.MapRegion(slot++, prt_base + p * kPrtPage, kPrtPage, foff, 0x12, prt_file, false) ==
                    Status::Ok);
    }
    MetalSampledTextureCache prt_cache;
    std::size_t rem_prt = 64u * 1024u * 1024u;
    id<MTLTexture> cached_mip2 = prt_cache.Upload(device, prt_mem, *prt, rem_prt, error);
    ARMGT_CHECK(cached_mip2 != nil && error.empty());
    ARMGT_CHECK(cached_mip2.width == 256 && cached_mip2.mipmapLevelCount == 9);
    ARMGT_CHECK(prt_cache.Misses() == 1 && prt_cache.EntryCount() == 1);
    prt_cache.AdvanceEpoch();
    rem_prt = 64u * 1024u * 1024u;
    id<MTLTexture> cached_hit = prt_cache.Upload(device, prt_mem, *prt, rem_prt, error);
    ARMGT_CHECK(cached_hit == cached_mip2 && prt_cache.Hits() == 1);
    // Stream in mip 0 page -> invalidation on the unmapped prefix evicts mip-2 entry.
    ARMGT_CHECK(prt_mem.MapRegion(slot++, prt_base, kPrtPage, (page_count - 1) * kPrtPage, 0x12, prt_file, false) ==
                Status::Ok);
    prt_cache.Invalidate(prt_base, kPrtPage);
    ARMGT_CHECK(prt_cache.EntryCount() == 0);
    rem_prt = 64u * 1024u * 1024u;
    id<MTLTexture> streamed_mip0 = prt_cache.Upload(device, prt_mem, *prt, rem_prt, error);
    ARMGT_CHECK(streamed_mip0 != nil && error.empty());
    ARMGT_CHECK(streamed_mip0.width == 1024 && streamed_mip0.mipmapLevelCount == 11);
    ::close(pfd);
    ::unlink(prt_file);
    std::printf("CheckSparseThinPrtMinLodUpload: PASS (sparse mip skip, T# min_lod & multi-region PRT cache)\n");
}

void CheckMixedArrayComputeAndChunkedBlit(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    using namespace armgt;
    constexpr std::uint32_t kLayers = 64;
    constexpr std::uint32_t kSize = 8;
    constexpr std::uint32_t kMips = 3; // 8x8, 4x4, 2x2
    GuestMemoryMap memory;

    const auto make_src_array = [&](MTLPixelFormat fmt, std::uint8_t base_tag) -> id<MTLTexture> {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:kSize height:kSize mipmapped:YES];
        desc.textureType = MTLTextureType2DArray;
        desc.arrayLength = kLayers;
        desc.mipmapLevelCount = kMips;
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
        ARMGT_CHECK(tex != nil);
        for (std::uint32_t lv = 0; lv < kMips; ++lv) {
            const std::uint32_t dim = kSize >> lv;
            std::vector<std::uint32_t> px(dim * dim);
            for (std::uint32_t ly = 0; ly < kLayers; ++ly) {
                const std::uint32_t val = static_cast<std::uint32_t>(base_tag) |
                                          (static_cast<std::uint32_t>(ly) << 8) |
                                          (static_cast<std::uint32_t>(lv + 1) << 16) | (0xffu << 24);
                std::fill(px.begin(), px.end(), val);
                [tex replaceRegion:MTLRegionMake2D(0, 0, dim, dim) mipmapLevel:lv slice:ly
                         withBytes:px.data() bytesPerRow:dim * 4 bytesPerImage:dim * dim * 4];
            }
        }
        return tex;
    };

    const auto read_texel = [&](id<MTLTexture> tex, std::uint32_t lv, std::uint32_t ly) -> std::uint32_t {
        id<MTLBuffer> buf = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        ARMGT_CHECK(buf != nil);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromTexture:tex sourceSlice:ly sourceLevel:lv sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(1, 1, 1) toBuffer:buf destinationOffset:0
            destinationBytesPerRow:256 destinationBytesPerImage:256];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ARMGT_CHECK(cb.status == MTLCommandBufferStatusCompleted);
        std::uint32_t out = 0;
        std::memcpy(&out, buf.contents, sizeof(out));
        return out;
    };

    const auto make_guest_desc = [&](MetalGuestTextureFormat fmt) -> MetalGuestTexture {
        MetalGuestTexture img{};
        img.format = fmt;
        img.type = MetalGuestTextureType::Texture2DArray;
        img.layout = MetalGuestTextureLayout::Linear;
        img.address = 0x7202000000ull;
        img.layers = kLayers;
        img.swizzle = {MetalGuestSwizzle::Red, MetalGuestSwizzle::Green,
                       MetalGuestSwizzle::Blue, MetalGuestSwizzle::Alpha};
        std::uint64_t off = 0;
        for (std::uint32_t lv = 0; lv < kMips; ++lv) {
            const std::uint32_t dim = kSize >> lv;
            const std::uint64_t sb = std::uint64_t{dim} * dim * 4;
            img.mips.push_back({off, sb, dim, dim, 1u, dim});
            off += sb * kLayers;
        }
        return img;
    };

    // 1. Compute-copy path (RGBA8Unorm, identity swizzle, 64 layers x 3 mips) + in-place PatchMixedGuestTexture.
    id<MTLTexture> src_a = make_src_array(MTLPixelFormatRGBA8Unorm, 0x11u);
    id<MTLTexture> src_b = make_src_array(MTLPixelFormatRGBA8Unorm, 0x77u);
    const auto img_unorm = make_guest_desc(MetalGuestTextureFormat::Rgba8Unorm);
    std::vector<MetalGuestTextureSliceSource> sources(kMips * kLayers);
    for (std::uint32_t lv = 0; lv < kMips; ++lv) {
        for (std::uint32_t ly = 0; ly < kLayers; ++ly) {
            sources[lv * kLayers + ly] = {src_a, ly, lv};
        }
    }
    std::size_t rem = 64u * 1024u * 1024u;
    std::string err;
    id<MTLCommandBuffer> cb1 = [queue commandBuffer];
    id<MTLTexture> assembled = UploadMixedGuestTexture(
        cb1, memory, img_unorm, sources, rem, err, true, 0x7u,
        MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView);
    ARMGT_CHECK(assembled != nil && err.empty());
    ARMGT_CHECK((assembled.usage & MTLTextureUsageShaderWrite) != 0);
    std::vector<MetalGuestTexturePatchSlice> patches;
    for (std::uint32_t lv = 0; lv < kMips; ++lv) {
        for (std::uint32_t ly = 16; ly < 32; ++ly) {
            patches.push_back({lv, ly, {src_b, ly, lv}});
        }
        // A missing middle slice on one level must split just this run.
        for (std::uint32_t ly = 39; ly < 44; ++ly) {
            if (lv != 1 || ly != 41) patches.push_back({lv, ly, {src_b, ly, lv}});
        }
    }
    std::reverse(patches.begin(), patches.end());
    id<MTLTexture> patched = PatchMixedGuestTexture(
        cb1, memory, img_unorm, assembled, assembled, patches, rem, err, true);
    ARMGT_CHECK(patched == assembled && err.empty());
    [cb1 commit];
    [cb1 waitUntilCompleted];
    ARMGT_CHECK(cb1.status == MTLCommandBufferStatusCompleted);
    for (std::uint32_t lv = 0; lv < kMips; ++lv) {
        for (std::uint32_t ly : {0u, 15u, 16u, 24u, 31u, 32u, 38u, 39u, 40u, 41u, 42u, 43u, 44u, 63u}) {
            const bool replaced = (ly >= 16 && ly < 32) || (ly >= 39 && ly < 44 && !(lv == 1 && ly == 41));
            const std::uint8_t tag = replaced ? 0x77u : 0x11u;
            const std::uint32_t exp = static_cast<std::uint32_t>(tag) | (ly << 8) | ((lv + 1) << 16) | (0xffu << 24);
            ARMGT_CHECK(read_texel(patched, lv, ly) == exp);
        }
    }

    // Ordered all-GPU patches should leave every layer outside the runs untouched.
    std::reverse(patches.begin(), patches.end());
    for (auto& patch : patches) patch.source.texture = src_a;
    id<MTLCommandBuffer> ordered = [queue commandBuffer];
    ARMGT_CHECK(PatchMixedGuestTexture(ordered, memory, img_unorm, assembled, assembled,
                                       patches, rem, err, true) == assembled);
    [ordered commit];
    [ordered waitUntilCompleted];
    ARMGT_CHECK(ordered.status == MTLCommandBufferStatusCompleted);
    for (std::uint32_t lv = 0; lv < kMips; ++lv) {
        for (std::uint32_t ly : {0u, 16u, 31u, 32u, 39u, 41u, 43u, 63u}) {
            ARMGT_CHECK(read_texel(assembled, lv, ly) == (0x11u | (ly << 8) | ((lv + 1) << 16) | (0xffu << 24)));
        }
    }

    // 2. Chunked-blit path (RGBA8Srgb -> non-compute-copyable, 64 layers x 3 mips across >24-blit chunks).
    id<MTLTexture> src_srgb = make_src_array(MTLPixelFormatRGBA8Unorm_sRGB, 0x33u);
    const auto img_srgb = make_guest_desc(MetalGuestTextureFormat::Rgba8Srgb);
    for (std::uint32_t lv = 0; lv < kMips; ++lv) {
        for (std::uint32_t ly = 0; ly < kLayers; ++ly) {
            sources[lv * kLayers + ly] = {src_srgb, ly, lv};
        }
    }
    id<MTLCommandBuffer> cb2 = [queue commandBuffer];
    id<MTLTexture> assembled_srgb = UploadMixedGuestTexture(
        cb2, memory, img_srgb, sources, rem, err, true, 0x7u,
        MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView);
    ARMGT_CHECK(assembled_srgb != nil && err.empty());
    [cb2 commit];
    [cb2 waitUntilCompleted];
    ARMGT_CHECK(cb2.status == MTLCommandBufferStatusCompleted);
    for (std::uint32_t lv = 0; lv < kMips; ++lv) {
        for (std::uint32_t ly : {0u, 23u, 24u, 47u, 48u, 63u}) {
            const std::uint32_t exp = 0x33u | (ly << 8) | ((lv + 1) << 16) | (0xffu << 24);
            ARMGT_CHECK(read_texel(assembled_srgb, lv, ly) == exp);
        }
    }
    std::printf("CheckMixedArrayComputeAndChunkedBlit: PASS (64-layer compute copy + in-place patch + chunked sRGB blit)\n");
}

// GT7's depth-only car shell must stay behind the paint that is drawn after it.
static bool TestCarShellStaysBehind() {
    constexpr std::uint64_t shell = 0xddec0839;
    armgt::MetalGraphicsState state{};
    state.depth.control = 0x7007c7;  // depth test and write, GREATER
    const auto moved = armgt::PushBackMetalCarShell({}, shell, state);
    const auto other_shader = armgt::PushBackMetalCarShell({}, shell + 1, state);
    const armgt::MetalDepthBiasState guest{true, 4.0f, 1.0f, 0.0f};
    const auto own_bias = armgt::PushBackMetalCarShell(guest, shell, state);
    state.depth.control = 0x7007a7;  // EQUAL needs the exact depth
    const auto equal = armgt::PushBackMetalCarShell({}, shell, state);
    state.depth.control = 0x7007c3;  // no depth write
    const auto read_only = armgt::PushBackMetalCarShell({}, shell, state);
    return moved.enabled && moved.constant < 0.0f && !other_shader.enabled && own_bias == guest &&
           !equal.enabled && !read_only.enabled;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--write-fixtures") {
        const std::filesystem::path directory = argv[2];
        WriteFixture(directory / "triangle.vert", kVertexSource);
        WriteFixture(directory / "triangle.frag", kFragmentSource);
        WriteFixture(directory / "bound.frag", kBoundFragmentSource);
        WriteFixture(directory / "attribute.vert", kAttributeVertexSource);
        WriteFixture(directory / "mrt.frag", kMrtFragmentSource);
        WriteFixture(directory / "depth_read.frag", kDepthReadSource);
        WriteFixture(directory / "depth_compare.frag", kComparisonReadSource);
        WriteFixture(directory / "garage_write.frag", R"glsl(
#version 450
layout(set = 0, binding = 1) buffer Output { uint data[]; } storage_out;
layout(location = 0) out vec4 output_color;
void main() { storage_out.data[0] = 1u; output_color = vec4(0.0); }
)glsl");
        WriteFixture(directory / "masked_color.frag", kMaskedColorFragmentSource);
        return 0;
    }
    if (!TestCarShellStaysBehind()) {
        std::fprintf(stderr, "The car shell is not pushed back correctly\n");
        return 1;
    }
    const bool prepare_only = argc > 1 && std::string_view(argv[1]) == "--prepare-only";
    const int input = prepare_only ? 2 : 1;
    if (argc != input + 9) {
        std::fprintf(stderr, "Usage: %s [--prepare-only] triangle.vert.spv triangle.frag.spv bound.frag.spv "
                             "attribute.vert.spv mrt.frag.spv depth_read.frag.spv masked_color.frag.spv depth_compare.frag.spv garage_write.frag.spv\n", argv[0]);
        return 2;
    }

    const auto vertex = ReadSpirv(argv[input]);
    const auto fragment = ReadSpirv(argv[input + 1]);
    const auto bound_fragment = ReadSpirv(argv[input + 2]);
    const auto attribute_vertex = ReadSpirv(argv[input + 3]);
    const auto mrt_fragment = ReadSpirv(argv[input + 4]);
    const auto depth_reader = ReadSpirv(argv[input + 5]);
    const auto masked_color_fragment = ReadSpirv(argv[input + 6]);
    const auto comparison_reader = ReadSpirv(argv[input + 7]);
    CheckThin1DColorBacking();
    if (prepare_only) {
        std::string error;
        const auto plain = armgt::PrepareMetalRasterPrograms({vertex, fragment}, error);
        ARMGT_CHECK(plain && !plain->fragment_uniform);
        const auto bound = armgt::PrepareMetalRasterPrograms({vertex, bound_fragment}, error);
        ARMGT_CHECK(bound && bound->fragment_uniform);
        ARMGT_CHECK(bound->fragment_uniform->descriptor_set == 2 &&
                    bound->fragment_uniform->binding == 7);
        ARMGT_CHECK(bound->fragment.source.find("[[buffer(0)]]") != std::string::npos);
        ARMGT_CHECK(!armgt::PrepareMetalRasterPrograms({attribute_vertex, fragment}, error));
        ARMGT_CHECK(error.find("vertex attribute at location 3") != std::string::npos);
        return 0;
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        ARMGT_CHECK(device);
        std::printf("Metal device: %s\n", device.name.UTF8String);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        ARMGT_CHECK(queue);

        constexpr auto format = MTLPixelFormatBGRA8Unorm;
        std::string error;
        const auto bound_pipeline =
            armgt::MetalRasterPipeline::Create(device, {vertex, bound_fragment}, format, error);
        if (!bound_pipeline) {
            std::fprintf(stderr, "Create with uniform buffer failed: %s\n", error.c_str());
        }
        ARMGT_CHECK(bound_pipeline && error.empty());
        ARMGT_CHECK(!armgt::MetalRasterPipeline::Create(device, {attribute_vertex, fragment}, format, error));
        ARMGT_CHECK(error.find("vertex attribute at location 3") != std::string::npos);
        std::printf("Attribute rejected: %s\n", error.c_str());
        ARMGT_CHECK(!armgt::MetalRasterPipeline::Create(device, {fragment, vertex}, format, error));
        ARMGT_CHECK(error.find("Vertex shader") != std::string::npos);

        CheckTextureCacheInvalidation(device);
        CheckSharedSampledUpload(device);
        CheckInactiveMultisampleTexture(device);
        CheckPartialBcTextureUpdate(device);
        CheckNoisyPageRewatch(device);
        CheckSampledArrayLayerValidation(device, queue);
        CheckStorageArrayLayerWriteback(device);
        RunDraw(device, queue, {vertex, fragment}, format);
        RunDraw(device, queue, {vertex, fragment}, MTLPixelFormatRGBA8Unorm);
        RunMultisampledColor(device, queue, {vertex, fragment}, format);
        RunMultisampledColor(device, queue, {vertex, fragment}, MTLPixelFormatRGBA8Unorm);
        RunMultisampledGuestColor(vertex, fragment, ReadSpirv(argv[input + 8]));
        RunBatchedBlendAlpha(device, queue, {vertex, fragment});
        RunReversedAlphaFetch(device, queue, {vertex, bound_fragment});
        RunLayeredColor(device, queue, {vertex, fragment});
        RunCroppedDepthFloat(device, queue);
        RunCroppedDepthCompare(device, queue);
        RunDepthReadbackLayout(device, queue);
        RunStencilZeroOnDepthPass(device, queue, {vertex, fragment});
        RunStencilMaskedTest(device, queue, {vertex, fragment});
        RunMultisampledDepthStencil(device, queue, {vertex, fragment}, masked_color_fragment);
        RunMultisampledGuestDepth(vertex, fragment, false);
        RunMultisampledGuestDepth(vertex, fragment, true);
        RunMixedSrgbMips(device, queue);
        RunRasterFaces(device, queue, {vertex, fragment});
        RunSingleLayerCullModes(device, queue);
        RunMultipleRenderTargets(device, queue, {vertex, mrt_fragment, true});
        RunUniformDraw(device, queue, *bound_pipeline);
        RunFastClearCmask();
        CheckMultisampleSubgroupBroadcastFirst(device, queue);
        CheckFirstCornerInputs(device, queue);
        CheckSparseThinPrtMinLodUpload(device);
        CheckMixedArrayComputeAndChunkedBlit(device, queue);
        RunCpuHtileDepth(vertex, fragment, depth_reader, comparison_reader);
    }
}
