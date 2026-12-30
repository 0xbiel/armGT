#include "metal_tessellation_pipeline.h"
#include "metal_raster_pipeline.h"
#include "metal_pipeline_archives.h"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_color_attachment.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "test_check.hpp"

#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>
#include <unistd.h>

namespace {

using namespace armgt;
constexpr NSUInteger kExtent = 64;
constexpr NSUInteger kRowBytes = kExtent * 4;

std::vector<std::uint32_t> ReadSpirv(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    ARMGT_CHECK(file);
    const auto size = static_cast<std::streamoff>(file.tellg());
    ARMGT_CHECK(size > 0 && size % sizeof(std::uint32_t) == 0 && size <= 8 * 1024 * 1024);
    std::vector<std::uint32_t> words(size / sizeof(std::uint32_t));
    file.seekg(0);
    ARMGT_CHECK(file.read(reinterpret_cast<char*>(words.data()), size));
    return words;
}

void CheckPixel(id<MTLBuffer> readback, NSUInteger x, NSUInteger y,
                std::array<std::uint8_t, 4> expected) {
    const auto* bytes = static_cast<const std::uint8_t*>(readback.contents) + y * kRowBytes + x * 4;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::abs(int{bytes[i]} - int{expected[i]}) > 1) {
            std::fprintf(stderr, "Pixel (%lu, %lu) channel %zu is %u, expected %u\n",
                         x, y, i, unsigned{bytes[i]}, unsigned{expected[i]});
            std::abort();
        }
    }
}

std::vector<std::uint8_t> CaptureScanout(DirectMetalBackend& backend) {
    char directory[] = "/tmp/armgt-depth-flip-XXXXXX";
    ARMGT_CHECK(::mkdtemp(directory));
    const std::string filename = std::string(directory) + "/frame.png";
    ARMGT_CHECK(backend.CaptureFramePng(filename));
    const auto url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(filename.data()), filename.size(), false);
    ARMGT_CHECK(url);
    const auto source = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    ARMGT_CHECK(source);
    const auto image = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
    CFRelease(source);
    ARMGT_CHECK(image && CGImageGetWidth(image) == kExtent && CGImageGetHeight(image) == kExtent &&
                CGImageGetBitsPerPixel(image) == 32);
    const auto data = CGDataProviderCopyData(CGImageGetDataProvider(image));
    CGImageRelease(image);
    ARMGT_CHECK(data);
    const auto* bytes = CFDataGetBytePtr(data);
    std::vector<std::uint8_t> pixels(bytes, bytes + CFDataGetLength(data));
    CFRelease(data);
    ARMGT_CHECK(::unlink(filename.c_str()) == 0 && ::rmdir(directory) == 0);
    return pixels;
}

void CheckGuestPatchScanout(const std::array<std::vector<std::uint32_t>, 4>& shaders,
                            const std::vector<std::uint32_t>& depth_vertex,
                            std::span<const std::byte> points, std::span<const std::byte> palette,
                            std::span<const std::byte> indices) {
    constexpr std::uint64_t base = 0x7203000000ull;
    constexpr std::uint64_t vertex_data = base + kPs4PageSize + 0x1400;
    constexpr std::uint64_t material_data = base + 0x500;
    constexpr std::uint64_t index_data = base + 0x600;
    constexpr std::uint64_t material_table = base + 2 * kPs4PageSize;
    constexpr std::uint64_t paint_data = base + 3 * kPs4PageSize;
    constexpr std::uint64_t depth_data = base + 4 * kPs4PageSize;
    constexpr std::uint64_t depth_shader = base + 0x700;
    constexpr std::uint64_t scanout = base + 0x1000;
    constexpr std::uint64_t cpu_depth = base + 8 * kPs4PageSize;
    constexpr std::size_t cpu_slice_bytes = 256 * 256 * sizeof(float);
    constexpr std::uint64_t htile_depth = cpu_depth + 6 * cpu_slice_bytes;
    constexpr auto htile_depth_extent = 1024u;
    constexpr std::size_t htile_depth_stride = htile_depth_extent * htile_depth_extent * sizeof(float);
    constexpr std::size_t htile_stride = htile_depth_extent * htile_depth_extent / 16;
    constexpr std::uint64_t htile = htile_depth + 4 * htile_depth_stride;
    constexpr auto mapped_bytes = htile - base + 4 * htile_stride;
    char file[] = "/tmp/armgt-patch-scanout-XXXXXX";
    const int fd = ::mkstemp(file);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, mapped_bytes) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, base, mapped_bytes, 0, 3, file, false) == Status::Ok);
    ::close(fd);
    ::unlink(file);
    ARMGT_CHECK(memory.WriteDirect(vertex_data, points.data(), points.size()));
    ARMGT_CHECK(memory.WriteDirect(material_data, palette.data(), palette.size()));
    ARMGT_CHECK(memory.WriteDirect(index_data, indices.data(), indices.size()));
    constexpr std::array table{
        static_cast<std::uint32_t>(material_data), std::uint32_t{material_data >> 32}, 16u, 0u, 77u,
        static_cast<std::uint32_t>(depth_data >> 8), (4u << 20) | (7u << 26), 63u | (63u << 14),
        (5u << 20) | (13u << 28), (63u << 13) | 3u, 3u << 13, 0u, 0u,
    };
    ARMGT_CHECK(memory.WriteDirect(material_table, table.data(), sizeof(table)));
    constexpr std::array<std::uint8_t, 4> white{255, 255, 255, 255};
    ARMGT_CHECK(memory.WriteDirect(paint_data, white.data(), white.size()));
    MetalBackendConfig config{};
    config.window_width = kExtent;
    config.window_height = kExtent;
    config.create_window = false;
    auto& depth_stage = config.verified_raster_programs.emplace_back().vertex;
    depth_stage.has_only_raster_effects = true;
    auto& vertex = depth_stage.program;
    vertex.gcn = {0x7e000287u, 0xbf810000u};
    vertex.spirv = depth_vertex;
    ARMGT_CHECK(memory.WriteDirect(depth_shader, vertex.gcn.data(), 8));
    std::array<std::uint8_t, 28> depth_record{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
    const std::uint32_t depth_length = 8u << 8;
    std::memcpy(depth_record.data() + 8, &depth_length, sizeof(depth_length));
    ARMGT_CHECK(memory.WriteDirect(depth_shader + 8, depth_record.data(), depth_record.size()));
    auto& profile = config.verified_tessellation_programs.emplace_back();
    const std::array stages{&profile.local, &profile.hull, &profile.domain, &profile.fragment};
    constexpr std::array offsets{0x148u, 0x108u, 0x48u, 0x08u};
    profile.ls_hs_config = (4u << 8) | (3u << 14);
    profile.tess_config = 0x49u;
    profile.local.program.resources2 = profile.fragment.program.resources2 = 8;
    profile.fragment.program.user_registers.push_back({12, 1, 0});
    profile.local.buffers.push_back({1, 4, 0, 16, 0});
    profile.fragment.buffers.push_back({2, 5, 16, 0, 0, 3});
    profile.fragment.bind_shadgt_aux_data = true;
    profile.fragment.images.push_back({2, 8, 4, MetalGuestTextureFormat::Rgba8Unorm,
                                       MetalGuestTextureType::Texture2D, 2});
    profile.fragment.samplers.push_back({2, 9, std::array{0u, 0u, 0u, 0u}});
    profile.fragment.images.push_back({2, 10, 21, MetalGuestTextureFormat::Depth32,
                                       MetalGuestTextureType::Texture2DArray, 3});
    profile.fragment.samplers.push_back({2, 11, std::array{1u << 12, 0u, 0u, 0u}, true});
    profile.fragment.srt = MetalVerifiedShaderSrt{
        .flat_buffer = MetalVerifiedShaderSrt::Binding{2, 6, 4},
        .dword_count = 29,
        .refresh = [](const GuestMemoryMap& memory, std::span<const std::uint32_t, 16> ud,
                      std::span<std::uint32_t> output, std::string& error) {
            std::ranges::copy(ud, output.begin());
            const auto address = (std::uint64_t{ud[1]} << 32) | ud[0];
            auto leaves = output.subspan(ud.size());
            bool gpu_written = false;
            if (!memory.ReadNonFaulting(address, leaves.data(), leaves.size_bytes(), &gpu_written) ||
                gpu_written) {
                error = "material table requires readable, CPU-owned backing";
                return false;
            }
            return true;
        },
    };
    std::vector<std::uint32_t> dcb;
    for (std::size_t i = 0; i < stages.size(); ++i) {
        auto& stage = *stages[i];
        const auto address = base + i * 0x100;
        stage.program.gcn = {0x7e000280u + static_cast<std::uint32_t>(i), 0xbf810000u};
        stage.program.spirv = shaders[i];
        ARMGT_CHECK(memory.WriteDirect(address, stage.program.gcn.data(), 8));
        std::array<std::uint8_t, 28> record{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
        const std::uint32_t length = 8u << 8;
        std::memcpy(record.data() + 8, &length, sizeof(length));
        ARMGT_CHECK(memory.WriteDirect(address + 8, record.data(), record.size()));
        const std::array packet{0xc0047600u, offsets[i], static_cast<std::uint32_t>(address >> 8),
                                static_cast<std::uint32_t>(address >> 40), 0u, stage.program.resources2};
        dcb.insert(dcb.end(), packet.begin(), packet.end());
    }
    auto alternate = profile;
    alternate.fragment.program.user_registers.front().value = 1;
    config.verified_tessellation_programs.push_back(std::move(alternate));
    constexpr std::array commands{
        0xc0047600u, 0x14cu, static_cast<std::uint32_t>(vertex_data), (16u << 16) | 0x72u, 8u, 0u,
        0xc0027600u, 0x00cu, static_cast<std::uint32_t>(material_table), std::uint32_t{material_table >> 32},
        0xc0087600u, 0x010u, static_cast<std::uint32_t>(paint_data >> 8), 10u << 20, 0u,
        4u | (5u << 3) | (6u << 6) | (7u << 9) | (8u << 20) | (9u << 28), 0u, 0u, 0u, 0u,
        0xc0017600u, 0x018u, 0u,
        0xc0046900u, 0x10fu, std::bit_cast<std::uint32_t>(32.0f), std::bit_cast<std::uint32_t>(32.0f),
        std::bit_cast<std::uint32_t>(32.0f), std::bit_cast<std::uint32_t>(32.0f),
        0xc0016900u, 0x206u, 0xfu,
        0xc0016900u, 0x200u, 0u,
        0xc0026900u, 0x2d5u, 0x45u, (4u << 8) | (3u << 14),
        0xc0016900u, 0x2dbu, 0x49u,    // Triangle, fractional odd, clockwise.
        0xc0017900u, 0x242u, 9u,       // Patch primitive.
        0xc0016900u, 0x08eu, 0xfu,     // Color target mask.
        0xc0016900u, 0x1c5u, 9u,       // ABGR_32 export.
        0xc0066900u, 0x318u, static_cast<std::uint32_t>(scanout >> 8), 7u, 63u, 0u, 0x828u, 8u,
        0xc0016900u, 0x102u, 0xffffffffu,
        0xc0012600u, static_cast<std::uint32_t>(index_data), static_cast<std::uint32_t>(index_data >> 32),
        0xc0033500u, 10u, 2u, 8u, 0u, // Indexed patches beginning at element two.
    };
    dcb.insert(dcb.end(), commands.begin(), commands.end());
    constexpr auto depth_base = static_cast<std::uint32_t>(depth_data >> 8);
    constexpr std::array depth_dcb{
        0xc0047600u, 0x48u, static_cast<std::uint32_t>(depth_shader >> 8),
        static_cast<std::uint32_t>(depth_shader >> 40), 0u, 0u,
        0xc0027600u, 0x8u, 0u, 0u,
        0xc0016900u, 0x2d5u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0016900u, 0x102u, 0u,
        0xc0016900u, 0x08eu, 0u,
        0xc0016900u, 0x1c5u, 0u,
        0xc0086900u, 0x10u, (5u << 20) | 3u, 0u, depth_base, 0u, depth_base, 0u,
        7u | (7u << 11), 63u,
        0xc0016900u, 0x200u, 0x46u,
        0xc0016900u, 0x002u, 0u,
        0xc0016900u, 0x00bu, 0u,
        0xc0016900u, 0x000u, 1u,
        0xc0012d00u, 3u, 2u,
        0xc0016900u, 0x000u, 0u,
    };
    constexpr std::array remaining_depth_dcb{
        0xc0016900u, 0x002u, 1u | (3u << 13),
        0xc0016900u, 0x00bu, std::bit_cast<std::uint32_t>(0.25f),
        0xc0016900u, 0x000u, 1u,
        0xc0012d00u, 3u, 2u,
        0xc0016900u, 0x002u, 3u | (3u << 13),
        0xc0016900u, 0x000u, 0u,
        0xc0012d00u, 3u, 2u,
        0xc0016900u, 0x002u, 3u << 13,
        0xc0012d00u, 3u, 2u,
        0xc0016900u, 0x200u, 0x7007a2u,
        0xc0012d00u, 3u, 2u,
    };

    {
        // A shadow map with layers that were never drawn is empty there. It must not cost the draw.
        DirectMetalBackend partial;
        ARMGT_CHECK(partial.Initialize(config, &memory));
        const int handle = partial.VideoOutOpen();
        ARMGT_CHECK(partial.VideoOutRegisterBuffers(handle, 0, &scanout, 1, kExtent, kExtent, kExtent,
                                                    0x80000000u, 1) == 0);
        partial.SubmitGfx(depth_dcb.data(), depth_dcb.size(), nullptr, 0);
        partial.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
        if (!partial.GetTelemetry().tessellation_draws_encoded) std::fprintf(stderr, "%s\n", partial.LastError().c_str());
        ARMGT_CHECK(partial.GetTelemetry().tessellation_draws_encoded > 0);
        ARMGT_CHECK(partial.GetTelemetry().graphics_submissions_rejected == 0);
        ARMGT_CHECK(partial.VideoOutSubmitFlip(handle, 0, 0, false));
    }
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const int handle = backend.VideoOutOpen();
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &scanout, 1, kExtent, kExtent, kExtent,
                                                0x80000000u, 1) == 0);
    const auto submit_depth_array = [&] {
        backend.SubmitGfx(depth_dcb.data(), depth_dcb.size(), nullptr, 0);
        backend.SubmitGfx(remaining_depth_dcb.data(), remaining_depth_dcb.size(), nullptr, 0);
    };
    submit_depth_array();
    memory.MarkGpuWritten(vertex_data, points.size());
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().tessellation_draws_encoded == 0);
    ARMGT_CHECK(backend.LastError().find("Guest shader buffer requires readable, CPU-owned backing") !=
                std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 0, false));
    memory.ClearGpuWritten(vertex_data, points.size());

    submit_depth_array();
    memory.MarkGpuWritten(material_table, sizeof(table));
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().tessellation_draws_encoded == 0);
    if (backend.LastError().find("material table requires readable, CPU-owned backing") == std::string::npos) {
        std::fprintf(stderr, "%s\n", backend.LastError().c_str());
    }
    ARMGT_CHECK(backend.LastError().find("material table requires readable, CPU-owned backing") !=
                std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 0, false));
    memory.ClearGpuWritten(material_table, sizeof(table));

    submit_depth_array();
    memory.MarkGpuWritten(paint_data, white.size());
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().tessellation_draws_encoded == 0);
    ARMGT_CHECK(backend.LastError().find("sampled image requires readable, CPU-owned backing") !=
                std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 0, false));
    memory.ClearGpuWritten(paint_data, white.size());

    submit_depth_array();
    const auto before_switch = backend.GetTelemetry();
    constexpr std::array shader_switch{
        0xc0017600u, 0x018u, 1u,
        0xc0033500u, 10u, 2u, 8u, 0u,
    };
    dcb.insert(dcb.end(), shader_switch.begin(), shader_switch.end());
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    const auto after_switch = backend.GetTelemetry();
    if (after_switch.tessellation_draws_encoded != 2) {
        std::fprintf(stderr, "%s\n", backend.LastError().c_str());
    }
    ARMGT_CHECK(after_switch.tessellation_draws_encoded == 2);
    ARMGT_CHECK(after_switch.spirv_to_msl_compiles == before_switch.spirv_to_msl_compiles);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 1, false));
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 1);
    const auto expected = CaptureScanout(backend);
    const auto first_patch_pixel = std::span{expected}.subspan(18 * kRowBytes + 16 * 4, 4);
    constexpr std::array<std::uint8_t, 4> left_patch{64, 64, 0, 255};
    ARMGT_CHECK(std::ranges::equal(first_patch_pixel, left_patch));

    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    const bool retained_depth_scanout = backend.VideoOutSubmitFlip(handle, 0, 2, false);
    if (!retained_depth_scanout) std::fprintf(stderr, "%s\n", backend.LastError().c_str());
    ARMGT_CHECK(retained_depth_scanout);
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 2);
    ARMGT_CHECK(CaptureScanout(backend) == expected);

    constexpr auto depth_slice_bytes = kExtent * kExtent * sizeof(float);
    backend.NotifyGuestWrite(depth_data + 2 * depth_slice_bytes, sizeof(float));
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    // The overwritten layer is empty until GT7 draws it again. The frame still appears.
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 3, false));
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 3);

    auto repair = depth_dcb;
    constexpr std::array depth_view{0xc0016900u, 0x002u};
    const auto view = std::ranges::search(repair, depth_view);
    ARMGT_CHECK(!view.empty() && view.end() != repair.end());
    *view.end() = 2u | (2u << 13);
    backend.SubmitGfx(repair.data(), repair.size(), nullptr, 0);
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 4, false));
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 4);
    ARMGT_CHECK(CaptureScanout(backend) == expected);
    std::puts("Reused depth across flips and repaired one invalidated slice with identical scanout pixels");

    // GT7 reuses an old attachment's storage for a differently shaped depth array.
    auto old_depth = depth_dcb;
    std::ranges::replace(old_depth, depth_base, static_cast<std::uint32_t>(cpu_depth >> 8));
    backend.SubmitGfx(old_depth.data(), old_depth.size(), nullptr, 0);
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 5, false));
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(cpu_depth, depth_slice_bytes));
    std::vector<std::byte> replacement(depth_slice_bytes - sizeof(float));
    const std::array release{GuestMemoryWrite{cpu_depth, replacement}};
    ARMGT_CHECK(memory.PublishGpuSubresources(release));
    backend.NotifyGuestWrite(cpu_depth, replacement.size());

    // Tile-mode-0 addresses of (128, 128) in slices 0 and 3, including the slice-3 bank rotation.
    constexpr float far_depth = 0.8f;
    ARMGT_CHECK(memory.WriteDirect(cpu_depth + 0x8000, &far_depth, sizeof(far_depth)));
    ARMGT_CHECK(memory.WriteDirect(cpu_depth + 3 * cpu_slice_bytes + 0xa800, &far_depth, sizeof(far_depth)));
    auto cpu_table = table;
    cpu_table[5] = static_cast<std::uint32_t>(cpu_depth >> 8);
    cpu_table[7] = 255u | (255u << 14);
    cpu_table[8] = 13u << 28;
    cpu_table[9] = (255u << 13) | 5u;
    cpu_table[10] = 5u << 13;
    ARMGT_CHECK(memory.WriteDirect(material_table, cpu_table.data(), sizeof(cpu_table)));

    constexpr auto cpu_base = static_cast<std::uint32_t>(cpu_depth >> 8);
    constexpr std::array cpu_depth_dcb{
        0xc0047600u, 0x48u, static_cast<std::uint32_t>(depth_shader >> 8),
        static_cast<std::uint32_t>(depth_shader >> 40), 0u, 0u,
        0xc0027600u, 0x8u, 0u, 0u,
        0xc0016900u, 0x2d5u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0016900u, 0x102u, 0u,
        0xc0016900u, 0x08eu, 0u,
        0xc0016900u, 0x1c5u, 0u,
        0xc0086900u, 0x10u, 0x80000003u, 0u, cpu_base, 0u, cpu_base, 0u, 0xf81fu, 0x3ffu,
        0xc0016900u, 0x200u, 0x7007a2u,
        0xc0016900u, 0x002u, 0xa000u,
        0xc0012d00u, 3u, 2u,
    };
    const auto last_word = cpu_depth + replacement.size();
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(last_word, sizeof(float)));
    backend.SubmitGfx(cpu_depth_dcb.data(), cpu_depth_dcb.size(), nullptr, 0);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 5, false));
    ARMGT_CHECK(backend.LastError().find("needs a Metal producer") != std::string::npos);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(last_word, sizeof(float)));
    constexpr float cleared = 0;
    ARMGT_CHECK(memory.WriteDirect(last_word, &cleared, sizeof(cleared)));
    memory.ClearGpuWritten(last_word, sizeof(cleared));
    backend.NotifyGuestWrite(last_word, sizeof(cleared));

    memory.MarkGpuWritten(cpu_depth + 5 * cpu_slice_bytes, cpu_slice_bytes);
    backend.SubmitGfx(cpu_depth_dcb.data(), cpu_depth_dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.LastError().find("slice is GPU-owned") != std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 5, false));
    memory.ClearGpuWritten(cpu_depth + 5 * cpu_slice_bytes, cpu_slice_bytes);

    backend.SubmitGfx(cpu_depth_dcb.data(), cpu_depth_dcb.size(), nullptr, 0);
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 6, false));
    ARMGT_CHECK(CaptureScanout(backend) == expected);

    std::vector<std::uint32_t> metadata(4 * htile_stride / sizeof(std::uint32_t), 0xfffffff0u);
    std::ranges::fill(std::span{metadata}.subspan(htile_stride / 4, htile_stride / 4), 0u);
    ARMGT_CHECK(memory.WriteDirect(htile, metadata.data(), metadata.size() * sizeof(std::uint32_t)));
    auto htile_table = cpu_table;
    htile_table[4] = 78u;
    htile_table[5] = static_cast<std::uint32_t>(htile_depth >> 8);
    htile_table[7] = 1023u | (1023u << 14);
    htile_table[9] = (1023u << 13) | 3u;
    htile_table[10] = 3u << 13;
    ARMGT_CHECK(memory.WriteDirect(material_table, htile_table.data(), sizeof(htile_table)));

    constexpr auto htile_depth_base = static_cast<std::uint32_t>(htile_depth >> 8);
    constexpr auto htile_viewport = std::bit_cast<std::uint32_t>(htile_depth_extent / 2.0f);
    constexpr std::array bind_htile{
        0xc0047600u, 0x48u, static_cast<std::uint32_t>(depth_shader >> 8),
        static_cast<std::uint32_t>(depth_shader >> 40), 0u, 0u,
        0xc0027600u, 0x8u, 0u, 0u,
        0xc0016900u, 0x2d5u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0016900u, 0x102u, 0u,
        0xc0016900u, 0x08eu, 0u,
        0xc0016900u, 0x1c5u, 0u,
        0xc0046900u, 0x10fu, htile_viewport, htile_viewport, htile_viewport, htile_viewport,
        0xc0086900u, 0x10u, 0xa0000003u, 0u, htile_depth_base, 0u, htile_depth_base, 0u,
        127u | (127u << 11), 0x3fffu,
        0xc0016900u, 0x005u, static_cast<std::uint32_t>(htile >> 8),
        0xc0016900u, 0x2afu, 8u,
        0xc0016900u, 0x200u, 0x700796u,
    };
    constexpr std::array draw_htile{
        0xc0016900u, 0x000u, 0u,
        0xc0016900u, 0x00bu, 0x3f800000u,
        0xc0016900u, 0x002u, 3u << 13,
        0xc0012d00u, 3u, 2u,
    };
    constexpr std::array clear_slice_one{
        0xc0016900u, 0x000u, 1u,
        0xc0016900u, 0x00bu, 0u,
        0xc0016900u, 0x002u, 1u | (1u << 13),
        0xc0012d00u, 3u, 2u,
    };
    backend.SubmitGfx(bind_htile.data(), bind_htile.size(), nullptr, 0);
    backend.SubmitGfx(draw_htile.data(), draw_htile.size(), nullptr, 0);
    ARMGT_CHECK(backend.LastError().find("slice 1 does not contain a uniform register clear") != std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 7, false));

    backend.SubmitGfx(bind_htile.data(), bind_htile.size(), nullptr, 0);
    backend.SubmitGfx(clear_slice_one.data(), clear_slice_one.size(), nullptr, 0);
    memory.MarkGpuWritten(htile + 3 * htile_stride, htile_stride);
    backend.SubmitGfx(draw_htile.data(), draw_htile.size(), nullptr, 0);
    ARMGT_CHECK(backend.LastError().find("slice 3 is GPU-owned") != std::string::npos);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 8, false));
    memory.ClearGpuWritten(htile + 3 * htile_stride, htile_stride);

    backend.SubmitGfx(bind_htile.data(), bind_htile.size(), nullptr, 0);
    backend.SubmitGfx(clear_slice_one.data(), clear_slice_one.size(), nullptr, 0);
    backend.SubmitGfx(draw_htile.data(), draw_htile.size(), nullptr, 0);
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 9, false));
    ARMGT_CHECK(CaptureScanout(backend) == expected);
}

void CheckGuestPatchMrt(const std::array<std::vector<std::uint32_t>, 4>& shaders,
                        const std::vector<std::uint32_t>& readback, std::span<const std::byte> points) {
    constexpr std::uint64_t base = 0x7208000000ull;
    constexpr auto reader = base + 0x400;
    constexpr auto vertices = base + 0x800;
    constexpr auto fence = base + 0xa00;
    constexpr auto result = base + 0xb00;
    constexpr std::uint32_t extent = 256;
    constexpr std::uint32_t stride = extent * extent * sizeof(std::uint32_t);
    constexpr std::uint32_t stencil_stride = extent * extent;
    constexpr auto hdr = base + kPs4PageSize;
    constexpr auto motion = hdr + stride;
    constexpr auto depth = motion + stride;
    constexpr auto stencil = depth + stride;
    constexpr auto mapped = stencil + stencil_stride - base;
    constexpr std::uint32_t hdr_info = (6u << 2) | (7u << 8);
    constexpr std::uint32_t motion_info = (5u << 2) | (7u << 8);
    constexpr std::uint32_t pitch = extent / 8 - 1;
    constexpr std::uint32_t slice = extent * extent / 64 - 1;
    char file[] = "/tmp/armgt-patch-mrt-XXXXXX";
    const int fd = ::mkstemp(file);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, mapped) == 0);
    ARMGT_CHECK(memory.MapRegion(0, base, mapped, 0, 3, file, false) == Status::Ok);
    ARMGT_CHECK(::close(fd) == 0 && ::unlink(file) == 0);
    ARMGT_CHECK(memory.WriteDirect(vertices, points.data(), points.size()));
    constexpr auto motion_seed = 0x3400'3000u; // Float16 RG = (0.125, 0.25).
    const std::vector<std::uint32_t> initial_motion(stride / sizeof(std::uint32_t), motion_seed);
    ARMGT_CHECK(memory.WriteDirect(motion, initial_motion.data(), stride));

    const auto write_shader = [&](std::uint64_t address, std::span<const std::uint32_t, 2> gcn) {
        ARMGT_CHECK(memory.WriteDirect(address, gcn.data(), gcn.size_bytes()));
        std::array<std::uint8_t, 28> record{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
        constexpr auto length = 8u << 8;
        std::memcpy(record.data() + 8, &length, sizeof(length));
        ARMGT_CHECK(memory.WriteDirect(address + gcn.size_bytes(), record.data(), record.size()));
    };
    MetalBackendConfig config{.create_window = false};
    auto& profile = config.verified_tessellation_programs.emplace_back();
    profile.ls_hs_config = (4u << 8) | (3u << 14);
    profile.tess_config = 0x49u;
    profile.local.program.resources2 = 8;
    profile.local.buffers.push_back({1, 4, 0, 16, 0});
    profile.fragment.color_write_masks[0] = 7u;
    profile.fragment.color_write_masks[1] = 1u;
    const std::array stages{&profile.local, &profile.hull, &profile.domain, &profile.fragment};
    constexpr std::array offsets{0x148u, 0x108u, 0x48u, 0x08u};
    std::vector<std::uint32_t> setup;
    for (std::size_t i = 0; i < stages.size(); ++i) {
        const auto address = base + i * 0x100;
        const std::array gcn{0x7e000280u + static_cast<std::uint32_t>(i), 0xbf810000u};
        write_shader(address, gcn);
        auto& program = stages[i]->program;
        program.gcn = std::vector<std::uint32_t>(gcn.begin(), gcn.end());
        program.spirv = shaders[i];
        const std::array bind{0xc0047600u, offsets[i], std::uint32_t(address >> 8), std::uint32_t(address >> 40),
                              0u, program.resources2};
        setup.insert(setup.end(), bind.begin(), bind.end());
    }
    constexpr std::array read_gcn{0x7e00028fu, 0xbf810000u};
    write_shader(reader, read_gcn);
    config.compile_compute_program = [&](const GuestMemoryMap&, const MetalGuestComputeDispatch&, std::string&,
                                         const MetalShaderInputReader&) {
        MetalVerifiedComputeProgram program;
        program.stage.program.gcn = std::vector<std::uint32_t>(read_gcn.begin(), read_gcn.end());
        program.stage.program.spirv = readback;
        constexpr std::array buffers{
            MetalGuestShaderBuffer{hdr, stride, 0, 0},
            MetalGuestShaderBuffer{motion, stride, 0, 0},
            MetalGuestShaderBuffer{depth, stride, 0, 0},
            MetalGuestShaderBuffer{stencil, stencil_stride, 0, 0},
            MetalGuestShaderBuffer{result, 4 * sizeof(std::uint32_t), 0, 0},
        };
        for (std::uint32_t slot = 0; slot < buffers.size(); ++slot) {
            program.stage.buffers.push_back({
                .descriptor_set = 0, .descriptor_binding = slot,
                .resolve = [buffer = buffers[slot]](const auto&, auto, const auto*) { return std::optional{buffer}; },
                .writable = slot == buffers.size() - 1,
            });
        }
        return std::optional{std::move(program)};
    };
    constexpr std::array registers{
        0xc0047600u, 0x14cu, std::uint32_t(vertices), (16u << 16) | std::uint32_t(vertices >> 32), 8u, 0u,
        0xc0017900u, 0x242u, 9u,
        0xc0026900u, 0x2d5u, 0x45u, (4u << 8) | (3u << 14),
        0xc0016900u, 0x2dbu, 0x49u,
        0xc0026900u, 0x08eu, 0x37u, 0x37u,
        0xc0016900u, 0x1c5u, 0x99u,
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0066900u, 0x318u, std::uint32_t(hdr >> 8), pitch, slice, 0u, hdr_info, 14u,
        0xc0066900u, 0x327u, std::uint32_t(motion >> 8), pitch, slice, 0u, motion_info, 14u,
        0xc0086900u, 0x010u, 3u, 0x20000001u, std::uint32_t(depth >> 8), std::uint32_t(stencil >> 8),
        std::uint32_t(depth >> 8), std::uint32_t(stencil >> 8), pitch | (pitch << 11), slice,
        0xc0036900u, 0x10bu, 0x40u, 0x5affff00u, 0u,
        0xc0016900u, 0x200u, 0x777u,
        0xc0016900u, 0x00bu, std::bit_cast<std::uint32_t>(1.0f),
    };
    setup.insert(setup.end(), registers.begin(), registers.end());

    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto submit = [&](std::span<const std::uint32_t> input) {
        std::vector<std::uint32_t> commands(input.begin(), input.end());
        constexpr std::array signal{
            0xc0044700u, 0x528u, std::uint32_t(fence), std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u,
        };
        std::uint32_t complete = 0;
        ARMGT_CHECK(memory.WriteDirect(fence, &complete, sizeof(complete)));
        commands.insert(commands.end(), signal.begin(), signal.end());
        backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        do {
            backend.PollCompletions();
            ARMGT_CHECK(memory.ReadNonFaulting(fence, &complete, sizeof(complete)));
            if (!complete) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (!complete && std::chrono::steady_clock::now() < deadline);
        if (!complete) std::fprintf(stderr, "%s\n", backend.LastError().c_str());
        ARMGT_CHECK(complete == 1 && backend.GetTelemetry().graphics_submissions_rejected == 0);
    };
    submit(setup);
    constexpr std::array read{
        0xc0027602u, 0x20cu, std::uint32_t(reader >> 8), std::uint32_t(reader >> 40),
        0xc0027602u, 0x212u, 0u, 0u, 0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    const auto color_layout = [=](std::uint64_t address, std::uint32_t info) {
        const auto surface = ResolveMetalColorTarget({std::uint32_t(address >> 8), pitch, slice, 0u, info, 14u});
        ARMGT_CHECK(surface);
        const auto layout = DescribeMetalColorBacking(*surface);
        ARMGT_CHECK(layout);
        return *layout;
    };
    const auto hdr_layout = color_layout(hdr, hdr_info);
    const auto motion_layout = color_layout(motion, motion_info);
    const MetalGuestDepthSurface depth_surface{depth, extent, extent, MetalGuestTextureFormat::Depth32, 0};
    const auto stencil_layout = DescribeMetalStencilBacking(depth_surface, stencil, 1);
    const auto depth_layout = DescribeMetalDepthBacking(depth_surface, stride, 1);
    ARMGT_CHECK(stencil_layout && depth_layout);
    const auto pixels = [&](const MetalGuestTexture& layout) {
        const auto& mip = layout.mips.front();
        std::vector<std::byte> tiled(mip.guest_slice_bytes), linear(layout.TightSliceBytes(mip));
        bool gpu = true;
        ARMGT_CHECK(memory.ReadSubresource(layout.address, tiled.data(), tiled.size(), &gpu) && !gpu);
        ARMGT_CHECK(layout.Detile(mip, tiled, linear));
        return linear;
    };
    constexpr auto inside = 72u * extent + 64u;
    const auto pixel_word = [&](const MetalGuestTexture& layout, std::uint32_t index) {
        const auto linear = pixels(layout);
        std::uint32_t word = 0;
        std::memcpy(&word, linear.data() + index * sizeof(word), sizeof(word));
        return word;
    };

    constexpr auto add = (1u << 30) | (1u << 8) | 1u;
    for (const auto blend : {add, 0u, 0u}) {
        const std::array draw{
            0xc0016900u, 0x1e1u, blend,
            0xc0016900u, 0x000u, blend ? 1u : 0u,
            0xc0012d00u, 8u, 2u,
        };
        submit(draw);
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(hdr, stride) &&
                    memory.IsSubresourceGpuWritten(motion, stride) &&
                    memory.IsSubresourceGpuWritten(depth, stride) &&
                    memory.IsSubresourceGpuWritten(stencil, stencil_stride));
        submit(read);
        constexpr std::uint32_t hdr_pixel = (0x1d0u << 22) | (0x380u << 11) | 0x340u;
        ARMGT_CHECK(pixel_word(hdr_layout, inside) == hdr_pixel && pixel_word(hdr_layout, 0) == 0);
        // The first draw adds red to the CPU seed. Both draws preserve green.
        const auto motion_pixel = blend ? 0x3400'3900u : 0x3400'3800u;
        ARMGT_CHECK(pixel_word(motion_layout, inside) == motion_pixel && pixel_word(motion_layout, 0) == motion_seed);
        ARMGT_CHECK(pixels(*stencil_layout)[inside] == std::byte{0x5a});
        const auto z = std::bit_cast<float>(pixel_word(*depth_layout, inside));
        ARMGT_CHECK(std::abs(z - (blend ? 1.0f : 0.30f)) < 0.0001f);
    }
    const auto repeated = backend.GetTelemetry();
    ARMGT_CHECK(repeated.tessellation_draws_encoded == 3 && repeated.compute_dispatches_encoded == 3);
    ARMGT_CHECK(repeated.spirv_to_msl_compiles == 9);

    constexpr std::array masked{
        0xc0016900u, 0x08eu, 7u,
        0xc0016900u, 0x200u, 0u,
        0xc0012d00u, 8u, 2u,
    };
    submit(masked);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(hdr, stride));
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(motion, stride));
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(depth, stride) &&
                !memory.IsSubresourceGpuWritten(stencil, stencil_stride));
    ARMGT_CHECK(pixel_word(motion_layout, inside) == 0x3400'3800u);
    ARMGT_CHECK(std::abs(std::bit_cast<float>(pixel_word(*depth_layout, inside)) - 0.30f) < 0.0001f);
    ARMGT_CHECK(pixels(*stencil_layout)[inside] == std::byte{0x5a});
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles == repeated.spirv_to_msl_compiles + 4);
}

} // namespace

int main(int argc, char** argv) {
    ARMGT_CHECK(argc == 8 || argc == 9);
    const auto local = ReadSpirv(argv[1]);
    const auto hull = ReadSpirv(argv[2]);
    const auto domain = ReadSpirv(argv[3]);
    const auto fragment = ReadSpirv(argv[4]);
    const auto depth_vertex = ReadSpirv(argv[5]);
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        ARMGT_CHECK(device);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        ARMGT_CHECK(queue);
        MTLRenderPipelineDescriptor* layout = [MTLRenderPipelineDescriptor new];
        layout.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        std::string error;
        char directory[] = "/tmp/armgt-tessellation-archive-XXXXXX";
        ARMGT_CHECK(::mkdtemp(directory));
        MetalPipelineArchives archives;
        const auto build = [&](MTLPixelFormat format) {
            layout.colorAttachments[0].pixelFormat = format;
            return MetalTessellationPipeline::Create(
                device, {local, hull, domain, fragment, 4, MetalIndexFormat::Uint16}, layout, error,
                nullptr, &archives);
        };
        ARMGT_CHECK(::setenv("ARMGT_MAX_ARCHIVE_MB", "0", 1) == 0);
        archives.Open(device, directory);
        ARMGT_CHECK(build(MTLPixelFormatRGBA8Unorm));
        archives.Flush();
        ARMGT_CHECK(archives.Hits() == 0 && archives.Misses() == 0);
        ARMGT_CHECK(std::filesystem::is_empty(directory));
        ARMGT_CHECK(::setenv("ARMGT_MAX_ARCHIVE_MB", "32", 1) == 0);
        archives.Open(device, directory);
        ARMGT_CHECK(build(MTLPixelFormatRGBA8Unorm) && archives.Misses() == 3);
        archives.Flush();
        archives.Open(device, directory);
        ARMGT_CHECK(build(MTLPixelFormatBGRA8Unorm) && archives.Hits() == 2 && archives.Misses() == 1);
        archives.Flush();
        archives.Open(device, directory);
        ARMGT_CHECK(build(MTLPixelFormatBGRA8Unorm));
        auto pipeline = build(MTLPixelFormatRGBA8Unorm);
        ARMGT_CHECK(archives.Hits() == 6 && archives.Misses() == 0);
        archives.Flush();
        ARMGT_CHECK(std::filesystem::remove_all(directory) == 4);
        if (!pipeline) std::fprintf(stderr, "%s\n", error.c_str());
        ARMGT_CHECK(pipeline);
        const auto local_bindings = pipeline->Bindings(MetalTessellationStage::Vertex);
        ARMGT_CHECK(local_bindings.size() == 2 && std::ranges::all_of(local_bindings, [](const auto& binding) {
            return binding.descriptor_set == 1 && binding.descriptor_binding == 4;
        }));
        const auto material_bindings = pipeline->Bindings(MetalTessellationStage::Fragment);
        ARMGT_CHECK(material_bindings.size() == 7 && material_bindings[0].descriptor_set == 2 &&
                    material_bindings[0].descriptor_binding == 5 &&
                    material_bindings[1].descriptor_binding == 6 && material_bindings[2].shadgt_aux_data);

        constexpr std::array control_points{
            std::array{-0.75f, -0.20f, 0.30f, 1.0f},
            std::array{-0.25f, -0.20f, 0.30f, 1.0f},
            std::array{-0.50f,  0.28f, 0.30f, 1.0f},
            std::array{ 2.00f,  2.00f, 0.30f, 1.0f},
            std::array{ 0.25f, -0.20f, 0.30f, 1.0f},
            std::array{ 0.75f, -0.20f, 0.30f, 1.0f},
            std::array{ 0.50f,  0.28f, 0.30f, 1.0f},
            std::array{ 2.00f,  2.00f, 0.30f, 1.0f},
        };
        constexpr std::array palette{1.0f, 0.5f, 1.0f, 1.0f};
        constexpr std::array<std::uint16_t, 10> indices{0xffff, 0xffff, 1, 2, 3, 4, 5, 6, 7, 8};
        id<MTLBuffer> vertices = [device newBufferWithBytes:control_points.data()
            length:sizeof(control_points) options:MTLResourceStorageModeShared];
        id<MTLBuffer> uniform = [device newBufferWithBytes:palette.data() length:sizeof(palette)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> index = [device newBufferWithBytes:indices.data() length:sizeof(indices)
                                                   options:MTLResourceStorageModeShared];
        std::array<std::uint32_t, 21> flat{};
        flat[20] = 77;
        auto aux = MetalShadGtAuxData{.xoffset = 32.0f, .yoffset = 32.0f, .xscale = 32.0f, .yscale = 32.0f};
        ARMGT_CHECK(aux.MarkBufferValid(3) && aux.MarkBufferValid(4));
        aux.valid_images[0] = 12;
        id<MTLBuffer> flat_buffer = [device newBufferWithBytes:flat.data() length:sizeof(flat)
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> aux_buffer = [device newBufferWithBytes:&aux length:sizeof(aux)
                                                        options:MTLResourceStorageModeShared];
        ARMGT_CHECK(vertices && uniform && index && flat_buffer && aux_buffer);
        auto* paint_info = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                             width:1 height:1 mipmapped:NO];
        paint_info.usage = MTLTextureUsageShaderRead;
        paint_info.storageMode = MTLStorageModeShared;
        id<MTLTexture> paint = [device newTextureWithDescriptor:paint_info];
        id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
        ARMGT_CHECK(paint && sampler);
        auto* shadow_info = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                               width:kExtent height:kExtent mipmapped:NO];
        shadow_info.textureType = MTLTextureType2DArray;
        shadow_info.arrayLength = 4;
        shadow_info.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        shadow_info.storageMode = MTLStorageModePrivate;
        id<MTLTexture> shadow = [device newTextureWithDescriptor:shadow_info];
        auto* compare_info = [MTLSamplerDescriptor new];
        compare_info.compareFunction = MTLCompareFunctionLess;
        id<MTLSamplerState> compare = [device newSamplerStateWithDescriptor:compare_info];
        const auto producer = MetalRasterPipeline::Create(device, {depth_vertex, {}},
                                                           MTLPixelFormatInvalid, error);
        ARMGT_CHECK(shadow && compare && producer);
        constexpr std::array<std::uint8_t, 4> white{255, 255, 255, 255};
        [paint replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:white.data()
                  bytesPerRow:white.size()];
        const std::array<MetalTessellationResource, 2> vs{
            MetalTessellationBuffer{vertices, 0, sizeof(control_points)},
            MetalTessellationBuffer{vertices, 0, sizeof(control_points)},
        };
        std::vector<MetalTessellationResource> fs{
            MetalTessellationBuffer{uniform, 0, sizeof(palette)},
            MetalTessellationBuffer{flat_buffer, 0, sizeof(flat)},
            MetalTessellationBuffer{aux_buffer, 0, sizeof(aux)},
        };
        for (const auto& binding : material_bindings.subspan(3)) {
            ARMGT_CHECK(binding.descriptor_set == 2);
            switch (binding.descriptor_binding) {
            case 8: fs.emplace_back(paint); break;
            case 9: fs.emplace_back(sampler); break;
            case 10: fs.emplace_back(shadow); break;
            case 11: fs.emplace_back(compare); break;
            default: ARMGT_CHECK(false);
            }
        }
        MetalTessellationDraw draw{
            .vertex_source = MetalTessellationIndexBuffer{index, 4, MetalIndexFormat::Uint16, -1},
            .elements_per_instance = 8,
            .instance_count = 2,
            .first_instance = 3,
            .resources = {vs, {}, {}, fs},
        };
        const auto bytes = pipeline->ScratchBytes({&draw, 1}, error);
        ARMGT_CHECK(bytes && *bytes > 0);
        id<MTLBuffer> scratch = [device newBufferWithLength:*bytes
                                                   options:MTLResourceStorageModePrivate];
        MTLTextureDescriptor* texture_info = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                         width:kExtent height:kExtent mipmapped:NO];
        texture_info.storageMode = MTLStorageModePrivate;
        texture_info.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> texture = [device newTextureWithDescriptor:texture_info];
        id<MTLBuffer> readback = [device newBufferWithLength:kExtent * kRowBytes
                                                    options:MTLResourceStorageModeShared];
        ARMGT_CHECK(scratch && texture && readback);
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        const MTLViewport viewport{0, 0, kExtent, kExtent, 0, 1};
        id<MTLCommandBuffer> rejected = [queue commandBuffer];
        auto invalid = draw;
        invalid.resources[3] = {};
        ARMGT_CHECK(!pipeline->EncodePass(rejected, pass, viewport, nil, {&invalid, 1},
                                          {scratch, 0, *bytes}, error));
        ARMGT_CHECK(error.find("resource count") != std::string::npos);
        ARMGT_CHECK(!pipeline->EncodePass(rejected, pass, viewport, nil, {&draw, 1},
                                          {scratch, 0, *bytes - 1}, error));
        ARMGT_CHECK(error.find("scratch") != std::string::npos);
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        auto* greater_info = [MTLDepthStencilDescriptor new];
        greater_info.depthCompareFunction = MTLCompareFunctionGreater;
        greater_info.depthWriteEnabled = YES;
        id<MTLDepthStencilState> greater = [device newDepthStencilStateWithDescriptor:greater_info];
        auto* never_info = [MTLDepthStencilDescriptor new];
        never_info.depthCompareFunction = MTLCompareFunctionNever;
        id<MTLDepthStencilState> never = [device newDepthStencilStateWithDescriptor:never_info];
        ARMGT_CHECK(greater && never);
        for (std::uint32_t slice = 0; slice < 4; ++slice) {
            const bool filled = slice == 0 || slice == 3;
            ARMGT_CHECK(producer->Encode(commands, {.color = nil, .depth = shadow, .clear_depth = 0.25,
                .depth_state = filled ? greater : never, .depth_slices = {slice, 1}},
                {0, 3, 1}, error));
        }
        const bool encoded = pipeline->EncodePass(commands, pass, viewport, nil, {&draw, 1},
                                                  {scratch, 0, *bytes}, error);
        if (!encoded) std::fprintf(stderr, "%s\n", error.c_str());
        ARMGT_CHECK(encoded);
        const auto read_color = [&](id<MTLCommandBuffer> buffer) {
            id<MTLBlitCommandEncoder> blit = [buffer blitCommandEncoder];
            ARMGT_CHECK(blit);
            [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(kExtent, kExtent, 1)
                         toBuffer:readback destinationOffset:0
            destinationBytesPerRow:kRowBytes destinationBytesPerImage:kExtent * kRowBytes];
            [blit endEncoding];
            [buffer commit];
            [buffer waitUntilCompleted];
            if (buffer.status != MTLCommandBufferStatusCompleted) {
                const char* detail = buffer.error.localizedDescription.UTF8String;
                std::fprintf(stderr, "%s\n", detail ? detail : "Metal tessellation command failed");
            }
            ARMGT_CHECK(buffer.status == MTLCommandBufferStatusCompleted);
        };
        read_color(commands);
        CheckPixel(readback, 16, 18, {64, 64, 64, 255});
        CheckPixel(readback, 48, 18, {64, 32, 64, 255});
        CheckPixel(readback, 16, 46, {64, 64, 64, 255});
        CheckPixel(readback, 48, 46, {64, 32, 64, 255});
        CheckPixel(readback, 32, 32, {0, 0, 0, 255});
        if (argc == 9) {
            // Same control points, hull and fragment as above. The domain
            // broadcasts the selected row in valid_images.x, and samples it
            // only if its bit is set in valid_images.y.
            const auto table_domain = ReadSpirv(argv[8]);
            auto table = MetalTessellationPipeline::Create(
                device, {local, hull, table_domain, fragment, 4, MetalIndexFormat::Uint16},
                layout, error);
            if (!table) std::fprintf(stderr, "%s\n", error.c_str());
            ARMGT_CHECK(table);
            const auto solid = [&](std::array<std::uint8_t, 4> rgba) {
                id<MTLTexture> tex = [device newTextureWithDescriptor:paint_info];
                [tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0
                          withBytes:rgba.data() bytesPerRow:rgba.size()];
                return tex;
            };
            const auto red = solid({255, 0, 0, 255});
            const auto green = solid({0, 255, 0, 255});
            const auto blue = solid({0, 0, 255, 255});
            id<MTLBuffer> params = [device newBufferWithLength:sizeof(aux)
                                                      options:MTLResourceStorageModeShared];
            std::vector<MetalTessellationResource> ds;
            for (const auto& binding : table->Bindings(MetalTessellationStage::Domain)) {
                if (binding.shadgt_aux_data) ds.emplace_back(MetalTessellationBuffer{params, 0, sizeof(aux)});
                else if (binding.descriptor_binding == 8) ds.emplace_back(sampler);
                else if (binding.descriptor_binding == 7) ds.emplace_back(red);
                else if (binding.descriptor_binding == 9) ds.emplace_back(green);
                else ds.emplace_back(blue);
            }
            ARMGT_CHECK(ds.size() == 34);
            auto table_draw = draw;
            table_draw.resources[2] = ds;
            const auto check_row = [&](std::uint32_t row, std::uint32_t valid,
                                       std::array<std::uint8_t, 4> expected) {
                auto input = aux;
                input.valid_images[0] = row;
                input.valid_images[1] = valid;
                std::memcpy(params.contents, &input, sizeof(input));
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                ARMGT_CHECK(table->EncodePass(cb, pass, viewport, nil, {&table_draw, 1},
                                              {scratch, 0, *bytes}, error));
                read_color(cb);
                CheckPixel(readback, 16, 18, expected);
                CheckPixel(readback, 16, 46, expected);
            };
            check_row(0, 1, {64, 0, 0, 255});
            check_row(1, 2, {0, 64, 0, 255});
            check_row(31, 0x80000000u, {0, 0, 64, 255});
            check_row(1, 1, {0, 0, 0, 0});
            check_row(32, 1, {0, 0, 0, 0});
        }
        for (const auto polygon_control : {2u, 6u, 7u}) {
            draw.faces = DecodeMetalRasterFaceState(9, polygon_control);
            id<MTLCommandBuffer> face_commands = [queue commandBuffer];
            id<MTLBuffer> scratch_readback = nil;
            if (draw.faces.cull == MetalFaceCull::Both) {
                id<MTLBlitCommandEncoder> clear = [face_commands blitCommandEncoder];
                ARMGT_CHECK(clear);
                [clear fillBuffer:scratch range:NSMakeRange(0, *bytes) value:0];
                [clear endEncoding];
                scratch_readback = [device newBufferWithLength:*bytes options:MTLResourceStorageModeShared];
                ARMGT_CHECK(scratch_readback);
            }
            ARMGT_CHECK(pipeline->EncodePass(face_commands, pass, viewport, nil, {&draw, 1},
                                              {scratch, 0, *bytes}, error));
            if (scratch_readback) {
                id<MTLBlitCommandEncoder> copy = [face_commands blitCommandEncoder];
                ARMGT_CHECK(copy);
                [copy copyFromBuffer:scratch sourceOffset:0 toBuffer:scratch_readback destinationOffset:0 size:*bytes];
                [copy endEncoding];
            }
            read_color(face_commands);
            const std::array<std::uint8_t, 4> expected = polygon_control == 6 ?
                std::array<std::uint8_t, 4>{64, 64, 64, 255} : std::array<std::uint8_t, 4>{0, 0, 0, 255};
            CheckPixel(readback, 16, 18, expected);
            if (scratch_readback) {
                const auto contents = std::span(static_cast<const std::byte*>(scratch_readback.contents), *bytes);
                ARMGT_CHECK(std::ranges::any_of(contents, [](auto byte) { return byte != std::byte{0}; }));
            }
        }
        std::puts("Rendered two distinct Metal patches in each of two instances");
        CheckGuestPatchScanout({local, hull, domain, fragment}, depth_vertex,
                               std::as_bytes(std::span{control_points}),
                               std::as_bytes(std::span{palette}), std::as_bytes(std::span{indices}));
        CheckGuestPatchMrt({local, hull, domain, ReadSpirv(argv[6])}, ReadSpirv(argv[7]),
                           std::as_bytes(std::span{control_points}));
    }
}

