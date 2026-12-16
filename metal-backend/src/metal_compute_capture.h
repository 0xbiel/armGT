#pragma once

#import <Metal/Metal.h>

#include "armgt/metal_backend.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_tessellation_shader.hpp"
#include "metal_shader_resources.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <thread>

namespace armgt {

// Opt-in, terminal capture for a dispatch that cannot safely be submitted again.
inline std::optional<std::uint64_t> ComputeCaptureHash() {
    static const auto target = []() -> std::optional<std::uint64_t> {
        const char* value = std::getenv("ARMGT_STOP_BEFORE_CS");
        if (!value) return {};
        std::string_view hex{value};
        if (hex.starts_with("0x")) hex.remove_prefix(2);
        std::uint64_t hash;
        auto [end, error] = std::from_chars(hex.data(), hex.data() + hex.size(), hash, 16);
        if (error != std::errc{} || end != hex.data() + hex.size() || !std::getenv("ARMGT_CS_CAPTURE_DIR")) {
            std::fprintf(stderr, "ARMGT_STOP_BEFORE_CS requires a hexadecimal hash and ARMGT_CS_CAPTURE_DIR\n");
            std::_Exit(1);
        }
        return hash;
    }();
    return target;
}

[[noreturn]] inline void CaptureComputeAndStop(
    id<MTLCommandBuffer> cmd, std::uint64_t hash, const char* engine,
    const MetalGuestComputeDispatch& dispatch, std::array<std::uint32_t, 3> dims,
    const MetalVerifiedShaderProgram& program, const std::string& msl,
    const MetalShaderStageInputs& inputs, std::span<const MetalTessellationBinding> bindings,
    std::span<const MetalTessellationResource> resources, const MetalShaderBufferSizes& sizes) {
    auto fail = [](const char* reason) {
        std::fprintf(stderr, "[armgt-capture] Stopped before dispatch: %s\n", reason);
        std::_Exit(1);
    };
    const std::filesystem::path dir{std::getenv("ARMGT_CS_CAPTURE_DIR")};
    std::error_code ec;
    if (!std::filesystem::create_directory(dir, ec)) fail("capture directory must be new");
    auto save = [&](const std::string& name, std::span<const std::byte> bytes) {
        std::ofstream out(dir / name, std::ios::binary);
        if (!bytes.empty()) out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        out.close();
        if (!out) fail("could not write capture file");
    };
    save("shader.gcn", std::as_bytes(std::span{program.gcn}));
    save("shader.spv", std::as_bytes(std::span{program.spirv}));
    save("shader.msl", std::as_bytes(std::span{msl}));
    save("flat.bin", std::as_bytes(std::span{inputs.flat_words}));
    save("user_data.bin", std::as_bytes(std::span{dispatch.user_data}));
    save("buffer_sizes.bin", std::as_bytes(std::span{sizes}));
    std::ofstream index(dir / "dispatch.txt");
    index << "engine " << engine << "\nhash 0x" << std::hex << hash << "\nshader 0x"
          << dispatch.shader_address << "\nindirect 0x" << dispatch.indirect_args_address
          << "\nrsrc 0x" << dispatch.pgm_rsrc1 << " 0x" << dispatch.pgm_rsrc2 << std::dec << '\n';
    auto triple = [&](const char* key, const auto& v) {
        index << key << ' ' << v[0] << ' ' << v[1] << ' ' << v[2] << '\n';
    };
    triple("grid", dims);
    triple("group_start", dispatch.group_start);
    triple("workgroup", dispatch.workgroup_size);
    triple("partial_workgroup", dispatch.partial_workgroup_size);

    constexpr NSUInteger max_prefix = 4 * 1024 * 1024;
    std::vector<id<MTLBuffer>> copies(resources.size(), nil);
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    if (!blit) fail("could not encode buffer snapshots");
    for (std::size_t i = 0; i < resources.size(); ++i) {
        const auto& binding = bindings[i];
        index << "binding " << i << " set " << binding.descriptor_set << " binding "
              << binding.descriptor_binding << " metal_slot " << binding.metal_index
              << " kind " << static_cast<int>(binding.kind);
        if (auto* gi = std::get_if<std::size_t>(&inputs.bindings[i])) {
            const auto& guest = inputs.guest_buffers[*gi];
            index << " guest 0x" << std::hex << guest.address << " control 0x" << guest.control_word
                  << std::dec << " stride " << guest.stride << " guest_bytes " << guest.byte_size
                  << " writable " << inputs.guest_buffer_writable[*gi];
        }
        if (auto* view = std::get_if<MetalTessellationBuffer>(&resources[i])) {
            const auto count = std::min(max_prefix, view->length);
            index << " offset " << view->offset << " length " << view->length << " captured " << count;
            if (count) {
                copies[i] = [cmd.device newBufferWithLength:count options:MTLResourceStorageModeShared];
                if (!copies[i]) fail("could not allocate buffer snapshot");
                [blit copyFromBuffer:view->buffer sourceOffset:view->offset toBuffer:copies[i]
                   destinationOffset:0 size:count];
            }
        }
        index << '\n';
    }
    [blit endEncoding];
    index.close();
    if (!index) fail("could not write dispatch manifest");
    // Copies must observe preceding work on this command buffer and its queue dependencies.
    [cmd commit];
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cmd.status < MTLCommandBufferStatusCompleted && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (cmd.status != MTLCommandBufferStatusCompleted) fail("GPU snapshots did not complete");
    for (std::size_t i = 0; i < copies.size(); ++i) {
        if (auto copy = copies[i])
            save("binding_" + std::to_string(i) + ".bin",
                 {static_cast<const std::byte*>(copy.contents), copy.length});
    }
    std::fprintf(stderr, "[armgt-capture] Captured dispatch before execution in %s\n", dir.c_str());
    std::_Exit(86);
}

} // namespace armgt
