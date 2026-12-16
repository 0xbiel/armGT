#include "metal_compute_reduction_dispatch.h"
#include "metal_compute_reduction_fixture.h"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace {
using namespace armgt;
using namespace armgt::metal::reduction;
using Kind = MetalTessellationResourceKind;
using Word = std::uint32_t;
using Buffer = MetalTessellationBuffer;

void Test(id<MTLDevice> device) {
    auto split = Lower(kReduction, "main0");
    ARMGT_CHECK(split);
    MetalGuestComputeDispatch dispatch;
    dispatch.workgroup_size = {4, 8, 16};
    dispatch.pgm_rsrc2 = 8u << 15;

    MetalVerifiedComputeProgram guest{};
    guest.workgroup_size = dispatch.workgroup_size;
    guest.stage.bind_shadgt_aux_data = true;
    MetalVerifiedShaderBuffer shared{};
    shared.kind = MetalVerifiedShaderBuffer::Kind::SharedMemory;
    shared.descriptor_binding = 1;
    shared.shader_buffer_index = 1;
    shared.writable = true;
    guest.stage.buffers.push_back(shared);
    MetalShaderStageLayout layout{};
    layout.uses_buffer_sizes = true;
    std::vector<MetalTessellationBinding> bindings;
    for (Word i = 0; i < 4; ++i) {
        const auto kind = i ? Kind::StorageBuffer : Kind::PushConstants;
        bindings.push_back({.kind = kind,
                            .descriptor_set = 0,
                            .descriptor_binding = i ? i - 1 : 0,
                            .metal_index = i,
                            .count = 1,
                            .shadgt_aux_data = i == 0,
                            .writable = i >= 2});
        layout.arguments.push_back({.kind = kind, .slot = i, .sampler_slot = 0, .writable = i >= 2});
    }
    const auto mapping = Layout(split->shape, guest, layout, bindings);
    ARMGT_CHECK(mapping);
    bindings[2].descriptor_binding = 7;
    ARMGT_CHECK(!Layout(split->shape, guest, layout, bindings));
    bindings[2].descriptor_binding = 1;
    guest.stage.buffers[0].shader_buffer_index = 2;
    ARMGT_CHECK(!Layout(split->shape, guest, layout, bindings));

    Candidate job;
    job.shape = split->shape;
    job.slots = *mapping;
    job.start = Compile(device, std::move(split->start));
    job.finish = Compile(device, std::move(split->finish));
    ARMGT_CHECK(job.start && job.finish);
    auto queue = [device newCommandQueue];
    ARMGT_CHECK(queue);
    for (const bool concurrent : {false, true}) {
        @autoreleasepool {
            MetalShaderStageInputs inputs{};
            inputs.bindings = {MetalShaderStageInputs::AuxData{}, std::size_t{0},
                               MetalShaderStageInputs::SharedMemory{}, std::size_t{1}};
            inputs.aux.valid_buffers[0] = 7;
            constexpr std::array<Word, 4> input{2u, 3u, 11u, 17u};
            constexpr Word sentinel = 0xdcdcdcdcu;
            auto aux = [device newBufferWithBytes:&inputs.aux
                                           length:sizeof(inputs.aux)
                                          options:MTLResourceStorageModeShared];
            auto seed = [device newBufferWithLength:512 options:MTLResourceStorageModeShared];
            auto scratch = [device newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
            auto readback = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            auto output = [device newBufferWithLength:512 options:MTLResourceStorageModeShared];
            ARMGT_CHECK(aux && seed && scratch && readback && output);
            std::memcpy(static_cast<char*>(seed.contents) + 256, input.data(), sizeof(input));
            std::memset(output.contents, 0xdc, output.length);
            std::vector<MetalTessellationResource> resources{
                Buffer{aux, 0, sizeof(inputs.aux)}, Buffer{seed, 256, sizeof(input)},
                Buffer{scratch, 0, 4096}, Buffer{output, 256, sizeof(Word)}};
            MetalShaderBufferSizes sizes{};
            std::string error;
            ARMGT_CHECK(ValidateMetalShaderResources(layout, resources, device, nil, {}, sizes, error));
            const auto eligible = [&] {
                return job.CanUse(dispatch, dispatch.group_count, inputs, resources, sizes);
            };
            job.ready.store(false);
            ARMGT_CHECK(!eligible());
            job.ready.store(true);
            dispatch.indirect_args_address = 64;
            ARMGT_CHECK(!eligible());
            dispatch.indirect_args_address = 0;
            dispatch.partial_workgroup_size[2] = 8;
            ARMGT_CHECK(!eligible());
            dispatch.partial_workgroup_size[2] = 0;
            dispatch.group_count[0] = 2;
            ARMGT_CHECK(!eligible());
            dispatch.group_count[0] = 1;
            inputs.aux.buffer_offsets[1] = 4;
            ARMGT_CHECK(!eligible());
            inputs.aux.buffer_offsets[1] = 0;
            std::get<Buffer>(resources[2]).offset = 4;
            ARMGT_CHECK(!eligible());
            std::get<Buffer>(resources[2]).offset = 0;
            ARMGT_CHECK(eligible());

            auto commands = [queue commandBuffer];
            auto encoder =
                [commands computeCommandEncoderWithDispatchType:(concurrent ? MTLDispatchTypeConcurrent
                                                                            : MTLDispatchTypeSerial)];
            [encoder setComputePipelineState:job.start];
            BindMetalComputeResources(encoder, layout, resources, sizes);
            job.Encode(encoder, concurrent);
            [encoder endEncoding];
            auto blit = [commands blitCommandEncoder];
            [blit copyFromBuffer:scratch sourceOffset:0 toBuffer:readback destinationOffset:0 size:4096];
            [blit endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);

            // Compute every intermediate word independently. Each slice origin
            // replaces its first word with its partial sum before the final fold.
            std::array<Word, 1024> expected{};
            Word total = 0;
            for (Word z = 0; z < 16; ++z) {
                Word sum = 0;
                for (Word y = 0; y < 8; ++y) {
                    for (Word x = 0; x < 4; ++x) {
                        auto i = 2 * (32 * z + 4 * y + x);
                        expected[i] = input[x] + y;
                        expected[i + 1] = input[x] + z;
                        sum += expected[i] + expected[i + 1];
                    }
                }
                expected[64 * z] = sum;
                total += sum;
            }
            ARMGT_CHECK(std::memcmp(readback.contents, expected.data(), sizeof(expected)) == 0);
            const auto* actual = static_cast<const Word*>(output.contents);
            for (Word i = 0; i < 128; ++i)
                ARMGT_CHECK(actual[i] == (i == 64 ? total : sentinel));
        }
    }
}
} // namespace

int main() {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        Test(device);
    }
}
