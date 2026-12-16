#pragma once
// Keep the existing PSO until both projected kernels are ready.
#include "metal_compute_reduction.h"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "metal_msl_library.h"
#include "metal_shader_resources.h"
#import <dispatch/dispatch.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>

namespace armgt::metal::reduction {
struct Resources {
    std::size_t scratch{}, auxiliary{};
    std::uint32_t scratch_index{};
};
inline bool Direct(const Shape& shape, const MetalGuestComputeDispatch& dispatch, const Dimensions& dims) {
    constexpr Dimensions single{1, 1, 1};
    return dims == single && dispatch.group_count == single && !dispatch.indirect_args_address &&
           dispatch.workgroup_size == shape.lanes && dispatch.partial_workgroup_size == Dimensions{} &&
           dispatch.group_start == Dimensions{} &&
           ((dispatch.pgm_rsrc2 >> 15) & 0x1ffu) * 512u == shape.bytes;
}
inline std::optional<Resources> Layout(const Shape& shape, const MetalVerifiedComputeProgram& guest,
                                       const MetalShaderStageLayout& layout,
                                       const std::vector<MetalTessellationBinding>& bindings) {
    using Kind = MetalTessellationResourceKind;
    if (guest.workgroup_size != shape.lanes || !guest.stage.bind_shadgt_aux_data || guest.store_coverage ||
        guest.unresolved_storage_descriptor || !layout.uses_buffer_sizes ||
        layout.arguments.size() != bindings.size() ||
        shape.scratch_slot >= MetalTessellationBufferSlots::sizes || !std::has_single_bit(shape.mask))
        return {};
    Resources slots{bindings.size(), bindings.size(),
                    static_cast<std::uint32_t>(std::countr_zero(shape.mask))};
    const MetalVerifiedShaderBuffer* shared = nullptr;
    for (const auto& b : guest.stage.buffers) {
        if (b.kind == MetalVerifiedShaderBuffer::Kind::GdsBuffer) return {};
        if (b.kind != MetalVerifiedShaderBuffer::Kind::SharedMemory) continue;
        if (shared || b.shader_buffer_index != slots.scratch_index) return {};
        shared = &b;
    }
    if (!shared) return {};
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        const auto& b = bindings[i];
        const auto& arg = layout.arguments[i];
        if (b.count != 1 || arg.slot != b.metal_index || arg.kind != b.kind) return {};
        if (b.shadgt_aux_data) {
            if (slots.auxiliary != bindings.size() || b.kind != Kind::PushConstants || b.metal_index != 0 ||
                arg.writable || arg.buffer_size > sizeof(MetalShadGtAuxData))
                return {};
            slots.auxiliary = i;
        }
        if (b.kind != Kind::StorageBuffer || b.metal_index != shape.scratch_slot) continue;
        if (slots.scratch != bindings.size() || !b.writable || !arg.writable ||
            b.descriptor_set != shared->descriptor_set || b.descriptor_binding != shared->descriptor_binding)
            return {};
        slots.scratch = i;
    }
    if (slots.scratch == bindings.size() || slots.auxiliary == bindings.size() ||
        slots.scratch == slots.auxiliary)
        return {};
    return slots;
}
struct Candidate {
    Shape shape;
    Resources slots;
    id<MTLComputePipelineState> start = nil, finish = nil;
    std::atomic<bool> ready{false};
    // Access only after the normal binding, range, and PSO checks have passed.
    [[nodiscard]] bool CanUse(const MetalGuestComputeDispatch& dispatch, const Dimensions& dims,
                              const MetalShaderStageInputs& inputs,
                              std::span<const MetalTessellationResource> resources,
                              const MetalShaderBufferSizes& sizes) const {
        using I = MetalShaderStageInputs;
        if (!ready.load(std::memory_order_acquire)) return false;
        if (!Direct(shape, dispatch, dims)) return false;
        if (resources.size() != inputs.bindings.size() ||
            resources.size() <= std::max(slots.scratch, slots.auxiliary) ||
            !std::holds_alternative<I::SharedMemory>(inputs.bindings[slots.scratch]) ||
            !std::holds_alternative<I::AuxData>(inputs.bindings[slots.auxiliary]))
            return false;
        if (shape.scratch_slot >= sizes.size() || sizes[shape.scratch_slot] != shape.bytes ||
            !(inputs.aux.valid_buffers[0] & shape.mask) ||
            slots.scratch_index >= inputs.aux.buffer_offsets.size() ||
            inputs.aux.buffer_offsets[slots.scratch_index])
            return false;
        const auto* scratch = std::get_if<MetalTessellationBuffer>(&resources[slots.scratch]);
        const auto* aux = std::get_if<MetalTessellationBuffer>(&resources[slots.auxiliary]);
        if (!scratch || !aux || !scratch->buffer || !aux->buffer || scratch->buffer == aux->buffer ||
            scratch->offset || scratch->length != shape.bytes || scratch->guest_length ||
            scratch->cpu_snapshot || aux->length != sizeof(MetalShadGtAuxData) ||
            aux->offset % alignof(MetalShadGtAuxData))
            return false;
        // The resource is the dedicated, freshly-created buffer from the
        // SharedMemory path. No imported, suballocated or aliased scratch.
        if (scratch->buffer.storageMode != MTLStorageModePrivate || scratch->buffer.length != shape.bytes ||
            scratch->buffer.heap)
            return false;
        for (std::size_t i = 0; i < resources.size(); ++i) {
            if (i == slots.scratch) continue;
            const auto* other = std::get_if<MetalTessellationBuffer>(&resources[i]);
            if (other && other->buffer == scratch->buffer) return false;
        }
        return true;
    }
    // Resource bindings and offsets are inherited unchanged. The caller has
    // selected start in place of its original PSO. Both physical dispatches
    // stay in the original encoder, behind/inside all original ACE hazards.
    void Encode(id<MTLComputeCommandEncoder> encoder, bool concurrent) const {
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, shape.lanes[2])
                threadsPerThreadgroup:MTLSizeMake(shape.lanes[0], shape.lanes[1], 1)];
        if (concurrent) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
        [encoder setComputePipelineState:finish];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(shape.lanes[2], 1, 1)];
    }
};
inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("ARMGT_GPU_SPLIT_REDUCTIONS");
        const char* math = std::getenv("ARMGT_METAL_MATH_MODE");
        return value && std::strcmp(value, "1") == 0 && (!math || std::strcmp(math, "relaxed") != 0);
    }();
    return enabled;
}
inline id<MTLComputePipelineState> Compile(id<MTLDevice> device, std::string text) {
    MetalMslSource source{std::move(text), "main0"};
    std::string err;
    auto function = CompileMetalFunction(device, source, "split reduction", err);
    if (!function) return nil;
    NSError* error = nil;
    return [device newComputePipelineStateWithFunction:function error:&error];
}
inline std::shared_ptr<Candidate> Prepare(id<MTLDevice> device, const MetalTessellationMslStage& msl,
                                          const MetalShaderStageLayout& layout,
                                          const MetalVerifiedComputeProgram& guest,
                                          const MetalGuestComputeDispatch& dispatch) {
    // Limit both the total number of jobs and outstanding source memory.
    // The guest program remains usable during this serial utility work.
    if (!Enabled()) return {};
    static std::atomic_uint submissions{0};
    constexpr unsigned maxJobs = 4;
    if (submissions.load(std::memory_order_relaxed) >= maxJobs) return {};
    auto program = Lower(msl.shader.source, msl.shader.entry_point);
    if (!program) return {};
    const auto shape = program->shape;
    auto mapping = Layout(shape, guest, layout, msl.resources);
    if (!mapping || !Direct(shape, dispatch, dispatch.group_count)) return {};
    if (submissions.fetch_add(1, std::memory_order_relaxed) >= maxJobs) return {};
    auto job = std::make_shared<Candidate>();
    job->shape = shape;
    job->slots = *mapping;
    auto source = std::make_shared<Kernels>(std::move(*program));
    static dispatch_queue_t work = dispatch_queue_create(
        "armgt.compute.reduction",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
    dispatch_async(work, ^{
      @autoreleasepool {
          auto start = Compile(device, std::move(source->start));
          auto finish = start ? Compile(device, std::move(source->finish)) : nil;
          const bool ok = start && finish &&
                          start.maxTotalThreadsPerThreadgroup >= shape.lanes[0] * shape.lanes[1] &&
                          finish.maxTotalThreadsPerThreadgroup >= shape.lanes[2];
          if (ok) {
              job->start = start;
              job->finish = finish;
              job->ready.store(true, std::memory_order_release);
          }
      }
    });
    return job;
}
} // namespace armgt::metal::reduction
