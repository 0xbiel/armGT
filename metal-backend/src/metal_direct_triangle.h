#pragma once

#include "metal_direct_buffers.h"

#include "armgt/direct/buffer.hpp"
#include "armgt/direct/triangle_gather.hpp"
#include "armgt/metal_backend.hpp"

namespace armgt::metal {

// Draw-local. The CPU owns only the V# and submitted index snapshot. The
// selector bytes stay in the exact buffer the VS reads, including UMA views.
struct DirectTriangle {
    direct::triangle::Link link{};
    direct::BufferBinding vertices{};
    std::size_t vertex_row{};
    direct::triangle::SubmittedDraw draw{};
    std::uint64_t mapping{}, writes{};

    bool Stable(const GuestMemoryMap& map) const {
        return mapping == map.MappingGeneration() && writes == map.RendererWriteSequence();
    }

    // Check the result of the actual vertex snapshot, including the fast
    // UMA case. An SRT cache hit alone cannot identify a guest buffer.
    bool Matches(const MetalShaderStageInputs& inputs) const {
        const auto slot = link.table_dword / 4;
        if (vertex_row >= inputs.bindings.size() || slot >= inputs.aux.buffer_offsets.size() ||
            inputs.aux.buffer_offsets[slot] ||
            !(inputs.aux.valid_buffers[slot / 32] & (1u << (slot % 32)))) return false;
        const auto& row = inputs.bindings[vertex_row];
        if (const auto* cached = std::get_if<MetalShaderStageInputs::CachedBuffer>(&row))
            return cached->address == vertices.address && cached->byte_size == vertices.byte_length;
        const auto* i = std::get_if<std::size_t>(&row);
        if (!i || *i >= inputs.guest_buffers.size() || *i >= inputs.guest_buffer_writable.size() ||
            inputs.guest_buffer_writable[*i]) return false;
        const auto& value = inputs.guest_buffers[*i];
        return value.address == vertices.address && value.byte_size == vertices.byte_length &&
               value.stride == vertices.stride && !value.open_ended && !value.swizzled &&
               value.control_word == link.Control();
    }

    // Called only after Matches succeeds on this draw. Use the true Metal
    // offset and the logical guest length, never a padded allocation size.
    std::optional<direct::triangle::Params> Prepare(std::size_t offset, std::size_t length,
                                                    std::size_t capacity) const {
        if (length != vertices.byte_length) return std::nullopt;
        return direct::triangle::Prepare(link, {
            link.table_sgpr, link.table_dword, link.Control(), vertices.stride,
            offset, length, capacity, true, true, true}, draw);
    }
};

template<class Ready, class Allocate>
std::optional<DirectTriangle> CaptureDirectTriangle(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& guest, const direct::triangle::Link& link,
    const MetalVerifiedShaderStage& stage, std::span<const MetalTessellationBinding> rows,
    std::size_t uploaded, DirectBufferBudget& budget, const Ready& ready, const Allocate& allocate,
    const direct::BindingPlan* native = nullptr, std::size_t fetch_begin = 0) try {
    using Kind = MetalTessellationResourceKind;
    using Buffer = MetalVerifiedShaderBuffer;
    using Upload = DirectBufferUpload;
    const auto& state = guest.state;
    const auto& vs = state.Program(MetalGuestGraphicsStage::Vs);
    const auto users = (vs.Resources2() >> 1) & 31u;
    if (state.primitive != 4 || state.primitive_restart || state.stage_enable ||
        guest.indirect_args_address || guest.first_instance || state.instances > 1 ||
        (!native && (!stage.bind_shadgt_aux_data || link.single)) || !link.Valid() ||
        users < 4 || users > vs.UserData().size()) return std::nullopt;
    DirectTriangle result{};
    result.link = link;
    result.mapping = memory.map.MappingGeneration();
    result.writes = memory.map.RendererWriteSequence();
    const auto readable = [&](GuestMemoryRange range) {
        return result.Stable(memory.map) && memory.HasReader() && memory.map.HasUniqueBacking(range) &&
               !memory.map.IsSubresourceGpuWritten(range.address, range.size) && ready(range) &&
               budget.Take(range.size);
    };
    constexpr auto limit = std::uint64_t{1} << 40;
    if (native) {
        // Use the exact fetch binding handed to the native vertex function.
        // The PS selector must not observe a second read of the V# table.
        bool found = false;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto index = rows[i].descriptor_binding;
            if (index < fetch_begin || index >= native->resources.size()) continue;
            const auto& value = native->resources[index];
            const auto& r = value.provenance;
            if (r.kind != direct::ResourceKind::Buffer || !r.formatted || r.word_count != 4) continue;
            bool match = true;
            for (unsigned j = 0; j < 4; ++j) {
                const auto& w = r.words[j];
                match &= w.source == direct::WordSource::RootWord &&
                         w.root_sgpr == link.table_sgpr && w.value == link.table_dword + j;
            }
            if (!match) continue;
            if (found || rows[i].kind != Kind::StorageBuffer || rows[i].writable ||
                rows[i].metal_index != value.slot || value.dummy || !value.buffer ||
                value.word_count != 4 || value.words[3] != link.Control() ||
                !value.byte_length || value.byte_length != value.buffer->byte_length ||
                value.address != value.buffer->address || value.address > limit - value.byte_length)
                return std::nullopt;
            result.vertex_row = i;
            result.vertices = *value.buffer;
            found = true;
        }
        if (!found) return std::nullopt;
    } else {
        const auto slot = link.table_dword / 4;
        const auto matches = [slot](const auto& r) { return !r.descriptor_set && r.descriptor_binding == slot; };
        const auto row = std::ranges::find_if(rows, matches);
        const auto source = std::ranges::find_if(stage.buffers, matches);
        if (row == rows.end() || row->kind != Kind::StorageBuffer || row->writable ||
            row->shadgt_aux_data || row->count != 1 || std::ranges::count_if(rows, matches) != 1 ||
            source == stage.buffers.end() || std::ranges::count_if(stage.buffers, matches) != 1 ||
            source->kind != Buffer::Kind::Guest || source->shader_buffer_index != slot ||
            source->writable || source->swizzled || source->null_descriptor ||
            source->control_word != link.Control()) return std::nullopt;
        result.vertex_row = row - rows.begin();
        const auto table = (std::uint64_t{vs.UserData()[3]} << 32) | vs.UserData()[2];
        const auto delta = link.table_dword * 4;
        std::array<std::uint32_t, 4> words{};
        if (!table || table % 4 || table > limit - delta - sizeof(words) ||
            !readable({table + delta, sizeof(words)}) ||
            !memory.Read(table + delta, std::as_writable_bytes(std::span(words))) ||
            !result.Stable(memory.map) || words[3] != source->control_word) return std::nullopt;
        const auto vertex = direct::DecodeBuffer(words);
        if (!vertex || !vertex->byte_length || vertex->stride != source->stride ||
            vertex->address > limit - vertex->byte_length ||
            !memory.map.IsValidMapping(vertex->address, vertex->byte_length)) return std::nullopt;
        result.vertices = *vertex;
    }

    std::string error;
    const auto geometry = PrepareMetalTriangleGeometry(guest, error);
    if (!geometry) return std::nullopt;
    auto& draw = result.draw;
    draw.count = guest.count;
    draw.direct_triangle_list = draw.one_instance = draw.original_indices = true;
    if (const auto* linear = std::get_if<MetalTriangleList>(&*geometry)) {
        draw.first_vertex = linear->first_vertex;
    } else {
        const auto& indexed = std::get<MetalGuestIndexedTriangles>(*geometry);
        const auto size = indexed.byte_size;
        // The immutable raster index stream is not a PS root descriptor.
        // Native gathers share it with the draw. Keep ordinary uploads
        // under their original cap and charge the actual snapshot once
        // against both the frame's read quota and raster index allocator.
        constexpr std::size_t max_index_snapshot = 1u << 20;
        if (size > (native ? max_index_snapshot : Upload::kPerBinding) ||
            uploaded > Upload::kPerDraw || (!native && size > Upload::kPerDraw - uploaded) ||
            !readable({indexed.address, size})) return std::nullopt;
        // The submission and PS share one upload. Never scan an UMA pointer
        // or re-read guest indices after validating their range.
        auto snapshot = allocate(size);
        if (snapshot.size() < size || !memory.Read(indexed.address, snapshot.last(size)) ||
            !result.Stable(memory.map)) return std::nullopt;
        draw.index_size = MetalIndexElementBytes(indexed.draw.format);
        draw.base_vertex = indexed.draw.base_vertex;
        draw.index_snapshot = snapshot;
        draw.index_offset = snapshot.size() - size;
        draw.immutable_indices = true;
    }
    if (!result.Stable(memory.map)) return std::nullopt;
    return result;
} catch (...) {
    return std::nullopt;
}

} // namespace armgt::metal
